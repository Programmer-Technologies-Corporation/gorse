// Copyright 2026 gorse Project Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// VideoHub fork: incremental item-to-item availability.
//
// Upstream only fills the item-to-item vector collections from the periodic
// master job, so a freshly inserted item has no neighbors until the next run.
// The helpers in this file let the REST layer index an item's embedding as soon
// as it is written and answer neighbor queries from the stored embedding when
// the item has not been indexed yet. Only embedding-based recommenders are
// supported: tags/users/auto vectors depend on dataset-wide IDF statistics that
// are only known to the master job.

package logics

import (
	"context"
	"iter"
	"maps"
	"slices"
	"sync"
	"time"

	"github.com/expr-lang/expr"
	"github.com/expr-lang/expr/vm"
	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/pkg/errors"
	"go.uber.org/zap"
)

var itemColumnPrograms sync.Map // column expression -> *vm.Program

func compileItemColumn(column string) (*vm.Program, error) {
	if program, ok := itemColumnPrograms.Load(column); ok {
		return program.(*vm.Program), nil
	}
	program, err := expr.Compile(column, expr.Env(map[string]any{"item": data.Item{}}))
	if err != nil {
		return nil, errors.WithStack(err)
	}
	itemColumnPrograms.Store(column, program)
	return program, nil
}

// ItemEmbedding evaluates the embedding column of an embedding-based
// item-to-item recommender for one item. present reports whether the column
// holds a value; err reports a value that is present but is not a numeric
// vector. The result is the same FP16 representation the
// periodic master job sends to the vector store.
func ItemEmbedding(cfg config.ItemToItemConfig, item *data.Item) (embedding []uint16, present bool, err error) {
	if cfg.Type != "embedding" {
		return nil, false, nil
	}
	program, err := compileItemColumn(cfg.Column)
	if err != nil {
		return nil, false, err
	}
	if item.Labels == nil {
		return nil, false, nil
	}
	result, err := expr.Run(program, map[string]any{"item": item})
	if err != nil || result == nil {
		// The column cannot be resolved for this label shape (missing key,
		// legacy string-array labels): the item simply has no embedding.
		return nil, false, nil
	}
	values, ok := floats.FromAny(result)
	if !ok {
		return nil, true, errors.Errorf("column %s of item %s is not a numeric vector", cfg.Column, item.ItemId)
	}
	if len(values) == 0 {
		return nil, false, nil
	}
	if !vectors.FiniteFloat16(values) {
		return nil, true, errors.Errorf("column %s of item %s contains a non-finite FP16 value", cfg.Column, item.ItemId)
	}
	return values, true, nil
}

// ItemVectorBatch holds the validated embeddings for one recommender. Prepare
// before persistence and publish only after the data write succeeds.
type ItemVectorBatch struct {
	Name             string
	Vectors          []vectors.Vector
	Skipped, Invalid int
}

func PrepareItemVectors(cfg config.ItemToItemConfig, items []data.Item, expected int) (ItemVectorBatch, error) {
	batch := ItemVectorBatch{Name: cfg.Name}
	for i := range items {
		item := &items[i]
		embedding, present, err := ItemEmbedding(cfg, item)
		if err != nil {
			if expected > 0 {
				return ItemVectorBatch{}, err
			}
			// Validation is opt-in. Isolate invalid values from the rest of
			// the batch even when they are allowed in the data store.
			batch.Invalid++
			log.Logger().Warn("invalid item embedding", zap.String("item_id", item.ItemId), zap.Error(err))
			continue
		}
		if !present {
			batch.Skipped++
			continue
		}
		if expected > 0 && len(embedding) != expected {
			return ItemVectorBatch{}, errors.Errorf("item %s: column %s has %d dimensions, expected %d",
				item.ItemId, cfg.Column, len(embedding), expected)
		}
		batch.Vectors = append(batch.Vectors, vectors.Vector{
			Id: item.ItemId, HValues: embedding, IsHidden: item.IsHidden, Categories: item.Categories,
		})
	}
	return batch, nil
}

// Index writes compatible vectors in bounded RPCs. Only the master may
// recreate an existing collection. A failed chunk does not block later ones.
func (b ItemVectorBatch) Index(ctx context.Context, client vectors.Database, vectorConfig vectors.VectorConfig, timestamp time.Time) (indexed, mismatched int, err error) {
	if len(b.Vectors) == 0 {
		return 0, 0, nil
	}
	collection := vectors.ItemToItemCollection(b.Name)
	dim, err := ensureDenseCollection(ctx, client, collection, b.Vectors[0].Len(), vectorConfig)
	if err != nil {
		return 0, 0, err
	}
	const batchSize = 256
	chunk := make([]vectors.Vector, 0, min(batchSize, len(b.Vectors)))
	for group := range slices.Chunk(b.Vectors, batchSize) {
		if err := ctx.Err(); err != nil {
			return indexed, mismatched, err
		}
		chunk = chunk[:0]
		for _, v := range group {
			if v.Len() != dim {
				mismatched++
				continue
			}
			v.Timestamp = timestamp
			chunk = append(chunk, v)
		}
		if len(chunk) == 0 {
			continue
		}
		if writeErr := client.AddVectors(ctx, collection, chunk); writeErr != nil {
			if err == nil {
				err = errors.WithStack(writeErr)
			}
			continue
		}
		indexed += len(chunk)
	}
	return indexed, mismatched, err
}

func ensureDenseCollection(ctx context.Context, client vectors.Database, collection string, dimension int, vectorConfig vectors.VectorConfig) (int, error) {
	info, err := client.DescribeCollection(ctx, collection)
	if errors.Is(err, storage.ErrNotFound) {
		createErr := client.AddCollection(ctx, collection, dimension, vectors.Euclidean, vectorConfig)
		if createErr == nil {
			return dimension, nil
		}
		// A concurrent writer may have created the collection first.
		info, err = client.DescribeCollection(ctx, collection)
		if err != nil {
			return 0, errors.WithStack(createErr)
		}
	}
	if err != nil {
		return 0, errors.WithStack(err)
	}
	if info.Distance != vectors.Euclidean {
		return 0, errors.Errorf("collection %s must use Euclidean distance for embedding neighbors", collection)
	}
	return info.Dimension, nil
}

// QueryItemToItemWithFallback only consults the data store if the source
// vector is missing. An empty category-filtered result is already definitive.
// The second result identifies fallback attempts, including misses and errors.
func QueryItemToItemWithFallback(ctx context.Context, client vectors.Database, dataClient data.Database, cfg config.ItemToItemConfig, itemId string, categories []string, n int, fallback bool) ([]cache.Score, bool, error) {
	collection := vectors.ItemToItemCollection(cfg.Name)
	indexed, err := client.GetVectors(ctx, collection, []string{itemId})
	if errors.Is(err, storage.ErrNotFound) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, errors.WithStack(err)
	}
	if len(indexed) > 0 {
		scores, err := queryItemNeighbors(ctx, client, cfg, indexed[0], categories, n)
		return scores, false, err
	}
	if !fallback || cfg.Type != "embedding" {
		return nil, false, nil
	}
	item, err := dataClient.GetItem(ctx, itemId)
	if errors.Is(err, storage.ErrNotFound) {
		return nil, true, nil
	}
	if err != nil {
		return nil, true, errors.WithStack(err)
	}
	embedding, present, err := ItemEmbedding(cfg, &item)
	if err != nil || !present {
		return nil, true, err
	}
	scores, err := queryItemNeighbors(ctx, client, cfg, vectors.Vector{Id: itemId, HValues: embedding}, categories, n)
	return scores, true, err
}

// QueryFeedbackNeighbors yields neighbors in feedback order. Bound the amount
// of data read ahead for session requests that stop at the context limit.
// Multiple positive signals on an item still contribute independently.
func QueryFeedbackNeighbors(ctx context.Context, client vectors.Database, cfg config.ItemToItemConfig, feedback []data.Feedback, categories []string, n int, fallback EmbeddingFallback) iter.Seq2[[]cache.Score, error] {
	return func(yield func([]cache.Score, error) bool) {
		for batch := range slices.Chunk(feedback, 64) {
			if err := ctx.Err(); err != nil {
				yield(nil, err)
				return
			}
			ids := make([]string, 0, len(batch))
			counts := make(map[string]int, len(batch))
			for _, f := range batch {
				if counts[f.ItemId] == 0 {
					ids = append(ids, f.ItemId)
				}
				counts[f.ItemId]++
			}
			indexed, err := client.GetVectors(ctx, vectors.ItemToItemCollection(cfg.Name), ids)
			if errors.Is(err, storage.ErrNotFound) {
				return // No collection exists to search, even with a stored source.
			}
			if err != nil {
				yield(nil, errors.WithStack(err))
				return
			}
			queries := make(map[string]vectors.Vector, len(ids))
			for _, v := range indexed {
				queries[v.Id] = v
			}
			var stored map[string][]uint16
			if fallback.client != nil && cfg.Type == "embedding" && len(queries) < len(ids) {
				stored = fallback.missing(ctx, cfg, ids, queries)
			}
			repeated := make(map[string][]cache.Score)
			for _, f := range batch {
				if err := ctx.Err(); err != nil {
					yield(nil, err)
					return
				}
				id := f.ItemId
				if scores, ok := repeated[id]; ok {
					if !yield(scores, nil) {
						return
					}
					continue
				}
				query, indexed := queries[id]
				if !indexed {
					if stored[id] == nil {
						continue
					}
					query = vectors.Vector{Id: id, HValues: stored[id]}
				}
				scores, err := queryItemNeighbors(ctx, client, cfg, query, categories, n)
				if err != nil && !indexed && ctx.Err() == nil {
					// A stale or malformed stored vector must not discard indexed candidates.
					log.Logger().Warn("item embedding fallback failed", zap.String("item_id", id), zap.Error(err))
					continue
				}
				if counts[id] > 1 {
					repeated[id] = scores
				}
				if !yield(scores, err) || err != nil {
					return
				}
			}
		}
	}
}

// EmbeddingFallback only loads sources missing from the index. Online requests
// read directly. A worker shares one cache across the users of a single run.
type EmbeddingFallback struct {
	client     data.Database
	dimensions int
	Cache      *EmbeddingCache
}

func NewEmbeddingFallback(client data.Database, cfg config.VideoHubConfig) EmbeddingFallback {
	if !cfg.IncrementalItemToItem {
		return EmbeddingFallback{}
	}
	return EmbeddingFallback{client: client, dimensions: cfg.EmbeddingDimensions}
}

// Limit retained vector payloads to 8 MiB at VideoHub's 256 dimensions when
// a recovering collection is nearly empty. Excess misses still participate.
const maxCachedEmbeddings = 16 * 1024

// EmbeddingCache retains just the FP16 embedding or a negative lookup, never
// the item's other labels. Its zero value is ready to use for one worker run.
type EmbeddingCache struct {
	mu      sync.Mutex
	entries map[embeddingKey]*embeddingBatch
}

type embeddingKey struct {
	column, id string
}

type embeddingBatch struct {
	ready  chan struct{}
	values map[string][]uint16
}

func (f EmbeddingFallback) missing(ctx context.Context, cfg config.ItemToItemConfig, ids []string, indexed map[string]vectors.Vector) map[string][]uint16 {
	missing := make([]string, 0, len(ids)-len(indexed))
	for _, id := range ids {
		if _, found := indexed[id]; !found {
			missing = append(missing, id)
		}
	}
	if f.Cache == nil {
		return f.load(ctx, cfg, missing)
	}
	return f.cached(ctx, cfg, missing, true)
}

func (f EmbeddingFallback) cached(ctx context.Context, cfg config.ItemToItemConfig, missing []string, retry bool) map[string][]uint16 {
	// Reserve the whole batch at once. Fetch our rows before waiting for
	// overlapping loads. Never hold the cache lock during a database call.
	c := f.Cache
	c.mu.Lock()
	if c.entries == nil {
		c.entries = make(map[embeddingKey]*embeddingBatch)
	}
	pending := make([]*embeddingBatch, len(missing))
	var batch *embeddingBatch
	var owned, uncached []string
	for i, id := range missing {
		key := embeddingKey{cfg.Column, id}
		if c.entries[key] == nil {
			if len(c.entries) >= maxCachedEmbeddings {
				uncached = append(uncached, id)
				continue
			}
			if batch == nil {
				batch = &embeddingBatch{ready: make(chan struct{})}
				owned = make([]string, 0, len(missing))
			}
			c.entries[key] = batch
			owned = append(owned, id)
		}
		pending[i] = c.entries[key]
	}
	c.mu.Unlock()
	if batch != nil {
		f.fill(ctx, cfg, batch, owned)
	}

	result := make(map[string][]uint16, len(pending))
	if len(uncached) > 0 {
		maps.Copy(result, f.load(ctx, cfg, uncached))
	}
	var failed []string
	for i, id := range missing {
		entry := pending[i]
		if entry == nil {
			continue
		}
		select {
		case <-ctx.Done():
			return nil
		case <-entry.ready:
			if retry && entry != batch && entry.values == nil {
				failed = append(failed, id)
			} else {
				result[id] = entry.values[id]
			}
		}
	}
	// A waiter may outlive the original reader's request. Coalesce one
	// retry for these IDs without replaying successful or negative reads.
	if len(failed) > 0 && ctx.Err() == nil {
		maps.Copy(result, f.cached(ctx, cfg, failed, false))
	}
	return result
}

func (f EmbeddingFallback) fill(ctx context.Context, cfg config.ItemToItemConfig, batch *embeddingBatch, ids []string) {
	defer func() {
		// Release waiters even when a worker recovers a panic. Only a
		// successful query can establish that a missing row is absent.
		if batch.values == nil {
			f.Cache.mu.Lock()
			for _, id := range ids {
				delete(f.Cache.entries, embeddingKey{cfg.Column, id})
			}
			f.Cache.mu.Unlock()
		}
		close(batch.ready)
	}()
	batch.values = f.load(ctx, cfg, ids)
}

func (f EmbeddingFallback) load(ctx context.Context, cfg config.ItemToItemConfig, missing []string) map[string][]uint16 {
	items, err := f.client.BatchGetItems(ctx, missing, data.GetOptions{})
	if err != nil {
		log.Logger().Warn("failed to load missing item embeddings", zap.String("recommender", cfg.Name), zap.Error(err))
		return nil
	}
	embeddings := make(map[string][]uint16, len(items))
	for i := range items {
		embedding, present, err := ItemEmbedding(cfg, &items[i])
		switch {
		case err != nil:
			log.Logger().Warn("invalid stored embedding", zap.String("item_id", items[i].ItemId), zap.Error(err))
		case !present:
			continue
		case f.dimensions > 0 && len(embedding) != f.dimensions:
			log.Logger().Warn("invalid stored embedding size", zap.String("item_id", items[i].ItemId),
				zap.Int("dimensions", len(embedding)), zap.Int("expected", f.dimensions))
		default:
			embeddings[items[i].ItemId] = embedding
		}
	}
	return embeddings
}
