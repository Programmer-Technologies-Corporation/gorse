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

// ErrEmbeddingDimensionMismatch is returned when an item embedding does not
// match the dimension of an existing item-to-item collection.
var ErrEmbeddingDimensionMismatch = errors.New("embedding dimension mismatch")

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
	return values, true, nil
}

// IndexItemVector upserts the embedding-based item-to-item vector of an item.
// It creates the collection on first use and refuses vectors whose dimension
// differs from an existing collection with ErrEmbeddingDimensionMismatch. The
// returned flag reports whether a vector was written; items without an
// embedding and non-embedding recommenders are skipped without error.
func IndexItemVector(
	ctx context.Context,
	client vectors.Database,
	cfg config.ItemToItemConfig,
	vectorConfig vectors.VectorConfig,
	item *data.Item,
	timestamp time.Time,
) (bool, error) {
	embedding, present, err := ItemEmbedding(cfg, item)
	if err != nil || !present {
		return false, err
	}
	collection := vectors.ItemToItemCollection(cfg.Name)
	if err = ensureDenseCollection(ctx, client, collection, len(embedding), vectorConfig); err != nil {
		return false, err
	}
	if err = client.AddVectors(ctx, collection, []vectors.Vector{{
		Id:         item.ItemId,
		HValues:    embedding,
		IsHidden:   item.IsHidden,
		Categories: item.Categories,
		Timestamp:  timestamp,
	}}); err != nil {
		return false, errors.WithStack(err)
	}
	return true, nil
}

func ensureDenseCollection(ctx context.Context, client vectors.Database, collection string, dimension int, vectorConfig vectors.VectorConfig) error {
	checkCollection := func(info *vectors.CollectionInfo) error {
		if info.Distance != vectors.Euclidean {
			return errors.Errorf("collection %s must use Euclidean distance for embedding neighbors", collection)
		}
		if info.Dimension != dimension {
			return errors.Wrapf(ErrEmbeddingDimensionMismatch,
				"collection %s expects %d dimensions, got %d", collection, info.Dimension, dimension)
		}
		return nil
	}
	info, err := client.DescribeCollection(ctx, collection)
	if err == nil {
		return checkCollection(info)
	}
	if !errors.Is(err, storage.ErrNotFound) {
		return errors.WithStack(err)
	}
	if err = client.AddCollection(ctx, collection, dimension, vectors.Euclidean, vectorConfig); err != nil {
		// A concurrent writer may have created the collection first.
		if info, describeErr := client.DescribeCollection(ctx, collection); describeErr == nil {
			return checkCollection(info)
		}
		return errors.WithStack(err)
	}
	return nil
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

	// Reserve the whole batch at once. Fetch our rows before waiting for
	// overlapping loads. Never hold the cache lock during a database call.
	c := f.Cache
	c.mu.Lock()
	if c.entries == nil {
		c.entries = make(map[embeddingKey]*embeddingBatch)
	}
	pending := make([]*embeddingBatch, len(missing))
	var batch *embeddingBatch
	var owned []string
	for i, id := range missing {
		key := embeddingKey{cfg.Column, id}
		if c.entries[key] == nil {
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
	for i, id := range missing {
		select {
		case <-ctx.Done():
			return nil
		case <-pending[i].ready:
			result[id] = pending[i].values[id]
		}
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
