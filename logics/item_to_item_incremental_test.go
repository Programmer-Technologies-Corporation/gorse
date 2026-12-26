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

package logics

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"testing"
	"testing/synctest"
	"time"

	"github.com/gorse-io/gorse/common/expression"
	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/samber/lo"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newIncrementalFixture(t *testing.T) (vectors.Database, data.Database) {
	vectorClient, err := vectors.Open(fmt.Sprintf("xvec://%s/vectors", t.TempDir()), "")
	require.NoError(t, err)
	require.NoError(t, vectorClient.Init())
	dataClient, err := data.Open(fmt.Sprintf("sqlite://%s/data.db", t.TempDir()), "")
	require.NoError(t, err)
	require.NoError(t, dataClient.Init())
	t.Cleanup(func() {
		assert.NoError(t, vectorClient.Close())
		assert.NoError(t, dataClient.Close())
	})
	return vectorClient, dataClient
}

func BenchmarkItemEmbedding(b *testing.B) {
	cfg := config.ItemToItemConfig{Type: "embedding", Column: "item.Labels.embedding"}
	values := make([]any, 256)
	for i := range values {
		values[i] = float64(i) / 256
	}
	item := data.Item{Labels: map[string]any{"embedding": values}}
	b.ReportAllocs()
	for b.Loop() {
		if _, ok, err := ItemEmbedding(cfg, &item); err != nil || !ok {
			b.Fatal(err)
		}
	}
}

func TestItemEmbedding(t *testing.T) {
	cfg := config.ItemToItemConfig{Name: "neighbors", Type: "embedding", Column: "item.Labels.embedding"}

	t.Run("json numbers from the REST layer", func(t *testing.T) {
		item := &data.Item{ItemId: "a", Labels: map[string]any{"embedding": []any{json.Number("0.5"), json.Number("1")}}}
		embedding, present, err := ItemEmbedding(cfg, item)
		require.NoError(t, err)
		assert.True(t, present)
		assert.Equal(t, floats.FromFloat32([]float32{0.5, 1}), embedding)
	})
	t.Run("float64 from the data store", func(t *testing.T) {
		item := &data.Item{ItemId: "a", Labels: map[string]any{"embedding": []any{0.5, 1.0}}}
		embedding, present, err := ItemEmbedding(cfg, item)
		require.NoError(t, err)
		assert.True(t, present)
		assert.Equal(t, floats.FromFloat32([]float32{0.5, 1}), embedding)
	})
	t.Run("missing column", func(t *testing.T) {
		item := &data.Item{ItemId: "a", Labels: map[string]any{"title": "x"}}
		_, present, err := ItemEmbedding(cfg, item)
		require.NoError(t, err)
		assert.False(t, present)
	})
	t.Run("nil labels", func(t *testing.T) {
		_, present, err := ItemEmbedding(cfg, &data.Item{ItemId: "a"})
		require.NoError(t, err)
		assert.False(t, present)
	})
	t.Run("non numeric column", func(t *testing.T) {
		item := &data.Item{ItemId: "a", Labels: map[string]any{"embedding": []any{"x", "y"}}}
		_, present, err := ItemEmbedding(cfg, item)
		assert.Error(t, err)
		assert.True(t, present)
	})
	t.Run("non embedding recommender", func(t *testing.T) {
		item := &data.Item{ItemId: "a", Labels: map[string]any{"embedding": []any{0.5, 1.0}}}
		_, present, err := ItemEmbedding(config.ItemToItemConfig{Name: "tags", Type: "tags", Column: "item.Labels.tags"}, item)
		require.NoError(t, err)
		assert.False(t, present)
	})
}

func TestIndexItemVectors(t *testing.T) {
	ctx := t.Context()
	vectorClient, _ := newIncrementalFixture(t)
	cfg := config.ItemToItemConfig{Name: "neighbors", Type: "embedding", Column: "item.Labels.embedding"}
	now := time.Now()
	batch, err := PrepareItemVectors(cfg, []data.Item{
		{ItemId: "a", Labels: map[string]any{"embedding": []float32{1, 0}}, Categories: []string{"movie"}},
		{ItemId: "b"},
		{ItemId: "c", Labels: map[string]any{"embedding": []float32{1, 0, 0}}},
		{ItemId: "overflow", Labels: map[string]any{"embedding": []float32{1, 1e6}}},
	}, 0)
	require.NoError(t, err)
	require.Equal(t, 1, batch.Skipped)
	require.Equal(t, 1, batch.Invalid)
	indexed, mismatch, err := batch.Index(ctx, vectorClient, vectors.VectorConfig{}, now)
	require.NoError(t, err)
	require.Equal(t, 1, indexed)
	require.Equal(t, 1, mismatch)
	info, err := vectorClient.DescribeCollection(ctx, vectors.ItemToItemCollection("neighbors"))
	require.NoError(t, err)
	assert.Equal(t, 2, info.Dimension)
	assert.Equal(t, vectors.Euclidean, info.Distance)

	batch, err = PrepareItemVectors(cfg, []data.Item{
		{ItemId: "a", Labels: map[string]any{"embedding": []float32{0, 1}}, IsHidden: true},
	}, 2)
	require.NoError(t, err)
	indexed, mismatch, err = batch.Index(ctx, vectorClient, vectors.VectorConfig{}, now)
	require.NoError(t, err)
	require.Equal(t, 1, indexed)
	require.Zero(t, mismatch)
	stored, err := vectorClient.GetVectors(ctx, vectors.ItemToItemCollection("neighbors"), []string{"a"})
	require.NoError(t, err)
	require.Len(t, stored, 1)
	assert.Equal(t, []float32{0, 1}, stored[0].Values)
	count, err := vectorClient.CountVectors(ctx, vectors.ItemToItemCollection("neighbors"))
	require.NoError(t, err)
	assert.Equal(t, int64(1), count)
}

type incrementalStore struct {
	vectors.Database
	describes int
	writes    []int
}

func (db *incrementalStore) DescribeCollection(context.Context, string) (*vectors.CollectionInfo, error) {
	db.describes++
	return &vectors.CollectionInfo{Dimension: 2, Distance: vectors.Euclidean}, nil
}

func (db *incrementalStore) AddVectors(ctx context.Context, name string, batch []vectors.Vector) error {
	db.writes = append(db.writes, len(batch))
	if len(db.writes) == 2 {
		return errors.New("unavailable")
	}
	return db.Database.AddVectors(ctx, name, batch)
}

func TestIncrementalWriteBatches(t *testing.T) {
	ctx := t.Context()
	store := &incrementalStore{Database: openHNSWStore(t)}
	defer store.Close()
	cfg := config.ItemToItemConfig{Name: "related", Type: "embedding", Column: "item.Labels.embedding"}
	name := vectors.ItemToItemCollection(cfg.Name)
	require.NoError(t, store.AddCollection(ctx, name, 2, vectors.Euclidean, vectors.VectorConfig{}))
	items := make([]data.Item, 513)
	for i := range items {
		items[i] = data.Item{ItemId: fmt.Sprint(i), Labels: map[string]any{"embedding": []float32{1, 0}}}
	}
	batch, err := PrepareItemVectors(cfg, items, 2)
	require.NoError(t, err)
	now := time.Now().Truncate(time.Millisecond)
	indexed, mismatch, err := batch.Index(ctx, store, vectors.VectorConfig{}, now)
	require.ErrorContains(t, err, "unavailable")
	require.Equal(t, 257, indexed)
	require.Zero(t, mismatch)
	require.Equal(t, 1, store.describes)
	require.Equal(t, []int{256, 256, 1}, store.writes)
	stored, err := store.GetVectors(ctx, name, []string{"0", "256", "512"})
	require.NoError(t, err)
	require.Len(t, stored, 2)
	require.Equal(t, "0", stored[0].Id)
	require.Equal(t, "512", stored[1].Id)
	require.True(t, stored[1].Timestamp.Equal(now))
	indexed, _, err = batch.Index(ctx, store, vectors.VectorConfig{}, now)
	require.NoError(t, err)
	require.Equal(t, len(items), indexed)
	count, err := store.CountVectors(ctx, name)
	require.NoError(t, err)
	require.Equal(t, int64(len(items)), count)
}

func TestRefreshFailureKeepsBatchesBoundedAndSkipsDeletion(t *testing.T) {
	ctx := t.Context()
	store := &incrementalStore{Database: openHNSWStore(t)}
	defer store.Close()
	const name = "refresh"
	now := time.Now().Truncate(time.Millisecond)
	require.NoError(t, store.AddCollection(ctx, name, 2, vectors.Euclidean, vectors.VectorConfig{}))
	require.NoError(t, store.Database.AddVectors(ctx, name, []vectors.Vector{
		{Id: "old", Values: []float32{0, 1}, Timestamp: now.Add(-time.Hour)},
	}))
	refresh := func(stamp time.Time) error {
		writer := newSimilarityVectorWriter(ctx, store, name, vectors.Euclidean, vectors.VectorConfig{}, stamp, 2, false)
		for i := range 7 {
			err := writer.Add(vectors.Vector{Id: fmt.Sprint(i), Values: []float32{1, 0}, Timestamp: stamp})
			if stamp.Equal(now) && i == 3 {
				require.ErrorContains(t, err, "unavailable")
			} else {
				require.NoError(t, err)
			}
		}
		return writer.Clean()
	}
	// The second batch fails. Later batches should still be indexed,
	// but a partial refresh must never remove old vectors.
	require.ErrorContains(t, refresh(now), "unavailable")
	require.Equal(t, []int{2, 2, 2, 1}, store.writes)
	got, err := store.GetVectors(ctx, name, []string{"old", "2", "6"})
	require.NoError(t, err)
	require.Len(t, got, 2)
	require.Equal(t, "old", got[0].Id)
	require.Equal(t, "6", got[1].Id)

	require.NoError(t, refresh(now.Add(time.Minute)))
	got, err = store.GetVectors(ctx, name, []string{"old", "2", "6"})
	require.NoError(t, err)
	require.Len(t, got, 2)
	require.Equal(t, "2", got[0].Id)
	require.Equal(t, "6", got[1].Id)
}

func TestEmbeddingNeighborWeights(t *testing.T) {
	ctx := t.Context()
	_, db := newIncrementalFixture(t)
	store := openHNSWStore(t)
	defer store.Close()
	cfg := config.ItemToItemConfig{Name: "related", Type: "embedding", Column: "item.Labels.embedding"}
	collection := vectors.ItemToItemCollection(cfg.Name)
	now := time.Now()
	seed := data.Item{ItemId: "seed", Labels: map[string]any{"embedding": []float32{1, 0}}}
	require.NoError(t, db.BatchInsertItems(ctx, []data.Item{seed}))
	require.NoError(t, store.AddCollection(ctx, collection, 2, vectors.Euclidean, vectors.VectorConfig{}))
	require.NoError(t, store.AddVectors(ctx, collection, []vectors.Vector{
		{Id: "same", Values: []float32{1, 0}, Timestamp: now},
		{Id: "orthogonal", Values: []float32{0, 1}, Timestamp: now},
		{Id: "opposite", Values: []float32{-1, 0}, Timestamp: now},
	}))
	fallback, used, err := QueryItemToItemWithFallback(ctx, store, db, cfg, seed.ItemId, nil, 3, true)
	require.NoError(t, err)
	require.True(t, used)
	require.Len(t, fallback, 3)
	for i, id := range []string{"same", "orthogonal", "opposite"} {
		require.Equal(t, id, fallback[i].Id)
		require.Equal(t, []float64{1, 1.0 / 3, 1.0 / 5}[i], fallback[i].Score)
	}
	batch, err := PrepareItemVectors(cfg, []data.Item{seed}, 2)
	require.NoError(t, err)
	indexed, _, err := batch.Index(ctx, store, vectors.VectorConfig{}, now)
	require.NoError(t, err)
	require.Equal(t, 1, indexed)
	scores, used, err := QueryItemToItemWithFallback(ctx, store, nil, cfg, seed.ItemId, nil, 3, true)
	require.NoError(t, err)
	require.False(t, used)
	require.Equal(t, fallback, scores)
	for _, raw := range []float32{1, float32(math.NaN()), float32(math.Inf(-1)), float32(math.Inf(1))} {
		require.Zero(t, similarityScore("embedding", raw))
	}
}

func TestEmbeddingMetricRebuiltOnlyByMaster(t *testing.T) {
	ctx := t.Context()
	store := openHNSWStore(t)
	defer store.Close()
	cfg := config.ItemToItemConfig{Name: "related", Type: "embedding", Column: "item.Labels.embedding"}
	collection := vectors.ItemToItemCollection(cfg.Name)
	now := time.Now()
	require.NoError(t, store.AddCollection(ctx, collection, 2, vectors.Cosine, vectors.VectorConfig{}))
	require.NoError(t, store.AddVectors(ctx, collection, []vectors.Vector{{Id: "original", Values: []float32{1, 0}, Timestamp: now}}))
	seed := data.Item{ItemId: "seed", Labels: map[string]any{"embedding": []float32{1, 0}}}
	batch, err := PrepareItemVectors(cfg, []data.Item{seed}, 2)
	require.NoError(t, err)
	indexed, _, err := batch.Index(ctx, store, vectors.VectorConfig{}, now)
	require.ErrorContains(t, err, "Euclidean")
	require.Zero(t, indexed)
	original, err := store.GetVectors(ctx, collection, []string{"original"})
	require.NoError(t, err)
	require.Len(t, original, 1)
	writer, err := NewItemToItem(cfg, now, &ItemToItemOptions{Context: ctx, VectorClient: store})
	require.NoError(t, err)
	require.NoError(t, writer.Add(&seed, nil))
	require.NoError(t, writer.Clean())
	info, err := store.DescribeCollection(ctx, collection)
	require.NoError(t, err)
	require.Equal(t, vectors.Euclidean, info.Distance)
	stored, err := store.GetVectors(ctx, collection, []string{"original", "seed"})
	require.NoError(t, err)
	require.Len(t, stored, 1)
	require.Equal(t, "seed", stored[0].Id)
}

func TestQueryItemToItemWithFallback(t *testing.T) {
	ctx := t.Context()
	vectorClient, dataClient := newIncrementalFixture(t)
	cfg := config.ItemToItemConfig{Name: "neighbors", Type: "embedding", Column: "item.Labels.embedding"}
	now := time.Now()
	collection := vectors.ItemToItemCollection("neighbors")

	// two indexed items and one item that only exists in the data store
	require.NoError(t, vectorClient.AddCollection(ctx, collection, 2, vectors.Euclidean, vectors.VectorConfig{}))
	require.NoError(t, vectorClient.AddVectors(ctx, collection, []vectors.Vector{
		{Id: "near", Values: []float32{0.1, 0}, Categories: []string{"movie"}, Timestamp: now},
		{Id: "far", Values: []float32{10, 0}, Categories: []string{"movie"}, Timestamp: now},
	}))
	require.NoError(t, dataClient.BatchInsertItems(ctx, []data.Item{
		{ItemId: "new", Labels: map[string]any{"embedding": []float32{0, 0}}, Timestamp: now},
		{ItemId: "near", Labels: map[string]any{"embedding": []float32{0.1, 0}}, Timestamp: now},
		{ItemId: "plain", Timestamp: now},
	}))

	// fallback disabled: nothing indexed for the new item
	scores, usedFallback, err := QueryItemToItemWithFallback(ctx, vectorClient, dataClient, cfg, "new", nil, 10, false)
	require.NoError(t, err)
	assert.False(t, usedFallback)
	assert.Empty(t, scores)

	// fallback enabled: neighbors come from the stored embedding
	scores, usedFallback, err = QueryItemToItemWithFallback(ctx, vectorClient, dataClient, cfg, "new", nil, 10, true)
	require.NoError(t, err)
	assert.True(t, usedFallback)
	assert.Equal(t, []string{"near", "far"}, lo.Map(scores, func(score cache.Score, _ int) string { return score.Id }))
	fallbackScores := scores

	// once indexed, the indexed path must produce exactly the same scores
	batch, err := PrepareItemVectors(cfg, []data.Item{{ItemId: "new", Labels: map[string]any{"embedding": []float32{0, 0}}}}, 2)
	require.NoError(t, err)
	indexed, _, err := batch.Index(ctx, vectorClient, vectors.VectorConfig{}, now)
	require.NoError(t, err)
	require.Equal(t, 1, indexed)
	scores, usedFallback, err = QueryItemToItemWithFallback(ctx, vectorClient, dataClient, cfg, "new", nil, 10, true)
	require.NoError(t, err)
	assert.False(t, usedFallback)
	assert.Equal(t, fallbackScores, scores)

	// indexed items keep using the indexed path and never return themselves
	scores, usedFallback, err = QueryItemToItemWithFallback(ctx, vectorClient, dataClient, cfg, "near", nil, 10, true)
	require.NoError(t, err)
	assert.False(t, usedFallback)
	assert.Equal(t, []string{"new", "far"}, lo.Map(scores, func(score cache.Score, _ int) string { return score.Id }))

	// items without an embedding and unknown items have no neighbors
	scores, usedFallback, err = QueryItemToItemWithFallback(ctx, vectorClient, dataClient, cfg, "plain", nil, 10, true)
	require.NoError(t, err)
	assert.True(t, usedFallback)
	assert.Empty(t, scores)
	scores, _, err = QueryItemToItemWithFallback(ctx, vectorClient, dataClient, cfg, "missing", nil, 10, true)
	require.NoError(t, err)
	assert.Empty(t, scores)

	// a missing collection is an empty result while fallback is enabled
	scores, usedFallback, err = QueryItemToItemWithFallback(ctx, vectorClient, dataClient,
		config.ItemToItemConfig{Name: "other", Type: "embedding", Column: "item.Labels.embedding"}, "new", nil, 10, true)
	require.NoError(t, err)
	assert.False(t, usedFallback, "there is no collection to search")
	assert.Empty(t, scores)
	scores, _, err = QueryItemToItemWithFallback(ctx, vectorClient, dataClient,
		config.ItemToItemConfig{Name: "other", Type: "embedding", Column: "item.Labels.embedding"}, "new", nil, 10, false)
	require.NoError(t, err, "a missing collection is empty even without the fallback")
	assert.Empty(t, scores)

	// tags recommenders never fall back
	reads := &countedItemReads{Database: dataClient}
	scores, usedFallback, err = QueryItemToItemWithFallback(ctx, vectorClient, reads,
		config.ItemToItemConfig{Name: "neighbors", Type: "tags", Column: "item.Labels.tags"}, "plain", nil, 10, true)
	require.NoError(t, err)
	assert.False(t, usedFallback)
	assert.Empty(t, scores)
	assert.Zero(t, reads.singles)
}

type countedItemReads struct {
	data.Database
	singles int
	batches [][]string
	err     error
}

func (s *countedItemReads) GetItem(ctx context.Context, id string) (data.Item, error) {
	s.singles++
	return s.Database.GetItem(ctx, id)
}

func (s *countedItemReads) BatchGetItems(ctx context.Context, ids []string, opts data.GetOptions) ([]data.Item, error) {
	s.batches = append(s.batches, ids)
	if s.err != nil {
		return nil, s.err
	}
	return s.Database.BatchGetItems(ctx, ids, opts)
}

type fallbackFixture struct {
	data.Database
	read func([]string) ([]data.Item, error)
}

func (f fallbackFixture) BatchGetItems(_ context.Context, ids []string, _ data.GetOptions) ([]data.Item, error) {
	return f.read(ids)
}

func TestEmbeddingCacheOverlappingBatches(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		var reads [][]string
		client := fallbackFixture{read: func(ids []string) ([]data.Item, error) {
			reads = append(reads, ids)
			if ids[0] == "a" {
				<-release
			}
			return []data.Item{{ItemId: ids[0], Labels: map[string]any{
				"embedding": []float32{1, 0}, "other": []float32{0, 1},
			}}}, nil
		}}
		f := NewEmbeddingFallback(client, config.VideoHubConfig{IncrementalItemToItem: true, EmbeddingDimensions: 2})
		f.Cache = &EmbeddingCache{}
		cfg := config.ItemToItemConfig{Type: "embedding", Column: "item.Labels.embedding"}
		results := make(chan map[string][]uint16, 2)
		go func() { results <- f.missing(t.Context(), cfg, []string{"a", "absent"}, nil) }()
		synctest.Wait()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go func() { results <- f.missing(ctx, cfg, []string{"a", "b"}, nil) }()
		synctest.Wait()
		require.Equal(t, [][]string{{"a", "absent"}, {"b"}}, reads)
		cancel()
		require.Nil(t, <-results)
		close(release)
		require.NotNil(t, (<-results)["a"])
		values := f.missing(t.Context(), cfg, []string{"a", "absent", "b"}, nil)
		require.Equal(t, values["a"], values["b"])
		require.Nil(t, values["absent"])
		require.Len(t, reads, 2)
		cfg.Column = "item.Labels.other"
		other := f.missing(t.Context(), cfg, []string{"b"}, nil)
		require.Equal(t, floats.FromFloat32([]float32{0, 1}), other["b"])
		require.Len(t, reads, 3)
	})
}

func TestEmbeddingCacheWaitersRetryFailedLoadOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		attempts := 0
		client := fallbackFixture{read: func(ids []string) ([]data.Item, error) {
			attempts++
			if attempts == 1 {
				<-release
				return nil, errors.New("unavailable")
			}
			return []data.Item{{ItemId: "a", Labels: map[string]any{"embedding": []float32{1, 0}}}}, nil
		}}
		f := NewEmbeddingFallback(client, config.VideoHubConfig{IncrementalItemToItem: true})
		f.Cache = &EmbeddingCache{}
		cfg := config.ItemToItemConfig{Type: "embedding", Column: "item.Labels.embedding"}
		read := func() []uint16 { return f.missing(t.Context(), cfg, []string{"a"}, nil)["a"] }
		first := make(chan []uint16, 1)
		go func() { first <- read() }()
		synctest.Wait()
		waiters := make(chan []uint16, 8)
		for range cap(waiters) {
			go func() { waiters <- read() }()
		}
		synctest.Wait()
		close(release)
		require.Nil(t, <-first)
		for range cap(waiters) {
			require.Equal(t, floats.FromFloat32([]float32{1, 0}), <-waiters)
		}
		require.Equal(t, 2, attempts)
	})
}

func TestEmbeddingCacheBoundDuringRecovery(t *testing.T) {
	ctx := t.Context()
	store := openHNSWStore(t)
	defer store.Close()
	cfg := config.ItemToItemConfig{Name: "related", Type: "embedding", Column: "item.Labels.embedding"}
	require.NoError(t, store.AddCollection(ctx, vectors.ItemToItemCollection(cfg.Name), 2, vectors.Euclidean, vectors.VectorConfig{}))
	reads := 0
	client := fallbackFixture{read: func(ids []string) ([]data.Item, error) {
		reads += len(ids)
		if ids[0] == "new" {
			return []data.Item{{ItemId: "new", Labels: map[string]any{"embedding": []float32{1, 0}}}}, nil
		}
		return nil, nil
	}}
	f := NewEmbeddingFallback(client, config.VideoHubConfig{IncrementalItemToItem: true})
	f.Cache = &EmbeddingCache{}
	for user := range maxCachedEmbeddings/64 + 1 {
		feedback := make([]data.Feedback, 64)
		for i := range feedback {
			feedback[i].ItemId = fmt.Sprint(64*user + i)
		}
		for _, err := range QueryFeedbackNeighbors(ctx, store, cfg, feedback, nil, 1, f) {
			require.NoError(t, err)
			t.Fatal("pending embeddings have no candidates")
		}
	}
	require.Len(t, f.Cache.entries, maxCachedEmbeddings)
	require.Equal(t, maxCachedEmbeddings+64, reads)
	for range 2 {
		got := f.missing(ctx, cfg, []string{"0", "new"}, nil)
		require.Nil(t, got["0"])
		require.NotNil(t, got["new"])
	}
	require.Equal(t, maxCachedEmbeddings+66, reads, "only the excess positive lookup is uncached")
	require.Len(t, f.Cache.entries, maxCachedEmbeddings)
}

func TestEmbeddingCacheRetriesFailedLoads(t *testing.T) {
	attempt := 0
	client := fallbackFixture{read: func(ids []string) ([]data.Item, error) {
		attempt++
		switch attempt {
		case 1:
			panic("test fault")
		case 2:
			return nil, errors.New("unavailable")
		default:
			return []data.Item{{ItemId: ids[0], Labels: map[string]any{"embedding": []float32{1, 0}}}}, nil
		}
	}}
	f := NewEmbeddingFallback(client, config.VideoHubConfig{IncrementalItemToItem: true})
	f.Cache = &EmbeddingCache{}
	cfg := config.ItemToItemConfig{Type: "embedding", Column: "item.Labels.embedding"}
	read := func() []uint16 { return f.missing(t.Context(), cfg, []string{"a"}, nil)["a"] }
	require.Panics(t, func() { read() })
	require.Nil(t, read())
	require.NotNil(t, read())
	require.NotNil(t, read())
	require.Equal(t, 3, attempt)
}

type countedVectorReads struct {
	vectors.Database
	reads, searches int
}

func (s *countedVectorReads) GetVectors(ctx context.Context, name string, ids []string) ([]vectors.Vector, error) {
	s.reads++
	return s.Database.GetVectors(ctx, name, ids)
}

func (s *countedVectorReads) QueryVectors(ctx context.Context, name string, query vectors.Vector, categories []string, n int) ([]vectors.ScoredVector, error) {
	s.searches++
	return s.Database.QueryVectors(ctx, name, query, categories, n)
}

func TestFeedbackEmbeddingFallback(t *testing.T) {
	ctx := t.Context()
	_, db := newIncrementalFixture(t)
	store := openHNSWStore(t)
	t.Cleanup(func() { require.NoError(t, store.Close()) })
	cfg := config.GetDefaultConfig()
	cfg.VideoHub.IncrementalItemToItem = true
	cfg.VideoHub.EmbeddingDimensions = 2
	cfg.Recommend.DataSource.PositiveFeedbackTypes = []expression.FeedbackTypeExpression{{FeedbackType: "like"}, {FeedbackType: "save"}}
	source := config.ItemToItemConfig{Name: "related", Type: "embedding", Column: "item.Labels.embedding"}
	cfg.Recommend.ItemToItem = []config.ItemToItemConfig{source}
	collection := vectors.ItemToItemCollection(source.Name)
	require.NoError(t, store.AddCollection(ctx, collection, 2, vectors.Euclidean, vectors.VectorConfig{}))
	require.NoError(t, store.AddVectors(ctx, collection, []vectors.Vector{
		{Id: "indexed", Values: []float32{0, 0}},
		{Id: "movie", Values: []float32{1, 0}, Categories: []string{"movie"}},
		{Id: "other", Values: []float32{0, 0}, Categories: []string{"other"}},
		{Id: "hidden", Values: []float32{0, 0}, IsHidden: true, Categories: []string{"movie"}},
	}))
	require.NoError(t, db.BatchInsertItems(ctx, []data.Item{
		{ItemId: "new", Labels: map[string]any{"embedding": []float32{0, 0}}},
		{ItemId: "bad", Labels: map[string]any{"embedding": []float32{1}}},
		{ItemId: "plain"},
	}))
	var feedback []data.Feedback
	for _, id := range []string{"indexed", "new", "bad", "plain"} {
		feedback = append(feedback, data.Feedback{FeedbackKey: data.FeedbackKey{UserId: "u", ItemId: id, FeedbackType: "like"}})
	}
	feedback = append(feedback, data.Feedback{FeedbackKey: data.FeedbackKey{UserId: "u", ItemId: "new", FeedbackType: "save"}})
	require.NoError(t, db.BatchInsertFeedback(ctx, feedback, true, true, false))
	items := &countedItemReads{Database: db}
	index := &countedVectorReads{Database: store}
	recommend := func(want float64) {
		t.Helper()
		r, err := NewRecommender(ctx, cfg, nil, items, index, false, "u", []string{"movie"})
		require.NoError(t, err)
		scores, _, err := r.recommendItemToItem(source.Name)(ctx)
		require.NoError(t, err)
		require.Len(t, scores, 1)
		require.Equal(t, "movie", scores[0].Id)
		require.InDelta(t, want, scores[0].Score, 1e-6)
	}
	recommend(1.5) // indexed like plus like and save on the unindexed source
	require.Len(t, items.batches, 1)
	require.ElementsMatch(t, []string{"new", "bad", "plain"}, items.batches[0])
	require.Equal(t, 1, index.reads)
	require.Equal(t, 2, index.searches, "one search per distinct source with an embedding")

	items.err = errors.New("unavailable")
	recommend(0.5) // a failed fallback must not lose an indexed candidate
	cfg.VideoHub.IncrementalItemToItem = false
	recommend(0.5)
	require.Len(t, items.batches, 2, "disabled fallback cannot read item labels")

	// Indexed vectors need no data reads, even when filters yield nothing.
	cfg.VideoHub.IncrementalItemToItem = true
	for scores, err := range QueryFeedbackNeighbors(ctx, index, source, feedback[:1], []string{"absent"}, 2, NewEmbeddingFallback(items, cfg.VideoHub)) {
		require.NoError(t, err)
		require.Empty(t, scores)
	}
	require.Len(t, items.batches, 2)
	_, used, err := QueryItemToItemWithFallback(ctx, index, nil, source, "indexed", []string{"absent"}, 2, true)
	require.NoError(t, err)
	require.False(t, used)
}

func TestFeedbackNeighborsRespectCancellationAndEarlyStop(t *testing.T) {
	client := openHNSWStore(t)
	defer client.Close()
	cfg := config.ItemToItemConfig{Name: "related", Type: "embedding", Column: "item.Labels.embedding"}
	name := vectors.ItemToItemCollection(cfg.Name)
	require.NoError(t, client.AddCollection(t.Context(), name, 2, vectors.Euclidean, vectors.VectorConfig{}))
	require.NoError(t, client.AddVectors(t.Context(), name, []vectors.Vector{{Id: "seed", Values: []float32{1, 0}}}))
	index := &countedVectorReads{Database: client}
	feedback := make([]data.Feedback, 130)
	for i := range feedback {
		feedback[i].ItemId = "seed"
	}
	for _, err := range QueryFeedbackNeighbors(t.Context(), index, cfg, feedback, nil, 1, EmbeddingFallback{}) {
		require.NoError(t, err)
		break
	}
	require.Equal(t, 1, index.reads)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	var result error
	for _, err := range QueryFeedbackNeighbors(ctx, index, cfg, feedback, nil, 1, EmbeddingFallback{}) {
		result = err
	}
	require.ErrorIs(t, result, context.Canceled)
	require.Equal(t, 1, index.reads)
}

func TestVectorWriterStats(t *testing.T) {
	ctx := t.Context()
	vectorClient, _ := newIncrementalFixture(t)
	now := time.Now().Truncate(time.Millisecond)
	writer := newSimilarityVectorWriter(ctx, vectorClient, "stats", vectors.Euclidean, vectors.VectorConfig{}, now, 10, false)
	require.NoError(t, writer.Add(vectors.Vector{Timestamp: now, Id: "a", Values: []float32{1, 0}}))
	require.NoError(t, writer.Add(vectors.Vector{Timestamp: now, Id: "b", Values: []float32{0, 1}}))
	require.NoError(t, writer.Add(vectors.Vector{Timestamp: now, Id: "c", Values: []float32{0, 1, 1}}))
	require.NoError(t, writer.Add(vectors.Vector{Timestamp: now, Id: "d"}))
	require.NoError(t, writer.Add(vectors.Vector{Timestamp: now, Id: "overflow", HValues: []uint16{0, 0x7c00}}))
	require.NoError(t, writer.Clean())
	added, skipped, invalid := writer.VectorWriterStats()
	assert.Equal(t, 3, added)
	assert.Equal(t, 1, skipped)
	assert.Equal(t, 2, invalid)
	count, err := vectorClient.CountVectors(ctx, "stats")
	require.NoError(t, err)
	require.Equal(t, int64(2), count)
}

func TestQueryItemToItemMissingCollection(t *testing.T) {
	vectorClient, _ := newIncrementalFixture(t)
	cfg := config.ItemToItemConfig{Name: "unbuilt", Type: "embedding", Column: "item.Labels.embedding"}
	scores, err := QueryItemToItem(t.Context(), vectorClient, cfg, "any", nil, 10)
	require.NoError(t, err, "a recommender without a collection has no neighbors instead of failing the caller")
	assert.Empty(t, scores)
}

func TestAppendSparseVectorDeduplicates(t *testing.T) {
	idf := []float32{1, 1, 1, 1}
	vector := newSparseVector([]int32{0, 1, 1, 3, 3, 3}, idf, 0)
	assert.Equal(t, []uint32{0, 1, 3}, vector.Indices)
	assert.Len(t, vector.Values, 3)
}
