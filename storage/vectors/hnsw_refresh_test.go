package vectors

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
)

func TestHNSWRefreshAccounting(t *testing.T) {
	for _, kind := range []string{"fp16", "fp32", "sparse"} {
		t.Run(kind, func(t *testing.T) {
			check := func(c *hnswCollection) {
				t.Helper()
				var ids, links, postings int64
				for _, id := range c.meta.ids {
					ids += int64(len(id))
				}
				require.Equal(t, ids, c.meta.idBytes)
				if c.dense != nil {
					for _, block := range c.dense.upper {
						links += int64(len(block)) * 4
					}
					require.Equal(t, links, c.dense.upperBytes)
				} else {
					for _, list := range c.sparse.postings {
						postings += int64(cap(list)) * 8
					}
					require.Equal(t, postings, c.sparse.postingBytes)
				}
			}
			c := compressionFixture(t, kind)
			check(c)
			require.NoError(t, c.snapshot())
			loaded, err := loadHNSWSnapshot(filepath.Join(c.dir, hnswSnapshotFile), c.name, c.dir, c.opts)
			require.NoError(t, err)
			check(loaded)
			loaded.compact(nil)
			require.Zero(t, loaded.tombstones())
			check(loaded)
		})
	}
}

func TestHNSWRefreshPreservesResultsAndGauges(t *testing.T) {
	for _, sparse := range []bool{false, true} {
		name := "refresh_dense"
		dim := 2
		distance := Euclidean
		if sparse {
			name, dim = "refresh_sparse", 0
			distance = Dot
		}
		t.Run(name, func(t *testing.T) {
			ctx := context.Background()
			db := openHNSW(t, t.TempDir(), "")
			defer db.Close()
			require.NoError(t, db.AddCollection(ctx, name, dim, distance, VectorConfig{}))
			now := time.Now().UTC().Truncate(time.Millisecond)
			batch := []Vector{
				{Id: "a", Values: []float32{1, 2}, Categories: []string{"live"}, Timestamp: now},
				{Id: "b", Values: []float32{2, 1}, Categories: []string{"live"}, Timestamp: now},
			}
			if sparse {
				for i := range batch {
					batch[i].Indices = []uint32{1, 2}
				}
			}
			require.NoError(t, db.AddVectors(ctx, name, batch))
			collection, err := db.collection(name)
			require.NoError(t, err)
			metricValue := func(m prometheus.Metric) float64 {
				t.Helper()
				var value dto.Metric
				require.NoError(t, m.Write(&value))
				if value.Gauge != nil {
					return value.Gauge.GetValue()
				}
				return value.Counter.GetValue()
			}
			checkGauges := func() {
				t.Helper()
				collection.mu.RLock()
				defer collection.mu.RUnlock()
				require.Equal(t, float64(collection.bytesLocked()), metricValue(hnswBytes.WithLabelValues(name)))
				require.Equal(t, float64(collection.meta.live), metricValue(hnswVectors.WithLabelValues(name)))
				require.Equal(t, float64(collection.tombstones()), metricValue(hnswTombstones.WithLabelValues(name)))
			}
			checkGauges()
			before, err := db.QueryVectors(ctx, name, batch[0], []string{"live"}, 2)
			require.NoError(t, err)
			require.Len(t, before, 2)
			unchanged := metricValue(hnswUpsertsTotal.WithLabelValues(name, "unchanged"))
			refreshed := now.Add(time.Hour)
			for i := range batch {
				batch[i].Timestamp = refreshed
				require.NoError(t, db.AddVectors(ctx, name, batch[i:i+1]))
				checkGauges()
			}
			require.Equal(t, unchanged+2, metricValue(hnswUpsertsTotal.WithLabelValues(name, "unchanged")))
			require.NoError(t, db.DeleteVectors(ctx, name, refreshed))
			after, err := db.QueryVectors(ctx, name, batch[0], []string{"live"}, 2)
			require.NoError(t, err)
			require.Len(t, after, 2)
			for i := range before {
				require.True(t, after[i].Timestamp.Equal(refreshed))
				before[i].Timestamp = after[i].Timestamp
			}
			require.Equal(t, before, after)
			stored, err := db.GetVectors(ctx, name, []string{"a", "b"})
			require.NoError(t, err)
			require.Equal(t, batch, stored)
			checkGauges()

			// Repeated categories are interned once. A changed order must
			// remain observable, even when the embedding is identical.
			batch[0].Categories = []string{"game", "live", "game"}
			require.NoError(t, db.AddVectors(ctx, name, batch[:1]))
			batch[0].Categories = []string{"live", "game"}
			require.NoError(t, db.AddVectors(ctx, name, batch[:1]))
			stored, err = db.GetVectors(ctx, name, []string{"a"})
			require.NoError(t, err)
			require.Equal(t, batch[:1], stored)
			checkGauges()

			// A master rerun at the same scan timestamp must still replace
			// changed values and publish gauges after a mixed batch.
			batch[1].Values = []float32{3, 1}
			require.NoError(t, db.AddVectors(ctx, name, batch))
			stored, err = db.GetVectors(ctx, name, []string{"b"})
			require.NoError(t, err)
			require.Equal(t, batch[1:], stored)
			checkGauges()
			batch[0].IsHidden = true
			require.NoError(t, db.AddVectors(ctx, name, batch[:1]))
			checkGauges()

			// Reject older metadata as well as older embeddings, without
			// rewinding the timestamp used by the next cleanup.
			stale := metricValue(hnswUpsertsTotal.WithLabelValues(name, "stale"))
			older := batch[0]
			older.IsHidden = false
			older.Timestamp = now
			older.Categories = []string{"stale"}
			require.NoError(t, db.AddVectors(ctx, name, []Vector{older}))
			require.NoError(t, db.DeleteVectors(ctx, name, refreshed))
			stored, err = db.GetVectors(ctx, name, []string{"a"})
			require.NoError(t, err)
			require.Equal(t, batch[:1], stored)
			require.Equal(t, stale+1, metricValue(hnswUpsertsTotal.WithLabelValues(name, "stale")))
			checkGauges()

			// Cancellation after one committed insertion must not leave stale
			// gauges, including when subsequent traffic only refreshes timestamps.
			partial := batch[0]
			partial.Id = "partial"
			cancelCtx, cancel := context.WithCancel(ctx)
			defer cancel()
			interrupted := &cancelOnSecondPoll{Context: cancelCtx, cancel: cancel}
			inserted := metricValue(hnswUpsertsTotal.WithLabelValues(name, "inserted"))
			require.ErrorIs(t, db.AddVectors(interrupted, name, []Vector{partial, batch[1]}), context.Canceled)
			require.Equal(t, inserted+1, metricValue(hnswUpsertsTotal.WithLabelValues(name, "inserted")))
			checkGauges()
			partial.Timestamp = refreshed.Add(time.Millisecond)
			require.NoError(t, db.AddVectors(ctx, name, []Vector{partial}))
			checkGauges()
			require.NoError(t, db.DeleteVectors(ctx, name, refreshed.Add(time.Millisecond)))
			checkGauges()
		})
	}
}

// upsert polls before each vector; cancel after the first vector is committed.
type cancelOnSecondPoll struct {
	context.Context
	cancel context.CancelFunc
	polls  int
}

func (c *cancelOnSecondPoll) Err() error {
	c.polls++
	if c.polls == 2 {
		c.cancel()
	}
	return c.Context.Err()
}
