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

package vectors

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/storage"
	"github.com/stretchr/testify/require"
)

// embeddingLike returns unit vectors with a low intrinsic dimension whose
// values are exact in FP16: the shape of the text embeddings VideoHub stores.
func embeddingLike(seed int64, n, dim int) [][]float32 {
	const latent, clusters = 24, 200
	shared := rand.New(rand.NewSource(99))
	projection := make([][]float32, dim)
	for d := range projection {
		projection[d] = make([]float32, latent)
		for j := range projection[d] {
			projection[d][j] = float32(shared.NormFloat64())
		}
	}
	centers := make([][]float32, clusters)
	for i := range centers {
		centers[i] = make([]float32, latent)
		for j := range centers[i] {
			centers[i][j] = float32(shared.NormFloat64()) * 2
		}
	}
	rng := rand.New(rand.NewSource(seed))
	out := make([][]float32, n)
	z := make([]float32, latent)
	for i := range out {
		center := centers[rng.Intn(clusters)]
		for j := range z {
			z[j] = center[j] + float32(rng.NormFloat64())*0.6
		}
		v := make([]float32, dim)
		var norm float64
		for d := range v {
			v[d] = floats.Dot(projection[d], z) + float32(rng.NormFloat64())*0.05
			norm += float64(v[d] * v[d])
		}
		for d := range v {
			v[d] /= float32(math.Sqrt(norm))
		}
		out[i] = floats.ToFloat32(floats.FromFloat32(v))
	}
	return out
}

// TestNormalizedEmbeddingMetrics compares graph recall and neighbor overlap
// after FP16 rounding. This measures retrieval, not end-user ranking quality.
func TestNormalizedEmbeddingMetrics(t *testing.T) {
	n, err := strconv.Atoi(os.Getenv("GORSE_VECTOR_BENCH"))
	if err != nil || n < 30 {
		t.Skip("set GORSE_VECTOR_BENCH to at least 30 for the metric comparison")
	}
	const dim, k = 256, 30
	ctx := t.Context()
	db := openHNSW(t, t.TempDir(), "?precision=fp16&scan_min=0")
	t.Cleanup(func() { require.NoError(t, db.Close()) })
	data, queries := embeddingLike(1, n, dim), embeddingLike(2, 100, dim)
	batch := toVectors(data, time.Now(), nil)
	for name, metric := range map[string]Distance{"euclidean": Euclidean, "cosine": Cosine} {
		require.NoError(t, db.AddCollection(ctx, name, dim, metric, VectorConfig{}))
		require.NoError(t, db.AddVectors(ctx, name, batch))
	}
	var euclideanRecall, cosineRecall, overlap float64
	for _, query := range queries {
		euclidean, err := db.QueryVectors(ctx, "euclidean", Vector{Values: query}, nil, k)
		require.NoError(t, err)
		require.Len(t, euclidean, k)
		cosine, err := db.QueryVectors(ctx, "cosine", Vector{Values: query}, nil, k)
		require.NoError(t, err)
		require.Len(t, cosine, k)
		ids := make([]string, k)
		for i := range k {
			ids[i] = euclidean[i].Id
			require.LessOrEqual(t, euclidean[i].Score, float32(0))
			require.LessOrEqual(t, math.Abs(float64(cosine[i].Score)), 1.00001)
		}
		euclideanRecall += recall(exactNeighbors(data, query, k, Euclidean, nil), euclidean)
		cosineRecall += recall(exactNeighbors(data, query, k, Cosine, nil), cosine)
		overlap += recall(ids, cosine)
	}
	count := float64(len(queries))
	t.Logf("n=%d dim=%d k=%d queries=%d euclidean_recall=%.5f cosine_recall=%.5f overlap=%.5f",
		n, dim, k, len(queries), euclideanRecall/count, cosineRecall/count, overlap/count)
}

func BenchmarkHNSWQuery(b *testing.B) {
	const n, dim = 50000, 256
	data := embeddingLike(1, n, dim)
	for _, fp16 := range []bool{true, false} {
		for _, m := range []int{16, 32, 48} {
			b.Run(fmt.Sprintf("fp16=%v/M=%d", fp16, m), func(b *testing.B) {
				index := newDenseIndex(dim, Euclidean, fp16, hnswParams{M: m, M0: 2 * m, EFConstruction: 200, EFSearch: 100})
				for _, v := range data {
					index.add(v, nil)
				}
				scratch := index.getScratch()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					index.search(scratch, data[i%n], 12, 100, nil)
				}
			})
		}
	}
}

// TestVectorStoreCycle compares what one master cycle costs on xvec and on
// hnsw: load N vectors, query, rewrite all of them unchanged (what every cycle
// after the first does), query again. Run it with GORSE_VECTOR_BENCH=<N>.
func TestVectorStoreCycle(t *testing.T) {
	n, err := strconv.Atoi(os.Getenv("GORSE_VECTOR_BENCH"))
	if err != nil || n <= 0 {
		t.Skip("set GORSE_VECTOR_BENCH to the number of vectors")
	}
	const dim, batch = 256, 1024
	ctx := context.Background()
	data := embeddingLike(1, n, dim)
	for _, prefix := range []string{storage.HNSWPrefix, storage.XvecPrefix} {
		db, err := Open(prefix+t.TempDir(), "")
		require.NoError(t, err)
		require.NoError(t, db.Init())
		require.NoError(t, db.AddCollection(ctx, "bench_vectors", dim, Euclidean, VectorConfig{}))
		step := func(name string, fn func()) {
			var before, after runtime.MemStats
			runtime.GC()
			runtime.ReadMemStats(&before)
			start := time.Now()
			fn()
			elapsed := time.Since(start)
			runtime.ReadMemStats(&after)
			runtime.GC()
			var live runtime.MemStats
			runtime.ReadMemStats(&live)
			t.Logf("%-8s %-22s %10v  allocated %6d MB  live heap %5d MB", prefix, name,
				elapsed.Round(time.Millisecond), (after.TotalAlloc-before.TotalAlloc)>>20, live.HeapAlloc>>20)
		}
		write := func(timestamp time.Time) {
			for start := 0; start < n; start += batch {
				end := min(start+batch, n)
				require.NoError(t, db.AddVectors(ctx, "bench_vectors", offsetVectors(data, start, end, timestamp)))
			}
			require.NoError(t, db.DeleteVectors(ctx, "bench_vectors", timestamp))
		}
		query := func(count int) {
			for i := 0; i < count; i++ {
				_, err := db.QueryVectors(ctx, "bench_vectors", Vector{Values: data[(i*7919)%n]}, nil, 12)
				require.NoError(t, err)
			}
		}
		cycle := time.Now().UTC().Truncate(time.Millisecond)
		step("first cycle (load)", func() { write(cycle) })
		step("first query", func() { query(1) })
		step("1000 queries", func() { query(1000) })
		step("next cycle (unchanged)", func() { write(cycle.Add(time.Hour)) })
		step("first query after", func() { query(1) })
		step("single upsert + query", func() {
			require.NoError(t, db.AddVectors(ctx, "bench_vectors", []Vector{{Id: "fresh", Values: data[0], Timestamp: cycle.Add(2 * time.Hour)}}))
			query(1)
		})
		require.NoError(t, db.Close())
	}
}

func offsetVectors(data [][]float32, start, end int, timestamp time.Time) []Vector {
	vectors := make([]Vector, 0, end-start)
	for i := start; i < end; i++ {
		vectors = append(vectors, Vector{Id: fmt.Sprintf("item-%d", i), Values: data[i], Timestamp: timestamp})
	}
	return vectors
}

// BenchmarkHNSWRefreshBatch models a master refresh of a populated collection.
// Measure the actual FP16 representation and metadata sent by the writer.
func BenchmarkHNSWRefreshBatch(b *testing.B) {
	const size = 1024
	ctx := b.Context()
	db := openHNSW(b, b.TempDir(), "?snapshot_interval=24h")
	b.Cleanup(func() { require.NoError(b, db.Close()) })
	require.NoError(b, db.AddCollection(ctx, "batch", 256, Euclidean, VectorConfig{}))
	batch := make([]Vector, size)
	for i, v := range embeddingLike(10, size, 256) {
		batch[i] = Vector{
			Id: strconv.Itoa(i), HValues: floats.FromFloat32(v),
			Categories: []string{"video", fmt.Sprintf("category-%d", i%50)},
			Timestamp:  time.UnixMilli(1700000000000),
		}
	}
	require.NoError(b, db.AddVectors(ctx, "batch", batch))
	b.ReportAllocs()
	for b.Loop() {
		for i := range batch {
			batch[i].Timestamp = batch[i].Timestamp.Add(time.Minute)
		}
		if err := db.AddVectors(ctx, "batch", batch); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkHNSWMetadataRefresh(b *testing.B) {
	const n = 4096
	ctx := b.Context()
	db := openHNSW(b, b.TempDir(), "?snapshot_interval=24h")
	b.Cleanup(func() { require.NoError(b, db.Close()) })
	require.NoError(b, db.AddCollection(ctx, "metadata", 16, Euclidean, VectorConfig{}))
	batch := offsetVectors(fp16Vectors(3, n, 16, 20), 0, n, time.UnixMilli(1700000000000))
	require.NoError(b, db.AddVectors(ctx, "metadata", batch))
	for b.Loop() {
		batch[0].IsHidden = !batch[0].IsHidden
		if err := db.AddVectors(ctx, "metadata", batch[:1]); err != nil {
			b.Fatal(err)
		}
	}
}

// Incremental ingestion refreshes one item at a time, unlike the bulk cycle.
func BenchmarkHNSWUnchangedRefresh(b *testing.B) {
	for _, n := range []int{10000, 100000} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			ctx := context.Background()
			data := embeddingLike(1, n, 256)
			db := openHNSW(b, b.TempDir(), "?snapshot_interval=24h")
			defer db.Close()
			require.NoError(b, db.AddCollection(ctx, "refresh", 256, Euclidean, VectorConfig{}))
			timestamp := time.UnixMilli(1700000000000)
			for i := 0; i < n; i += 1024 {
				require.NoError(b, db.AddVectors(ctx, "refresh", offsetVectors(data, i, min(i+1024, n), timestamp)))
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				slot := (i*7919 + 13) % n
				err := db.AddVectors(ctx, "refresh", []Vector{{
					Id: fmt.Sprintf("item-%d", slot), Values: data[slot],
					Timestamp: timestamp.Add(time.Duration(i+1) * time.Millisecond),
				}})
				if err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
		})
	}
}
