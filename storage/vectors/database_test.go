// Copyright 2026 gorse Project Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package vectors

import (
	"context"
	"encoding/hex"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/storage"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/stretchr/testify/suite"
)

const defaultVectorSize = 4

type changingCollection struct {
	Database
	reads   atomic.Int32
	release chan struct{}
}

func (db *changingCollection) DescribeCollection(ctx context.Context, name string) (*CollectionInfo, error) {
	if db.reads.Add(1) == 1 {
		return &CollectionInfo{Name: name, Distance: Euclidean}, nil
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-db.release:
		return &CollectionInfo{Name: name, Distance: Cosine}, nil
	}
}

func TestCollectionDistanceRefresh(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		db := &changingCollection{release: make(chan struct{})}
		var distances collectionDistances
		for range 2 {
			metric, err := distances.get(t.Context(), db, "items")
			require.NoError(t, err)
			require.Equal(t, Euclidean, metric)
		}
		require.Equal(t, int32(1), db.reads.Load())
		time.Sleep(collectionDistanceTTL)
		for range 10 {
			go func() {
				metric, err := distances.get(t.Context(), db, "items")
				assert.NoError(t, err)
				assert.Equal(t, Cosine, metric)
			}()
		}
		synctest.Wait()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		done := make(chan error, 1)
		go func() { _, err := distances.get(ctx, db, "items"); done <- err }()
		synctest.Wait()
		cancel()
		require.ErrorIs(t, <-done, context.Canceled)
		close(db.release)
		synctest.Wait()
		require.Equal(t, int32(2), db.reads.Load())
	})
}

func (suite *vectorsTestSuite) testRemoteRecreation(uri string) {
	t := suite.T()
	ctx := t.Context()
	reader, err := Open(uri, "gorse_")
	require.NoError(t, err)
	defer reader.Close()
	const name = "recreated"
	query := Vector{Values: []float32{1, 0}}
	for _, metric := range []Distance{Euclidean, Cosine} {
		require.NoError(t, suite.AddCollection(ctx, name, 2, metric, VectorConfig{}))
		info, err := reader.DescribeCollection(ctx, name)
		require.NoError(t, err)
		require.Equal(t, 2, info.Dimension)
		require.Equal(t, metric, info.Distance)
		require.NoError(t, suite.AddVectors(ctx, name, []Vector{{Id: "neighbor", Values: []float32{0, 1}, Timestamp: time.Now()}}))
		results, err := reader.QueryVectors(ctx, name, query, nil, 1)
		require.NoError(t, err)
		require.Len(t, results, 1)
		if metric == Euclidean {
			require.InDelta(t, -2, results[0].Score, 1e-5)
		} else {
			require.InDelta(t, 0, results[0].Score, 1e-5)
		}
		require.NoError(t, suite.DeleteCollection(ctx, name))
		_, err = reader.QueryVectors(ctx, name, query, nil, 1)
		require.Error(t, err, "a failed search must invalidate the cached metric")
	}
}

func TestInvalidVectorStoreURLsDoNotExposeCredentials(t *testing.T) {
	for _, path := range []string{
		"unknown://username:private@host",
		"qdrant://bad port?apiKey=private",
		"qdrant://host:65536?apiKey=private",
		"qdrant://host?apiKey=private%zz",
		"qdrant://host?apiKey=private&poolSize=-1",
		"milvus://name:private@host:bad/db",
		"milvus://name:private@host?enableTLSAuth=invalid",
		"weaviate://host?apiKey=private&timeout=invalid",
		"weaviates://host?apiKey=private%zz",
	} {
		_, err := Open(path, "")
		if assert.Error(t, err) {
			assert.NotContains(t, err.Error(), "private")
		}
	}
}

func TestFiniteFloat16(t *testing.T) {
	// All 65,536 FP16 encodings in each word lane and each scalar tail
	// position, with a non-aligned start and finite adjacent lanes.
	values := []uint16{0, 0xfbff, 0x7bff, 0x8000, 1, 2, 3, 4, 5, 6, 7, 8}[1:]
	for n := 0; n <= len(values); n++ {
		require.True(t, FiniteFloat16(values[:n]))
	}
	for i, original := range values {
		for bits := range 1 << 16 {
			values[i] = uint16(bits)
			if FiniteFloat16(values) != (bits&0x7c00 != 0x7c00) {
				t.Fatalf("unexpected classification for %#04x at position %d", bits, i)
			}
		}
		values[i] = original
	}
}

func TestHalfBytes(t *testing.T) {
	values := []uint16{0x0001, 0x3c00, 0x7e01, 0xffff}
	encoded := Float16Bytes(values)
	assert.Equal(t, "0100003c017effff", hex.EncodeToString(encoded))
	decoded := Float16Values(encoded)
	assert.Equal(t, values, decoded)
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		_ = Float16Bytes(values)
	}))
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		_ = Float16Values(encoded)
	}))

	values[0] = 0x1234
	assert.Equal(t, []byte{0x34, 0x12}, encoded[:2])
	decoded[1] = 0xabcd
	assert.Equal(t, uint16(0xabcd), values[1])
}

type vectorsTestSuite struct {
	suite.Suite
	Database
}

func (suite *vectorsTestSuite) SetupTest() {
	log.SetTestLogger(suite.T())
	suite.NoError(Purge(suite.T().Context(), suite.Database))
}

func (suite *vectorsTestSuite) TestPurge() {
	ctx := suite.T().Context()
	suite.NoError(suite.AddCollection(ctx, "a", defaultVectorSize, Cosine, VectorConfig{}))
	suite.NoError(suite.AddCollection(ctx, "b", defaultVectorSize, Cosine, VectorConfig{}))
	suite.NoError(Purge(ctx, suite.Database))

	collections, err := suite.ListCollections(ctx)
	suite.NoError(err)
	suite.Empty(collections)
}

func (suite *vectorsTestSuite) TestCollections() {
	ctx := suite.T().Context()
	// list collections
	collections, err := suite.ListCollections(ctx)
	suite.NoError(err)
	suite.Empty(collections)
	// create collection
	err = suite.AddCollection(ctx, "test", defaultVectorSize, Cosine, VectorConfig{})
	suite.NoError(err)
	// describe collection
	info, err := suite.DescribeCollection(ctx, "test")
	suite.NoError(err)
	suite.Equal("test", info.Name)
	if info.Dimension > 0 {
		suite.Equal(defaultVectorSize, info.Dimension)
	}
	suite.Equal(Cosine, info.Distance)
	suite.Equal(QuantizationNone, info.Type)
	suite.Zero(info.Bits)
	// list collections
	collections, err = suite.ListCollections(ctx)
	suite.NoError(err)
	suite.Equal([]string{"test"}, collections)
	// delete collection
	err = suite.DeleteCollection(ctx, "test")
	suite.NoError(err)
	// describe deleted collection
	_, err = suite.DescribeCollection(ctx, "test")
	suite.ErrorIs(err, storage.ErrNotFound)
	// list collections
	collections, err = suite.ListCollections(ctx)
	suite.NoError(err)
	suite.Empty(collections)
	// delete non-existent collection
	err = suite.DeleteCollection(ctx, "non-existent")
	suite.Error(err)
}

func (suite *vectorsTestSuite) TestVectors() {
	ctx := suite.T().Context()
	err := suite.AddCollection(ctx, "test", defaultVectorSize, Cosine, VectorConfig{})
	suite.NoError(err)
	count, err := suite.CountVectors(ctx, "test")
	suite.NoError(err)
	suite.Zero(count)

	vectorA := make([]float32, defaultVectorSize)
	vectorA[0] = 1
	vectorB := make([]float32, defaultVectorSize)
	vectorB[0] = 0.9
	vectorB[1] = 0.1

	err = suite.AddVectors(ctx, "test", []Vector{
		{
			Id:         "a",
			Values:     vectorA,
			Categories: []string{"cat-a", "common"},
		},
		{
			Id:         "b",
			Values:     vectorB,
			Categories: []string{"cat-b", "common"},
		},
	})
	suite.NoError(err)
	count, err = suite.CountVectors(ctx, "test")
	suite.NoError(err)
	suite.Equal(int64(2), count)

	results, err := suite.QueryVectors(ctx, "test", Vector{Values: vectorA}, []string{"cat-a"}, 10)
	suite.NoError(err)
	suite.Len(results, 1)
	suite.Equal("a", results[0].Id)
	suite.NotEmpty(results[0].Categories)

	results, err = suite.QueryVectors(ctx, "test", Vector{Values: vectorA}, []string{"common"}, 10)
	suite.NoError(err)
	suite.Len(results, 2)
	suite.Equal("a", results[0].Id)
	suite.Equal("b", results[1].Id)
	suite.Greater(results[0].Score, results[1].Score)
	for _, result := range results {
		suite.NotEmpty(result.Categories)
	}

	results, err = suite.QueryVectors(ctx, "test", Vector{Values: vectorA}, []string{"cat-a", "common"}, 10)
	suite.NoError(err)
	suite.Len(results, 1)
	suite.Equal("a", results[0].Id)

	results, err = suite.QueryVectors(ctx, "test", Vector{Values: vectorA}, nil, 1)
	suite.NoError(err)
	suite.NotEmpty(results)
	for _, result := range results {
		suite.NotEmpty(result.Categories)
	}

	queryVectors, err := suite.GetVectors(ctx, "test", []string{"a"})
	suite.NoError(err)
	suite.Require().Len(queryVectors, 1)
	results, err = suite.QueryVectors(ctx, "test", queryVectors[0], nil, 10)
	suite.NoError(err)
	suite.Require().Len(results, 2)
	suite.Equal("a", results[0].Id)
	suite.Equal("b", results[1].Id)
}

func (suite *vectorsTestSuite) TestHalfVectors() {
	ctx := suite.T().Context()
	err := suite.AddCollection(ctx, "test_half", defaultVectorSize, Cosine, VectorConfig{})
	suite.Require().NoError(err)

	vectorA := []float32{1, 0, 0, 0}
	vectorB := []float32{0, 1, 0, 0}
	err = suite.AddVectors(ctx, "test_half", []Vector{
		{Id: "a", Values: []float32{0}, HValues: floats.FromFloat32(vectorA), Indices: []uint32{1}},
		{Id: "b", HValues: floats.FromFloat32(vectorB)},
	})
	suite.Require().NoError(err)

	vectors, err := suite.GetVectors(ctx, "test_half", []string{"a", "b"})
	suite.Require().NoError(err)
	suite.Require().Len(vectors, 2)
	suite.InDeltaSlice(vectorA, vectors[0].Values, 0.001)
	suite.InDeltaSlice(vectorB, vectors[1].Values, 0.001)

	results, err := suite.QueryVectors(ctx, "test_half", Vector{
		Values:  []float32{0},
		HValues: floats.FromFloat32(vectorA),
		Indices: []uint32{1},
	}, nil, 2)
	suite.Require().NoError(err)
	suite.Require().Len(results, 2)
	suite.Equal("a", results[0].Id)
	suite.Equal("b", results[1].Id)
}

func (suite *vectorsTestSuite) TestGetVectors() {
	ctx := suite.T().Context()
	err := suite.AddCollection(ctx, "test", defaultVectorSize, Cosine, VectorConfig{})
	suite.Require().NoError(err)

	timestampA := time.Now().UTC().Truncate(time.Millisecond)
	timestampB := timestampA.Add(time.Second)
	vectorA := Vector{
		Id:         "a",
		Values:     []float32{1, 0, 0, 0},
		Categories: []string{"cat-a", "common"},
		Timestamp:  timestampA,
	}
	vectorB := Vector{
		Id:         "b",
		Values:     []float32{0, 1, 0, 0},
		IsHidden:   true,
		Categories: []string{"cat-b", "common"},
		Timestamp:  timestampB,
	}
	err = suite.AddVectors(ctx, "test", []Vector{vectorA, vectorB})
	suite.Require().NoError(err)

	results, err := suite.GetVectors(ctx, "test", []string{"b", "missing", "a", "b"})
	suite.Require().NoError(err)
	suite.Equal([]Vector{vectorB, vectorA}, results)

	results, err = suite.GetVectors(ctx, "test", nil)
	suite.Require().NoError(err)
	suite.Empty(results)
}

func (suite *vectorsTestSuite) TestSparse() {
	ctx := suite.T().Context()
	err := suite.AddCollection(ctx, "test_sparse", 0, Dot, VectorConfig{})
	suite.Require().NoError(err)

	info, err := suite.DescribeCollection(ctx, "test_sparse")
	suite.Require().NoError(err)
	suite.Zero(info.Dimension)
	suite.Equal(Dot, info.Distance)

	cutoff := time.Now().UTC().Truncate(time.Millisecond)
	err = suite.AddVectors(ctx, "test_sparse", []Vector{
		{Id: "old", Indices: []uint32{1, 100}, Values: []float32{1, 1}, Timestamp: cutoff.Add(-time.Hour)},
		{Id: "match", Indices: []uint32{1, 100}, Values: []float32{1, 2}, Timestamp: cutoff},
		{Id: "other", Indices: []uint32{2, 200}, Values: []float32{1, 2}, Timestamp: cutoff},
	})
	suite.Require().NoError(err)

	count, err := suite.CountVectors(ctx, "test_sparse")
	suite.Require().NoError(err)
	suite.Equal(int64(3), count)

	vectors, err := suite.GetVectors(ctx, "test_sparse", []string{"match", "missing"})
	suite.Require().NoError(err)
	suite.Require().Len(vectors, 1)
	suite.Equal("match", vectors[0].Id)
	suite.Equal([]uint32{1, 100}, vectors[0].Indices)
	suite.Equal([]float32{1, 2}, vectors[0].Values)
	suite.Equal(cutoff, vectors[0].Timestamp)

	results, err := suite.QueryVectors(ctx, "test_sparse", Vector{
		Indices: []uint32{1, 100},
		Values:  []float32{1, 2},
	}, nil, 10)
	suite.Require().NoError(err)
	suite.Require().Len(results, 2)
	suite.Equal("match", results[0].Id)

	err = suite.DeleteVectors(ctx, "test_sparse", cutoff)
	suite.Require().NoError(err)
	count, err = suite.CountVectors(ctx, "test_sparse")
	suite.Require().NoError(err)
	suite.Equal(int64(2), count)

	err = suite.DeleteCollection(ctx, "test_sparse")
	suite.Require().NoError(err)
	_, err = suite.DescribeCollection(ctx, "test_sparse")
	suite.ErrorIs(err, storage.ErrNotFound)
}

func (suite *vectorsTestSuite) TestHidden() {
	ctx := suite.T().Context()
	err := suite.AddCollection(ctx, "test_hidden", defaultVectorSize, Cosine, VectorConfig{})
	suite.Require().NoError(err)

	query := []float32{1, 0, 0, 0}
	err = suite.AddVectors(ctx, "test_hidden", []Vector{
		{Id: "visible", Values: []float32{0.9, 0.1, 0, 0}, Categories: []string{"common", "quo'te"}},
		{Id: "hidden", Values: query, IsHidden: true, Categories: []string{"common", "quo'te"}},
	})
	suite.Require().NoError(err)

	count, err := suite.CountVectors(ctx, "test_hidden")
	suite.Require().NoError(err)
	suite.Equal(int64(2), count)

	results, err := suite.QueryVectors(ctx, "test_hidden", Vector{Values: query}, nil, 10)
	suite.Require().NoError(err)
	suite.Require().Len(results, 1)
	suite.Equal("visible", results[0].Id)

	results, err = suite.QueryVectors(ctx, "test_hidden", Vector{Values: query}, []string{"common"}, 10)
	suite.Require().NoError(err)
	suite.Require().Len(results, 1)
	suite.Equal("visible", results[0].Id)

	results, err = suite.QueryVectors(ctx, "test_hidden", Vector{Values: query}, []string{"quo'te"}, 10)
	suite.Require().NoError(err)
	suite.Require().Len(results, 1)
	suite.Equal("visible", results[0].Id)
}

func (suite *vectorsTestSuite) TestCosine() {
	ctx := suite.T().Context()
	const name = "test_cosine"
	suite.Require().NoError(suite.AddCollection(ctx, name, defaultVectorSize, Cosine, VectorConfig{}))
	suite.Require().NoError(suite.AddVectors(ctx, name, []Vector{
		{Id: "parallel", Values: []float32{3, 0, 0, 0}},
		{Id: "orthogonal", Values: []float32{0, 1, 0, 0}},
		{Id: "opposite", Values: []float32{-2, 0, 0, 0}},
	}))
	results, err := suite.QueryVectors(ctx, name, Vector{Values: []float32{2, 0, 0, 0}}, nil, 3)
	suite.Require().NoError(err)
	suite.Require().Len(results, 3)
	for i, id := range []string{"parallel", "orthogonal", "opposite"} {
		suite.Equal(id, results[i].Id)
		suite.InDelta([]float32{1, 0, -1}[i], results[i].Score, 1e-5)
	}
}

func (suite *vectorsTestSuite) TestDot() {
	ctx := suite.T().Context()
	err := suite.AddCollection(ctx, "test_dot", defaultVectorSize, Dot, VectorConfig{})
	suite.Require().NoError(err)

	query := []float32{1, 0, 0, 0}
	err = suite.AddVectors(ctx, "test_dot", []Vector{
		{Id: "a", Values: []float32{2, 0, 0, 0}},
		{Id: "b", Values: []float32{1, 1, 0, 0}},
	})
	suite.Require().NoError(err)

	results, err := suite.QueryVectors(ctx, "test_dot", Vector{Values: query}, nil, 2)
	suite.Require().NoError(err)
	suite.Require().Len(results, 2)
	suite.Equal("a", results[0].Id)
	suite.Equal("b", results[1].Id)
	suite.Greater(results[0].Score, results[1].Score)
}

func (suite *vectorsTestSuite) TestEuclidean() {
	ctx := suite.T().Context()
	const name = "test_euclidean"
	suite.Require().NoError(suite.AddCollection(ctx, name, defaultVectorSize, Euclidean, VectorConfig{}))
	suite.Require().NoError(suite.AddVectors(ctx, name, []Vector{
		{Id: "same", Values: []float32{0, 0, 0, 0}},
		{Id: "near", Values: []float32{0.5, 0, 0, 0}},
		{Id: "unit", Values: []float32{1, 0, 0, 0}},
		{Id: "far", Values: []float32{2, 0, 0, 0}},
	}))
	results, err := suite.QueryVectors(ctx, name, Vector{Values: []float32{0, 0, 0, 0}}, nil, 4)
	suite.Require().NoError(err)
	suite.Require().Len(results, 4)
	for i, id := range []string{"same", "near", "unit", "far"} {
		suite.Equal(id, results[i].Id)
		suite.InDelta([]float32{0, -0.25, -1, -4}[i], results[i].Score, 1e-5)
	}
}

func (suite *vectorsTestSuite) TestDeleteVectors() {
	ctx := suite.T().Context()
	err := suite.AddCollection(ctx, "test", defaultVectorSize, Cosine, VectorConfig{})
	suite.NoError(err)

	vectorA := make([]float32, defaultVectorSize)
	vectorA[0] = 1
	vectorB := make([]float32, defaultVectorSize)
	vectorB[0] = 0.9
	vectorB[1] = 0.1

	cutoff := time.Now().UTC().Truncate(time.Millisecond)
	err = suite.AddVectors(ctx, "test", []Vector{
		{
			Id:         "old",
			Values:     vectorA,
			Categories: []string{"common"},
			Timestamp:  cutoff.Add(-time.Hour),
		},
		{
			Id:         "new",
			Values:     vectorB,
			Categories: []string{"common"},
			Timestamp:  cutoff,
		},
	})
	suite.NoError(err)

	err = suite.DeleteVectors(ctx, "test", cutoff)
	suite.NoError(err)
	count, err := suite.CountVectors(ctx, "test")
	suite.NoError(err)
	suite.Equal(int64(1), count)

	results, err := suite.QueryVectors(ctx, "test", Vector{Values: vectorA}, []string{"common"}, 10)
	suite.NoError(err)
	suite.Len(results, 1)
	suite.Equal("new", results[0].Id)
}

func (suite *vectorsTestSuite) testQuantization(quantization QuantizationType, bits int) {
	suite.T().Helper()
	ctx := suite.T().Context()

	err := suite.AddCollection(ctx, "test_quantization", defaultVectorSize, Cosine, VectorConfig{
		Type: quantization,
		Bits: bits,
	})
	suite.Require().NoError(err)

	cfg, err := suite.DescribeCollection(ctx, "test_quantization")
	suite.NoError(err)
	suite.Equal(quantization, cfg.Type)
	if bits > 0 {
		suite.Equal(bits, cfg.Bits)
	}

	vectorA := make([]float32, defaultVectorSize)
	vectorA[0] = 1
	vectorB := make([]float32, defaultVectorSize)
	vectorB[0] = 0.9
	vectorB[1] = 0.1

	err = suite.AddVectors(ctx, "test_quantization", []Vector{
		{
			Id:         "a",
			Values:     vectorA,
			Categories: []string{"cat-a", "common"},
		},
		{
			Id:         "b",
			Values:     vectorB,
			Categories: []string{"cat-b", "common"},
		},
	})
	suite.NoError(err)

	results, err := suite.QueryVectors(ctx, "test_quantization", Vector{Values: vectorA}, []string{"common"}, 10)
	suite.NoError(err)
	suite.Len(results, 2)

	err = suite.DeleteCollection(ctx, "test_quantization")
	suite.NoError(err)
}
