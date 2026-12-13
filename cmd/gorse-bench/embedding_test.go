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

package main

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/parallel"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/model/cf"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

func TestEmbeddingComparison(t *testing.T) {
	d := dataset.NewDataset(time.Time{}, 3, 7)
	for _, item := range []struct {
		id     string
		values any
	}{
		{"x", []any{1., 0.}},
		{"y", floats.FromFloat32([]float32{0, 1})},
		{"opposite", []float32{-1, 0}},
		{"zero", []any{0., 0.}},
		{"missing", nil},
		{"target", []any{1., 0.}},
		{"between", []any{math.Sqrt(.5), math.Sqrt(.5)}},
	} {
		d.AddItem(data.Item{ItemId: item.id, Labels: map[string]any{"embedding": item.values}})
	}
	d.AddUser(data.User{UserId: "u"})
	d.AddUser(data.User{UserId: "no-history"})
	d.AddUser(data.User{UserId: "missing-target"})
	d.AddFeedback("missing-target", "x", time.Unix(1, 0))
	d.AddFeedback("missing-target", "missing", time.Unix(2, 0))
	for i, id := range []string{"x", "y", "missing", "target"} {
		d.AddFeedback("u", id, time.Unix(int64(i), 0))
	}
	d.AddFeedback("no-history", "zero", time.Unix(1, 0))
	d.AddFeedback("no-history", "target", time.Unix(2, 0))
	train, test := d.SplitLatest(3)
	require.IsType(t, []uint16{}, test.GetItems()[0].Labels.(map[string]any)["embedding"])
	set, err := storedEmbeddings(t.Context(), test.GetItems(), "item.Labels.embedding", 4)
	require.NoError(t, err)
	require.Equal(t, 2, set.dim)
	require.Equal(t, 5, set.usable)
	require.Empty(t, set.items[3].values)
	require.Empty(t, set.items[4].values)
	for i, weight := range []float64{1, 1.0 / 3, 1.0 / 5} {
		w, c := set.items[0].scores(set.items[i])
		require.Equal(t, weight, w)
		require.Equal(t, float64(1-i), c)
	}

	// The sum of the two positive weights favors an exact match to one
	// shot. Cosine favors the diagonal between the two shots.
	samples := sampleEmbeddings(d, train, test, func(i int) bool { return set.items[i].values != nil })
	require.ElementsMatch(t, []int32{2, 5, 6}, samples[0].candidates)
	for _, jobs := range []int{1, 4} {
		result, err := compareEmbeddings(t.Context(), set.items, samples, 1, jobs)
		require.NoError(t, err)
		require.Equal(t, 1, result.users)
		require.Equal(t, 1, result.missingTargets)
		require.Equal(t, 3, result.minCandidates)
		require.Equal(t, 3, result.maxCandidates)
		require.Equal(t, cf.Score{NDCG: 1, Precision: 1, Recall: 1}, result.scores[0])
		require.Equal(t, cf.Score{}, result.scores[1])
	}
}

func TestEmbeddingSamplingExcludesTruncatedHistoryAndMissingItems(t *testing.T) {
	d := dataset.NewDataset(time.Time{}, 1, 1000)
	d.AddUser(data.User{UserId: "u"})
	for i := range 1000 {
		d.AddItem(data.Item{ItemId: strconv.Itoa(i)})
	}
	for i, id := range []string{"0", "1", "2", "2"} {
		d.AddFeedback("u", id, time.Unix(int64(i), 0))
	}
	train, test := d.SplitLatest(1)
	available := func(i int) bool { return i < 200 }
	samples := sampleEmbeddings(d, train, test, available)
	require.Equal(t, samples, sampleEmbeddings(d, train, test, available))
	require.Equal(t, []int32{1}, samples[0].history)
	require.Len(t, samples[0].candidates, 100)
	seen := map[int32]bool{}
	for _, id := range samples[0].candidates {
		require.GreaterOrEqual(t, id, int32(2))
		require.Less(t, id, int32(200))
		require.False(t, seen[id])
		seen[id] = true
	}
	require.True(t, seen[2])
}

func TestEmbeddingInputErrors(t *testing.T) {
	for _, args := range [][2]string{{"", ""}, {"item.Labels.x", "item.Comment"}} {
		require.Error(t, validateEmbeddingArgs(args[0], args[1], 1, 1, 1))
	}
	require.Error(t, validateEmbeddingArgs("x", "", 0, 1, 1))
	require.Error(t, validateEmbeddingArgs("x", "", 1, 0, 1))
	require.Error(t, validateEmbeddingArgs("x", "", 1, 1, 0))
	require.NoError(t, validateEmbeddingArgs("x", "", 1, 1, 1))
	require.NoError(t, validateEmbeddingArgs("", "y", 1, 1, 1))
	d := dataset.NewDataset(time.Time{}, 0, 2)
	d.AddItem(data.Item{ItemId: "a", Labels: map[string]any{"x": []any{1., 2.}}})
	d.AddItem(data.Item{ItemId: "b", Labels: map[string]any{"x": []any{1.}}})
	_, err := storedEmbeddings(t.Context(), d.GetItems(), "item.Labels.missing", 2)
	require.ErrorContains(t, err, "no usable")
	_, err = storedEmbeddings(t.Context(), d.GetItems(), "invalid !!!", 2)
	require.Error(t, err)
	d.AddItem(data.Item{ItemId: "c", Labels: map[string]any{"x": []any{1., 0.}}})
	d.AddItem(data.Item{ItemId: "d", Labels: map[string]any{"x": []float32{70000, 0}}})
	d.AddItem(data.Item{ItemId: "e", Labels: map[string]any{"x": "invalid"}})
	set, err := storedEmbeddings(t.Context(), d.GetItems(), "item.Labels.x", 2)
	require.NoError(t, err)
	require.Equal(t, 2, set.dim)
	require.Equal(t, 2, set.usable)
	require.Equal(t, 3, set.invalid)
	_, err = compareEmbeddings(t.Context(), nil, nil, 1, 1)
	require.ErrorContains(t, err, "no users")
}

type benchItems struct {
	data.Database
	rows []data.Item
}

func (db benchItems) GetItemStream(context.Context, int, *time.Time) (chan []data.Item, chan error) {
	rows := make(chan []data.Item, 1)
	rows <- db.rows
	close(rows)
	errs := make(chan error)
	close(errs)
	return rows, errs
}

func TestEmbeddingComparisonGeneratesOnce(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct{ Input string }
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		switch req.Input {
		case "raw title":
			_, _ = w.Write([]byte(`{"data":[{"embedding":[1,0]}]}`))
		case "failed":
			http.Error(w, "temporarily unavailable", http.StatusTooManyRequests)
		case "incomplete":
			_, _ = w.Write([]byte(`{"data":[]}`))
		default:
			t.Errorf("unexpected request for %q", req.Input)
		}
	}))
	defer server.Close()
	db := benchItems{rows: []data.Item{
		{ItemId: "x", Labels: map[string]any{"title": "raw title"}},
		{ItemId: "empty", Labels: map[string]any{"title": " "}},
		{ItemId: "excluded", Labels: map[string]any{"title": "excluded"}},
		{ItemId: "failed", Labels: map[string]any{"title": "failed"}},
		{ItemId: "incomplete", Labels: map[string]any{"title": "incomplete"}},
	}}
	src, err := newTextSource(db, "item.Labels.title")
	require.NoError(t, err)
	items, errs := src.GetItemStream(t.Context(), 256, nil)
	var collected []data.Item
	for batch := range items {
		collected = append(collected, batch...)
	}
	require.NoError(t, <-errs)
	require.Equal(t, db.rows, collected)
	require.Equal(t, []string{"raw title", "", "excluded", "failed", "incomplete"}, src.texts)
	cfg := config.OpenAIConfig{BaseURL: server.URL, EmbeddingModel: "test"}
	bits, n, err := src.generate(t.Context(), cfg, []embeddingSample{{history: []int32{0}, candidates: []int32{3, 4}}, {history: []int32{0}, candidates: []int32{3, 4}}}, 2)
	require.NoError(t, err)
	require.Equal(t, 3, n)
	require.Equal(t, int32(3), calls.Load())
	require.Equal(t, []float32{1, 0}, floats.ToFloat32(bits[0]))
	for _, v := range bits[1:] {
		require.Empty(t, v)
	}
	_, _, err = src.generate(t.Context(), cfg, []embeddingSample{{candidates: []int32{4}}}, 2)
	require.ErrorContains(t, err, "missing embedding")
}

func TestEmbeddingRequestQuotaCanBeCanceled(t *testing.T) {
	parallel.InitEmbeddingLimiters(1, 60)
	defer parallel.InitEmbeddingLimiters(0, 0)
	require.Zero(t, parallel.EmbeddingRequestsLimiter.Take(1))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err := requestEmbedding(ctx, nil, config.OpenAIConfig{}, "title")
	require.ErrorIs(t, err, context.Canceled)
}
