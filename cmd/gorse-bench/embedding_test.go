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
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/model/cf"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

func TestEmbeddingComparison(t *testing.T) {
	d := dataset.NewDataset(time.Time{}, 2, 7)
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
	for i, id := range []string{"x", "y", "missing", "target"} {
		d.AddFeedback("u", id, time.Unix(int64(i), 0))
	}
	d.AddFeedback("no-history", "zero", time.Unix(1, 0))
	d.AddFeedback("no-history", "target", time.Unix(2, 0))
	train, test := d.SplitLatest(3)
	require.IsType(t, []uint16{}, test.GetItems()[0].Labels.(map[string]any)["embedding"])
	set, err := loadEmbeddings(t.Context(), nil, config.OpenAIConfig{}, test, "item.Labels.embedding", "", 4)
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
	negatives := test.SampleUserNegatives(d, 99)
	for _, jobs := range []int{1, 4} {
		scores, n, err := compareEmbeddings(t.Context(), set.items, train, test, negatives, 1, jobs)
		require.NoError(t, err)
		require.Equal(t, 1, n)
		require.Equal(t, cf.Score{NDCG: 1, Precision: 1, Recall: 1}, scores[0])
		require.Equal(t, cf.Score{}, scores[1])
	}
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
	load := func(column string) error {
		_, err := loadEmbeddings(t.Context(), nil, config.OpenAIConfig{}, d, column, "", 2)
		return err
	}
	require.ErrorContains(t, load("item.Labels.missing"), "no usable")
	require.ErrorContains(t, load("item.Labels.x"), "expected 2")
	d.GetItems()[1].Labels = map[string]any{"x": []float32{70000, 0}}
	require.ErrorContains(t, load("item.Labels.x"), "non-finite")
	_, _, err := compareEmbeddings(t.Context(), nil, d, d, nil, 1, 1)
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
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Input != "raw title" {
			http.Error(w, "wrong text", 400)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if calls.Add(1) == 1 {
			_, _ = w.Write([]byte(`{"data":[{"embedding":[1,0]}]}`))
		} else {
			_, _ = w.Write([]byte(`{"data":[]}`))
		}
	}))
	defer server.Close()
	db := benchItems{rows: []data.Item{
		{ItemId: "x", Labels: map[string]any{"title": "raw title"}},
		{ItemId: "empty", Labels: map[string]any{"title": " "}},
		{ItemId: "excluded", Labels: map[string]any{"title": "excluded"}},
	}}
	d := dataset.NewDataset(time.Time{}, 0, 2)
	d.AddItem(db.rows[0])
	d.AddItem(db.rows[1])
	cfg := config.OpenAIConfig{BaseURL: server.URL, EmbeddingModel: "test"}
	set, err := loadEmbeddings(t.Context(), db, cfg, d, "", "item.Labels.title", 2)
	require.NoError(t, err)
	require.Equal(t, int32(1), calls.Load())
	require.Equal(t, 1, set.usable)
	require.Equal(t, []float32{1, 0}, set.items[0].values)
	_, err = loadEmbeddings(t.Context(), db, cfg, d, "", "item.Labels.title", 2)
	require.ErrorContains(t, err, "missing embedding")
}
