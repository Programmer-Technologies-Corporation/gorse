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
	"fmt"
	"math"
	"strings"

	mapset "github.com/deckarep/golang-set/v2"
	"github.com/expr-lang/expr"
	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/heap"
	"github.com/gorse-io/gorse/common/parallel"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/logics"
	"github.com/gorse-io/gorse/model/cf"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/sashabaranov/go-openai"
	"github.com/schollz/progressbar/v3"
)

func validateEmbeddingArgs(column, text string, shots, topK, jobs int) error {
	if (column == "") == (text == "") {
		return fmt.Errorf("specify exactly one of --embedding-column and --text-column")
	}
	if shots < 1 || topK < 1 || jobs < 1 {
		return fmt.Errorf("--shots, --top and --jobs must be positive")
	}
	return nil
}

type benchEmbedding struct {
	values         []float32
	norm2, invNorm float32
}

type embeddingSet struct {
	items       []benchEmbedding
	dim, usable int
}

// The CF dataset interns string labels as integer IDs. Evaluate text against the
// original rows and generate each embedding once for both scoring methods.
func embeddingTexts(ctx context.Context, db data.Database, split dataset.CFSplit, column string) ([]string, error) {
	program, err := expr.Compile(column, expr.Env(map[string]any{"item": data.Item{}}))
	if err != nil {
		return nil, err
	}
	texts := make([]string, split.CountItems())
	batches, errs := db.GetItemStream(ctx, 256, nil)
	for batch := range batches {
		for _, item := range batch {
			idx := split.GetItemDict().Id(item.ItemId)
			if idx < 0 {
				continue
			}
			v, err := expr.Run(program, map[string]any{"item": item})
			if err == nil {
				texts[idx], _ = v.(string)
			}
		}
	}
	return texts, <-errs
}

func loadEmbeddings(ctx context.Context, db data.Database, cfg config.OpenAIConfig, split dataset.CFSplit, column, text string, jobs int) (*embeddingSet, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	recommender := config.ItemToItemConfig{Type: "embedding", Column: column}
	var client *openai.Client
	var texts []string
	var bar *progressbar.ProgressBar
	if text != "" {
		var err error
		texts, err = embeddingTexts(ctx, db, split, text)
		if err != nil {
			return nil, err
		}
		clientConfig := openai.DefaultConfig(cfg.AuthToken)
		clientConfig.BaseURL = cfg.BaseURL
		client = openai.NewClientWithConfig(clientConfig)
		bar = progressbar.Default(int64(split.CountItems()))
	}

	set := &embeddingSet{items: make([]benchEmbedding, split.CountItems())}
	err := parallel.Parallel(ctx, split.CountItems(), jobs, func(_, i int) error {
		item := &split.GetItems()[i]
		var bits []uint16
		if client == nil {
			var err error
			bits, _, err = logics.ItemEmbedding(recommender, item)
			if err != nil {
				return err
			}
		} else {
			_ = bar.Add(1)
			if strings.TrimSpace(texts[i]) == "" {
				return nil
			}
			resp, err := client.CreateEmbeddings(ctx, openai.EmbeddingRequest{
				Input: texts[i], Model: openai.EmbeddingModel(cfg.EmbeddingModel), Dimensions: cfg.EmbeddingDimensions,
			})
			if err != nil {
				return fmt.Errorf("embed item %q: %w", item.ItemId, err)
			}
			if len(resp.Data) != 1 || len(resp.Data[0].Embedding) == 0 {
				return fmt.Errorf("missing embedding for item %q", item.ItemId)
			}
			bits = floats.FromFloat32(resp.Data[0].Embedding)
			if !vectors.FiniteFloat16(bits) {
				return fmt.Errorf("non-finite FP16 embedding for item %q", item.ItemId)
			}
		}
		if len(bits) == 0 {
			return nil
		}
		values := floats.ToFloat32(bits)
		// Cosine is undefined at zero. Give both metrics the same usable inputs.
		if norm2 := floats.Dot(values, values); norm2 > 0 {
			set.items[i] = benchEmbedding{values, norm2, float32(1 / math.Sqrt(float64(norm2)))}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	for i, item := range set.items {
		if item.values == nil {
			continue
		}
		if set.dim != 0 && set.dim != len(item.values) {
			return nil, fmt.Errorf("item %q has %d dimensions, expected %d", split.GetItems()[i].ItemId, len(item.values), set.dim)
		}
		set.dim = len(item.values)
		set.usable++
	}
	if set.usable == 0 {
		return nil, fmt.Errorf("no usable nonzero embeddings found")
	}
	return set, nil
}

// Use one dot product per pair, just like the HNSW distance implementation.
func (item benchEmbedding) scores(shot benchEmbedding) (weight, cosine float64) {
	dot := floats.Dot(item.values, shot.values)
	d2 := max(0, item.norm2+shot.norm2-2*dot)
	return logics.EmbeddingWeight(d2), float64(dot * item.invNorm * shot.invNorm)
}

func compareEmbeddings(ctx context.Context, items []benchEmbedding, train, test dataset.CFSplit, negatives [][]int32, topK, jobs int) ([2]cf.Score, int, error) {
	type result struct {
		scores [2]cf.Score
		used   bool
	}
	results := make([]result, test.CountUsers())
	err := parallel.For(ctx, test.CountUsers(), jobs, func(user int) {
		targets := test.GetUserFeedback()[user]
		if len(targets) == 0 {
			return
		}
		var shots []benchEmbedding
		for _, idx := range train.GetUserFeedback()[user] {
			if items[idx].values != nil {
				shots = append(shots, items[idx])
			}
		}
		if len(shots) == 0 {
			return
		}
		ranks := [2]*heap.TopKFilter[int32, float64]{heap.NewTopKFilter[int32, float64](topK), heap.NewTopKFilter[int32, float64](topK)}
		for _, candidates := range [][]int32{targets, negatives[user]} {
			for _, idx := range candidates {
				if items[idx].values == nil {
					continue
				}
				var weights, cosines float64
				for _, shot := range shots {
					w, c := items[idx].scores(shot)
					weights += w
					cosines += c
				}
				ranks[0].Push(idx, weights)
				ranks[1].Push(idx, cosines)
			}
		}
		if ranks[0].Len() == 0 {
			return
		}
		targetSet := mapset.NewSet(targets...)
		results[user].used = true
		for i, rank := range ranks {
			ids := rank.PopAllValues()
			results[user].scores[i] = cf.Score{NDCG: cf.NDCG(targetSet, ids), Precision: cf.Precision(targetSet, ids), Recall: cf.Recall(targetSet, ids)}
		}
	})
	var scores [2]cf.Score
	if err != nil {
		return scores, 0, err
	}
	// Reduce in user order so changing the number of jobs doesn't change totals.
	var totals [2][3]float64
	var count int
	for _, r := range results {
		if r.used {
			count++
			for i, score := range r.scores {
				totals[i][0] += float64(score.NDCG)
				totals[i][1] += float64(score.Precision)
				totals[i][2] += float64(score.Recall)
			}
		}
	}
	if count == 0 {
		return scores, 0, fmt.Errorf("no users with usable history and candidates")
	}
	for i, sum := range totals {
		scores[i] = cf.Score{NDCG: float32(sum[0] / float64(count)), Precision: float32(sum[1] / float64(count)), Recall: float32(sum[2] / float64(count))}
	}
	return scores, count, nil
}
