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
	"sync/atomic"

	mapset "github.com/deckarep/golang-set/v2"
	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/heap"
	"github.com/gorse-io/gorse/common/parallel"
	"github.com/gorse-io/gorse/common/util"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/logics"
	"github.com/gorse-io/gorse/model/cf"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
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
	items                           []benchEmbedding
	dim, usable, invalid, attempted int
}

func storedEmbeddings(ctx context.Context, items []data.Item, column string, jobs int) (*embeddingSet, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cfg := config.ItemToItemConfig{Type: "embedding", Column: column}
	bits := make([][]uint16, len(items))
	var invalid atomic.Int64
	err := parallel.Parallel(ctx, len(items), jobs, func(_, i int) error {
		v, present, err := logics.ItemEmbedding(cfg, &items[i])
		if err != nil {
			if !present {
				return err // A malformed expression affects the whole run.
			}
			invalid.Add(1)
		} else {
			bits[i] = v
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return prepareEmbeddings(bits, len(items), int(invalid.Load()))
}

func prepareEmbeddings(bits [][]uint16, attempted, invalid int) (*embeddingSet, error) {
	set := &embeddingSet{items: make([]benchEmbedding, len(bits)), attempted: attempted, invalid: invalid}
	counts := make(map[int]int)
	for i, v := range bits {
		if len(v) == 0 {
			continue
		}
		if !vectors.FiniteFloat16(v) {
			set.invalid++
			continue
		}
		values := floats.ToFloat32(v)
		// Cosine is undefined at zero. Give both metrics the same usable inputs.
		norm2 := floats.Dot(values, values)
		if norm2 == 0 {
			set.invalid++
			continue
		}
		set.items[i] = benchEmbedding{values, norm2, float32(1 / math.Sqrt(float64(norm2)))}
		counts[len(values)]++
	}
	// Ignore outliers like the master writer. Resolve ties in input order.
	for _, v := range set.items {
		if counts[len(v.values)] > counts[set.dim] {
			set.dim = len(v.values)
		}
	}
	if set.dim == 0 {
		return nil, fmt.Errorf("no usable nonzero embeddings found (%d invalid)", set.invalid)
	}
	for i, v := range set.items {
		if v.values == nil {
			continue
		}
		if len(v.values) != set.dim {
			set.items[i] = benchEmbedding{}
			set.invalid++
		} else {
			set.usable++
		}
	}
	return set, nil
}

// Use one dot product per pair, just like the HNSW distance implementation.
func (item benchEmbedding) scores(shot benchEmbedding) (weight, cosine float64) {
	dot := floats.Dot(item.values, shot.values)
	d2 := max(0, item.norm2+shot.norm2-2*dot)
	return logics.EmbeddingWeight(d2), float64(dot * item.invNorm * shot.invNorm)
}

type embeddingSample struct {
	target              int32
	missingTarget       bool
	history, candidates []int32
}

// Sample only available items. Exclude all known positives, even when --shots
// truncates the history. A target is never eligible for its own history.
func sampleEmbeddings(full, train, test dataset.CFSplit, available func(int) bool) []embeddingSample {
	positions := make([]int32, full.CountItems())
	pool := make([]int32, 0, full.CountItems())
	for i := range positions {
		positions[i] = -1
		if available(i) {
			positions[i] = int32(len(pool))
			pool = append(pool, int32(i))
		}
	}
	rng := util.NewRandomGenerator(0)
	samples := make([]embeddingSample, full.CountUsers())
	for user, targets := range test.GetUserFeedback() {
		s := &samples[user]
		s.target = -1
		if len(targets) == 0 {
			continue
		}
		s.target = targets[0]
		if positions[s.target] < 0 {
			s.missingTarget = true
			continue
		}
		input := train.GetUserFeedback()[user]
		history := make([]int32, 0, len(input))
		for _, id := range input {
			if positions[id] >= 0 {
				history = append(history, id)
			}
		}
		if len(history) == 0 {
			continue
		}
		seen := mapset.NewSet[int32]()
		for _, id := range full.GetUserFeedback()[user] {
			if pos := positions[id]; pos >= 0 {
				seen.Add(pos)
			}
		}
		negative := rng.SampleInt32(0, int32(len(pool)), 99, seen)
		if len(negative) == 0 {
			continue
		}
		s.history = history
		s.candidates = make([]int32, len(negative)+1)
		s.candidates[0] = s.target
		for i, p := range negative {
			s.candidates[i+1] = pool[p]
		}
		// Do not systematically favor or penalize the target on a tied score.
		rng.Shuffle(len(s.candidates), func(i, j int) { s.candidates[i], s.candidates[j] = s.candidates[j], s.candidates[i] })
	}
	return samples
}

type embeddingEvaluation struct {
	scores                                              [2]cf.Score
	users, missingTargets, minCandidates, maxCandidates int
}

func compareEmbeddings(ctx context.Context, items []benchEmbedding, samples []embeddingSample, topK, jobs int) (embeddingEvaluation, error) {
	type result struct {
		scores     [2]cf.Score
		candidates int
	}
	results := make([]result, len(samples))
	err := parallel.For(ctx, len(samples), jobs, func(user int) {
		s := samples[user]
		if len(s.candidates) == 0 || items[s.target].values == nil {
			return
		}
		shots := make([]benchEmbedding, 0, len(s.history))
		for _, idx := range s.history {
			if items[idx].values != nil {
				shots = append(shots, items[idx])
			}
		}
		if len(shots) == 0 {
			return
		}
		ranks := [2]*heap.TopKFilter[int32, float64]{heap.NewTopKFilter[int32, float64](topK), heap.NewTopKFilter[int32, float64](topK)}
		for _, idx := range s.candidates {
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
			results[user].candidates++
		}
		if results[user].candidates < 2 {
			return
		}
		targetSet := mapset.NewSet(s.target)
		for i, rank := range ranks {
			ids := rank.PopAllValues()
			results[user].scores[i] = cf.Score{NDCG: cf.NDCG(targetSet, ids), Precision: cf.Precision(targetSet, ids), Recall: cf.Recall(targetSet, ids)}
		}
	})
	var out embeddingEvaluation
	if err != nil {
		return out, err
	}
	// Reduce in user order so changing the number of jobs doesn't change totals.
	var totals [2][3]float64
	for user, r := range results {
		if s := samples[user]; s.missingTarget || (len(s.candidates) > 0 && items[s.target].values == nil) {
			out.missingTargets++
		}
		if r.candidates < 2 {
			continue
		}
		if out.users == 0 || r.candidates < out.minCandidates {
			out.minCandidates = r.candidates
		}
		out.maxCandidates = max(out.maxCandidates, r.candidates)
		out.users++
		for i, score := range r.scores {
			totals[i][0] += float64(score.NDCG)
			totals[i][1] += float64(score.Precision)
			totals[i][2] += float64(score.Recall)
		}
	}
	if out.users == 0 {
		return out, fmt.Errorf("no users with a usable target, history and at least one negative")
	}
	n := float64(out.users)
	for i, sum := range totals {
		out.scores[i] = cf.Score{NDCG: float32(sum[0] / n), Precision: float32(sum[1] / n), Recall: float32(sum[2] / n)}
	}
	return out, nil
}
