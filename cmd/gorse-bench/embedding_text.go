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
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/expr-lang/expr"
	"github.com/expr-lang/expr/vm"
	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/parallel"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/sashabaranov/go-openai"
	"github.com/schollz/progressbar/v3"
	"go.uber.org/zap"
)

// Capture text in the original item stream, before the CF dataset interns
// string labels. Keeping the same order avoids a second scan and an ID map.
type textSource struct {
	data.Database
	column *vm.Program
	texts  []string
}

func newTextSource(db data.Database, column string) (*textSource, error) {
	program, err := expr.Compile(column, expr.Env(map[string]any{"item": data.Item{}}))
	if err != nil {
		return nil, err
	}
	return &textSource{Database: db, column: program}, nil
}

func (s *textSource) GetItemStream(ctx context.Context, size int, since *time.Time) (chan []data.Item, chan error) {
	rows, errs := s.Database.GetItemStream(ctx, size, since)
	out := make(chan []data.Item)
	go func() {
		defer close(out)
		for batch := range rows {
			for _, item := range batch {
				value, err := expr.Run(s.column, map[string]any{"item": item})
				var text string
				if err == nil {
					text, _ = value.(string)
				}
				s.texts = append(s.texts, strings.TrimSpace(text))
			}
			out <- batch
		}
	}()
	return out, errs
}

func requestEmbedding(ctx context.Context, client *openai.Client, cfg config.OpenAIConfig, text string) ([]uint16, error) {
	// Reserve one token per UTF-8 byte as a conservative estimate across
	// embedding models with different tokenizers.
	delay := max(parallel.EmbeddingRequestsLimiter.Take(1), parallel.EmbeddingTokensLimiter.Take(int64(len(text))))
	if delay > 0 {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(delay):
		}
	}
	resp, err := client.CreateEmbeddings(ctx, openai.EmbeddingRequest{
		Input: text, Model: openai.EmbeddingModel(cfg.EmbeddingModel), Dimensions: cfg.EmbeddingDimensions,
	})
	if err != nil {
		return nil, err
	}
	if len(resp.Data) != 1 || len(resp.Data[0].Embedding) == 0 {
		return nil, fmt.Errorf("missing embedding in model response")
	}
	return floats.FromFloat32(resp.Data[0].Embedding), nil
}

func (s *textSource) generate(ctx context.Context, cfg config.OpenAIConfig, samples []embeddingSample, jobs int) ([][]uint16, int, error) {
	// A sampled negative may occur in many comparisons. Pay for it once.
	selected := make([]bool, len(s.texts))
	for _, sample := range samples {
		for _, idx := range sample.history {
			selected[idx] = true
		}
		for _, idx := range sample.candidates {
			selected[idx] = true
		}
	}
	var ids []int
	for i, used := range selected {
		if used {
			ids = append(ids, i)
		}
	}
	if len(ids) == 0 {
		return nil, 0, fmt.Errorf("no users with text for the target, history and at least one negative")
	}
	clientConfig := openai.DefaultConfig(cfg.AuthToken)
	clientConfig.BaseURL = cfg.BaseURL
	client := openai.NewClientWithConfig(clientConfig)
	bar := progressbar.Default(int64(len(ids)))
	var first sync.Once
	var firstErr error
	var failed atomic.Int64
	bits := make([][]uint16, len(s.texts))
	err := parallel.For(ctx, len(ids), jobs, func(i int) {
		idx := ids[i]
		v, err := requestEmbedding(ctx, client, cfg, s.texts[idx])
		if err != nil {
			first.Do(func() { firstErr = err })
			failed.Add(1)
		} else {
			bits[idx] = v
		}
		_ = bar.Add(1)
	})
	if err != nil {
		return nil, 0, err
	}
	if int(failed.Load()) == len(ids) {
		return nil, 0, fmt.Errorf("all %d embedding requests failed: %w", len(ids), firstErr)
	}
	if firstErr != nil {
		log.Logger().Warn("some sampled items could not be embedded", zap.Int64("failed", failed.Load()), zap.Error(firstErr))
	}
	return bits, len(ids), nil
}
