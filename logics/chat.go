// Copyright 2025 gorse Project Authors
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

package logics

import (
	"context"
	"strings"

	"github.com/gorse-io/gorse/common/reranker"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/nikolalohinski/gonja/v2"
	"github.com/nikolalohinski/gonja/v2/exec"
)

type FeedbackItem struct {
	FeedbackType string
	data.Item
}

type ChatReranker struct {
	queryTemplate *exec.Template
	docTemplate   *exec.Template
	client        *reranker.Client
	model         string
}

func NewChatReranker(cfg config.RerankerAPIConfig, queryTemplate, docTemplate string) (*ChatReranker, error) {
	client := reranker.NewClient(cfg.AuthToken, cfg.URL)
	qTpl, err := gonja.FromString(queryTemplate)
	if err != nil {
		return nil, err
	}
	dTpl, err := gonja.FromString(docTemplate)
	if err != nil {
		return nil, err
	}
	return &ChatReranker{
		queryTemplate: qTpl,
		docTemplate:   dTpl,
		client:        client,
		model:         cfg.Model,
	}, nil
}

// RenderRerankerPrompt renders the same templates for dashboard previews and live ranking.
func RenderRerankerPrompt(queryTemplate, docTemplate *exec.Template, user *data.User, feedback []*FeedbackItem, items []*data.Item) (string, []string, error) {
	// render query
	var queryBuf strings.Builder
	queryCtx := exec.NewContext(map[string]any{
		"user":     user,
		"feedback": feedback,
	})
	if err := queryTemplate.Execute(&queryBuf, queryCtx); err != nil {
		return "", nil, err
	}
	// render documents
	documents := make([]string, len(items))
	for i, item := range items {
		var docBuf strings.Builder
		docCtx := exec.NewContext(map[string]any{
			"item": item,
		})
		if err := docTemplate.Execute(&docBuf, docCtx); err != nil {
			return "", nil, err
		}
		documents[i] = docBuf.String()
	}
	return queryBuf.String(), documents, nil
}

func (r *ChatReranker) Rank(ctx context.Context, user *data.User, feedback []*FeedbackItem, items []*data.Item) ([]cache.Score, error) {
	query, documents, err := RenderRerankerPrompt(r.queryTemplate, r.docTemplate, user, feedback, items)
	if err != nil {
		return nil, err
	}
	resp, err := r.client.Rerank(ctx, reranker.RerankRequest{
		Model:     r.model,
		Query:     query,
		Documents: documents,
	})
	if err != nil {
		return nil, err
	}
	result := make([]cache.Score, len(resp.Results))
	for i, rerankResult := range resp.Results {
		result[i].Id = items[rerankResult.Index].ItemId
		result[i].Score = rerankResult.RelevanceScore
	}
	return result, nil
}
