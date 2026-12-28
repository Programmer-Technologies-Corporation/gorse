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

package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/gorse-io/gorse/common/expression"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/samber/lo"
	"github.com/steinfletcher/apitest"
	"github.com/stretchr/testify/require"
)

func (suite *ServerTestSuite) enableIncrementalItemToItem() {
	suite.Config.VideoHub.IncrementalItemToItem = true
	suite.Config.Recommend.ItemToItem = []config.ItemToItemConfig{
		{Name: "neighbors", Type: "embedding", Column: "item.Labels.embedding"},
		{Name: "label_neighbors", Type: "tags", Column: "item.Labels.tags"},
	}
}

func (suite *ServerTestSuite) neighborIds(path string) []string {
	request := httptest.NewRequest(http.MethodGet, path, nil)
	request.Header.Set("X-API-Key", apiKey)
	recorder := httptest.NewRecorder()
	suite.handler.ServeHTTP(recorder, request)
	suite.Require().Equal(http.StatusOK, recorder.Code, recorder.Body.String())
	var scores []cache.Score
	suite.Require().NoError(json.Unmarshal(recorder.Body.Bytes(), &scores))
	return lo.Map(scores, func(score cache.Score, _ int) string { return score.Id })
}

type queryLimits struct {
	vectors.Database
	topK []int
}

func (q *queryLimits) QueryVectors(ctx context.Context, name string, v vectors.Vector, categories []string, topK int) ([]vectors.ScoredVector, error) {
	q.topK = append(q.topK, topK)
	return q.Database.QueryVectors(ctx, name, v, categories, topK)
}

func (suite *ServerTestSuite) TestNeighborSearchFollowsThePageNotTheCacheSize() {
	suite.enableIncrementalItemToItem()
	suite.Config.Recommend.CacheSize = 240
	apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).JSON([]Item{
		{ItemId: "source", Labels: map[string]any{"embedding": []float64{0, 0}}},
		{ItemId: "near", Labels: map[string]any{"embedding": []float64{0.1, 0}}},
		{ItemId: "far", Labels: map[string]any{"embedding": []float64{10, 0}}},
	}).Expect(suite.T()).Status(http.StatusOK).End()
	limits := &queryLimits{Database: suite.VectorClient}
	suite.VectorClient = limits

	suite.Equal([]string{"near"}, suite.neighborIds("/api/item-to-item/neighbors/source?n=1"))
	suite.Equal([]string{"far"}, suite.neighborIds("/api/item-to-item/neighbors/source?n=1&offset=1"))
	suite.Equal([]string{"near", "far"}, suite.neighborIds("/api/item-to-item/neighbors/source?n=50"))
	suite.Equal([]string{"near", "far"}, suite.neighborIds("/api/item-to-item/neighbors/source?n=0"))
	// One extra result leaves room for the source itself.
	suite.Equal([]int{minNeighborSearch + 1, minNeighborSearch + 1, 51, 241}, limits.topK)
}

func (suite *ServerTestSuite) TestNeighborSearchRefillsPageUsingCurrentCategories() {
	suite.enableIncrementalItemToItem()
	suite.Config.Recommend.CacheSize = 240
	items := []Item{
		{ItemId: "source", Labels: map[string]any{"embedding": []float64{0, 0}}},
		{ItemId: "match", Labels: map[string]any{"embedding": []float64{50, 0}}},
	}
	for i := range 40 {
		items = append(items, Item{ItemId: fmt.Sprintf("closer-%d", i), Categories: []string{"series"},
			Labels: map[string]any{"embedding": []float64{float64(i + 1), 0}}})
	}
	apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).JSON(items).
		Expect(suite.T()).Status(http.StatusOK).End()

	// A new category may not have reached the vector index yet.
	suite.Require().NoError(suite.DataClient.ModifyItem(suite.T().Context(), "match", data.ItemPatch{Categories: []string{"movie"}}))
	suite.Equal([]string{"match"}, suite.neighborIds("/api/item-to-item/neighbors/source?category=movie&n=1"))
}

func (suite *ServerTestSuite) TestIncrementalItemToItemOnInsert() {
	suite.enableIncrementalItemToItem()
	ctx := suite.T().Context()
	items := []Item{
		{ItemId: "source", Labels: map[string]any{"embedding": []float64{0, 0}}},
		{ItemId: "near", Labels: map[string]any{"embedding": []float64{0.1, 0}}, Categories: []string{"movie"}},
		{ItemId: "far", Labels: map[string]any{"embedding": []float64{10, 0}}},
		{ItemId: "hidden", Labels: map[string]any{"embedding": []float64{0.02, 0}}, IsHidden: true},
		{ItemId: "plain", Labels: map[string]any{"tags": []string{"a"}}},
	}
	apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).JSON(items).
		Expect(suite.T()).Status(http.StatusOK).End()

	// neighbors are available immediately, without a master job
	suite.Equal([]string{"near", "far"}, suite.neighborIds("/api/item-to-item/neighbors/source"))
	suite.Equal([]string{"near"}, suite.neighborIds("/api/item-to-item/neighbors/source?category=movie"))
	// hidden items keep their own neighbors but are not neighbors of others
	suite.Equal([]string{"source", "near", "far"}, suite.neighborIds("/api/item-to-item/neighbors/hidden"))
	// only the embedding recommender is indexed
	count, err := suite.VectorClient.CountVectors(ctx, vectors.ItemToItemCollection("neighbors"))
	suite.NoError(err)
	suite.Equal(int64(4), count)
	_, err = suite.VectorClient.DescribeCollection(ctx, vectors.ItemToItemCollection("label_neighbors"))
	suite.Error(err)
	suite.Empty(suite.neighborIds("/api/item-to-item/label_neighbors/source"))
}

type visibilityWrites struct {
	cache.Database
	ids    []string
	failID string
}

func (c *visibilityWrites) UpdateScores(ctx context.Context, collections []string, subset *string, id string, patch cache.ScorePatch) error {
	c.ids = append(c.ids, id)
	if id == c.failID {
		return errors.New("injected cache failure")
	}
	return c.Database.UpdateScores(ctx, collections, subset, id, patch)
}

func (suite *ServerTestSuite) TestBulkRefreshContinuesAfterCacheFailure() {
	suite.enableIncrementalItemToItem()
	original := suite.CacheClient
	defer func() { suite.CacheClient = original }()
	writes := &visibilityWrites{Database: original, failID: "b"}
	suite.CacheClient = writes
	ids := []string{"a", "b", "c"}
	items := make([]Item, len(ids))
	for i, id := range ids {
		items[i] = Item{ItemId: id, Labels: map[string]any{"embedding": []float64{1, float64(i)}}}
	}
	response := apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).
		JSON(items).Expect(suite.T()).Status(http.StatusInternalServerError).End()
	body, err := io.ReadAll(response.Response.Body)
	suite.Require().NoError(err)
	suite.Contains(string(body), "injected cache failure")
	suite.Equal(ids, writes.ids)
	ctx := suite.T().Context()
	stored, err := suite.VectorClient.GetVectors(ctx, vectors.ItemToItemCollection("neighbors"), ids)
	suite.Require().NoError(err)
	suite.Len(stored, 3)
	for _, id := range ids {
		_, err := original.Get(ctx, cache.Key(cache.LastModifyItemTime, id)).Time()
		suite.NoError(err)
	}
}

func TestItemWritesReserveOnlyOverlappingIDs(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var writes itemWrites
		release, err := writes.acquire(t.Context(), "a", "b", "a")
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		waiter := make(chan error, 1)
		go func() {
			unlock, err := writes.acquire(ctx, "c", "b", "a")
			if err == nil {
				unlock()
			}
			waiter <- err
		}()
		synctest.Wait()
		require.Empty(t, waiter)
		disjoint, err := writes.acquire(t.Context(), "c")
		require.NoError(t, err)
		disjoint()
		cancel()
		require.ErrorIs(t, <-waiter, context.Canceled)
		release()
		require.Empty(t, writes.active)
	})
}

func (suite *ServerTestSuite) TestConcurrentItemPatchAfterBulkCommit() {
	suite.enableIncrementalItemToItem()
	suite.Config.VideoHub.LabelPatch = true
	original, originalVectors := suite.DataClient, suite.VectorClient
	defer func() { suite.DataClient, suite.VectorClient = original, originalVectors }()
	synctest.Test(suite.T(), func(t *testing.T) {
		store, err := vectors.Open("hnsw://"+t.TempDir(), "")
		require.NoError(t, err)
		require.NoError(t, store.Init())
		defer store.Close()
		suite.VectorClient = store
		committed, resume := make(chan struct{}), make(chan struct{})
		suite.DataClient = &projectionRecorder{Database: original, afterWrite: func() {
			close(committed)
			<-resume
		}}
		send := func(method, path, body string) <-chan *httptest.ResponseRecorder {
			done := make(chan *httptest.ResponseRecorder, 1)
			go func() {
				request := httptest.NewRequest(method, path, strings.NewReader(body))
				request.Header.Set("Content-Type", "application/json")
				request.Header.Set("X-API-Key", apiKey)
				recorder := httptest.NewRecorder()
				suite.handler.ServeHTTP(recorder, request)
				done <- recorder
			}()
			return done
		}
		bulk := send(http.MethodPost, "/api/items", `[{"ItemId":"a","Labels":{"embedding":[1,0]}},{"ItemId":"b"}]`)
		<-committed
		patch := send(http.MethodPatch, "/api/item/a/labels", `{"embedding":[0,1]}`)
		synctest.Wait()
		waiting := len(patch) == 0
		close(resume)
		for _, response := range []*httptest.ResponseRecorder{<-bulk, <-patch} {
			require.Equal(t, http.StatusOK, response.Code, response.Body.String())
		}
		require.True(t, waiting, "patch must wait for publication of the committed batch")
		stored, err := store.GetVectors(t.Context(), vectors.ItemToItemCollection("neighbors"), []string{"a"})
		require.NoError(t, err)
		require.Len(t, stored, 1)
		require.Equal(t, []float32{0, 1}, stored[0].Values)
	})
}

func (suite *ServerTestSuite) TestBulkItemVisibilityFollowsPersistence() {
	suite.enableIncrementalItemToItem()
	suite.Config.VideoHub.EmbeddingDimensions = 2
	originalDB, originalCache := suite.DataClient, suite.CacheClient
	defer func() { suite.DataClient, suite.CacheClient = originalDB, originalCache }()
	visibility := &visibilityWrites{Database: originalCache}
	suite.CacheClient = visibility
	valid := Item{ItemId: "existing", IsHidden: true, Labels: map[string]any{"embedding": []float64{1, 0}}}
	bad := Item{ItemId: "bad", Labels: map[string]any{"embedding": []float64{1}}}
	post := func(items []Item, status int) {
		apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).
			JSON(items).Expect(suite.T()).Status(status).End()
	}
	post([]Item{valid, bad}, http.StatusBadRequest)
	suite.Empty(visibility.ids)
	suite.DataClient = data.NoDatabase{}
	post([]Item{valid}, http.StatusInternalServerError)
	suite.Empty(visibility.ids)
	suite.DataClient = &projectionRecorder{Database: originalDB, afterWrite: func() {
		suite.Empty(visibility.ids, "cache visibility changed before the data write returned")
	}}
	post([]Item{valid}, http.StatusOK)
	suite.Equal([]string{"existing"}, visibility.ids)
}

func (suite *ServerTestSuite) TestIncrementalItemToItemDisabled() {
	suite.Config.Recommend.ItemToItem = []config.ItemToItemConfig{{Name: "neighbors", Type: "embedding", Column: "item.Labels.embedding"}}
	apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).JSON([]Item{
		{ItemId: "source", Labels: map[string]any{"embedding": []float64{0, 0}}},
		{ItemId: "near", Labels: map[string]any{"embedding": []float64{0.1, 0}}},
	}).Expect(suite.T()).Status(http.StatusOK).End()
	_, err := suite.VectorClient.DescribeCollection(suite.T().Context(), vectors.ItemToItemCollection("neighbors"))
	suite.Error(err, "upstream behaviour: nothing is indexed outside the master job")
}

func (suite *ServerTestSuite) TestItemToItemFallbackFromStoredEmbedding() {
	suite.enableIncrementalItemToItem()
	ctx := suite.T().Context()
	now := time.Now()
	collection := vectors.ItemToItemCollection("neighbors")
	suite.NoError(suite.VectorClient.AddCollection(ctx, collection, 2, vectors.Euclidean, vectors.VectorConfig{}))
	suite.NoError(suite.VectorClient.AddVectors(ctx, collection, []vectors.Vector{
		{Id: "near", Values: []float32{0.1, 0}, Timestamp: now},
		{Id: "far", Values: []float32{10, 0}, Timestamp: now},
	}))
	// the new item exists only in the data store, e.g. inserted while the flag was off
	suite.NoError(suite.DataClient.BatchInsertItems(ctx, []data.Item{
		{ItemId: "new", Labels: map[string]any{"embedding": []float32{0, 0}}, Timestamp: now},
		{ItemId: "near", Labels: map[string]any{"embedding": []float32{0.1, 0}}, Timestamp: now},
		{ItemId: "far", Labels: map[string]any{"embedding": []float32{10, 0}}, Timestamp: now},
	}))
	suite.Equal([]string{"near", "far"}, suite.neighborIds("/api/item-to-item/neighbors/new"))
	suite.Equal([]string{"near", "far"}, suite.neighborIds("/api/item/new/neighbors"))
	suite.Equal([]string{"far"}, suite.neighborIds("/api/item-to-item/neighbors/new?n=1&offset=1"))

	suite.Config.VideoHub.IncrementalItemToItem = false
	suite.Empty(suite.neighborIds("/api/item-to-item/neighbors/new"))
}

func (suite *ServerTestSuite) TestSessionRecommendUsesMissingEmbeddings() {
	suite.enableIncrementalItemToItem()
	ctx := suite.T().Context()
	suite.Config.Recommend.ContextSize = 1
	suite.Config.Recommend.DataSource.PositiveFeedbackTypes = []expression.FeedbackTypeExpression{{FeedbackType: "like"}}
	collection := vectors.ItemToItemCollection("neighbors")
	suite.Require().NoError(suite.VectorClient.AddCollection(ctx, collection, 2, vectors.Euclidean, vectors.VectorConfig{}))
	suite.Require().NoError(suite.VectorClient.AddVectors(ctx, collection, []vectors.Vector{
		{Id: "movie", Values: []float32{1, 0}},
		{Id: "hidden", Values: []float32{0, 0}},
	}))
	suite.Require().NoError(suite.DataClient.BatchInsertItems(ctx, []data.Item{
		{ItemId: "new", Labels: map[string]any{"embedding": []float32{0, 0}}},
		{ItemId: "movie", Categories: []string{"film"}},
		{ItemId: "hidden", Categories: []string{"film"}, IsHidden: true},
	}))
	feedback := []data.Feedback{{FeedbackKey: data.FeedbackKey{FeedbackType: "like", ItemId: "new"}}}
	session := func(want []cache.Score) {
		apitest.New().Handler(suite.handler).Post("/api/session/recommend/film").Header("X-API-Key", apiKey).
			JSON(feedback).Expect(suite.T()).Status(http.StatusOK).Body(suite.marshal(want)).End()
	}
	session([]cache.Score{{Id: "movie", Score: 0.5}})
	suite.Config.VideoHub.IncrementalItemToItem = false
	session(nil)
}

func (suite *ServerTestSuite) TestPatchMissingAndFailedTimestampCache() {
	ctx := suite.T().Context()
	suite.Require().NoError(suite.DataClient.BatchInsertItems(ctx, []data.Item{{ItemId: "exists"}}))
	suite.Require().NoError(suite.DataClient.BatchInsertUsers(ctx, []data.User{{UserId: "exists"}}))
	original := suite.CacheClient
	suite.CacheClient = cache.NoDatabase{}
	defer func() { suite.CacheClient = original }()
	for _, entity := range []string{"item", "user"} {
		apitest.New().Handler(suite.handler).Patch("/api/"+entity+"/missing").Header("X-API-Key", apiKey).
			JSON(map[string]any{"Comment": "absent", "IsHidden": true}).
			Expect(suite.T()).Status(http.StatusNotFound).End()
		apitest.New().Handler(suite.handler).Patch("/api/"+entity+"/exists").Header("X-API-Key", apiKey).
			JSON(map[string]any{"Comment": "saved"}).
			Expect(suite.T()).Status(http.StatusOK).Body(`{"RowAffected": 1}`).End()
	}
	item, err := suite.DataClient.GetItem(ctx, "exists")
	suite.Require().NoError(err)
	suite.Equal("saved", item.Comment)
	user, err := suite.DataClient.GetUser(ctx, "exists")
	suite.Require().NoError(err)
	suite.Equal("saved", user.Comment)
}

func (suite *ServerTestSuite) TestModifyItemReindexes() {
	suite.enableIncrementalItemToItem()
	ctx := suite.T().Context()
	apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).JSON([]Item{
		{ItemId: "source", Labels: map[string]any{"embedding": []float64{0, 0}}},
		{ItemId: "near", Labels: map[string]any{"title": "no embedding yet"}},
	}).Expect(suite.T()).Status(http.StatusOK).End()
	suite.Empty(suite.neighborIds("/api/item-to-item/neighbors/source"))

	// a label patch that adds the embedding indexes the item
	apitest.New().Handler(suite.handler).Patch("/api/item/near").Header("X-API-Key", apiKey).
		JSON(data.ItemPatch{Labels: map[string]any{"embedding": []float64{0.1, 0}}}).
		Expect(suite.T()).Status(http.StatusOK).End()
	suite.Equal([]string{"near"}, suite.neighborIds("/api/item-to-item/neighbors/source"))

	// hiding the item removes it from other items' neighbors
	apitest.New().Handler(suite.handler).Patch("/api/item/near").Header("X-API-Key", apiKey).
		JSON(data.ItemPatch{IsHidden: lo.ToPtr(true)}).
		Expect(suite.T()).Status(http.StatusOK).End()
	stored, err := suite.VectorClient.GetVectors(ctx, vectors.ItemToItemCollection("neighbors"), []string{"near"})
	suite.NoError(err)
	suite.Require().Len(stored, 1)
	suite.True(stored[0].IsHidden)
	suite.Empty(suite.neighborIds("/api/item-to-item/neighbors/source"))
}

func (suite *ServerTestSuite) TestCategoryChangesKeepEmbeddingAndVisibility() {
	suite.enableIncrementalItemToItem()
	ctx := suite.T().Context()
	apitest.New().Handler(suite.handler).Post("/api/item").Header("X-API-Key", apiKey).
		JSON(Item{ItemId: "a", IsHidden: true, Labels: map[string]any{"embedding": []float64{0, 1}, "title": "keep"}}).
		Expect(suite.T()).Status(http.StatusOK).End()
	check := func(categories ...string) {
		item, err := suite.DataClient.GetItem(ctx, "a")
		suite.Require().NoError(err)
		suite.True(item.IsHidden)
		suite.Equal("keep", item.Labels.(map[string]any)["title"])
		suite.ElementsMatch(categories, item.Categories)
		stored, err := suite.VectorClient.GetVectors(ctx, vectors.ItemToItemCollection("neighbors"), []string{"a"})
		suite.Require().NoError(err)
		suite.Require().Len(stored, 1)
		suite.True(stored[0].IsHidden)
		suite.Equal([]float32{0, 1}, stored[0].Values)
		suite.ElementsMatch(categories, stored[0].Categories)
	}
	for range 2 {
		apitest.New().Handler(suite.handler).Put("/api/item/a/category/movie").Header("X-API-Key", apiKey).
			Expect(suite.T()).Status(http.StatusOK).End()
		check("movie")
	}
	apitest.New().Handler(suite.handler).Delete("/api/item/a/category/movie").Header("X-API-Key", apiKey).
		Expect(suite.T()).Status(http.StatusOK).End()
	check()
	apitest.New().Handler(suite.handler).Put("/api/item/missing/category/movie").Header("X-API-Key", apiKey).
		Expect(suite.T()).Status(http.StatusNotFound).End()
}

func (suite *ServerTestSuite) TestPatchItemLabels() {
	ctx := suite.T().Context()
	suite.enableIncrementalItemToItem()
	suite.NoError(suite.DataClient.BatchInsertItems(ctx, []data.Item{
		{ItemId: "a", Labels: map[string]any{"title": "old", "embedding": []float64{0, 0}, "keep": "yes"}, Timestamp: time.Now()},
		{ItemId: "legacy", Labels: []string{"tag"}, Timestamp: time.Now()},
	}))

	// disabled by default
	apitest.New().Handler(suite.handler).Patch("/api/item/a/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"title": "new"}).
		Expect(suite.T()).Status(http.StatusNotFound).End()
	suite.Config.VideoHub.LabelPatch = true

	// merge: replace embedding, delete title, add a key, keep the rest
	apitest.New().Handler(suite.handler).Patch("/api/item/a/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"embedding": []float64{1, 0}, "title": nil, "added": "x"}).
		Expect(suite.T()).Status(http.StatusOK).End()
	item, err := suite.DataClient.GetItem(ctx, "a")
	suite.NoError(err)
	labels, ok := item.Labels.(map[string]any)
	suite.Require().True(ok)
	suite.Equal("yes", labels["keep"])
	suite.Equal("x", labels["added"])
	suite.NotContains(labels, "title")
	suite.Equal([]any{1.0, 0.0}, labels["embedding"])
	// the incremental index follows the patch
	stored, err := suite.VectorClient.GetVectors(ctx, vectors.ItemToItemCollection("neighbors"), []string{"a"})
	suite.NoError(err)
	suite.Require().Len(stored, 1)
	suite.Equal([]float32{1, 0}, stored[0].Values)
	// Repeating the same logical patch still heals derived index loss. The
	// split-count SQL implementation suppresses the identical persistent row
	// update independently of this cache/index refresh.
	suite.NoError(suite.VectorClient.DeleteVectors(ctx, vectors.ItemToItemCollection("neighbors"), time.Now().Add(time.Minute)))
	count, err := suite.VectorClient.CountVectors(ctx, vectors.ItemToItemCollection("neighbors"))
	suite.NoError(err)
	suite.Zero(count)
	suite.Require().NoError(suite.CacheClient.Set(ctx, cache.Time(cache.Key(cache.LastModifyItemTime, "a"), time.Now().Add(-time.Hour))))
	apitest.New().Handler(suite.handler).Patch("/api/item/a/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"embedding": []float64{1, 0}}).
		Expect(suite.T()).Status(http.StatusOK).End()
	stored, err = suite.VectorClient.GetVectors(ctx, vectors.ItemToItemCollection("neighbors"), []string{"a"})
	suite.NoError(err)
	suite.Require().Len(stored, 1)
	suite.Equal([]float32{1, 0}, stored[0].Values)
	// the modify timestamp is refreshed
	modified, err := suite.CacheClient.Get(ctx, cache.Key(cache.LastModifyItemTime, "a")).Time()
	suite.NoError(err)
	suite.WithinDuration(time.Now(), modified, time.Minute)

	// rejected inputs
	apitest.New().Handler(suite.handler).Patch("/api/item/a/labels").Header("X-API-Key", apiKey).
		Body(`["not", "an", "object"]`).Header("Content-Type", "application/json").
		Expect(suite.T()).Status(http.StatusBadRequest).End()
	apitest.New().Handler(suite.handler).Patch("/api/item/a/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{}).
		Expect(suite.T()).Status(http.StatusBadRequest).End()
	apitest.New().Handler(suite.handler).Patch("/api/item/missing/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"title": "new"}).
		Expect(suite.T()).Status(http.StatusNotFound).End()
	apitest.New().Handler(suite.handler).Patch("/api/item/legacy/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"title": "new"}).
		Expect(suite.T()).Status(http.StatusBadRequest).End()
}

func (suite *ServerTestSuite) TestEmbeddingDimensionsValidation() {
	suite.enableIncrementalItemToItem()
	suite.Config.VideoHub.LabelPatch = true
	suite.Config.VideoHub.EmbeddingDimensions = 2

	apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).JSON([]Item{
		{ItemId: "ok", Labels: map[string]any{"embedding": []float64{0, 0}}},
		{ItemId: "no_embedding", Labels: map[string]any{"title": "x"}},
	}).Expect(suite.T()).Status(http.StatusOK).End()
	apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).JSON([]Item{
		{ItemId: "bad", Labels: map[string]any{"embedding": []float64{0, 0, 0}}},
	}).Expect(suite.T()).Status(http.StatusBadRequest).End()
	_, err := suite.DataClient.GetItem(suite.T().Context(), "bad")
	suite.ErrorIs(err, storage.ErrNotFound, "rejected items must not reach the data store")
	apitest.New().Handler(suite.handler).Post("/api/item").Header("X-API-Key", apiKey).
		JSON(Item{ItemId: "overflow", Labels: map[string]any{"embedding": []float64{1, 1e6}}}).
		Expect(suite.T()).Status(http.StatusBadRequest).End()
	_, err = suite.DataClient.GetItem(suite.T().Context(), "overflow")
	suite.ErrorIs(err, storage.ErrNotFound, "an embedding outside the FP16 range must not reach the data store")

	apitest.New().Handler(suite.handler).Post("/api/item").Header("X-API-Key", apiKey).
		JSON(Item{ItemId: "bad", Labels: map[string]any{"embedding": []float64{1}}}).
		Expect(suite.T()).Status(http.StatusBadRequest).End()
	apitest.New().Handler(suite.handler).Patch("/api/item/ok").Header("X-API-Key", apiKey).
		JSON(data.ItemPatch{Labels: map[string]any{"embedding": []float64{1, 2, 3}}}).
		Expect(suite.T()).Status(http.StatusBadRequest).End()
	apitest.New().Handler(suite.handler).Patch("/api/item/ok/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"embedding": []float64{1, 2, 3}}).
		Expect(suite.T()).Status(http.StatusBadRequest).End()
	apitest.New().Handler(suite.handler).Patch("/api/item/ok/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"embedding": []float64{1, 2}}).
		Expect(suite.T()).Status(http.StatusOK).End()
}

func (suite *ServerTestSuite) TestQueryLimitFilter() {
	suite.NoError(suite.DataClient.BatchInsertItems(suite.T().Context(), []data.Item{
		{ItemId: "a", Timestamp: time.Now()}, {ItemId: "b", Timestamp: time.Now()},
		{ItemId: "c", Timestamp: time.Now()}, {ItemId: "d", Timestamp: time.Now()},
	}))
	listItems := func(n string) int {
		request := httptest.NewRequest(http.MethodGet, "/api/items?n="+n, nil)
		request.Header.Set("X-API-Key", apiKey)
		recorder := httptest.NewRecorder()
		suite.handler.ServeHTTP(recorder, request)
		suite.Require().Equal(http.StatusOK, recorder.Code, recorder.Body.String())
		var iterator ItemIterator
		suite.Require().NoError(json.Unmarshal(recorder.Body.Bytes(), &iterator))
		return len(iterator.Items)
	}
	suite.Equal(4, listItems("10"))
	suite.Config.VideoHub.MaxQueryN = 2
	suite.Equal(2, listItems("10"))
	suite.Equal(1, listItems("1"))
	suite.Config.VideoHub.MaxQueryN = 0
	suite.Equal(4, listItems("10"))
}
