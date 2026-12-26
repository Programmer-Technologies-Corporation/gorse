package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"time"

	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/steinfletcher/apitest"
)

type projectionRecorder struct {
	data.Database
	projection bool
	afterWrite func()
	reads      int
}

func (d *projectionRecorder) GetItem(ctx context.Context, id string) (data.Item, error) {
	d.reads++
	return d.Database.GetItem(ctx, id)
}

func (d *projectionRecorder) BatchGetItems(ctx context.Context, ids []string, opts data.GetOptions) ([]data.Item, error) {
	d.reads++
	return d.Database.BatchGetItems(ctx, ids, opts)
}

func (d *projectionRecorder) BatchInsertItems(ctx context.Context, items []data.Item) error {
	d.projection = data.IsTwitchLiveProjection(ctx)
	err := d.Database.BatchInsertItems(ctx, items)
	if err == nil && d.afterWrite != nil {
		d.afterWrite()
	}
	return err
}

func (d *projectionRecorder) PatchItemLabelsAtomic(ctx context.Context, id string, patch map[string]any, validate func(data.Item) error) (data.Item, bool, error) {
	patcher, ok := d.Database.(data.AtomicItemLabelPatcher)
	if !ok {
		return data.Item{}, false, nil
	}
	item, handled, err := patcher.PatchItemLabelsAtomic(ctx, id, patch, validate)
	if err == nil && handled && d.afterWrite != nil {
		d.afterWrite()
	}
	return item, handled, err
}

func (suite *ServerTestSuite) TestTwitchProjectionIntentDoesNotChangeOrdinaryUpserts() {
	original := suite.DataClient
	recorder := &projectionRecorder{Database: original}
	suite.DataClient = recorder
	defer func() { suite.DataClient = original }()
	items := []Item{{ItemId: "live", Comment: "stream"}}
	apitest.New().Handler(suite.handler).Post("/api/items").Query("twitch_live_projection", "true").
		Header("X-API-Key", apiKey).JSON(items).Expect(suite.T()).Status(http.StatusOK).End()
	suite.True(recorder.projection)
	suite.Equal(1, recorder.reads, "only the committed projection needs to be reloaded")
	apitest.New().Handler(suite.handler).Post("/api/items").
		Header("X-API-Key", apiKey).JSON(items).Expect(suite.T()).Status(http.StatusOK).End()
	suite.False(recorder.projection)
	suite.Equal(1, recorder.reads, "ordinary upserts do not need to reload any labels")
	apitest.New().Handler(suite.handler).Post("/api/items").Query("twitch_live_projection", "true").
		Header("X-API-Key", apiKey).JSON(append(items, Item{ItemId: "other"})).Expect(suite.T()).Status(http.StatusBadRequest).End()
}

func (suite *ServerTestSuite) TestMySQLTwitchProjectionKeepsPatchedVectorInIndex() {
	uri := os.Getenv("TWITCH_COUNT_MYSQL_URI")
	if uri == "" {
		suite.T().Skip("TWITCH_COUNT_MYSQL_URI is not set")
	}
	original := suite.DataClient
	db, err := data.Open(uri, fmt.Sprintf("api_%d_", time.Now().UnixNano()),
		storage.WithIsolationLevel("READ-COMMITTED"), storage.WithSeparateTwitchViewCounts(true))
	suite.Require().NoError(err)
	suite.Require().NoError(db.Init())
	suite.DataClient = db
	defer func() { suite.DataClient = original; suite.NoError(db.Purge()); suite.NoError(db.Close()) }()
	suite.enableIncrementalItemToItem()
	suite.Config.VideoHub.LabelPatch = true
	item := Item{ItemId: "live", Timestamp: "2026-10-04T12:00:00Z", Labels: map[string]any{
		"platform": "twitch", "externalKind": "Live", "viewCount": 1000,
		"embedding": []float64{0, 0},
	}}
	project := func() {
		apitest.New().Handler(suite.handler).Post("/api/items").Query("twitch_live_projection", "true").
			Header("X-API-Key", apiKey).JSON([]Item{item}).Expect(suite.T()).Status(http.StatusOK).End()
	}
	project()
	apitest.New().Handler(suite.handler).Patch("/api/item/live/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"embedding": []float64{1, 0}, "extra": "retained"}).Expect(suite.T()).Status(http.StatusOK).End()
	item.Labels.(map[string]any)["viewCount"] = 1001
	project() // incoming vector is still old; the committed patched vector must win
	stored, err := db.GetItem(suite.T().Context(), "live")
	suite.Require().NoError(err)
	suite.Equal(float64(1001), stored.Labels.(map[string]any)["viewCount"])
	suite.Equal("retained", stored.Labels.(map[string]any)["extra"])
	indexed, err := suite.VectorClient.GetVectors(suite.T().Context(), vectors.ItemToItemCollection("neighbors"), []string{"live"})
	suite.Require().NoError(err)
	suite.Require().Len(indexed, 1)
	suite.Equal([]float32{1, 0}, indexed[0].Values)

	suite.Require().NoError(db.BatchInsertItems(suite.T().Context(), []data.Item{{ItemId: "legacy", Labels: []any{"tag"}}}))
	apitest.New().Handler(suite.handler).Patch("/api/item/legacy/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"extra": "value"}).Expect(suite.T()).Status(http.StatusBadRequest).End()

	// An atomic label patch also completes its post-commit refresh after the
	// caller cancels, without restoring an old viewer count.
	patchCtx, cancelPatch := context.WithCancel(context.Background())
	defer cancelPatch()
	recorder := &projectionRecorder{Database: db, afterWrite: cancelPatch}
	suite.DataClient = recorder
	request := httptest.NewRequest(http.MethodPatch, "/api/item/live/labels", strings.NewReader(`{"embedding":[0,1]}`)).WithContext(patchCtx)
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("X-API-Key", apiKey)
	response := httptest.NewRecorder()
	suite.handler.ServeHTTP(response, request)
	suite.Require().ErrorIs(patchCtx.Err(), context.Canceled)
	suite.Zero(recorder.reads, "atomic patches must not validate an unlocked snapshot")
	stored, err = db.GetItem(suite.T().Context(), "live")
	suite.Require().NoError(err)
	suite.Equal(float64(1001), stored.Labels.(map[string]any)["viewCount"])
	suite.Equal(http.StatusOK, response.Code, response.Body.String())
	indexed, err = suite.VectorClient.GetVectors(suite.T().Context(), vectors.ItemToItemCollection("neighbors"), []string{"live"})
	suite.Require().NoError(err)
	suite.Require().Len(indexed, 1)
	suite.Equal([]float32{0, 1}, indexed[0].Values)
}

func (suite *ServerTestSuite) TestMySQLYouTubeCountProjectionKeepsRecommendationsAndHealsIndex() {
	uri := os.Getenv("TWITCH_COUNT_MYSQL_URI")
	if uri == "" {
		suite.T().Skip("TWITCH_COUNT_MYSQL_URI is not set")
	}
	original := suite.DataClient
	db, err := data.Open(uri, fmt.Sprintf("api_yt_%d_", time.Now().UnixNano()),
		storage.WithIsolationLevel("READ-COMMITTED"), storage.WithSeparateTwitchViewCounts(true))
	suite.Require().NoError(err)
	suite.Require().NoError(db.Init())
	suite.DataClient = db
	defer func() { suite.DataClient = original; suite.NoError(db.Purge()); suite.NoError(db.Close()) }()
	suite.enableIncrementalItemToItem()
	suite.Config.VideoHub.LabelPatch = true
	items := []Item{
		{ItemId: "source", Timestamp: "2026-10-04T12:00:00Z", Labels: map[string]any{"platform": "youtube", "externalKind": "Video", "viewCount": 1000, "embedding": []float64{0, 0}}},
		{ItemId: "near", Timestamp: "2026-10-04T12:00:00Z", Labels: map[string]any{"platform": "youtube", "externalKind": "Video", "viewCount": 1000, "embedding": []float64{.1, 0}}},
	}
	project := func() {
		apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).JSON(items).Expect(suite.T()).Status(http.StatusOK).End()
	}
	project()
	suite.Equal([]string{"near"}, suite.neighborIds("/api/item/source/neighbors"))
	items[0].Labels.(map[string]any)["viewCount"] = 2000
	project()
	stored, err := db.GetItem(suite.T().Context(), "source")
	suite.Require().NoError(err)
	suite.Equal(float64(2000), stored.Labels.(map[string]any)["viewCount"])
	suite.Equal([]string{"near"}, suite.neighborIds("/api/item/source/neighbors"))
	// A persistent no-op still repairs derived vectors after their loss.
	collection := vectors.ItemToItemCollection("neighbors")
	suite.Require().NoError(suite.VectorClient.DeleteVectors(suite.T().Context(), collection, time.Now().Add(time.Minute)))
	count, err := suite.VectorClient.CountVectors(suite.T().Context(), collection)
	suite.Require().NoError(err)
	suite.Require().Zero(count)
	project()
	restored, err := suite.VectorClient.GetVectors(suite.T().Context(), collection, []string{"source", "near"})
	suite.Require().NoError(err)
	suite.Require().Len(restored, 2)
	suite.Equal("source", restored[0].Id)
	suite.Equal([]float32{0, 0}, restored[0].Values)
	suite.Equal("near", restored[1].Id)
	suite.InDeltaSlice([]float32{.1, 0}, restored[1].Values, .0001)
	suite.Equal([]string{"near"}, suite.neighborIds("/api/item/source/neighbors"))
	apitest.New().Handler(suite.handler).Patch("/api/item/source/labels").Header("X-API-Key", apiKey).
		JSON(map[string]any{"embedding": []float64{1, 0}}).Expect(suite.T()).Status(http.StatusOK).End()
	stored, err = db.GetItem(suite.T().Context(), "source")
	suite.Require().NoError(err)
	suite.Equal(float64(2000), stored.Labels.(map[string]any)["viewCount"])
	indexed, err := suite.VectorClient.GetVectors(suite.T().Context(), vectors.ItemToItemCollection("neighbors"), []string{"source"})
	suite.Require().NoError(err)
	suite.Require().Len(indexed, 1)
	suite.Equal([]float32{1, 0}, indexed[0].Values)
}

func (suite *ServerTestSuite) TestTwitchProjectionRefreshSurvivesRequestCancellation() {
	suite.checkPostCommitRefresh("/api/items?twitch_live_projection=true")
}

func (suite *ServerTestSuite) TestOrdinaryRefreshSurvivesRequestCancellation() {
	suite.checkPostCommitRefresh("/api/items")
}

func (suite *ServerTestSuite) checkPostCommitRefresh(path string) {
	suite.enableIncrementalItemToItem()
	original := suite.DataClient
	apitest.New().Handler(suite.handler).Post("/api/items").Header("X-API-Key", apiKey).
		JSON([]Item{{ItemId: "canceled", Timestamp: "2026-10-04T12:00:00Z", Categories: []string{"old"}, Labels: map[string]any{"embedding": []float64{0, 1}}}}).
		Expect(suite.T()).Status(http.StatusOK).End()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	suite.DataClient = &projectionRecorder{Database: original, afterWrite: cancel}
	defer func() { suite.DataClient = original }()
	item := Item{ItemId: "canceled", Timestamp: "2026-10-04T12:00:00Z", IsHidden: true,
		Categories: []string{"restricted"}, Labels: map[string]any{"embedding": []float64{1, 0}}}
	body, err := json.Marshal([]Item{item})
	suite.Require().NoError(err)
	request := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(body)).WithContext(ctx)
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("X-API-Key", apiKey)
	recorder := httptest.NewRecorder()
	suite.handler.ServeHTTP(recorder, request)
	suite.Require().ErrorIs(ctx.Err(), context.Canceled)
	suite.Equal(http.StatusOK, recorder.Code, recorder.Body.String())
	indexed, err := suite.VectorClient.GetVectors(context.Background(), vectors.ItemToItemCollection("neighbors"), []string{"canceled"})
	suite.Require().NoError(err)
	suite.Require().Len(indexed, 1)
	suite.True(indexed[0].IsHidden)
	suite.Equal([]string{"restricted"}, indexed[0].Categories)
	suite.Equal([]float32{1, 0}, indexed[0].Values)
}
