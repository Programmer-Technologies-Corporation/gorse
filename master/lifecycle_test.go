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

package master

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/emicklei/go-restful/v3"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/monitor"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/storage/meta"
	"github.com/stretchr/testify/require"
)

func TestMasterShutdownDuringStartup(t *testing.T) {
	log.SetTestLogger(t)
	dir := t.TempDir()
	cfg := config.GetDefaultConfig()
	cfg.Master.Host, cfg.Master.HttpHost = "127.0.0.1", "127.0.0.1"
	cfg.Master.Port, cfg.Master.HttpPort = 0, 0
	cfg.Database.DataStore = "sqlite://" + filepath.Join(dir, "data.db")
	cfg.Database.CacheStore = "sqlite://" + filepath.Join(dir, "cache.db")
	cfg.Database.VectorStore = "hnsw://" + filepath.Join(dir, "vectors")
	cfg.Blob.URI = filepath.Join(dir, "blob")
	m := NewMaster(cfg, dir, false, "")
	go m.Serve()
	require.Eventually(t, m.started.Load, time.Second, time.Millisecond)
	returned := make(chan struct{})
	go func() {
		m.Shutdown()
		m.Shutdown()
		close(returned)
	}()
	select {
	case <-returned:
		require.ErrorIs(t, m.backgroundContext.Err(), context.Canceled)
	case <-time.After(10 * time.Second):
		t.Fatal("shutdown did not join startup and both listeners")
	}
}

func TestConfigChangesDuringStartup(t *testing.T) {
	log.SetTestLogger(t)
	m := newMockMasterRPC(t)
	defer m.metaStore.Close()
	m.configPath = filepath.Join(t.TempDir(), "config.toml")
	m.scheduled = make(chan struct{}, 1)
	write := func(value string) {
		t.Helper()
		require.NoError(t, os.WriteFile(m.configPath, []byte(value), 0600))
	}
	write("[server]\ndefault_n = 10\n")
	initial, err := os.Stat(m.configPath)
	require.NoError(t, err)
	m.Config, err = config.LoadConfig(m.configPath)
	require.NoError(t, err)
	m.WebService = new(restful.WebService)
	m.handler = m.newHandler()
	m.active.Store(&m.Master)
	// No file event will arrive for the change that precedes registration.
	write("[server]\ndefault_n = 321\n[recommend.ranker]\nfit_period = \"17m\"\n")
	ctx, cancel := context.WithCancel(t.Context())
	var wg sync.WaitGroup
	wg.Go(func() { m.watchConfigFile(ctx, initial) })
	select {
	case <-m.scheduled:
	case <-time.After(5 * time.Second):
		t.Error("startup edit did not schedule a refresh")
	}
	cancel()
	wg.Wait()
	active := m.current()
	require.Equal(t, 321, active.Config.Server.DefaultN)
	require.Equal(t, 17*time.Minute, active.taskPeriod())

	// Do not publish a partial configuration, even if the server setting
	// would be valid on its own. Keep secrets out of the diagnostic.
	for _, section := range []string{
		"[database.mysql]\nmax_idle_conns = 42",
		"[blob.s3]\nsecret_access_key = 'test-credential'\n[blob]\nuri = 'other'",
		"[master]\nmeta_timeout = '92s'",
		"[master]\nssl_mode = true",
		"[oidc]\nenable = true",
		"[tracing]\nenable_tracing = true",
		"[openai]\nembedding_rpm = 999",
	} {
		write("[server]\ndefault_n = 4\n" + section + "\n")
		err = m.reloadConfigFromFile()
		require.ErrorContains(t, err, "master restart")
		require.NotContains(t, err.Error(), "test-credential")
		require.Same(t, active, m.current())
		require.Empty(t, m.scheduled)
	}
	working, stop := context.WithCancel(t.Context())
	defer stop()
	m.cancel = stop
	write("[server]\ndefault_n = 8\n")
	require.NoError(t, m.reloadConfigFromFile())
	require.NoError(t, working.Err(), "a settings-only edit lets the existing cycle finish")
	require.Len(t, m.scheduled, 1)
	<-m.scheduled
	write("[[recommend.item-to-item]]\nname = 'similar'\ntype = 'embedding'\ncolumn = 'item.Labels.embedding'\n")
	require.NoError(t, m.reloadConfigFromFile())
	require.ErrorIs(t, working.Err(), context.Canceled)
	require.Len(t, m.scheduled, 1)
	<-m.scheduled
	active = m.current()
	require.NoError(t, os.Remove(m.configPath))
	require.Error(t, m.reloadConfigFromFile())
	require.Same(t, active, m.current(), "a missing file must not publish defaults")
	require.Empty(t, m.scheduled)
}

func TestStoredOverrideIsValidatedBeforePublication(t *testing.T) {
	m := newMockMasterRPC(t)
	defer m.metaStore.Close()
	cfg := config.GetDefaultConfig()
	for _, raw := range []string{
		`{"Ranker":{"Recommenders":["invalid"]},"CacheSize":"wrong-type"}`,
		`{"Ranker":{"Recommenders":["invalid"]}}`,
	} {
		require.NoError(t, m.metaStore.Put(meta.RECOMMEND_CONFIG, raw))
		require.Error(t, m.applyRecommendOverride(cfg))
		require.Equal(t, config.GetDefaultConfig(), cfg)
	}
	override := cfg.Recommend
	override.CacheSize = 211
	raw, err := json.Marshal(override)
	require.NoError(t, err)
	require.NoError(t, m.metaStore.Put(meta.RECOMMEND_CONFIG, string(raw)))
	require.NoError(t, m.applyRecommendOverride(cfg))
	require.Equal(t, 211, cfg.Recommend.CacheSize)
}

func TestInitialEmbeddingIndexFailureAllowsOtherSources(t *testing.T) {
	log.SetTestLogger(t)
	m := newMockMasterRPC(t)
	defer m.metaStore.Close()
	defer m.backgroundWaitGroup.Wait()
	m.tracer = monitor.NewTracer(t.Name())
	m.Config.VideoHub.IncrementalItemToItem = true
	rec := config.ItemToItemConfig{Name: "neighbors", Type: "embedding", Column: "item.Labels.embedding"}
	m.Config.Recommend.ItemToItem = []config.ItemToItemConfig{rec}
	m.Config.Recommend.Ranker.Recommenders = []string{rec.FullName(), "latest"}
	m.Config.Recommend.NonPersonalized = []config.NonPersonalizedConfig{{Name: "broken", Score: "invalid("}}
	require.True(t, m.buildingRankerIndex())
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	require.Error(t, m.runLoadDatasetTask(ctx))
	require.True(t, m.buildingRankerIndex(), "a canceled cycle has a replacement scheduled")
	require.Error(t, m.runLoadDatasetTask(t.Context()))
	require.False(t, m.buildingRankerIndex(), "the worker must still be able to use latest")
}

func TestInitialEmbeddingIndexReadiness(t *testing.T) {
	m := newMockMasterRPC(t)
	defer m.metaStore.Close()
	m.Config.VideoHub.IncrementalItemToItem = true
	rec := config.ItemToItemConfig{Name: "neighbors", Type: "embedding", Column: "item.Labels.embedding"}
	m.Config.Recommend.ItemToItem = []config.ItemToItemConfig{rec}
	pending := func() bool {
		msg, err := m.GetMeta(t.Context(), &protocol.NodeInfo{Uuid: "a", NodeType: protocol.NodeType_Worker})
		require.NoError(t, err)
		return msg.ItemIndexBuilding
	}
	require.False(t, pending(), "latest-only ranking does not require the index")
	m.Config.Recommend.Ranker.Recommenders = []string{rec.FullName()}
	require.True(t, pending())
	m.WebService = new(restful.WebService)
	m.handler = m.newHandler()
	m.active.Store(&m.Master)
	next := *m.Config
	next.Server.DefaultN++
	m.configMu.Lock()
	m.publishConfig(&next)
	m.configMu.Unlock()
	require.True(t, pending(), "the initial scan is still running")
	m.finishInitialItemRefresh()
	require.False(t, pending(), "an unrelated edit during the first scan must not require a second scan")
	previous := m.current()
	changed := next
	rec.Column = "item.Labels.replacement"
	changed.Recommend.ItemToItem = []config.ItemToItemConfig{rec}
	m.configMu.Lock()
	m.publishConfig(&changed)
	m.configMu.Unlock()
	require.True(t, pending(), "an embedding source change requires another build")
	previous.finishInitialItemRefresh()
	require.True(t, pending(), "an old cycle cannot signal completion for the new index")
	m.current().finishInitialItemRefresh()
	require.False(t, pending())
}

func TestMasterConfigPublication(t *testing.T) {
	log.SetTestLogger(t)
	m := newMockMasterRPC(t)
	defer m.metaStore.Close()
	m.Config.Master.DashboardUserName = "operator"
	m.Config.Server.APIKey = "first"
	m.WebService = new(restful.WebService)
	m.handler = m.newHandler()
	m.active.Store(&m.Master)
	previous := m.current()
	get := func(node *Master, key string) int {
		req := httptest.NewRequest(http.MethodGet, "/api/item/item/neighbors/", nil)
		req.Header.Set("X-API-Key", key)
		response := httptest.NewRecorder()
		node.handler.ServeHTTP(response, req)
		return response.Code
	}
	// An authorized request reaches the unconfigured recommender (404).
	require.Equal(t, http.StatusNotFound, get(previous, "first"))
	var wg sync.WaitGroup
	wg.Go(func() {
		for range 30 {
			node := m.current()
			if get(node, node.Config.Server.APIKey) != http.StatusNotFound {
				t.Error("a request changed configuration during dispatch")
			}
		}
	})
	for _, key := range []string{"second", "third", "fourth"} {
		next := *m.current().Config
		next.Server.APIKey = key
		m.configMu.Lock()
		m.publishConfig(&next)
		m.configMu.Unlock()
	}
	wg.Wait()
	require.Equal(t, http.StatusNotFound, get(previous, "first"))
	require.Equal(t, http.StatusUnauthorized, get(m.current(), "first"))
	require.Equal(t, http.StatusNotFound, get(m.current(), "fourth"))
	metadata, err := m.GetMeta(t.Context(), &protocol.NodeInfo{Uuid: "one", NodeType: protocol.NodeType_Server})
	require.NoError(t, err)
	var cfg config.Config
	require.NoError(t, json.Unmarshal([]byte(metadata.Config), &cfg))
	require.Equal(t, "fourth", cfg.Server.APIKey)
	require.Same(t, previous.masterState, m.current().masterState)
}
