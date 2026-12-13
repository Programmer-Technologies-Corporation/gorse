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
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/emicklei/go-restful/v3"
	"github.com/gorse-io/gorse/common/log"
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
