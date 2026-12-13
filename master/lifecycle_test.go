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
	"path/filepath"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/config"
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
