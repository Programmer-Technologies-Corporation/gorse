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

package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

func TestServerShutdownBeforeServing(t *testing.T) {
	s := NewServer("127.0.0.1", 0, "127.0.0.1", 0, "", nil)
	s.Shutdown()
	s.Serve()
	s.Shutdown()
	require.Nil(t, s.conn)
}

type retiringDatabase struct {
	data.Database
	closed atomic.Int32
}

func (db *retiringDatabase) Close() error {
	db.closed.Add(1)
	return db.Database.Close()
}

func TestServerReloadWhileServing(t *testing.T) {
	log.SetTestLogger(t)
	s := NewServer("", 0, "", 0, "", nil)
	defer func() { s.stores.Release() }()
	get := func(path, key string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		req.Header.Set("X-API-Key", key)
		res := httptest.NewRecorder()
		s.serveHTTP(res, req)
		return res
	}
	const path = "/api/item/one/neighbors/"
	require.Equal(t, http.StatusServiceUnavailable, get(path, "").Code)
	require.Equal(t, http.StatusServiceUnavailable, get("/api/health/ready", "").Code)
	require.Equal(t, http.StatusOK, get("/api/health/live", "").Code)
	cfg := config.GetDefaultConfig()
	cfg.Server.APIKey = "before"
	marshal := func() string {
		raw, err := json.Marshal(cfg)
		require.NoError(t, err)
		return string(raw)
	}

	entered, release := make(chan struct{}), make(chan struct{})
	defer func() {
		select {
		case <-release:
		default:
			close(release)
		}
	}()
	s.OnRequest = func(e RequestEvent) {
		if e.StatusCode == http.StatusNotFound {
			select {
			case <-entered:
			default:
				close(entered)
				<-release
			}
		}
	}
	require.NoError(t, s.applyConfig(marshal()))
	old, stores, writes := s.Config, s.stores, s.itemWrites
	retiring := &retiringDatabase{Database: stores.Data}
	stores.Data = retiring
	require.NoError(t, s.applyConfig(marshal()))
	require.Same(t, old, s.Config)
	done := make(chan int, 1)
	go func() { done <- get(path, "before").Code }()
	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("request failed to enter the authenticated handler")
	}

	cfg.Server.APIKey = "after"
	cfg.Master.HttpCorsMethods[0] = "PATCH"
	raw := marshal()
	reloaded := make(chan error, 1)
	go func() { reloaded <- s.applyConfig(raw) }()
	select {
	case err := <-reloaded:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("a request blocked publication of the next configuration")
	}
	require.Same(t, stores, s.stores)
	require.Same(t, writes, s.itemWrites)
	require.Equal(t, "GET", old.Master.HttpCorsMethods[0])
	require.Equal(t, "PATCH", s.Config.Master.HttpCorsMethods[0])
	require.Equal(t, http.StatusUnauthorized, get(path, "before").Code)
	require.Equal(t, http.StatusNotFound, get(path, "after").Code)
	current := s.Config
	require.Error(t, s.applyConfig(`{"Server":{"APIKey":""}}`))
	cfg.Tracing.EnableTracing = true
	cfg.Tracing.Exporter = "unsupported"
	require.Error(t, s.applyConfig(marshal()))
	require.Same(t, current, s.Config)
	require.Equal(t, http.StatusUnauthorized, get(path, "").Code)
	require.Equal(t, http.StatusNotFound, get(path, "after").Code)

	cfg.Tracing.EnableTracing = false
	cfg.Tracing.Exporter = "otlp"
	cfg.Database.DataTablePrefix = "replacement"
	require.NoError(t, s.applyConfig(marshal()))
	require.NotSame(t, stores, s.stores)
	require.Same(t, writes, s.itemWrites)
	require.Zero(t, retiring.closed.Load(), "the original handler is still running")
	close(release)
	require.Equal(t, http.StatusNotFound, <-done)
	require.EqualValues(t, 1, retiring.closed.Load(), "the last request must release the retired stores")
}
