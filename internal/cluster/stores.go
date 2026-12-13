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

// Package cluster connects server and worker nodes to the stores advertised by the master.
package cluster

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"sync/atomic"

	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"go.uber.org/zap"
	"google.golang.org/grpc"
)

// Stores keeps connections alive until the last request, model download or
// recommendation run using them finishes. The node holds one reference.
type Stores struct {
	Data     data.Database
	Cache    cache.Database
	Vectors  vectors.Database
	database config.DatabaseConfig
	refs     atomic.Int64
}

// Connect decodes the complete master config into fresh memory. On success the
// caller owns one reference, even if a settings-only change reuses the clients.
func Connect(raw string, current *Stores, conn *grpc.ClientConn) (*config.Config, *Stores, error) {
	var cfg config.Config
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		return nil, nil, fmt.Errorf("decode master config: %w", err)
	}
	if err := cfg.Validate(); err != nil {
		return nil, nil, fmt.Errorf("validate master config: %w", err)
	}
	if current != nil && current.database == cfg.Database {
		return &cfg, current.Acquire(), nil
	}

	next := &Stores{database: cfg.Database}
	next.refs.Store(1)
	if err := next.open(conn); err != nil {
		next.Release()
		return nil, nil, err
	}
	return &cfg, next, nil
}

func (s *Stores) open(conn *grpc.ClientConn) error {
	db := &s.database
	var err error
	if strings.HasPrefix(db.DataStore, storage.SQLitePrefix) {
		s.Data = data.NewProxyClient(conn)
	} else {
		s.Data, err = data.Open(db.DataStore, db.DataTablePrefix, db.StorageOptions(db.DataStore)...)
		if err != nil {
			return fmt.Errorf("open data store: %w", err)
		}
	}
	if strings.HasPrefix(db.CacheStore, storage.SQLitePrefix) {
		s.Cache = cache.NewProxyClient(conn)
	} else {
		s.Cache, err = cache.Open(db.CacheStore, db.CacheTablePrefix, db.StorageOptions(db.CacheStore)...)
		if err != nil {
			return fmt.Errorf("open cache store: %w", err)
		}
	}
	if storage.IsEmbeddedVectorStore(db.VectorStore) {
		s.Vectors = vectors.NewProxyClient(conn)
	} else {
		s.Vectors, err = vectors.Open(db.VectorStore, db.VectorTablePrefix)
		if err != nil {
			return fmt.Errorf("open vector store: %w", err)
		}
	}
	return nil
}

// Acquire must be called while the caller still owns a reference or holds
// the lock protecting the node's current stores.
func (s *Stores) Acquire() *Stores {
	s.refs.Add(1)
	return s
}

func (s *Stores) Release() {
	if s == nil || s.refs.Add(-1) != 0 {
		return
	}
	for _, client := range []io.Closer{s.Data, s.Cache, s.Vectors} {
		if client != nil {
			if err := client.Close(); err != nil {
				log.Logger().Error("failed to close store", zap.Error(err))
			}
		}
	}
}
