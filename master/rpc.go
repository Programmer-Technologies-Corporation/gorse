// Copyright 2021 gorse Project Authors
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
	"strings"
	"time"

	"github.com/gorse-io/gorse/common/monitor"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/meta"
	"github.com/pkg/errors"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// GetMeta returns latest configuration.
func (m *Master) GetMeta(ctx context.Context, nodeInfo *protocol.NodeInfo) (*protocol.Meta, error) {
	if nodeInfo == nil {
		return nil, status.Error(codes.InvalidArgument, "node info is required")
	}
	// Check the same locked configuration snapshot that will be returned, before
	// registering a node or exposing any connection credentials.
	m.ConfigMutex.RLock()
	if m.itemStorageFenceActive() && !protocol.HasItemStorageCapability(ctx) {
		m.ConfigMutex.RUnlock()
		return nil, status.Error(codes.FailedPrecondition, "node does not support the active item storage layout")
	}
	s, err := json.Marshal(m.Config)
	m.ConfigMutex.RUnlock()
	if err != nil {
		return nil, err
	}
	// register node
	node := &meta.Node{
		UUID:       nodeInfo.Uuid,
		Hostname:   nodeInfo.Hostname,
		Type:       nodeInfo.NodeType.String(),
		Version:    nodeInfo.BinaryVersion,
		UpdateTime: time.Now().UTC(),
	}
	if err := m.metaStore.UpdateNode(node); err != nil {
		return nil, err
	}
	// save ranking model version
	m.collaborativeFilteringModelMutex.RLock()
	collaborativeFilteringModelId := m.collaborativeFilteringMeta.ID
	m.collaborativeFilteringModelMutex.RUnlock()
	// save click model version
	m.clickThroughRateModelMutex.RLock()
	clickThroughRateModelId := m.clickThroughRateMeta.ID
	m.clickThroughRateModelMutex.RUnlock()
	// collect nodes
	workers := make([]string, 0)
	servers := make([]string, 0)
	nodes, err := m.metaStore.ListNodes()
	if err != nil {
		return nil, err
	}
	for _, n := range nodes {
		switch n.Type {
		case protocol.NodeType_Worker.String():
			workers = append(workers, n.UUID)
		case protocol.NodeType_Server.String():
			servers = append(servers, n.UUID)
		}
	}
	return &protocol.Meta{
		Config:                        string(s),
		CollaborativeFilteringModelId: collaborativeFilteringModelId,
		ClickThroughRateModelId:       clickThroughRateModelId,
		Me:                            nodeInfo.Uuid,
		Workers:                       workers,
		Servers:                       servers,
	}, nil
}

// The startup snapshot stays fixed throughout the process lifetime. Literal
// Master instances in tests use their configuration until Serve captures it.
func (m *Master) itemStorageFenceActive() bool {
	database := m.startupDatabase
	if database == nil {
		database = &m.Config.Database
	}
	mode := database.MySQL.ItemEmbeddingsMode
	return strings.HasPrefix(database.DataStore, storage.MySQLPrefix) && (mode == "compatible" || mode == "split")
}

func (m *Master) PushProgress(
	_ context.Context,
	in *protocol.PushProgressRequest) (*protocol.PushProgressResponse, error) {
	// check empty progress
	if len(in.Progress) == 0 {
		return &protocol.PushProgressResponse{}, nil
	}
	// check tracers
	tracer := in.Progress[0].Tracer
	for _, p := range in.Progress {
		if p.Tracer != tracer {
			return nil, errors.Errorf("tracers must be the same, expect %v, got %v", tracer, p.Tracer)
		}
	}
	// store progress
	m.remoteProgress.Store(tracer, monitor.DecodeProgress(in))
	return &protocol.PushProgressResponse{}, nil
}
