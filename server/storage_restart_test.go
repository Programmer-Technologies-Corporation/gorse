package server

import (
	"context"
	"encoding/json"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"testing"
)

type storageMetaClient struct {
	protocol.MasterClient
	value string
}

func (c storageMetaClient) GetMeta(context.Context, *protocol.NodeInfo, ...grpc.CallOption) (*protocol.Meta, error) {
	return &protocol.Meta{Config: c.value}, nil
}
func TestStorageConfigChangesRequireRestart(t *testing.T) {
	for _, kind := range []string{"mode", "counts", "prefix", "dsn", "isolation"} {
		t.Run(kind, func(t *testing.T) {
			cfg := config.GetDefaultConfig()
			original := cfg.Database
			next := *cfg
			switch kind {
			case "mode":
				next.Database.MySQL.ItemEmbeddingsMode = "split"
			case "counts":
				next.Database.MySQL.SeparateTwitchViewCounts = !original.MySQL.SeparateTwitchViewCounts
			case "prefix":
				next.Database.DataTablePrefix = "different_"
			case "dsn":
				next.Database.DataStore = "mysql://synthetic"
			case "isolation":
				next.Database.MySQL.IsolationLevel = "READ-COMMITTED"
			}
			raw, e := json.Marshal(next)
			require.NoError(t, e)
			s := &Server{testMode: true, startupDatabase: &original, masterClient: storageMetaClient{value: string(raw)}}
			s.Config = cfg
			old := new(data.NoDatabase)
			s.DataClient = old
			s.Sync()
			require.True(t, s.RequiresRestart())
			require.Same(t, cfg, s.Config)
			require.Same(t, old, s.DataClient)
		})
	}
}
func TestStorageOpenFailurePreservesClient(t *testing.T) {
	cfg := config.GetDefaultConfig()
	cfg.Database.DataStore = "invalid://synthetic"
	raw, e := json.Marshal(cfg)
	require.NoError(t, e)
	s := &Server{testMode: true, masterClient: storageMetaClient{value: string(raw)}}
	s.Config = config.GetDefaultConfig()
	old := new(data.NoDatabase)
	s.DataClient = old
	s.Sync()
	require.Same(t, old, s.DataClient)
	require.Empty(t, s.dataPath)
}
