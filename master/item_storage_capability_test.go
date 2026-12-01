package master

import (
	"context"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/server"
	"github.com/gorse-io/gorse/storage/meta"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"
)

func TestItemStorageCapabilityBeforeRegistrationAndSecrets(t *testing.T) {
	for _, mode := range []string{"off", "compatible", "split"} {
		t.Run(mode, func(t *testing.T) {
			store, err := meta.Open(fmt.Sprintf("sqlite://%s/meta.db", t.TempDir()), time.Second)
			require.NoError(t, err)
			require.NoError(t, store.Init())
			t.Cleanup(func() { require.NoError(t, store.Close()) })
			cfg := config.GetDefaultConfig()
			cfg.Database.DataStore = "mysql://fixture:synthetic-secret@tcp(localhost:3306)/fixture"
			cfg.Database.MySQL.ItemEmbeddingsMode = mode
			m := &Master{RestServer: server.RestServer{Config: cfg}, metaStore: store}
			lis := bufconn.Listen(1 << 20)
			gs := grpc.NewServer()
			protocol.RegisterMasterServer(gs, m)
			go func() { _ = gs.Serve(lis) }()
			t.Cleanup(func() { gs.Stop(); _ = lis.Close() })
			conn, err := grpc.NewClient("passthrough:///fixture", grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return lis.DialContext(ctx) }), grpc.WithTransportCredentials(insecure.NewCredentials()))
			require.NoError(t, err)
			t.Cleanup(func() { require.NoError(t, conn.Close()) })
			client := protocol.NewMasterClient(conn)
			old := &protocol.NodeInfo{NodeType: protocol.NodeType_Worker, Uuid: "old-client", BinaryVersion: "videohub"}
			response, err := client.GetMeta(t.Context(), old)
			if mode == "off" {
				require.NoError(t, err)
				require.Contains(t, response.Config, "synthetic-secret")
				return
			}
			require.Equal(t, codes.FailedPrecondition, status.Code(err))
			require.Nil(t, response)
			require.NotContains(t, err.Error(), "synthetic-secret")
			nodes, err := store.ListNodes()
			require.NoError(t, err)
			require.Empty(t, nodes)
			for _, values := range [][]string{{"unknown"}, {protocol.ItemStorageCapability, protocol.ItemStorageCapability}, {""}} {
				md := metadata.MD{protocol.ItemStorageCapabilityHeader: values}
				response, err = client.GetMeta(metadata.NewOutgoingContext(t.Context(), md), old)
				require.Nil(t, response)
				require.Equal(t, codes.FailedPrecondition, status.Code(err))
			}
			nodes, err = store.ListNodes()
			require.NoError(t, err)
			require.Empty(t, nodes)
			response, err = client.GetMeta(protocol.WithItemStorageCapability(t.Context()), &protocol.NodeInfo{NodeType: protocol.NodeType_Server, Uuid: "modern"})
			require.NoError(t, err)
			require.Contains(t, response.Config, "synthetic-secret")
			nodes, err = store.ListNodes()
			require.NoError(t, err)
			require.Len(t, nodes, 1)
			require.Equal(t, "modern", nodes[0].UUID)
			_, err = m.GetMeta(t.Context(), nil)
			require.Equal(t, codes.InvalidArgument, status.Code(err))
		})
	}
}

func TestStorageDatabaseReloadRejected(t *testing.T) {
	m := newMockMasterRPC(t)
	defer m.metaStore.Close()
	cfg := m.Config
	path := filepath.Join(t.TempDir(), "config.toml")
	require.NoError(t, os.WriteFile(path, []byte("[database]\ndata_store='mysql://retired:synthetic@tcp(localhost)/fixture'\n"), 0600))
	m.configPath = path
	require.ErrorContains(t, m.reloadConfigFromFile(), "coordinated restart")
	require.Same(t, cfg, m.Config)
	original := cfg.Database
	original.DataStore = "mysql://synthetic"
	original.MySQL.ItemEmbeddingsMode = "compatible"
	m.startupDatabase = &original
	cfg.Database.MySQL.ItemEmbeddingsMode = "off"
	require.True(t, m.itemStorageFenceActive())
}
