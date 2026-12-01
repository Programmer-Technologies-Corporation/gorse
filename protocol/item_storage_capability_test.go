package protocol

import (
	"context"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"
	"io"
	"net"
	"sync/atomic"
	"testing"
)

type fencedDataFixture struct {
	UnimplementedDataStoreServer
	calls atomic.Int64
}

func (f *fencedDataFixture) Ping(context.Context, *PingRequest) (*PingResponse, error) {
	f.calls.Add(1)
	return &PingResponse{}, nil
}
func (f *fencedDataFixture) GetItemStream(_ *GetItemStreamRequest, s grpc.ServerStreamingServer[GetItemStreamResponse]) error {
	f.calls.Add(1)
	return s.Send(&GetItemStreamResponse{})
}
func TestItemStorageGuardsAllRPCs(t *testing.T) {
	for _, required := range []bool{false, true} {
		for _, modern := range []bool{false, true} {
			f := new(fencedDataFixture)
			lis := bufconn.Listen(1 << 20)
			gs := grpc.NewServer(grpc.UnaryInterceptor(ItemStorageUnaryGuard(required)), grpc.StreamInterceptor(ItemStorageStreamGuard(required)))
			RegisterDataStoreServer(gs, f)
			go func() { _ = gs.Serve(lis) }()
			t.Cleanup(func() { gs.Stop(); _ = lis.Close() })
			opts := []grpc.DialOption{grpc.WithTransportCredentials(insecure.NewCredentials()), grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return lis.DialContext(ctx) })}
			if modern {
				opts = append(opts, grpc.WithPerRPCCredentials(ItemStorageCredentials{}))
			}
			conn, err := grpc.NewClient("passthrough:///fixture", opts...)
			require.NoError(t, err)
			t.Cleanup(func() { _ = conn.Close() })
			client := NewDataStoreClient(conn)
			_, err = client.Ping(t.Context(), &PingRequest{})
			stream, streamErr := client.GetItemStream(t.Context(), &GetItemStreamRequest{})
			if streamErr == nil {
				_, streamErr = stream.Recv()
			}
			if required && !modern {
				require.Equal(t, codes.FailedPrecondition, status.Code(err))
				require.Equal(t, codes.FailedPrecondition, status.Code(streamErr))
				require.Zero(t, f.calls.Load())
			} else {
				require.NoError(t, err)
				require.NoError(t, streamErr)
				_, err = stream.Recv()
				require.ErrorIs(t, err, io.EOF)
				require.Equal(t, int64(2), f.calls.Load())
			}
		}
	}
}
