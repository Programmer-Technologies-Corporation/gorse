package protocol

import (
	"context"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
)

const ItemStorageCapabilityHeader = "gorse-item-storage-capability"
const ItemStorageCapability = "embedding-cache-v1"

// WithItemStorageCapability declares this binary's storage contract. It is a
// compatibility signal, not authentication or permission to migrate data.
func WithItemStorageCapability(ctx context.Context) context.Context {
	md, _ := metadata.FromOutgoingContext(ctx)
	md = md.Copy()
	md.Set(ItemStorageCapabilityHeader, ItemStorageCapability)
	return metadata.NewOutgoingContext(ctx, md)
}

func HasItemStorageCapability(ctx context.Context) bool {
	md, _ := metadata.FromIncomingContext(ctx)
	values := md.Get(ItemStorageCapabilityHeader)
	return len(values) == 1 && values[0] == ItemStorageCapability
}

// ItemStorageCredentials adds the compatibility declaration to every unary and
// streaming RPC on a node connection. The marker contains no secret.
type ItemStorageCredentials struct{}

func (ItemStorageCredentials) GetRequestMetadata(context.Context, ...string) (map[string]string, error) {
	return map[string]string{ItemStorageCapabilityHeader: ItemStorageCapability}, nil
}
func (ItemStorageCredentials) RequireTransportSecurity() bool { return false }

func ItemStorageUnaryGuard(required bool) grpc.UnaryServerInterceptor {
	return func(ctx context.Context, req any, _ *grpc.UnaryServerInfo, handler grpc.UnaryHandler) (any, error) {
		if required && !HasItemStorageCapability(ctx) {
			return nil, status.Error(codes.FailedPrecondition, "node does not support the active item storage layout")
		}
		return handler(ctx, req)
	}
}

func ItemStorageStreamGuard(required bool) grpc.StreamServerInterceptor {
	return func(srv any, stream grpc.ServerStream, _ *grpc.StreamServerInfo, handler grpc.StreamHandler) error {
		if required && !HasItemStorageCapability(stream.Context()) {
			return status.Error(codes.FailedPrecondition, "node does not support the active item storage layout")
		}
		return handler(srv, stream)
	}
}
