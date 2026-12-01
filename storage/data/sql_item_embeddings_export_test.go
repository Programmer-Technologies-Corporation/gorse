package data

import (
	"context"
	"github.com/pkg/errors"
)

func (d *SQLDatabase) changeItemEmbeddingRepresentation(ctx context.Context, ids []string, rollback bool) (int64, error) {
	return d.changeItemEmbeddingRepresentationGuarded(ctx, ids, rollback, nil)
}

// These primitive adapters exist only in the test binary. Production callers
// must use RunEmbeddingMaintenance, including its barrier and capacity checks.
// ConvertItemEmbeddings is an explicit, bounded maintenance primitive. It is
// never run by Init. Operators must fence old binaries and reserve rollback
// space before enabling split mode. The caller checkpoints only after success.
func (d *SQLDatabase) ConvertItemEmbeddings(ctx context.Context, ids []string) (int64, error) {
	if d.itemEmbeddingsMode != "split" {
		return 0, errors.New("conversion requires split mode and an externally verified old-binary fence")
	}
	return d.changeItemEmbeddingRepresentation(ctx, ids, false)
}

// RehydrateItemEmbeddings requires compatible mode on all writers and an
// external write barrier. Old binaries must remain blocked until the table is
// empty and logical reads have been verified. Conflicting copies abort a chunk.
func (d *SQLDatabase) RehydrateItemEmbeddings(ctx context.Context, ids []string) (int64, error) {
	if d.itemEmbeddingsMode != "compatible" {
		return 0, errors.New("rehydration requires compatible mode and an external write barrier")
	}
	return d.changeItemEmbeddingRepresentation(ctx, ids, true)
}
