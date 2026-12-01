package data

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/gorse-io/gorse/storage"
	"github.com/stretchr/testify/require"
	"gorm.io/gorm"
	"gorm.io/gorm/clause"
)

// The test-only GORM callback pauses the comparison SELECT after it has read an
// earlier vector. A concurrent insert can then appear after the base pre-lock.
// No hook or timing delay is added to the production writer.
func TestMySQLEmbeddingLateInsertFullReplacement(t *testing.T) {
	uri := os.Getenv("TWITCH_COUNT_MYSQL_URI")
	if uri == "" {
		t.Skip("TWITCH_COUNT_MYSQL_URI is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	prefix := fmt.Sprintf("race_%d_", time.Now().UnixNano())
	open := func() *SQLDatabase {
		db, err := Open(uri, prefix, storage.WithIsolationLevel("READ-COMMITTED"), storage.WithSeparateTwitchViewCounts(true), storage.WithItemEmbeddingsMode("split"))
		require.NoError(t, err)
		require.NoError(t, db.Init())
		t.Cleanup(func() { require.NoError(t, db.Close()) })
		return db.(*SQLDatabase)
	}
	db, writer := open(), open()
	t.Cleanup(func() { require.NoError(t, db.Purge()) })
	item := func(id string, vector bool) Item {
		labels := map[string]any{"tag": "same"}
		if vector {
			labels["embedding"] = []float64{.25, .5}
		}
		return Item{ItemId: id, Labels: labels}
	}
	require.NoError(t, writer.BatchInsertItems(ctx, []Item{item("a", true)}))
	gate := prefix + "gate"
	conn, err := writer.client.Conn(ctx)
	require.NoError(t, err)
	defer conn.Close()
	var acquired int
	require.NoError(t, conn.QueryRowContext(ctx, "SELECT GET_LOCK(?,0)", gate).Scan(&acquired))
	require.Equal(t, 1, acquired)
	defer conn.ExecContext(context.Background(), "SELECT RELEASE_LOCK(?)", gate)
	require.NoError(t, db.gormDB.Callback().Query().Before("gorm:query").Register("embedding_test_gate", func(tx *gorm.DB) {
		expression, ok := tx.Statement.Clauses["SELECT"].Expression.(clause.Expr)
		if ok && strings.Contains(expression.SQL, "labels_equal") {
			expression.SQL += ", IF(item_id='a',GET_LOCK('" + gate + "',10),0) AS test_gate"
			tx.Statement.AddClause(clause.Select{Expression: expression})
		}
	}))
	done := make(chan error, 1)
	go func() { done <- db.BatchInsertItems(ctx, []Item{item("a", true), item("z", false)}) }()
	require.Eventually(t, func() bool {
		var n int
		err := writer.client.QueryRowContext(ctx, "SELECT COUNT(*) FROM information_schema.PROCESSLIST WHERE STATE='User lock' AND INFO LIKE ?", "%"+gate+"%").Scan(&n)
		return err == nil && n > 0
	}, 5*time.Second, 10*time.Millisecond)
	require.NoError(t, writer.BatchInsertItems(ctx, []Item{item("z", true)}))
	_, err = conn.ExecContext(ctx, "SELECT RELEASE_LOCK(?)", gate)
	require.NoError(t, err)
	require.NoError(t, <-done)
	got, err := writer.GetItem(ctx, "z")
	require.NoError(t, err)
	require.NotContains(t, got.Labels.(map[string]any), "embedding", "later full replacement must clear a concurrently inserted vector")
}
