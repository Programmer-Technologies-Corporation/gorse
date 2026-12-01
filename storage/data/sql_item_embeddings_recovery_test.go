package data_test

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"database/sql/driver"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	mysqldriver "github.com/go-sql-driver/mysql"
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

// An external local-only harness crashes/restarts a labeled disposable MySQL
// between phases. Never point this explicitly opted-in fixture at real data.
func TestMySQLEmbeddingCrashRestoreQualification(t *testing.T) {
	phase := os.Getenv("EMBEDDING_RECOVERY_PHASE")
	if phase == "" {
		t.Skip("external disposable crash/restore harness not requested")
	}
	uri := os.Getenv("EMBEDDING_RECOVERY_URI")
	require.True(t, strings.HasSuffix(uri, "/gorse_embedding_recovery"), "dedicated synthetic database required")
	ctx := context.Background()
	open := func(mode string) *data.SQLDatabase {
		db, err := data.Open(uri, "recovery_", storage.WithIsolationLevel("READ-COMMITTED"), storage.WithSeparateTwitchViewCounts(true), storage.WithItemEmbeddingsMode(mode))
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, db.Close()) })
		return db.(*data.SQLDatabase)
	}
	client, err := sql.Open("mysql", strings.TrimPrefix(uri, storage.MySQLPrefix))
	require.NoError(t, err)
	defer client.Close()
	db := open("split")
	compatible := open("compatible")
	if phase == "seed" {
		require.NoError(t, db.Init())
	}
	item := func(id string) data.Item {
		v := liveItem(id, 7)
		v.Timestamp = time.Date(2026, 11, 4, 0, 0, 0, 0, time.UTC)
		v.Comment = "synthetic crash recovery"
		v.Labels.(map[string]any)["embedding"] = []float64{.25, .5, .75}
		return v
	}
	digest := func(v data.Item) string {
		b, e := json.Marshal(v)
		require.NoError(t, e)
		sum := sha256.Sum256(b)
		return hex.EncodeToString(sum[:])
	}
	switch phase {
	case "seed":
		_, err = client.Exec("CREATE TABLE recovery_expected(item_id VARCHAR(256) PRIMARY KEY, logical_sha256 CHAR(64) NOT NULL)")
		require.NoError(t, err)
		inline := []data.Item{item("migration-pending"), item("legacy"), item("committed-conversion")}
		require.NoError(t, compatible.BatchInsertItems(ctx, inline))
		_, err = db.ConvertItemEmbeddings(ctx, []string{"committed-conversion"})
		require.NoError(t, err)
		require.NoError(t, db.BatchInsertItems(data.WithTwitchLiveProjection(ctx), []data.Item{item("committed"), item("rollback-pending"), item("committed-rehydration")}))
		_, err = compatible.RehydrateItemEmbeddings(ctx, []string{"committed-rehydration"})
		require.NoError(t, err)
		_, _, err = db.PatchItemLabelsAtomic(ctx, "committed", map[string]any{"embedding": []float64{.75, .875, 1}, "independent": true}, func(data.Item) error { return nil })
		require.NoError(t, err)
		count := item("committed")
		count.Labels.(map[string]any)["viewCount"] = 11
		require.NoError(t, db.BatchInsertItems(data.WithTwitchLiveProjection(ctx), []data.Item{count}))
		stream, errs := db.GetItemStream(ctx, 10, nil)
		for batch := range stream {
			for _, v := range batch {
				_, err = client.Exec("INSERT INTO recovery_expected VALUES(?,?)", v.ItemId, digest(v))
				require.NoError(t, err)
			}
		}
		require.NoError(t, <-errs)
		t.Log("RECOVERY_ACK: 6 committed logical items, count and independent vector, completed conversion and rehydration")
	case "pending_insert", "pending_convert", "pending_rollback":
		var ddl string
		switch phase {
		case "pending_insert":
			ddl = "CREATE TRIGGER recovery_pause BEFORE INSERT ON recovery_item_view_counts FOR EACH ROW BEGIN IF NEW.item_id='interrupted' THEN DO GET_LOCK('qualification_crash_writer',0); DO SLEEP(120); END IF; END"
		case "pending_convert":
			ddl = "CREATE TRIGGER recovery_pause BEFORE UPDATE ON recovery_items FOR EACH ROW BEGIN IF NEW.item_id='migration-pending' THEN DO GET_LOCK('qualification_crash_writer',0); DO SLEEP(120); END IF; END"
		case "pending_rollback":
			ddl = "CREATE TRIGGER recovery_pause BEFORE DELETE ON recovery_item_embeddings FOR EACH ROW BEGIN IF OLD.item_id='rollback-pending' THEN DO GET_LOCK('qualification_crash_writer',0); DO SLEEP(120); END IF; END"
		}
		_, err = client.Exec(ddl)
		require.NoError(t, err)
		switch phase {
		case "pending_insert":
			err = db.BatchInsertItems(ctx, []data.Item{item("interrupted")})
		case "pending_convert":
			_, err = db.ConvertItemEmbeddings(ctx, []string{"migration-pending"})
		case "pending_rollback":
			_, err = compatible.RehydrateItemEmbeddings(ctx, []string{"rollback-pending"})
		}
		t.Fatalf("harness failed to crash the paused transaction: %v", err)
	case "verify":
		// Check raw orphan state before Init or any representation write.
		for _, table := range []string{"recovery_item_embeddings", "recovery_item_view_counts"} {
			var orphans int
			require.NoError(t, client.QueryRow("SELECT COUNT(*) FROM "+table+" a LEFT JOIN recovery_items i ON a.item_id=i.item_id WHERE i.item_id IS NULL").Scan(&orphans))
			require.Zero(t, orphans, table)
		}
		_, err = client.Exec("DROP TRIGGER IF EXISTS recovery_pause")
		require.NoError(t, err)
		rows, e := client.Query("SELECT item_id,logical_sha256 FROM recovery_expected ORDER BY item_id")
		require.NoError(t, e)
		want := map[string]string{}
		for rows.Next() {
			var id, hash string
			require.NoError(t, rows.Scan(&id, &hash))
			want[id] = hash
		}
		require.NoError(t, rows.Err())
		rows.Close()
		require.Len(t, want, 6)
		stream, errs := db.GetItemStream(ctx, 10, nil)
		seen := 0
		for batch := range stream {
			for _, v := range batch {
				require.Equal(t, want[v.ItemId], digest(v), v.ItemId)
				seen++
			}
		}
		require.NoError(t, <-errs)
		require.Equal(t, len(want), seen)
		var count int
		require.NoError(t, client.QueryRow("SELECT COUNT(*) FROM recovery_item_embeddings WHERE item_id='migration-pending'").Scan(&count))
		require.Zero(t, count, "interrupted conversion must not leave auxiliary data")
		require.NoError(t, client.QueryRow("SELECT JSON_CONTAINS_PATH(labels,'one','$.embedding') FROM recovery_items WHERE item_id='rollback-pending'").Scan(&count))
		require.Zero(t, count, "interrupted rehydration must not add an inline copy")
		require.NoError(t, client.QueryRow("SELECT COUNT(*) FROM recovery_item_view_counts WHERE item_id='interrupted'").Scan(&count))
		require.Zero(t, count)
		t.Log("RECOVERY_VERIFIED: committed logical digests match; interrupted insert/conversion/rehydration absent")
	case "account_fence":
		// Local accounts only. This proves the SQL half of the proposed fence;
		// it does not fix or test the master's separate GetMeta credential gate.
		for _, user := range []string{"qualification_old", "qualification_new"} {
			_, err = client.Exec("CREATE USER '" + user + "'@'%' IDENTIFIED BY 'synthetic-fixture-only'")
			require.NoError(t, err)
			_, err = client.Exec("GRANT SELECT,INSERT,UPDATE,DELETE ON gorse_embedding_recovery.* TO '" + user + "'@'%'")
			require.NoError(t, err)
			defer client.Exec("DROP USER '" + user + "'@'%'")
		}
		oldDSN := strings.Replace(strings.TrimPrefix(uri, storage.MySQLPrefix), "root@", "qualification_old:synthetic-fixture-only@", 1)
		oldPool, err := sql.Open("mysql", oldDSN)
		require.NoError(t, err)
		defer oldPool.Close()
		oldSession, err := oldPool.Conn(ctx)
		require.NoError(t, err)
		defer oldSession.Close()
		var id int64
		require.NoError(t, oldSession.QueryRowContext(ctx, "SELECT CONNECTION_ID()").Scan(&id))
		_, err = client.Exec("ALTER USER 'qualification_old'@'%' ACCOUNT LOCK")
		require.NoError(t, err)
		var rows int
		require.NoError(t, oldSession.QueryRowContext(ctx, "SELECT COUNT(*) FROM recovery_items").Scan(&rows))
		require.Equal(t, 6, rows)
		_, err = oldSession.ExecContext(ctx, "UPDATE recovery_items SET comment=comment WHERE item_id='committed'")
		require.NoError(t, err)
		fresh, err := sql.Open("mysql", oldDSN)
		require.NoError(t, err)
		defer fresh.Close()
		var locked *mysqldriver.MySQLError
		require.ErrorAs(t, fresh.PingContext(ctx), &locked)
		require.Equal(t, uint16(3118), locked.Number, "fresh connection must fail specifically because account is locked")
		var priorComment string
		require.NoError(t, client.QueryRow("SELECT comment FROM recovery_items WHERE item_id='committed'").Scan(&priorComment))
		pending, err := oldSession.BeginTx(ctx, nil)
		require.NoError(t, err)
		defer pending.Rollback()
		_, err = pending.ExecContext(ctx, "UPDATE recovery_items SET comment='uncommitted fenced write' WHERE item_id='committed'")
		require.NoError(t, err)
		_, err = client.Exec(fmt.Sprintf("KILL CONNECTION %d", id))
		require.NoError(t, err)
		closed := pending.QueryRowContext(ctx, "SELECT COUNT(*) FROM recovery_items").Scan(&rows)
		require.True(t, errors.Is(closed, driver.ErrBadConn) || errors.Is(closed, sql.ErrConnDone) || errors.Is(closed, mysqldriver.ErrInvalidConn), "expected closed connection, got %T: %v", closed, closed)
		require.Eventually(t, func() bool {
			var count int
			e := client.QueryRow("SELECT COUNT(*) FROM information_schema.PROCESSLIST WHERE USER='qualification_old'").Scan(&count)
			return e == nil && count == 0
		}, 3*time.Second, 10*time.Millisecond)
		var afterComment string
		require.NoError(t, client.QueryRow("SELECT comment FROM recovery_items WHERE item_id='committed'").Scan(&afterComment))
		require.Equal(t, priorComment, afterComment, "killed uncommitted write must roll back")
		newURI := strings.Replace(uri, "root@", "qualification_new:synthetic-fixture-only@", 1)
		modern, err := data.Open(newURI, "recovery_", storage.WithIsolationLevel("READ-COMMITTED"), storage.WithSeparateTwitchViewCounts(true), storage.WithItemEmbeddingsMode("compatible"))
		require.NoError(t, err)
		defer modern.Close()
		got, err := modern.GetItem(ctx, "committed")
		require.NoError(t, err)
		require.Contains(t, got.Labels.(map[string]any), "embedding")
		t.Logf("ACCOUNT_FENCE_VERIFIED: locked error=%d; existing session retained read/write until KILL; closed=%T:%v; zero old sessions and uncommitted write rolled back; new account reads logical item", locked.Number, closed, closed)
	case "rehydrate_all":
		ids := []string{"committed", "committed-conversion", "committed-rehydration", "legacy", "migration-pending", "rollback-pending"}
		_, err = compatible.RehydrateItemEmbeddings(ctx, ids)
		require.NoError(t, err)
		_, err = compatible.RehydrateItemEmbeddings(ctx, ids)
		require.NoError(t, err)
		old := open("off")
		require.NoError(t, old.Init())
		for _, id := range ids {
			got, e := old.GetItem(ctx, id)
			require.NoError(t, e)
			var want string
			require.NoError(t, client.QueryRow("SELECT logical_sha256 FROM recovery_expected WHERE item_id=?", id).Scan(&want))
			require.Equal(t, want, digest(got), id)
		}
		t.Log("ROLLBACK_VERIFIED: all rows inline, idempotent rehydration and off-mode logical reads equivalent")
	default:
		t.Fatal(fmt.Sprintf("unsupported recovery phase %q", phase))
	}
}
