package data

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/gorse-io/gorse/storage"
	"github.com/stretchr/testify/require"
)

func TestEmbeddingDoublewritePath(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("Linux filesystem paths")
	}
	for _, c := range []struct{ home, configured, expected string }{
		{"", "", "/data"}, {"/home", "", "/home"}, {"./home", "", "/data/home"},
		{"", "dw", "/data/#dw"}, {"", "./dw", "/data/dw"}, {"", "#dw", "/data/#dw"}, {"", "/dw", "/dw"},
	} {
		require.Equal(t, c.expected, embeddingDoublewritePath("/data", c.home, c.configured))
	}
}

func maintenanceTestOpen(t *testing.T, prefix, mode string) *SQLDatabase {
	t.Helper()
	v, e := Open(os.Getenv("TWITCH_COUNT_MYSQL_URI"), prefix, storage.WithIsolationLevel("READ-COMMITTED"), storage.WithSeparateTwitchViewCounts(true), storage.WithItemEmbeddingsMode(mode))
	require.NoError(t, e)
	d := v.(*SQLDatabase)
	d.client.SetMaxOpenConns(1)
	d.client.SetMaxIdleConns(1)
	return d
}

func TestEmbeddingMaintenanceCrashChild(t *testing.T) {
	if os.Getenv("EMBEDDING_MAINTENANCE_CHILD") != "1" {
		t.Skip("subprocess only")
	}
	var p EmbeddingMaintenancePlan
	require.NoError(t, json.Unmarshal([]byte(os.Getenv("EMBEDDING_MAINTENANCE_PLAN")), &p))
	mode := "split"
	if p.Operation == "rehydrate" {
		mode = "compatible"
	}
	d := maintenanceTestOpen(t, p.Prefix, mode)
	defer d.Close()
	count := 0
	target := os.Getenv("EMBEDDING_MAINTENANCE_STAGE")
	_, e := d.runEmbeddingMaintenance(t.Context(), p, os.Getenv("EMBEDDING_MAINTENANCE_CHECKPOINT"), false, embeddingMaintenanceHooks{stage: func(stage string) error {
		if stage == target || (target == "initial_rename" && stage == "before_rename") {
			count++
			if target == "initial_rename" || stage != "before_rename" && stage != "after_rename" || count == 2 {
				process, _ := os.FindProcess(os.Getpid())
				_ = process.Kill()
				panic("kill failed")
			}
		}
		return nil
	}})
	require.NoError(t, e)
	t.Fatal("fault point was not reached")
}

func TestMySQLEmbeddingMaintenanceRunner(t *testing.T) {
	if os.Getenv("EMBEDDING_MAINTENANCE_TEST") != "1" || runtime.GOOS != "linux" {
		t.Skip("isolated Linux maintenance fixture only")
	}
	prefix := fmt.Sprintf("ops_%d_", time.Now().UnixNano())
	admin := maintenanceTestOpen(t, prefix, "split")
	require.NoError(t, admin.gormDB.Exec("CREATE USER 'ops_maintenance'@'localhost'").Error)
	require.NoError(t, admin.gormDB.Exec("GRANT ALL PRIVILEGES ON *.* TO 'ops_maintenance'@'localhost' WITH GRANT OPTION").Error)
	require.NoError(t, admin.gormDB.Exec("SET GLOBAL event_scheduler=OFF").Error)
	require.NoError(t, admin.Close())
	t.Setenv("TWITCH_COUNT_MYSQL_URI", strings.Replace(os.Getenv("TWITCH_COUNT_MYSQL_URI"), "mysql://root@", "mysql://ops_maintenance@", 1))
	d := maintenanceTestOpen(t, prefix, "split")
	require.NoError(t, d.Init())
	// This fixture owns the entire disconnected MySQL instance. Preserve account
	// states and restore them; never use this harness on a shared database.
	var unlocked []struct{ User, Host string }
	require.NoError(t, d.gormDB.Raw("SELECT User,Host FROM mysql.user WHERE account_locked='N' AND CONCAT(User,'@',Host)<>CURRENT_USER()").Scan(&unlocked).Error)
	for _, a := range unlocked {
		require.Equal(t, "root", a.User)
		require.Contains(t, []string{"localhost", "%"}, a.Host)
		require.NoError(t, d.gormDB.Exec(fmt.Sprintf("ALTER USER 'root'@'%s' ACCOUNT LOCK", a.Host)).Error)
	}
	t.Cleanup(func() {
		db := maintenanceTestOpen(t, prefix, "compatible")
		for _, a := range unlocked {
			require.Equal(t, "root", a.User)
			require.Contains(t, []string{"localhost", "%"}, a.Host)
			require.NoError(t, db.gormDB.Exec(fmt.Sprintf("ALTER USER 'root'@'%s' ACCOUNT UNLOCK", a.Host)).Error)
		}
		require.NoError(t, db.Purge())
		require.NoError(t, db.gormDB.Exec("DROP USER 'ops_maintenance'@'localhost'").Error)
		require.NoError(t, db.Close())
	})
	var uuid string
	require.NoError(t, d.client.QueryRow("SELECT @@server_uuid").Scan(&uuid))
	plan := EmbeddingMaintenancePlan{RunID: "synthetic", ManifestSHA256: strings.Repeat("a", 64), ServerUUID: uuid, MaintenanceAccount: "ops_maintenance@localhost", Database: "gorse_test", Prefix: prefix, Operation: "convert", ExpiresUTC: time.Now().UTC().Add(time.Hour), DataMount: "/var/lib/mysql", StorageMounts: []string{"/var/lib/mysql", "/tmp"}, FloorBytes: 2 << 30, RollbackReserveBytes: 256 << 20, MaxCatalogJSONBytes: 16 << 20, MaxChunkJSONBytes: 1 << 20, ChunkSize: 2}
	seed := func(t *testing.T) {
		d.itemEmbeddingsMode = "compatible"
		var items []Item
		for i := 0; i < 7; i++ {
			items = append(items, Item{ItemId: fmt.Sprint(i), Labels: map[string]any{"embedding": []float64{.25, float64(i)}, "other": "synthetic"}, Timestamp: time.Now().UTC()})
		}
		require.NoError(t, d.BatchInsertItems(t.Context(), items))
		d.itemEmbeddingsMode = "split"
	}
	seed(t)
	t.Run("guards", func(t *testing.T) {
		for _, kind := range []string{"expired", "identity", "capacity", "catalog", "chunk", "mode", "manifest", "root", "reserve"} {
			t.Run(kind, func(t *testing.T) {
				p := plan
				h := embeddingMaintenanceHooks{}
				switch kind {
				case "expired":
					p.ExpiresUTC = time.Now().Add(-time.Second)
				case "identity":
					p.ServerUUID = "wrong"
				case "capacity":
					h.free = func(string) (uint64, error) { return 0, nil }
				case "catalog":
					p.MaxCatalogJSONBytes = 1
				case "chunk":
					p.MaxChunkJSONBytes = 1
				case "mode":
					p.Operation = "rehydrate"
				case "root":
					p.MaintenanceAccount = "root@%"
				case "reserve":
					p.RollbackReserveBytes = 1
				case "manifest":
					p.ManifestSHA256 = "invalid"
				}
				_, e := d.runEmbeddingMaintenance(t.Context(), p, filepath.Join(t.TempDir(), "checkpoint"), false, h)
				require.Error(t, e)
				var n int
				require.NoError(t, d.client.QueryRow("SELECT COUNT(*) FROM "+prefix+"item_embeddings").Scan(&n))
				require.Zero(t, n)
			})
		}
		require.NoError(t, d.gormDB.Exec("CREATE USER 'ops_unlocked'@'localhost'").Error)
		_, e := d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "checkpoint"), false)
		require.ErrorContains(t, e, "locked")
		require.NoError(t, d.gormDB.Exec("DROP USER 'ops_unlocked'@'localhost'").Error)
		other := maintenanceTestOpen(t, prefix, "split")
		require.NoError(t, other.client.Ping())
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "checkpoint"), false)
		require.ErrorContains(t, e, "session")
		require.NoError(t, other.Close())
		p := filepath.Join(t.TempDir(), "checkpoint")
		require.NoError(t, os.WriteFile(p, []byte("broken"), 0600))
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, p, true)
		require.ErrorContains(t, e, "checkpoint")

		// PROCESS must be proved, not inferred from a seemingly empty process list.
		require.NoError(t, d.gormDB.Exec("REVOKE PROCESS ON *.* FROM 'ops_maintenance'@'localhost'").Error)
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "no-process"), false)
		require.ErrorContains(t, e, "PROCESS")
		require.NoError(t, d.gormDB.Exec("GRANT PROCESS ON *.* TO 'ops_maintenance'@'localhost'").Error)
		// A held advisory lock prevents a second runner from entering the scope.
		d.client.SetMaxOpenConns(2)
		lockNameHash := sha256.Sum256([]byte(plan.Database + "\x00" + plan.Prefix))
		lockName := "gorse-embedding-" + hex.EncodeToString(lockNameHash[:16])
		lockConn, e := d.client.Conn(t.Context())
		require.NoError(t, e)
		var owned int
		require.NoError(t, lockConn.QueryRowContext(t.Context(), "SELECT GET_LOCK(?,0)", lockName).Scan(&owned))
		require.Equal(t, 1, owned)
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "second-runner"), false)
		require.ErrorContains(t, e, "another maintenance")
		_, e = lockConn.ExecContext(t.Context(), "DO RELEASE_LOCK(?)", lockName)
		require.NoError(t, e)
		require.NoError(t, lockConn.Close())
		d.client.SetMaxOpenConns(1)

		require.NoError(t, d.gormDB.Exec("SET SESSION sql_log_bin=0").Error)
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "disabled-binlog"), false)
		require.ErrorContains(t, e, "durable")
		require.NoError(t, d.gormDB.Exec("SET SESSION sql_log_bin=1").Error)
		require.NoError(t, d.gormDB.Exec("SET SESSION binlog_format='STATEMENT'").Error)
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "statement-binlog"), false)
		require.ErrorContains(t, e, "durable")
		require.NoError(t, d.gormDB.Exec("SET SESSION binlog_format='ROW'").Error)
		socket := d.mysqlAddress
		d.mysqlAddress = "/wrong/socket"
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "wrong-socket"), false)
		require.ErrorContains(t, e, "storage paths")
		d.mysqlAddress = socket
		d.mysqlNetwork = "tcp"
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "tcp"), false)
		require.ErrorContains(t, e, "Unix socket")
		d.mysqlNetwork = "unix"
		require.NoError(t, d.gormDB.Exec("SET GLOBAL event_scheduler=ON").Error)
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "scheduler"), false)
		require.Error(t, e)
		require.NoError(t, d.gormDB.Exec("SET GLOBAL event_scheduler=OFF").Error)
		require.NoError(t, d.gormDB.Exec("CREATE TRIGGER "+mysqlIdentifier(prefix+"unexpected")+" BEFORE UPDATE ON "+mysqlIdentifier(prefix+"items")+" FOR EACH ROW SET NEW.comment=NEW.comment").Error)
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "trigger"), false)
		require.ErrorContains(t, e, "triggers")
		require.NoError(t, d.gormDB.Exec("DROP TRIGGER "+mysqlIdentifier(prefix+"unexpected")).Error)
		require.NoError(t, d.gormDB.Exec("ALTER TABLE "+mysqlIdentifier(prefix+"item_embeddings")+" ADD COLUMN unexpected INT NULL").Error)
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "extra-column"), false)
		require.ErrorContains(t, e, "schema")
		require.NoError(t, d.gormDB.Exec("ALTER TABLE "+mysqlIdentifier(prefix+"item_embeddings")+" DROP COLUMN unexpected").Error)
		require.NoError(t, d.gormDB.Exec("ALTER TABLE "+mysqlIdentifier(prefix+"item_embeddings")+" MODIFY embedding_json LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_bin GENERATED ALWAYS AS ('invalid') STORED").Error)
		_, e = d.RunEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "schema"), false)
		require.ErrorContains(t, e, "schema")
		require.NoError(t, d.gormDB.Exec("ALTER TABLE "+mysqlIdentifier(prefix+"item_embeddings")+" MODIFY embedding_json LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_bin GENERATED ALWAYS AS (CAST(embedding AS CHAR CHARACTER SET utf8mb4)) STORED").Error)

		killed := false
		_, e = d.runEmbeddingMaintenance(t.Context(), plan, filepath.Join(t.TempDir(), "lost-session"), false, embeddingMaintenanceHooks{stage: func(stage string) error {
			if stage != "before_commit" || killed {
				return nil
			}
			killed = true
			killer := maintenanceTestOpen(t, prefix, "split")
			defer killer.Close()
			var id uint64
			require.NoError(t, killer.client.QueryRow("SELECT ID FROM information_schema.PROCESSLIST WHERE USER='ops_maintenance' AND ID<>CONNECTION_ID()").Scan(&id))
			require.NoError(t, killer.gormDB.Exec(fmt.Sprintf("KILL CONNECTION %d", id)).Error)
			return nil
		}})
		require.True(t, killed)
		require.ErrorContains(t, e, "transaction aborted")
		var remaining int
		require.NoError(t, d.client.QueryRow("SELECT COUNT(*) FROM "+prefix+"item_embeddings").Scan(&remaining))
		require.Zero(t, remaining)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, e = d.RunEmbeddingMaintenance(ctx, plan, filepath.Join(t.TempDir(), "checkpoint"), false)
		require.Error(t, e)
	})
	for _, operation := range []string{"convert", "rehydrate"} {
		for _, stage := range []string{"initial_rename", "before_chunk", "before_commit", "after_commit", "before_rename", "after_rename"} {
			t.Run("crash_"+operation+"_"+stage, func(t *testing.T) {
				seed(t)
				p := plan
				p.RunID = operation + "-" + stage
				p.Operation = operation
				mode := "split"
				if operation == "rehydrate" {
					_, e := d.ConvertItemEmbeddings(t.Context(), []string{"0", "1", "2", "3", "4", "5", "6"})
					require.NoError(t, e)
					mode = "compatible"
					d.itemEmbeddingsMode = mode
				}
				path := filepath.Join(t.TempDir(), "checkpoint.json")
				raw, e := json.Marshal(p)
				require.NoError(t, e)
				exe, e := os.Executable()
				require.NoError(t, e)
				require.NoError(t, d.Close())
				cmd := exec.CommandContext(t.Context(), exe, "-test.run=^TestEmbeddingMaintenanceCrashChild$", "-test.v")
				cmd.Env = append(os.Environ(), "EMBEDDING_MAINTENANCE_CHILD=1", "EMBEDDING_MAINTENANCE_PLAN="+string(raw), "EMBEDDING_MAINTENANCE_STAGE="+stage, "EMBEDDING_MAINTENANCE_CHECKPOINT="+path)
				output, e := cmd.CombinedOutput()
				require.Error(t, e, "%s", output)
				var exit *exec.ExitError
				require.True(t, errors.As(e, &exit))
				require.Contains(t, e.Error(), "killed", "%s", output)
				d = maintenanceTestOpen(t, prefix, mode)
				hash := sha256.Sum256([]byte(p.Database + "\x00" + p.Prefix))
				lockName := "gorse-embedding-" + hex.EncodeToString(hash[:16])
				require.Eventually(t, func() bool {
					var owner sql.NullInt64
					err := d.client.QueryRow("SELECT IS_USED_LOCK(?)", lockName).Scan(&owner)
					return err == nil && !owner.Valid
				}, 5*time.Second, 10*time.Millisecond, "MySQL must finish rollback/release before resume")
				resume := stage != "initial_rename"
				if !resume {
					_, e := os.Stat(path)
					require.True(t, os.IsNotExist(e))
				}
				cp, e := d.RunEmbeddingMaintenance(t.Context(), p, path, resume)
				require.NoError(t, e)
				require.True(t, cp.Complete)
				var n int
				require.NoError(t, d.client.QueryRow("SELECT COUNT(*) FROM "+prefix+"item_embeddings").Scan(&n))
				if operation == "convert" {
					require.Equal(t, 7, n)
				} else {
					require.Zero(t, n)
				}
				var beforeFile, afterFile, ignoredA, ignoredB, ignoredC string
				var beforePos, afterPos int64
				require.NoError(t, d.client.QueryRow("SHOW MASTER STATUS").Scan(&beforeFile, &beforePos, &ignoredA, &ignoredB, &ignoredC))
				again, e := d.RunEmbeddingMaintenance(t.Context(), p, path, true)
				require.NoError(t, e)
				require.Equal(t, cp, again)
				require.NoError(t, d.client.QueryRow("SHOW MASTER STATUS").Scan(&afterFile, &afterPos, &ignoredA, &ignoredB, &ignoredC))
				require.Equal(t, beforeFile, afterFile)
				require.Equal(t, beforePos, afterPos, "completed replay must generate no binlog bytes")
				require.Equal(t, uint64(7), cp.ProcessedIDs)
				if operation == "convert" && stage == "before_chunk" {
					require.NoError(t, d.gormDB.Exec("UPDATE "+prefix+"items SET comment='changed' WHERE item_id='0'").Error)
					_, e = d.RunEmbeddingMaintenance(t.Context(), p, path, true)
					require.ErrorContains(t, e, "logical catalog changed")
					require.NoError(t, d.gormDB.Exec("UPDATE "+prefix+"items SET comment='' WHERE item_id='0'").Error)
				}
				d.itemEmbeddingsMode = "compatible"
				p.Operation = "rehydrate"
				p.RunID += "-rollback"
				cp, e = d.RunEmbeddingMaintenance(t.Context(), p, filepath.Join(t.TempDir(), "rollback.json"), false)
				require.NoError(t, e)
				require.True(t, cp.Complete)
				require.NoError(t, d.client.QueryRow("SELECT COUNT(*) FROM "+prefix+"item_embeddings").Scan(&n))
				require.Zero(t, n)
				d.itemEmbeddingsMode = "split"
			})
		}
	}
	require.NoError(t, d.Close())
}
