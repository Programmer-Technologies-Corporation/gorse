package data

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"gorm.io/gorm"
	"gorm.io/gorm/logger"
)

// EmbeddingMaintenancePlan is an explicit, expiring offline maintenance scope.
// The caller must use a dedicated connection pool, an approved image/secret
// fence, and execution in the exact MySQL mount namespace. This
// runner never creates schema, changes accounts, or unlocks/restarts writers.
type EmbeddingMaintenancePlan struct {
	RunID              string    `json:"run_id"`
	ManifestSHA256     string    `json:"manifest_sha256"`
	ServerUUID         string    `json:"server_uuid"`
	MaintenanceAccount string    `json:"maintenance_account"`
	Database           string    `json:"database"`
	Prefix             string    `json:"prefix"`
	Operation          string    `json:"operation"`
	ExpiresUTC         time.Time `json:"expires_utc"`
	DataMount          string    `json:"data_mount"`
	// Optional extra absolute storage paths to reserve. MySQL data, binlog,
	// temp, undo, redo and tablespace paths are discovered and checked as well.
	StorageMounts        []string `json:"storage_mounts"`
	FloorBytes           uint64   `json:"floor_bytes"`
	RollbackReserveBytes uint64   `json:"rollback_reserve_bytes"`
	MaxCatalogJSONBytes  uint64   `json:"max_catalog_json_bytes"`
	MaxChunkJSONBytes    uint64   `json:"max_chunk_json_bytes"`
	ChunkSize            int      `json:"chunk_size"`
}

type EmbeddingMaintenanceCheckpoint struct {
	Version       int    `json:"version"`
	PlanSHA256    string `json:"plan_sha256"`
	LogicalSHA256 string `json:"logical_sha256"`
	LastID        string `json:"last_id"`
	Chunks        uint64 `json:"chunks"`
	ProcessedIDs  uint64 `json:"processed_ids"`
	Complete      bool   `json:"complete"`
}

// Hooks are unexported fault injection points, never flags in the operator CLI.
type embeddingMaintenanceHooks struct {
	stage func(string) error
	free  func(string) (uint64, error)
}

func (d *SQLDatabase) RunEmbeddingMaintenance(ctx context.Context, p EmbeddingMaintenancePlan, checkpoint string, resume bool) (EmbeddingMaintenanceCheckpoint, error) {
	return d.runEmbeddingMaintenance(ctx, p, checkpoint, resume, embeddingMaintenanceHooks{})
}

func (d *SQLDatabase) runEmbeddingMaintenance(ctx context.Context, p EmbeddingMaintenancePlan, path string, resume bool, h embeddingMaintenanceHooks) (cp EmbeddingMaintenanceCheckpoint, err error) {
	fail := func(message string) (EmbeddingMaintenanceCheckpoint, error) { return cp, errors.New(message) }
	if d.driver != MySQL || !d.itemEmbeddingsEnabled() || p.Prefix != string(d.TablePrefix) || p.RunID == "" || len(p.ManifestSHA256) != 64 || p.ServerUUID == "" || p.Database == "" || p.ChunkSize < 1 || p.ChunkSize > 100 || p.MaxChunkJSONBytes == 0 || p.MaxCatalogJSONBytes == 0 || p.FloorBytes < 2<<30 || p.RollbackReserveBytes == 0 || len(p.StorageMounts) == 0 || p.DataMount == "" {
		return fail("invalid maintenance plan")
	}
	if _, err = hex.DecodeString(p.ManifestSHA256); err != nil {
		return fail("invalid manifest digest")
	}
	if !filepath.IsAbs(p.DataMount) {
		return fail("data mount must be absolute")
	}
	for _, path := range p.StorageMounts {
		if !filepath.IsAbs(path) {
			return fail("storage paths must be absolute")
		}
	}
	if !strings.HasSuffix(p.MaintenanceAccount, "@localhost") || strings.HasPrefix(p.MaintenanceAccount, "root@") || d.mysqlNetwork != "unix" || !filepath.IsAbs(d.mysqlAddress) {
		return fail("a dedicated non-root localhost maintenance account and absolute Unix socket are required")
	}
	if p.MaxCatalogJSONBytes > (^uint64(0)-(64<<20))/8 || p.RollbackReserveBytes < 8*p.MaxCatalogJSONBytes+(64<<20) {
		return fail("rollback reserve is below the conservative catalog budget")
	}
	if p.Operation != "convert" && p.Operation != "rehydrate" {
		return fail("invalid maintenance operation")
	}
	if p.Operation == "convert" && d.itemEmbeddingsMode != "split" || p.Operation == "rehydrate" && d.itemEmbeddingsMode != "compatible" {
		return fail("maintenance mode mismatch")
	}
	raw, _ := json.Marshal(p)
	hash := sha256.Sum256(raw)
	planHash := hex.EncodeToString(hash[:])
	if resume {
		b, e := os.ReadFile(path)
		if e != nil || json.Unmarshal(b, &cp) != nil || cp.Version != 3 || cp.PlanSHA256 != planHash || len(cp.LogicalSHA256) != 64 {
			return fail("checkpoint missing, corrupt or for another plan")
		}
	} else {
		if _, e := os.Lstat(path); !os.IsNotExist(e) {
			return fail("checkpoint already exists or cannot be inspected")
		}
		cp = EmbeddingMaintenanceCheckpoint{Version: 3, PlanSHA256: planHash}
	}
	conn, e := d.client.Conn(ctx)
	if e != nil {
		return fail("maintenance connection failed")
	}
	defer conn.Close()
	// Use this same pinned MySQL session for the advisory lock and every chunk.
	// A killed connection cannot reconnect and silently reacquire ownership.
	db := *d
	db.gormDB = d.gormDB.Session(&gorm.Session{NewDB: true, Context: ctx, Logger: logger.Discard})
	db.gormDB.Statement.ConnPool = conn
	lockHash := sha256.Sum256([]byte(p.Database + "\x00" + p.Prefix))
	lockName := "gorse-embedding-" + hex.EncodeToString(lockHash[:16])
	var acquired sql.NullInt64
	if e = conn.QueryRowContext(ctx, "SELECT GET_LOCK(?,0)", lockName).Scan(&acquired); e != nil || !acquired.Valid || acquired.Int64 != 1 {
		return fail("another maintenance runner owns the database scope")
	}
	defer func() {
		releaseCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_, _ = conn.ExecContext(releaseCtx, "DO RELEASE_LOCK(?)", lockName)
	}()
	free := h.free
	if free == nil {
		free = embeddingFilesystemFree
	}
	guard := func(tx *gorm.DB) error {
		if !time.Now().UTC().Before(p.ExpiresUTC) {
			return errors.New("maintenance plan expired")
		}
		var identity struct {
			UUID      string
			DB        string
			Isolation string
			Owned     bool
		}
		if tx.Raw("SELECT @@server_uuid AS uuid,DATABASE() AS db,@@transaction_isolation AS isolation,COALESCE(IS_USED_LOCK(?)=CONNECTION_ID(),0) AS owned", lockName).Scan(&identity).Error != nil || identity.UUID != p.ServerUUID || identity.DB != p.Database || !identity.Owned || identity.Isolation == "READ-UNCOMMITTED" {
			return errors.New("database identity, isolation or lock changed")
		}
		// Direct PROCESS is deliberately required. A partial process list must
		// never be mistaken for proof that all writers have drained.
		var process string
		var account string
		if tx.Raw("SELECT CURRENT_USER()").Scan(&account).Error != nil || account != p.MaintenanceAccount {
			return errors.New("maintenance account identity mismatch")
		}
		if tx.Raw("SELECT Process_priv FROM mysql.user WHERE CONCAT(User,'@',Host)=CURRENT_USER()").Scan(&process).Error != nil || process != "Y" {
			return errors.New("direct PROCESS privilege and account visibility required")
		}
		var unlocked, sessions, replication int64
		var scheduler string
		if tx.Raw("SELECT COUNT(*) FROM mysql.user WHERE CONCAT(User,'@',Host)<>CURRENT_USER() AND account_locked<>'Y'").Scan(&unlocked).Error != nil || unlocked != 0 {
			return errors.New("all other MySQL accounts must be locked")
		}
		if tx.Raw("SELECT COUNT(*) FROM information_schema.PROCESSLIST WHERE ID<>CONNECTION_ID() ").Scan(&sessions).Error != nil || sessions != 0 {
			return errors.New("unexpected MySQL session; writer barrier not established")
		}
		if tx.Raw("SELECT @@GLOBAL.event_scheduler").Scan(&scheduler).Error != nil || (scheduler != "OFF" && scheduler != "DISABLED") {
			return errors.New("MySQL event scheduler must be disabled for the writer barrier")
		}

		if tx.Raw("SELECT COUNT(*) FROM performance_schema.replication_connection_configuration").Scan(&replication).Error != nil || replication != 0 {
			return errors.New("replication must be assessed outside this offline runner")
		}
		auto, e := os.ReadFile(filepath.Join(p.DataMount, "auto.cnf"))
		if e != nil || !strings.Contains(string(auto), "server-uuid="+p.ServerUUID+"\n") {
			return errors.New("data mount does not match MySQL server identity")
		}
		var paths struct {
			DataDir, Binlog, TmpDir, UndoDir, RedoDir, TempTablespaces string
			PIDFile                                                    string `gorm:"column:pid_file"`
			Socket                                                     string
		}
		var durable bool
		if tx.Raw("SELECT @@log_bin AND @@SESSION.sql_log_bin AND @@SESSION.binlog_format='ROW' AND @@GLOBAL.binlog_format='ROW' AND @@sync_binlog=1 AND @@innodb_flush_log_at_trx_commit=1").Scan(&durable).Error != nil || !durable {
			return errors.New("expected durable binary logging is not enabled")
		}
		if tx.Raw("SELECT @@datadir AS data_dir,@@log_bin_basename AS binlog,@@tmpdir AS tmp_dir,@@innodb_undo_directory AS undo_dir,@@innodb_log_group_home_dir AS redo_dir,@@innodb_temp_tablespaces_dir AS temp_tablespaces,@@pid_file AS pid_file,@@socket AS socket").Scan(&paths).Error != nil || filepath.Clean(paths.DataDir) != filepath.Clean(p.DataMount) || !filepath.IsAbs(paths.PIDFile) || paths.Socket != d.mysqlAddress {
			return errors.New("runner must share the verified MySQL storage paths")
		}
		if e = verifyEmbeddingMySQLNamespace(paths.PIDFile); e != nil {
			return e
		}
		if !filepath.IsAbs(paths.Binlog) || !filepath.IsAbs(paths.TmpDir) {
			return errors.New("unresolved MySQL binary log or temporary storage")
		}
		mounts := append([]string(nil), p.StorageMounts...)
		mounts = append(mounts, paths.DataDir, filepath.Dir(paths.Binlog))
		var extra struct {
			General, Slow                                bool
			GeneralFile, SlowFile, Doublewrite, DataHome string
		}
		if tx.Raw("SELECT @@general_log AS general,@@slow_query_log AS slow,@@general_log_file AS general_file,@@slow_query_log_file AS slow_file,COALESCE(@@innodb_doublewrite_dir,'') AS doublewrite,COALESCE(@@innodb_data_home_dir,'') AS data_home").Scan(&extra).Error != nil {
			return errors.New("additional MySQL storage paths cannot be verified")
		}
		if extra.General || extra.Slow {
			return errors.New("general and slow query logging must be off for this bounded offline runner")
		}
		if extra.Doublewrite != "" && !filepath.IsAbs(extra.Doublewrite) && extra.DataHome != "" {
			return errors.New("relative doublewrite directory with explicit data home is not qualified")
		}
		extra.Doublewrite = embeddingDoublewritePath(paths.DataDir, extra.DataHome, extra.Doublewrite)
		mounts = append(mounts, extra.Doublewrite)
		for _, path := range append(strings.Split(paths.TmpDir, ":"), paths.UndoDir, paths.RedoDir, paths.TempTablespaces) {
			if path == "" {
				return errors.New("unresolved MySQL storage path")
			}
			if !filepath.IsAbs(path) {
				path = filepath.Join(paths.DataDir, path)
			}
			mounts = append(mounts, path)
		}
		// Include every InnoDB data/undo file (including external tablespaces).
		// Stat the actual file, not just its parent, to detect bind mounts.
		var files []string
		if tx.Raw("SELECT FILE_NAME FROM information_schema.FILES WHERE ENGINE='InnoDB' AND FILE_NAME IS NOT NULL").Scan(&files).Error != nil || len(files) == 0 {
			return errors.New("InnoDB storage paths cannot be verified")
		}
		for _, path := range files {
			if !filepath.IsAbs(path) {
				path = filepath.Join(paths.DataDir, path)
			}
			mounts = append(mounts, path)
		}
		redoRoot := paths.RedoDir
		if !filepath.IsAbs(redoRoot) {
			redoRoot = filepath.Join(paths.DataDir, redoRoot)
		}
		redo := filepath.Join(redoRoot, "#innodb_redo")
		if _, e := os.Stat(redo); e == nil {
			mounts = append(mounts, redo)
		} else if !os.IsNotExist(e) {
			return errors.New("redo storage cannot be inspected")
		}
		// 8x the bounded chunk JSON plus a fixed allowance is an intentionally
		// conservative local guard, not a substitute for the approved full budget.
		if p.MaxChunkJSONBytes > (^uint64(0)-p.FloorBytes)/8 || p.RollbackReserveBytes > ^uint64(0)-p.FloorBytes-8*p.MaxChunkJSONBytes || p.FloorBytes+p.RollbackReserveBytes+8*p.MaxChunkJSONBytes > ^uint64(0)-(64<<20) {
			return errors.New("capacity plan overflow")
		}
		required := p.FloorBytes + p.RollbackReserveBytes + 8*p.MaxChunkJSONBytes + (64 << 20)
		for _, mount := range mounts {
			available, e := free(mount)
			if e != nil || available < required {
				return errors.New("insufficient verified filesystem reserve")
			}
		}
		return ctx.Err()
	}
	if e = guard(db.gormDB.WithContext(ctx)); e != nil {
		return cp, e
	}
	if e = db.verifyItemEmbeddingsSchema(); e != nil {
		return fail("embedding schema preflight failed")
	}
	var triggers int64
	if db.gormDB.Raw("SELECT COUNT(*) FROM information_schema.TRIGGERS WHERE TRIGGER_SCHEMA=DATABASE() AND EVENT_OBJECT_TABLE IN (?,?,?)", d.ItemsTable(), d.itemEmbeddingsTable(), string(d.TablePrefix)+"item_view_counts").Scan(&triggers).Error != nil || triggers != 0 {
		return fail("unexpected triggers in maintenance tables")
	}
	base, aux := mysqlIdentifier(d.ItemsTable()), mysqlIdentifier(d.itemEmbeddingsTable())
	var orphans int64
	if db.gormDB.WithContext(ctx).Raw("SELECT COUNT(*) FROM "+aux+" e LEFT JOIN "+base+" i ON i.item_id=e.item_id WHERE i.item_id IS NULL").Scan(&orphans).Error != nil || orphans != 0 {
		return fail("auxiliary table missing or orphaned")
	}
	var size uint64
	if db.gormDB.WithContext(ctx).Raw("SELECT COALESCE(SUM(JSON_STORAGE_SIZE(labels)+COALESCE(OCTET_LENGTH(CAST(JSON_EXTRACT(labels,'$.embedding') AS CHAR CHARACTER SET utf8mb4)),0)),0)+(SELECT COALESCE(SUM(JSON_STORAGE_SIZE(embedding)+OCTET_LENGTH(embedding_json)),0) FROM "+aux+") FROM "+base).Scan(&size).Error != nil || size > p.MaxCatalogJSONBytes {
		return fail("catalog exceeds approved JSON size budget")
	}
	digest := func() (string, error) {
		rows, e := conn.QueryContext(ctx, "SELECT item_id,CAST(JSON_ARRAY(is_hidden,categories,time_stamp,"+db.itemEmbeddingLabelsExpression()+",comment) AS CHAR CHARACTER SET utf8mb4) FROM "+base+" ORDER BY item_id")
		if e != nil {
			return "", e
		}
		defer rows.Close()
		sum := sha256.New()
		for rows.Next() {
			var id, value []byte
			if e = rows.Scan(&id, &value); e != nil {
				return "", e
			}
			for _, b := range [][]byte{id, value} {
				_ = binary.Write(sum, binary.LittleEndian, uint64(len(b)))
				_, _ = sum.Write(b)
			}
		}
		if e = rows.Err(); e != nil {
			return "", e
		}
		return hex.EncodeToString(sum.Sum(nil)), nil
	}
	current, e := digest()
	if e != nil {
		return fail("logical catalog verification failed")
	}
	if resume {
		if current != cp.LogicalSHA256 {
			return fail("logical catalog changed since checkpoint")
		}
	} else {
		cp.LogicalSHA256 = current
		if e = writeEmbeddingCheckpoint(path, cp, h.stage); e != nil {
			return cp, e
		}
	}
	for !cp.Complete {
		if e = guard(db.gormDB.WithContext(ctx)); e != nil {
			return cp, e
		}
		query := "SELECT item_id,JSON_STORAGE_SIZE(labels)+COALESCE(OCTET_LENGTH(CAST(JSON_EXTRACT(labels,'$.embedding') AS CHAR CHARACTER SET utf8mb4)),0)+COALESCE((SELECT JSON_STORAGE_SIZE(embedding)+OCTET_LENGTH(embedding_json) FROM " + aux + " e WHERE e.item_id=" + base + ".item_id),0) AS bytes FROM " + base
		args := []any{}
		if cp.Chunks > 0 {
			query += " WHERE item_id>?"
			args = append(args, cp.LastID)
		}
		query += " ORDER BY item_id LIMIT ?"
		args = append(args, p.ChunkSize)
		var batch []struct {
			ItemID string `gorm:"column:item_id"`
			Bytes  uint64
		}
		if e = db.gormDB.WithContext(ctx).Raw(query, args...).Scan(&batch).Error; e != nil {
			return fail("maintenance keyset read failed")
		}
		if len(batch) == 0 {
			break
		}
		ids := make([]string, 0, len(batch))
		var chunkBytes uint64
		for _, row := range batch {
			if row.Bytes > p.MaxChunkJSONBytes {
				return fail("single row exceeds approved chunk budget")
			}
			if chunkBytes > p.MaxChunkJSONBytes-row.Bytes {
				break
			}
			ids = append(ids, row.ItemID)
			chunkBytes += row.Bytes
		}
		if h.stage != nil {
			if e = h.stage("before_chunk"); e != nil {
				return cp, e
			}
		}
		checks := 0
		transactionGuard := func(tx *gorm.DB) error {
			if e := guard(tx); e != nil {
				return e
			}
			checks++
			if h.stage != nil && checks%2 == 0 {
				return h.stage("before_commit")
			}
			return nil
		}
		_, e := db.changeItemEmbeddingRepresentationGuarded(ctx, ids, p.Operation == "rehydrate", transactionGuard)
		if e != nil {
			return fail("maintenance transaction aborted; resume the last durable checkpoint")
		}
		if h.stage != nil {
			if e = h.stage("after_commit"); e != nil {
				return cp, e
			}
		}
		cp.LastID = ids[len(ids)-1]
		cp.Chunks++
		cp.ProcessedIDs += uint64(len(ids))
		if e = writeEmbeddingCheckpoint(path, cp, h.stage); e != nil {
			return cp, e
		}
	}
	current, e = digest()
	if e != nil || current != cp.LogicalSHA256 {
		return fail("final logical digest mismatch; keep writer barrier active")
	}
	var remaining int64
	query := "SELECT COUNT(*) FROM " + aux
	if p.Operation == "convert" {
		query = "SELECT COUNT(*) FROM " + base + " WHERE JSON_TYPE(labels)='OBJECT' AND JSON_CONTAINS_PATH(labels,'one','$.embedding')"
	}
	if db.gormDB.WithContext(ctx).Raw(query).Scan(&remaining).Error != nil || remaining != 0 {
		return fail("maintenance scan left unprocessed representations")
	}
	if e = guard(db.gormDB.WithContext(ctx)); e != nil {
		return cp, e
	}
	if cp.Complete {
		return cp, nil
	}
	cp.Complete = true
	e = writeEmbeddingCheckpoint(path, cp, h.stage)
	return cp, e
}

// MySQL defaults doublewrite storage to innodb_data_home_dir, then datadir.
// Explicit relative names without '.', '#' or '/' receive a '#' prefix.
func embeddingDoublewritePath(dataDir, dataHome, configured string) string {
	path := configured
	if path == "" {
		path = dataHome
		if path == "" {
			path = dataDir
		}
	} else if !strings.ContainsAny(path[:1], ".#/") {
		path = "#" + path
	}
	if !filepath.IsAbs(path) {
		path = filepath.Join(dataDir, path)
	}
	return filepath.Clean(path)
}

func writeEmbeddingCheckpoint(path string, cp EmbeddingMaintenanceCheckpoint, stage func(string) error) error {
	// Atomic replacement and directory fsync are required; unsupported platforms
	// refuse rather than claiming a crash-durable checkpoint.
	if !embeddingCheckpointSupported() {
		return errors.New("durable maintenance checkpoints require Linux")
	}
	b, e := json.Marshal(cp)
	if e != nil {
		return e
	}
	f, e := os.CreateTemp(filepath.Dir(path), ".embedding-checkpoint-")
	if e != nil {
		return errors.New("cannot create checkpoint temporary file")
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if _, e = f.Write(b); e == nil {
		e = f.Sync()
	}
	closeErr := f.Close()
	if e != nil || closeErr != nil {
		return errors.New("checkpoint write or sync failed")
	}
	if stage != nil {
		if e = stage("before_rename"); e != nil {
			return e
		}
	}
	if e = os.Rename(tmp, path); e != nil {
		return errors.New("checkpoint atomic replacement failed")
	}
	if stage != nil {
		if e = stage("after_rename"); e != nil {
			return e
		}
	}
	directory, e := os.Open(filepath.Dir(path))
	if e != nil {
		return errors.New("cannot open checkpoint directory")
	}
	defer directory.Close()
	if directory.Sync() != nil {
		return errors.New("checkpoint directory sync failed")
	}
	return nil
}

// DecodeEmbeddingMaintenancePlan rejects trailing data and unknown fields.
func DecodeEmbeddingMaintenancePlan(r io.Reader) (EmbeddingMaintenancePlan, error) {
	var p EmbeddingMaintenancePlan
	dec := json.NewDecoder(io.LimitReader(r, 1<<20))
	dec.DisallowUnknownFields()
	if e := dec.Decode(&p); e != nil {
		return p, fmt.Errorf("invalid maintenance plan JSON")
	}
	var extra any
	if dec.Decode(&extra) != io.EOF {
		return p, errors.New("trailing maintenance plan data")
	}
	return p, nil
}
