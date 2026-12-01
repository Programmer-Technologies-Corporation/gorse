# Optional MySQL item embedding storage

This local candidate keeps the public Item/labels API unchanged. It requires the
existing coordinated count layout and READ COMMITTED or stronger isolation.
It does not change binlog settings, retention, durability, or model parameters.

`database.mysql.item_embeddings_mode` defaults to `off`:

* `off`: existing layout. Init refuses to proceed if auxiliary embeddings exist.
  This check only protects processes that call Init; it is not a fleet fence.
* `compatible`: read both representations; changed full replacements write
  inline and clear old auxiliary data. Existing converted rows remain readable.
* `split`: split newly inserted items and genuinely changed full replacements.
  Count-only and suppressed projections never cause conversion. Embedding-only
  updates to already converted items leave the base row unchanged.
  Metadata-only and unrelated-label patches preserve native legacy inline
  vectors; explicit vector changes or the maintenance runner can convert them.

These modes are not an authorization or a fence against old binaries. Do not
enable conversion until all readers/writers are compatible, a technical fence
has been verified, external readers and search columns are inventoried, and
migration plus rollback space is reserved. A coordinated credential/session and
deployment restriction is one possible fence; it requires separate approval.
This candidate requires the `embedding-cache-v1` capability on every master RPC
(unary and streaming), before registration or returning Config. The gate uses
the startup database configuration. Database configuration changes require a
coordinated full-stack restart. A separate `GORSE_DATA_STORE_FILE` secret channel
is unknown to old binaries; the legacy DSN must refer to a verified retired
account. Pin compatible image IDs across every deploy/rollback path. The public
capability marker is not authentication or a replacement for private RPC access.
Locking the old account must be paired with terminating its existing sessions.
Old binaries cannot read converted rows and can resurrect stale vectors.

The auxiliary table has the same ID/collation as items, an authoritative JSON
NOT NULL embedding, a stored generated LONGTEXT utf8mb4_bin read cache, and a
cascading foreign key. MySQL generates the text from the native JSON value in
the same row transaction. Reads select this text; reconstruction, comparison,
conversion and rollback always use native JSON. Neither raw client text nor
reparsed serialized JSON preserves every native MySQL floating-point value.
Metadata-only and unrelated-label patches avoid round-tripping vectors through
text, including legacy inline rows. Identical unrelated-label patches produce
no vector writes. Explicit full vector replacements keep existing input semantics. Init verifies
the exact generated expression and stored-column type and rejects earlier
experimental layouts instead of silently altering them. SQL NULL/no row means no embedding key; JSON null is a
present key. Inline values win during compatibility. Reads retrieve base labels,
count and auxiliary vector in one statement, and an internal Go projection
assembles labels. This avoids repeated MySQL reconstruction of large JSON while
retaining a single committed snapshot. The internal projection is never exposed
through public JSON. ID-only reads omit the auxiliary expression.

Full and partial writers lock the base row first. Batches lock IDs in sorted
order before reading auxiliary values, including under REPEATABLE READ. All
representations commit together. Full replacements clear omitted embeddings;
patch removal invalidates them; independent patches retain the source projection
fingerprint. Native MySQL JSON equality suppresses unchanged vector writes.
Ordinary and Twitch batches preserve duplicate-ID-first-wins semantics. Separate
base/vector/count writes are batched within the same transaction when possible.

Search reconciliation rejects full-label and embedding search fields because the
existing generated search column only reads base labels. Use explicit stable
fields such as comment or creatorName. Logical exports must use GetItemStream or
other logical reads, and physical dumps must include the auxiliary table. The
candidate does not create or copy any production backups or binlog payloads.

The `gorse-embedding-maintenance` CLI performs explicit offline conversion or
rehydration. The public library runner requires a dedicated connection pool;
primitive conversion adapters exist only in test binaries. The CLI requires an
expiring plan, the actual protected root-owned manifest, a private DSN file,
and a Linux checkpoint path. It pins one MySQL session/advisory lock, verifies
server UUID/database/schema, rejects other unlocked accounts or sessions,
requires PROCESS visibility and disabled events, and checks ROW logging/durability
without changing them. General and slow query logs must be off for this runner.
Use a dedicated non-root localhost maintenance principal and prove
an authorized account-unlock/recovery path before locking the other accounts.
The runner never grants privileges or establishes that external barrier.

Connect through the local absolute Unix socket matching `@@socket`. Execute
inside the exact MySQL container as an OS user able to inspect mysqld's
mount namespace and data files. UUID plus kernel mount-namespace checks prevent
mistaking a sidecar's free space for MySQL's. The runner measures actual data,
binlog, temp, undo, redo, doublewrite and tablespace paths around each transaction.
MySQL's default doublewrite directory resolves through innodb_data_home_dir to
datadir; explicitly named relative directories follow MySQL's '#' prefix rule.
A relative doublewrite directory combined with an explicit data home is refused
until that non-default layout is independently qualified.
See [MySQL doublewrite storage](https://dev.mysql.com/doc/refman/8.0/en/innodb-doublewrite-buffer.html).
Catalog/chunk budgets include text bytes and serialized inline vectors; the
constant rollback reserve is at least eight times the approved catalog-byte cap
plus 64 MiB, with a separate 2 GiB floor and per-chunk allowance. These are
conservative abort thresholds, not proven production sizing bounds.

Chunks use indexed keyset ordering and at most 100 IDs, with an additional byte
cap. Conflicts abort the transaction. Checkpoints are written only after commit
using temp-file fsync, rename and directory fsync; version-3 checkpoints include
digests of all base metadata and native labels. Logical digests and remaining
representations are rechecked on resume, including a completed checkpoint.
Crash after commit but before checkpoint safely replays the chunk. A killed
connection cannot reconnect under its old advisory lock. Wait for MySQL's
rollback and lock release before resuming. An expired plan needs a newly approved
plan/checkpoint and an idempotent rescan from the beginning. The manifest must
have protected root-owned ancestors and no symlinks. The DSN file must be owned
by root or the runner OS user, with no group/world permissions, and readable by
that runner. It is intentionally distinct from the runtime application secret.

The runner does not create schema, lock/unlock accounts, stop services, deploy,
or purge anything. Keep the barrier until final logical verification and an
empty auxiliary table before allowing old binaries after rehydration. Logical
exports must include vectors; physical dumps must include both tables. Allocated
InnoDB files do not shrink automatically. Prefer lazy conversion of hot rows to
an eager full-catalog rewrite; the generated cache also has storage/write costs
that must be included in migration and rollback budgets.

Local qualification uses disposable MySQL 8.0.32 with ROW/FULL logging. The
integration tests cover mixed/legacy JSON, source projections, counts, full-text
search, streaming, failure/connection loss, rollback conflicts, and concurrent
writers under all three supported isolation levels. HTTP tests exercise actual
Twitch/YouTube vectors and recommendation neighbors. The opt-in 5,000-item workload
uses synthetic 256-dimensional vectors, varied metadata, missing vectors, hidden
items and a stored generated search column. It measures actual Gorse reads and
write bytes, not a promised whole-server percentage. Production sizing, deployed
isolation and technical fencing remain release gates. Local process-crash tests
cover insert/conversion/rehydration and a fresh streamed synthetic logical restore;
they do not certify host power loss or a whole-application production restore.
This work does not authorize publishing or deployment.
