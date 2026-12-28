# VideoHub fork of Gorse

This branch (`videohub`) carries the changes VideoHub needs on top of upstream
`gorse-io/gorse` `master`. The `[videohub]` section controls additional
item endpoints, incremental indexing, embedding validation and
query limits. Storage correctness fixes, panic boundaries and metrics apply
to all deployments.

## Branch layout and syncing with upstream

| Branch     | Purpose                                                     |
|------------|-------------------------------------------------------------|
| `master`   | mirror of upstream `master`, never carries VideoHub commits |
| `videohub` | upstream commits + the commits described here               |

The repository's ruleset requires linear history and forbids force pushes on
every branch, so `videohub` can neither merge upstream nor be rebased onto it.
Cherry-pick compatible commits with `-x` on a topic branch. For partial ports,
record the PR, source commit and reasons for the differences. Use **Rebase and
merge** to preserve the individual commits.

### Review through `4598cf33`

Last upstream commit reviewed is `4598cf33881d90d994be22915613a31d87be6921`
(#1450). The range `24e22a8..4598cf33` contains 25 commits. We cherry-picked
16 with fork-specific adjustments where needed, adapted seven separately and
left two out. This is a selective sync, so a commit absent from Git ancestry
may already be covered here.

| Upstream | Decision and effect |
|---|---|
| #1422 | Removed the unused `common/ann` package. Production HNSW is in `storage/vectors`. |
| #1429, #1450 | Kept the computation graph alive through backpropagation and scheduled batch matrix products in contiguous ranges using the existing float32 tensors. |
| #1431, #1438 | Rejected malformed LibFM records and corrected the ARM64 Euclidean routine's stack frame. |
| #1420 | Reported completion once after the worker span ends, including on cancellation. Each progress RPC has its own `master.meta_timeout`. A blocked report cannot back up user jobs. |
| #1426, #1433 | Installed QEMU through APT and updated the Redis cluster test fixture for Redis 8.12. |
| #1416, #1417 | Added Qdrant, Milvus and Weaviate connection options, including authentication and TLS. Credentials in connection strings are masked. Retained the fork's CI cache. |
| #1428, #1448, #1449 | Added Go client JSONL import/export, selectable test image tags and feedback label round-trip coverage. |
| #1437 | Moved seeded sampling to `math/rand/v2` PCG. Repeating a seed is deterministic within this version. Old seeds yield different samples and can change training results. The HNSW graph generator is unchanged. |
| #1442 | Restored staticcheck defaults, updated gRPC dialing and removed the deprecated Zipkin exporter. Use `otlp` or `otlphttp`. Explicit GCS credential files are treated as service accounts. |
| #1454 | Standardized cosine similarity across vector backends. Existing Euclidean collections keep their scoring convention. |
| #1421 `2145bd05` | **Adapted.** Set `RestServer.OnRequest` and `Master.OnSnapshot` before serving to opt into typed events. Callbacks run inline and should return quickly. Unobserved requests need no counting wrapper or goroutine. Unobserved dataset loads skip the deep-size walks. Kept `runTask` panic recovery. |
| #1432 `a39ae501`, #1441 `275d7b43` | **Adapted the refresh optimization.** Compare unchanged vectors cheaply in HNSW. Continue scanning and cleaning item and user collections every cycle. A separate `UpdateAt` checkpoint can skip late commits, removed embeddings, deletes and writes lost in a snapshot rollback. VideoHub uses feedback-based user similarity. |
| #1443 `160949ec` | **Adapted.** Read stored item embeddings only on index misses. Batch feedback sources and share misses within a worker cycle. Keep the indexed path for user neighbors. |
| #1451 `c7edaec9` | **Adapted.** Return 404 on a missing row and 400 for an invalid patch. Preserve the locked, top-level item label merge and ordinary PATCH replacement semantics. Avoid an unlocked read/modify/write for nested JSON. |
| #1401 `e0ae4aa8` | **Adapted.** Normalize backend scores and test distance handling. Preserve negative squared Euclidean store scores and the positive candidate weights described below. Qdrant and Weaviate coalesce metric lookups, invalidate on local changes or query errors and refresh after one minute to observe external replacements. |
| #1455 `81e5cabc` | **Benchmark only.** Compare cosine and production scoring on identical candidate samples. Keep Euclidean weights for serving and training inputs. |
| #1398 `199f79e6` | **Deferred.** The new tensor API and protobuf representation support storage-only FP16. The upstream AFM still computes in float32. The fork already stores item embeddings as FP16. No training or serving path uses the new conversion. |
| #1445 `fc915641` | **Omitted.** These Windows publishing jobs belong to the upstream Docker Hub release workflow. VideoHub builds Linux AMD64 and ARM64 images from `gorse-images/Dockerfile`. |

### Rollout

1. Publish the fork commit before distributing the VideoHub submodule pin.
   Build all three Linux images from the same revision.
2. Upgrade the master first. The internal `ItemPatch.categories_set` field
   distinguishes an empty category array from an omitted field. The new
   `Meta.item_index_building` field tells workers when to defer offline ranking.
3. Upgrade the server and worker. Check `/api/health/ready` on each node
   and verify that the worker completes a recommendation pass after indexing.
4. Upgrade the VideoHub caller. `HideItemAsync` sends only the hidden flag
   and uses the PATCH 404 to identify a missing item.

No database migration, model conversion or HNSW snapshot conversion is
required. VideoHub already uses the OTLP setting with tracing disabled.

### Previous review through `24e22a8`

The following compatible changes after the previous `bc8ca79`
checkpoint are included, with their original commits recorded by `cherry-pick
-x`: `fe13232` (batch AFM materialization), `dc18f93` (pipelined Redis score
scans), `37ee00e` (direct feedback-item lookup), `882f428` (compact item
embeddings during dataset loading), `a9a3c1c` (dashboard secret redaction), and
`c2b2278` (thread-safe feedback counts).

The selected changes keep three fork contracts: `hnsw://` filesystem URLs pass
through dashboard redaction while every credential is fully masked; item-label
arrays remain in their original numeric form when a non-personalized expression
can read them (the compact FP16 form is retained when no such recommender is
configured); and cache garbage collection stages and deduplicates whole-subset
deletions until after a pipelined Redis scan completes.

The remaining commits through that review checkpoint are intentionally not an
implicit upgrade backlog. In particular, the xvec HNSW/index-preparation chain
overlaps this fork's production `hnsw://` store and existing optimize/dedup
hooks; the decision/external-ranker features are not used by VideoHub's local FM
ranker; item/user `UpdateAt`, ClickHouse removal, the CLI split and later build
pipeline changes alter storage, API or release contracts without a current
VideoHub benefit. Re-evaluate skipped commits individually against the active
configuration rather than cherry-picking a contiguous range.

```bash
git fetch upstream
git checkout master && git merge --ff-only upstream/master && git push origin master
git checkout -b sync-upstream videohub
git log --reverse --oneline <last upstream commit reviewed>..upstream/master
# Review dependencies and VideoHub contracts, then cherry-pick selected commits.
git cherry-pick -x <compatible upstream commit>...
go build ./... && go test ./config/ ./logics/ ./server/ ./worker/ ./master/ ./model/ctr/ ./storage/... ./common/floats/
# update "Last upstream commit reviewed" and the selected/deferred rationale above
```

### Where the fork extends upstream

Most additions are in these files.

- `config/config.go` `VideoHubConfig` (plus the `[videohub]` block in `config/config.toml`)
- `logics/item_to_item_incremental.go`
- `server/videohub.go`
- `worker/guard.go`
- `master/guard.go`
- `model/ctr/metrics.go`
- `storage/cache/redis_memory.go`
- `storage/scheme_videohub.go`, `storage/vectors/hnsw_*.go` (the `hnsw://` vector store)
- `common/floats/floats_videohub.go` (allocation-free FP16 helpers)

The following entry points also carry fork changes.

- `server/rest.go` applies the query limit, registers the fork routes, validates
  embeddings, and coordinates persistence, visibility and vector publication.
- `worker/pipeline.go` isolates failures per user, shares the embedding cache
  and falls back to unranked candidates when ranking fails.
- `worker/worker.go` bounds progress reports and cancels offline work at shutdown.
- `worker/metadata.go` pins settings, stores, worker membership and models for
  each run. It updates model ID gauges only when replacing or clearing models.
- `storage/vectors/proxy.go`: `toStatus`/`fromStatus` carry `storage.ErrNotFound`, `ErrAlreadyExists` and `ErrNotSupported` through gRPC for every method (only `DescribeCollection` did), so a not-yet-built collection means "no neighbors" on worker and server too.
- `master/tasks.go`: every task step wrapped in `runTask`, item-to-item stats,
  malformed embedding count, cache document counts in `collectGarbage`, model id gauges.
- `master/master.go` publishes master settings and routes together, loads model
  ID gauges at startup and owns the task schedule.
- `model/ctr/fm.go`, `fm_xla.go`: skipped-embedding counters.
- `logics/vector_writer.go`: `VectorWriterStats`.
- `logics/item_to_item.go`: missing collection means "no neighbors"; no error log per item without labels or an embedding.
- `logics/vector_writer.go`: `appendSparseVector` drops repeated ids (a user with several feedback types on one item made the vector store reject the user-to-user vector with "duplicate coordinate").
- `storage/cache/redis.go`: the document scan skips hashes deleted while scanning instead of failing garbage collection.
- `config/config.go`: `hnsw://` accepted by the `vector_store` validator.
- `logics/vector_writer.go` (`Clean`) and `master/tasks.go` (collaborative filtering index): call `Optimize` once the collection is written.
- `storage/vectors/xvec.go`: `xvec.NewCollectionOptions()` instead of the zero options (mmap), query results without vectors.
- `internal/cluster/stores.go` routes embedded stores through the master and
  releases old clients once all requests, runs and downloads finish.

## Configuration

```toml
[videohub]
# Index embedding-based item-to-item vectors on item insert/patch and answer
# neighbor queries from the stored embedding for items that are not indexed yet.
incremental_item_to_item = false
# PATCH /api/item/{item-id}/labels merges label keys (null deletes a key).
label_patch = false
# Require finite FP16 values and the configured length for embeddings (0 = off).
embedding_dimensions = 0
# Cap the "n" query parameter of every endpoint (0 = off).
max_query_n = 0
```

Environment overrides: `GORSE_VIDEOHUB_INCREMENTAL_ITEM_TO_ITEM`,
`GORSE_VIDEOHUB_LABEL_PATCH`, `GORSE_VIDEOHUB_EMBEDDING_DIMENSIONS`,
`GORSE_VIDEOHUB_MAX_QUERY_N`.

### Startup, reload and shutdown

An explicit `-c` path must be readable. Omit the flag to use defaults and
environment variables. The master validates the stored dashboard override
as a complete recommendation section before applying it. An invalid override
at startup logs an error and leaves the file settings intact. Correct or
reset that override in the dashboard before the next file reload.

Each request or task uses one configuration for its lifetime. A failed
reload keeps the previous configuration. A successful edit schedules a
fresh master cycle, including changes to the training interval. Restart
the master to change databases, blob storage, listeners, TLS,
`master.meta_timeout`, OIDC, OpenAI or tracing. These settings initialize
resources at startup. Changing them in a live edit rejects the whole edit.

The standalone server responds with 503 until it has a valid configuration
from the master. `GET /api/health/live` stays available during registration.
Workers wait for their membership to appear in the master's response.
Changing stores clears the current worker models and discards old downloads
even if a model ID is reused.

`SIGTERM` and `SIGINT` both request graceful shutdown. Allow time for active
requests and the master snapshot to finish. VideoHub Compose gives the
master one minute before Docker forces a stop. A forced stop can lose vector
updates since the last snapshot. The next full scan repairs those gaps.

## 1. AFM/CTR tensor panics

Upstream status on `master` (all included in this branch):

- `#1331` ignores embeddings whose name was not seen during training.
- `#1347` sizes the feature tensors per batch instead of using the training-time
  `numDimension`, which is the actual fix for the "feature vector longer than
  training" index-out-of-range panic that killed workers on 0.5.11. The `v0.5.11`
  tag does **not** contain it; `release-0.5` and `master` do.
- `#1336` fixes a panic in the user/item feedback endpoint.

What the fork adds, because upstream still has no boundary between the model and
the process:

- **Worker**: every per-user recommendation job recovers panics
  (`gorse_worker_recommend_panics_total`) and continues with the next user. The
  ranking call itself runs in `safeBatchPredict`; a panic or a wrong output size
  is logged with the user id and candidate count, counted in
  `gorse_worker_ranking_failures_total{reason}`, and the user is served the
  unranked candidate order instead of nothing.
- **Master**: every task step (`load_dataset`, `item_to_item`,
  `train_click_through_rate`, ...) runs through `runTask`, so a training panic
  fails that step (`gorse_master_task_panics_total{task}`,
  `gorse_master_task_failures_total{task}`) and the task loop stays alive. Before
  this, `RunTasksLoop` recovered the panic once and then silently stopped
  scheduling tasks.
- **Boundary validation**: `[videohub].embedding_dimensions` rejects item writes
  (`POST /api/item(s)`, `PATCH /api/item/{id}`, the label patch) whose embedding
  has an unexpected length or a non-finite FP16 value with HTTP 400 and
  `gorse_server_rejected_embeddings_total`.
  Malformed vectors that still reach the models are counted instead of silently
  zero-filled: `gorse_ctr_skipped_embeddings_total{reason}` at inference and
  `gorse_master_ctr_dataset_malformed_embeddings` when the training set is built.

## 2. Redis artifact lifecycle (audit)

On 0.5.11 every item-to-item and user-to-user neighbor list was materialised in
the cache store as one Redis hash **per neighbor** (`documents:item-to-item:<name>/<item>:<neighbor>`,
seven fields each, indexed by RediSearch), written by the master job for every
item and recommender. With `cache_size = 30`, two item-to-item recommenders and
60k items that is 3.6M hashes plus the search index, which is the memory
consumer that was observed. Those hashes had no TTL; they were only reclaimed by
the garbage collection scan when an item disappeared from the dataset.

Upstream `master` (this branch) no longer writes neighbors to the cache store at
all. Item-to-item and user-to-user similarity lives in the vector store (one
vector per item per recommender, `xvec` by default) and neighbors are computed
per request from the vector index. What remains in Redis:

| Collection / key                        | Bound                                            | Retention                                   |
|-----------------------------------------|--------------------------------------------------|---------------------------------------------|
| `recommend/<user>` documents            | `recommend.cache_size` × users with fresh recs   | replaced per refresh, stale entries deleted |
| `non-personalized/<name>` documents     | `recommend.cache_size` per recommender           | replaced per master cycle                   |
| `collaborative-filtering/<user>`        | `recommend.cache_size` × users                   | GC when the user leaves the dataset         |
| `last_modify_item_time/<item>` etc.     | one small key per item / user                    | never deleted                               |
| time series points                      | one point per metric per cycle                   | never deleted (upstream behaviour)          |

**Superseded generations.** A cache store that served 0.5.x still holds those
neighbor hashes (a VideoHub dev instance had ~28k of them) and upstream `master`
never reclaims them. The fork's garbage collection deletes every document in the
`item-to-item` and `user-to-user` collections, which nothing writes any more,
and logs how many it reclaimed.

Telemetry added so this stays visible: `gorse_master_cache_documents_total{collection}`
(counted during the existing garbage-collection scan, no extra scan) and
`gorse_master_cache_memory_bytes` (Redis `used_memory`). Vector store growth is
reported by `gorse_master_vector_store_vectors_total{collection}` and
`gorse_master_vector_store_estimated_bytes{collection}`.

Bounded neighbor counts are now a query-time property: `n` is capped by
`[videohub].max_query_n` and the per-item vector footprint is fixed by the
embedding dimension.

## 3. Incremental item-to-item availability

Enable `[videohub].incremental_item_to_item` to publish embeddings after item
writes. The server prepares and validates ordinary bulk vectors once, commits
the rows, then writes up to 256 vectors per RPC for each embedding recommender.
Twitch live projections reload the committed rows because the database may
have preserved a newer embedding. A column expression is compiled once and
the value remains FP16 through indexing and lookup.

A first insert can create a Euclidean collection. Only the master can rebuild
an existing collection with incompatible dimensions or distance. A failed
chunk is counted and logged, and later chunks still run while the post-commit
context is live. The periodic master scan repairs missing writes, removes
deleted items and drops vectors when a label no longer has an embedding.
Removing an embedding can leave its previous vector in the index until that
scan. Sparse recommenders depend on dataset-wide IDF weights and remain
master-only.

### First offline recommendation pass

When incremental indexing is enabled and the ranker uses an embedding
recommender, the master advertises `item_index_building` until its first
refresh attempt finishes. The worker can download models while it waits.
Without this barrier a partial index can populate the recommendation cache
with a weak match that survives later refreshes. Online queries remain
available. A canceled cycle waits for its replacement. A failed initial
attempt releases the worker so it can still use other candidate sources.
A settings-only reload shares the in-progress build. Changing the item-to-item
definitions cancels the old cycle and schedules a new one. If a new model is
pending when the index becomes ready, the worker lets the download finish
first. A failed download still wakes the worker with the available models.

### Interrupted refreshes

A failed data cursor aborts the dataset load. A canceled reader releases its
cursor even if the consumer has stopped reading. SQL readers decode labels
and categories while the driver still owns the current row.

Each master index processes bounded batches. A failed write leaves later
batches and other indexes free to finish. The failed index skips deletion
and reports an error. The next complete cycle retries the missing vectors
and removes stale entries.

### Reading neighbors

Direct queries, the dashboard, session recommendations and online and offline
feedback recommendations look in the index first. They load a source item's
stored embedding only when its vector is missing and a collection exists. An
empty category match or an absent collection yields no neighbors. REST
responses still check current visibility and categories using an ID-only
data query. Track direct fallback results with
`gorse_server_item_to_item_fallback_total{recommender,result}`.

`GET /api/item-to-item/{name}/{item-id}` searches for the requested page plus
the user's read items, with a minimum of 30 or the cache size if smaller.
The server checks visibility and categories in the data store before paging.
If filtering a full search leaves the page short, it retries once with up to
`recommend.cache_size` neighbors. This also finds newly recategorized items
whose vector metadata is stale.
Upstream searches for at least `recommend.cache_size`,
so a larger candidate cache would slow every direct query.

`GET /api/collaborative-filtering/{user-id}` returns the matrix factorization
candidates that the worker caches for the user. Upstream returns the final
ranked list there, the same items as `GET /api/recommend/{user-id}`, so a caller
that blends both endpoints counts one list twice. Scores are dot products. They
can be negative and are comparable only within one response. Item changes update
the cache. A worker can refresh it from an older model, so the server also checks
the current visibility and categories of up to `recommend.cache_size` candidates
in one ID-only query before excluding read items and applying pagination.

Feedback queries deduplicate reads within groups of 64 signals and preserve
their order and repeated contributions. Workers coalesce concurrent loads
and retain up to 16,384 positive and negative entries per recommendation run,
keyed by column and item ID. Further misses read directly. Failed reads are
evicted and existing waiters can retry once. Online requests have no shared
fallback cache.

### Keeping recommendation weights comparable

Embedding collections expose `-d²` for squared Euclidean distance `d²`. Each
valid neighbor contributes `1 / (1 + d²)` to an item's or user's candidate
score. Indexed and stored-source queries have the same weights. Identical,
orthogonal and opposite unit vectors give 1, 1/3 and 1/5. Cosine collections
return similarity directly. VideoHub requests normalized Bedrock embeddings,
so the order of exact neighbors for a single source is the same before
rounding. Summing the scores over multiple sources can change the candidate
order. VideoHub gives a zero or negative neighbor score no source credit.

Run an offline evaluation against a test database with a local configuration.

```bash
go run ./cmd/gorse-bench embedding -c ./config.toml --embedding-column item.Labels.embedding --shots 10 --top 10
```

The benchmark holds out each user's latest positive item and removes all
other signals on that item from the history. Shots are distinct items.
Up to 99 sampled negatives exclude the full positive history, even when
`--shots` is smaller. Missing, zero, non-finite and inconsistent vectors are
excluded. Users need a valid target, history and at least one negative.
Both metrics score the same candidates against every shot. Output includes
coverage, candidate counts, NDCG, precision and recall. Production applies
per-source neighbor limits and a subsequent ranker, so the benchmark measures
only the effect of the scoring function on the sampled candidates.

The optional `--text-column` mode can incur API charges. It captures text
during the original database scan and requests embeddings only for sampled
items with text. Requests use the configured RPM and TPM limits with a
conservative token estimate of one per UTF-8 byte. The benchmark counts
failed requests and can evaluate the remaining vectors.

The synthetic graph check found exact top-30 recall and complete neighbor
overlap for both metrics over 100 queries against 20,000 clustered,
normalized 256-dimensional FP16 vectors. Production relevance requires
representative feedback.

```bash
GORSE_VECTOR_BENCH=20000 go test ./storage/vectors -run '^TestNormalizedEmbeddingMetrics$' -v
```

## 4. Embedding mutation

`[videohub].label_patch = true` enables `PATCH /api/item/{item-id}/labels` with a
JSON object body. Top-level keys are merged into the existing label object,
`null` deletes a key, everything else is kept. This lets a client replace
`embedding` without resending title, metadata or categories. The endpoint refreshes
the item's last-modify time and, with incremental item-to-item enabled, re-indexes
the vector. Items whose labels are a legacy string array cannot be merged (400).

### Mutation and failure handling

Bulk inserts, item PATCH, category changes, label merges and deletes reserve
the affected item IDs on the serving node through publication. A waiting
request can cancel. Unrelated IDs remain writable. This ordering is local to
a server. Split-count MySQL label merges also lock the database row. An
identical canonical label object skips persistent writes and still refreshes
derived state, so a retry can repair lost cache or index updates. Ordinary
item batches use the same normalized projection comparison and preserve the
acknowledged row count for unchanged items.

Item and user PATCH return 404 on a missing row and succeed on an unchanged
existing row. Item visibility and category updates write only their own
fields. An omitted category array means no change, while `[]` clears every
category, including across the gRPC proxy. After an item commit the server
allows up to ten seconds for cache and vector publication even if the client
disconnects. A bulk cache error returns 500 after attempting all updates.
A client can retry the committed write. An ordinary item PATCH logs a failed
modification-time write, while a failed visibility update returns 500.

`gorse_server_label_patch_total{result}` counts endpoint outcomes.
`gorse_data_item_label_patch_commits_total{result="changed"|"unchanged"}` and
`gorse_data_item_projection_commits_total{branch="created"|"changed"|"unchanged"}`
expose persistent-write decisions without item-level labels.

## 5. Instrumentation

All metrics are exposed on the existing Prometheus endpoints (`/metrics` on the
master, worker and server HTTP ports).

| Blind spot                     | Metric                                                                                         |
|--------------------------------|------------------------------------------------------------------------------------------------|
| task duration / age / failures | `gorse_master_task_duration_seconds{task}`, `gorse_master_task_last_success_timestamp_seconds{task}`, `gorse_master_task_failures_total{task}`, `gorse_master_task_panics_total{task}` |
| generated cache keys           | `gorse_master_cache_documents_total{collection}`                                               |
| cache bytes                    | `gorse_master_cache_memory_bytes`                                                              |
| vector store size              | `gorse_master_vector_store_vectors_total{collection}`, `gorse_master_vector_store_estimated_bytes{collection}` |
| items without embeddings       | `gorse_master_item_to_item_items_without_vector{recommender}`, `gorse_master_item_to_item_invalid_vectors{recommender}`, `gorse_master_item_to_item_vectors_total{recommender}` |
| model generation id            | `gorse_master_model_id{model}`, `gorse_worker_model_id{model}`                                 |
| neighbor generation age        | `gorse_master_item_to_item_last_update_timestamp_seconds{recommender}` (age = `time() - value`) |
| recommendation backlog         | `gorse_worker_recommend_outcomes_total{outcome}` (`updated`, `skipped_up_to_date`, `skipped_cold_start`, `skipped_no_cf_embedding`, `failed`, `panic`) |
| training failures              | `gorse_master_task_failures_total{task="train_click_through_rate"|"train_collaborative_filtering"}` |
| skipped malformed samples      | `gorse_ctr_skipped_embeddings_total{reason}`, `gorse_master_ctr_dataset_malformed_embeddings`, `gorse_server_rejected_embeddings_total{recommender}` |
| ranking failures               | `gorse_worker_ranking_failures_total{reason}`, `gorse_worker_recommend_panics_total`           |
| incremental indexing           | `gorse_server_item_vector_index_total{recommender,result}`, `gorse_server_item_to_item_fallback_total{recommender,result}` |
| label patches                  | `gorse_server_label_patch_total{result}`                                                       |
| persistent item writes         | `gorse_data_item_label_patch_commits_total{result}`, `gorse_data_item_projection_commits_total{branch}` |
| clamped queries                | `gorse_server_query_n_clamped_total`                                                           |

## 6. Bounded-memory operation

Structures that scale with the catalog, with their bounds on this branch:

| Structure                                  | Size driver                                   | Bound / control                                              |
|--------------------------------------------|-----------------------------------------------|--------------------------------------------------------------|
| master dataset (items, labels, feedback)   | items × labels, positive feedback             | `recommend.data_source.item_ttl`, `positive_feedback_ttl`    |
| CTR training set embeddings (FP16)         | items × dim × 2 B                             | one embedding column, `embedding_dimensions`                 |
| item-to-item vector collections            | `hnsw://`: items × (2 × dim + 4 × M0 + 120) B, see section 7; `xvec://` holds several copies on the heap | one vector per item, `gorse_vector_index_memory_bytes` |
| collaborative filtering collections        | items × factors × 4 B, two generations kept   | upstream keeps the two newest complete models                |
| Redis documents                            | see section 2                                 | `recommend.cache_size`, `cache_documents_total`              |
| worker item cache                          | candidates touched in one cycle               | freed after each cycle; embeddings compressed to FP16        |
| worker fallback embeddings                 | at most 16,384 entries per run                | 8 MiB of vector payload at 256 dimensions, plus map and batch overhead |
| API responses                              | `n` per request                               | `[videohub].max_query_n`                                     |

Operational guidance:

- Give every Gorse container an explicit memory limit **and** `GOMEMLIMIT`
  (about 85–90 % of the limit). The Go runtime then collects garbage aggressively
  before the kernel OOM-kills the process, which turns "worker restarts" into a
  visible `go_memstats` plateau.
- Give Redis a `maxmemory`; the VideoHub compose file uses `allkeys-lru` so the
  cache degrades gracefully instead of failing writes. Watch
  `gorse_master_cache_memory_bytes` against that limit.
- Item quotas (`[quota]`) exist upstream and are the hard cap on catalog growth;
  `max_items_count` is the right knob if ingestion should stop rather than
  grow memory.

## 7. Neighbor computation: the `hnsw://` vector store

Item-to-item, user-to-user and collaborative filtering use the vector store.
Upstream removed the old in-memory ANN package in #1422. At the original
migration, the embedded `xvec` backend had three costs for Gorse's write
pattern.

- every upsert appends a new row and a tombstone, even for an identical
  document, and nothing is ever compacted because Gorse never calls `Flush` or
  `Optimize`; a collection stops accepting writes at 10 M retained rows;
- the first query after **any** write rebuilds the whole DiskANN index (Vamana
  graph plus product quantizer training) over every retained row, dead versions
  included, while holding the collection lock. The fork's incremental item
  indexing (section 3) turns every item insert into such a rebuild;
- documents, the decoded snapshot and the index all live on the Go heap, and a
  filtered query allocates per row before the graph search starts.

Measured with `GORSE_VECTOR_BENCH=100000 go test ./storage/vectors -run TestVectorStoreCycle -v`
(100 k vectors, 256 dimensions, one core, Windows/amd64):

| Step                              | `xvec://`            | `hnsw://`          |
|-----------------------------------|----------------------|--------------------|
| first cycle (load)                | 2.9 s, 2.8 GB alloc  | 17.7 s, 0.4 GB     |
| first query                       | 7.9 s, 4.4 GB alloc  | < 1 ms             |
| 1000 queries                      | 51.9 s, 118 GB alloc | 0.12 s, 2 MB alloc |
| next cycle, nothing changed       | 7.7 s, 6.8 GB alloc  | 0.09 s             |
| first query after that cycle      | 19.2 s, 8.9 GB alloc | < 1 ms             |
| one item upsert + one query       | 19.4 s, 8.9 GB alloc | 1 ms               |
| live heap after two cycles        | 1.1 GB               | ~90 MB             |

`hnsw://` is a vector store written for that pattern. It is selected by URL, so
`xvec://` keeps working and switching back is a one line change:

```toml
[database]
vector_store = "hnsw:///var/lib/gorse/master/hnsw"
```

What it does:

- **Incremental cycles.** One persistent HNSW graph per dense collection. An
  upsert whose vector is bit-identical only refreshes the timestamp; a change of
  `hidden` or categories is an in-place metadata update; only a changed vector
  is re-linked (new slot, old slot becomes a tombstone that still routes
  searches). `DeleteVectors` tombstones what the cycle did not touch. The cycle
  over an unchanged catalog is a comparison per item. Identical category sets
  reuse their IDs. Memory gauges use incremental byte counts for dense graphs,
  category metadata and sparse postings.
- **Ordering.** Only `hnsw://` rejects a write with a strictly older millisecond
  timestamp than the current vector. The master stamps each batch at the start
  of the dataset scan, so a newer server hide or embedding survives a delayed
  batch. Equal timestamps are accepted for retries. Keep node clocks aligned.
  A fast writer clock can delay replacement or cleanup until the master catches
  up. Other stores retain their own write-order semantics.
- **Compaction instead of rebuilds.** When tombstones pass `compact_ratio`
  (default 20 % of the slots, at least 1024) the graph is rebuilt in the
  background from a frozen prefix of the slabs; writes that arrive meanwhile are
  replayed before the swap. Queries and writes keep running. This is the only
  time a whole graph is built after the first load. Changing `m`, `m0` or
  `ef_construction` triggers the same rebuild.
- **FP16 storage.** Gorse hands embeddings over already rounded to FP16, so a
  collection whose first batch survives an FP16 round trip is stored as FP16
  (half the memory, and faster than FP32 here because distance evaluation is
  memory bound). Anything else (collaborative filtering factors) stays FP32.
  `precision=fp16|fp32` overrides the choice.
- **Graph parameters.** `M = 32`, `M0 = 64`, `ef_construction = 200`,
  `ef_search = 100`, with the HNSW neighbor selection heuristic instead of the
  old "closest M" strategy. On embedding-like data recall@10 is 1.00 at
  `M = 32` and still 0.999 at `M = 16`; the old index (`M = 48`, no heuristic)
  reaches 0.994 while being 4.7x slower per query. `BenchmarkHNSWQuery` compares
  `M` and precision.
- **No allocation in searches.** A pooled scratch per index holds an
  epoch-marked `[]uint32` visited array, two typed binary heaps and the decode
  buffers. `TestHNSWSearchDoesNotAllocate` pins 0 allocations per search; the
  old `searchLayer` allocated about 107 KB per query.
- **SIMD distances without square roots.** Every metric is one SIMD dot product
  (`floats.Dot`, FP16 decoded by the SIMD `floats.ToFloat32To`): squared
  Euclidean distance is `|a|^2 + |q|^2 - 2a.q` with both norms precomputed. The
  score returned for Euclidean collections stays the negated squared distance,
  the same contract as the `xvec` backend, so `1 / (1 + d^2)` API scores do not
  change.
- **Inner product collections** (collaborative filtering) are indexed through
  the usual reduction to nearest neighbor search (one extra coordinate
  `sqrt(phi^2 - |v|^2)` on stored vectors); queries still rank by plain inner
  product. It lifts recall@10 on a hard synthetic set from 0.64 to 0.85.
- **Filters.** Category sets are interned, a filter is evaluated once per set
  instead of once per vector, and filters that match fewer than `scan_min`
  (4096) vectors or less than `scan_ratio` (5 %) are answered by an exact scan
  of the matches instead of walking the graph past everything they reject.
- **Sparse collections** (tag and feedback similarity) use an exact inverted
  index. Their vectors change every cycle because IDF weights move, so they are
  compacted in place, which is linear.
- **Persistence.** One snapshot file per collection
  (`<root>/<collection>/index.bin`, CRC32, written to a temporary file and
  renamed). Snapshots are taken when a collection changed and has been quiet for
  two seconds, every `snapshot_interval` (1 m), on `Optimize` and on `Close`.
  Timestamp-only changes are not worth a snapshot. The previous snapshot is
  kept as `index.bin.old` until the new one is in place (rename is not atomic
  on Windows) and is loaded when `index.bin` is missing or fails its checksum.
  A crash can lose writes since the last snapshot. The next full master scan
  reconciles the collection against the data store. During recovery, stored
  source embeddings can search the remaining indexed candidates. If neither
  snapshot is readable, the master counts and logs the failure and starts
  without the collection. Neighbors become available as vectors arrive.
- **Quantization.** `database.vector.quantization_type` is rejected at config
  load for `hnsw://` and `xvec://` (both would fail every indexing task at
  runtime); `precision` is the hnsw knob.

### Refresh cost after the upstream sync

The following medians come from six one-second runs per revision on Linux
AMD64, Go 1.27, Ryzen 7 7800X3D, `GOMAXPROCS=4`. The baseline was the initial
eight upstream ports (`af924755`) with the same benchmark functions. These
microbenchmarks cover in-process work and exclude RPCs, database scans and
end-to-end recommendation latency.

| Operation | Baseline | Updated | Allocations per operation |
|---|---:|---:|---:|
| Refresh 1,024 unchanged 256-dimensional FP16 vectors with categories | 351.7 µs | 112.7 µs | 2,348 → 0 |
| Toggle one hidden flag in 4,096 slots | 4.62 µs | 0.83 µs | 1 → 1 |
| Extract a 256-number JSON label as FP16 | 12.45 µs | 0.98 µs | 775 → 6 |

```bash
GOMAXPROCS=4 go test -run '^$' -bench '^Benchmark(HNSWRefreshBatch|HNSWMetadataRefresh|ItemEmbedding)$' -benchmem -count=6 -benchtime=1s ./storage/vectors ./logics
```

### The `xvec://` fallback

Three fixes keep upstream's store usable as a fallback. They do not make it
competitive, the numbers below are 20 k vectors on xvec `0f0a064` (2026-09-21),
which behaves like the pinned version in this benchmark:

- **`Optimize` after every cycle.** Upstream never calls it, and every remote
  backend implements it as a no-op, so it was clearly meant for xvec. Without
  it the writing segment is never sealed: each query after a write rebuilds the
  index (2.6 s, 1.5 GB allocated) and dead rows pile up until the 10 M row
  limit. With it the index is built once per cycle (2.3 s), superseded rows are
  dropped (live heap 228 MB -> 102 MB) and a single upsert followed by a query
  only rebuilds the small writing segment (82 ms).
- **`xvec.NewCollectionOptions()`.** The zero `CollectionOptions` get the 64 MiB
  buffer from normalization but leave `EnableMmap` false, so sealed index
  artifacts were read into the heap. The flag is persisted in the collection
  manifest: collections created before this change keep mmap off until they are
  recreated. It only matters together with `Optimize`, nothing was ever sealed
  before.
- **No vectors in query results.** No caller reads them; decoding them and
  sending them through the master's gRPC proxy was pure cost.

What remains and cannot be fixed from Gorse: every filtered query (Gorse always
filters on `hidden = false`) forward-scans all rows and allocates about 24 MB at
20 k vectors (8.9 ms per query against 0.07 ms on `hnsw://`), documents stay on
the heap in any case, and `Optimize` is a full rewrite plus index build.

Options (URL query): `m`, `m0`, `ef_construction`, `ef_search`, `precision`,
`snapshot_interval`, `snapshot_compression`, `compact_ratio`, `scan_ratio`, `scan_min`.
Snapshot compression defaults to `none`; see [lossless snapshot compression](snapshot-compression.md)
for the opt-in format, decoder bounds, measurements, and old-binary rollback procedure.

Metrics (master `/metrics`):

| Metric | Meaning |
|---|---|
| `gorse_vector_index_vectors{collection}` | live vectors |
| `gorse_vector_index_tombstones{collection}` | vectors awaiting compaction |
| `gorse_vector_index_memory_bytes{collection}` | estimated heap of the collection |
| `gorse_vector_index_upserts_total{collection,outcome}` | `inserted`, `replaced`, `metadata`, `unchanged` or `stale` |
| `gorse_vector_index_deletes_total{collection}` | vectors a cycle no longer produced |
| `gorse_vector_index_compactions_total`, `_compaction_seconds` | graph rebuilds |
| `gorse_vector_index_snapshot_seconds`, `_snapshot_bytes`, `_snapshot_failures_total` | persistence |
| `gorse_vector_index_load_failures_total{collection}` | snapshots rejected at startup |
| `gorse_vector_index_query_seconds{mode}` | latency by `graph`, `scan`, `inverted` |

Sizing: a dense FP16 collection costs about `items x (2 x dim + 4 x M0 + 120)`
bytes, 0.76 KB per item at 256 dimensions, so roughly 76 MB per 100 k items, plus
the same again while a compaction or a snapshot copy is in flight.

To migrate from `xvec://`, point `vector_store` at a new directory and restart
the master. The first item-to-item and user-to-user cycle populates the store
and the next collaborative filtering fit recreates its collection. An empty
collection has no candidates for the stored-source fallback. Keep the old
`xvec` directory until the switch has settled.
