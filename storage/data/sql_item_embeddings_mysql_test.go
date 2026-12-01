package data_test

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

func embeddingFixture(t *testing.T, isolation string) (data.Database, *data.SQLDatabase, *data.SQLDatabase, *sql.DB, string) {
	t.Helper()
	uri := os.Getenv("TWITCH_COUNT_MYSQL_URI")
	if uri == "" {
		t.Skip("TWITCH_COUNT_MYSQL_URI is not set")
	}
	prefix := fmt.Sprintf("emb_%d_", time.Now().UnixNano())
	open := func(mode string) data.Database {
		db, err := data.Open(uri, prefix, storage.WithIsolationLevel(isolation), storage.WithSeparateTwitchViewCounts(true), storage.WithItemEmbeddingsMode(mode))
		require.NoError(t, err)
		require.NoError(t, db.Init())
		t.Cleanup(func() { require.NoError(t, db.Close()) })
		return db
	}
	baseline := open("off")
	compatible := open("compatible").(*data.SQLDatabase)
	split := open("split").(*data.SQLDatabase)
	client, err := sql.Open("mysql", strings.TrimPrefix(uri, storage.MySQLPrefix))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, split.Purge()); require.NoError(t, client.Close()) })
	return baseline, compatible, split, client, prefix
}

func embeddingCount(t *testing.T, client *sql.DB, prefix string) int {
	t.Helper()
	var n int
	require.NoError(t, client.QueryRow("SELECT COUNT(*) FROM "+prefix+"item_embeddings").Scan(&n))
	return n
}
func normalizedItem(t *testing.T, item data.Item) data.Item {
	t.Helper()
	b, err := json.Marshal(item)
	require.NoError(t, err)
	var out data.Item
	require.NoError(t, json.Unmarshal(b, &out))
	return out
}
func embeddingLogBytes(t *testing.T, client *sql.DB, fn func()) int64 {
	t.Helper()
	files := func() map[string]int64 {
		rows, err := client.Query("SHOW BINARY LOGS")
		require.NoError(t, err)
		defer rows.Close()
		result := map[string]int64{}
		for rows.Next() {
			var name, encrypted string
			var size int64
			require.NoError(t, rows.Scan(&name, &size, &encrypted))
			result[name] = size
		}
		require.NoError(t, rows.Err())
		return result
	}
	before := files()
	fn()
	after := files()
	var growth int64
	for _, size := range after {
		growth += size
	}
	for name, size := range before {
		require.Contains(t, after, name, "deletion invalidates the byte measurement")
		require.GreaterOrEqual(t, after[name], size, "truncation invalidates the byte measurement")
		growth -= size
	}
	return growth
}

func TestMySQLEmbeddingBinlogMeasurementAcrossRotation(t *testing.T) {
	_, _, _, client, _ := embeddingFixture(t, "READ-COMMITTED")
	require.Positive(t, embeddingLogBytes(t, client, func() { _, err := client.Exec("FLUSH BINARY LOGS"); require.NoError(t, err) }))
	require.Zero(t, embeddingLogBytes(t, client, func() {}))
}

func TestMySQLEmbeddingReadPathsAndLifecycle(t *testing.T) {
	_, compatible, db, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	ctx := context.Background()
	var items []data.Item
	for i, labels := range []any{map[string]any{"embedding": []float64{.25, .5}, "nullable": nil}, map[string]any{"embedding": nil}, map[string]any{"embedding": []any{}}, map[string]any{"embedding": map[string]any{"nested": []int{1, 2}}}, map[string]any{"tag": "missing"}, []string{"legacy"}, nil} {
		items = append(items, data.Item{ItemId: fmt.Sprint(i), Timestamp: time.Date(2026, 11, 1, 0, 0, 0, 0, time.UTC), Categories: []string{"format:vod"}, Labels: labels, Comment: "synthetic searchable astronomy"})
	}
	require.NoError(t, db.BatchInsertItems(ctx, items))
	require.Equal(t, 4, embeddingCount(t, client, prefix))
	for _, item := range items {
		got, err := db.GetItem(ctx, item.ItemId)
		require.NoError(t, err)
		require.Equal(t, normalizedItem(t, item), got)
	}
	var ids []string
	for _, item := range items {
		ids = append(ids, item.ItemId)
	}
	batch, err := db.BatchGetItems(ctx, ids, data.GetOptions{})
	require.NoError(t, err)
	require.Len(t, batch, len(items))
	_, page, err := db.GetItems(ctx, "", 100, nil)
	require.NoError(t, err)
	require.Equal(t, batch, page)
	latest, err := db.GetLatestItems(ctx, 100, nil, nil)
	require.NoError(t, err)
	require.Len(t, latest, len(items))
	stream, streamErrors := db.GetItemStream(ctx, 2, nil)
	var all []data.Item
	for batch := range stream {
		all = append(all, batch...)
	}
	require.NoError(t, <-streamErrors)
	require.Equal(t, page, all)
	require.NoError(t, db.Reconcile(config.SearchConfig{Columns: []string{"item.Comment"}}))
	found, err := db.SearchItems(ctx, "astronomy", 10)
	require.NoError(t, err)
	require.Len(t, found, len(items))
	for _, got := range found {
		expected, err := db.GetItem(ctx, got.ItemId)
		require.NoError(t, err)
		require.Equal(t, expected, got.Item)
	}
	for _, field := range []string{"item.Labels", "item.Labels.embedding", "item.Labels.embedding.0"} {
		require.Error(t, db.Reconcile(config.SearchConfig{Columns: []string{field}}))
	}
	_, err = compatible.RehydrateItemEmbeddings(ctx, ids)
	require.NoError(t, err)
	require.Zero(t, embeddingCount(t, client, prefix))
	_, err = compatible.RehydrateItemEmbeddings(ctx, ids)
	require.NoError(t, err)
	require.NoError(t, db.DeleteItem(ctx, "0"))
	require.Equal(t, 0, embeddingCount(t, client, prefix))
}

func TestMySQLEmbeddingLazyConversionAndProjection(t *testing.T) {
	baseline, compatible, db, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	ctx := context.Background()
	marked := data.WithTwitchLiveProjection(ctx)
	item := liveItem("live", 1)
	require.NoError(t, baseline.BatchInsertItems(marked, []data.Item{item}))
	require.Equal(t, int64(0), embeddingLogBytes(t, client, func() { require.NoError(t, db.BatchInsertItems(marked, []data.Item{item})) }))
	item.Labels.(map[string]any)["viewCount"] = int64(2)
	require.NoError(t, db.BatchInsertItems(marked, []data.Item{item}))
	require.Zero(t, embeddingCount(t, client, prefix), "count-only write must not convert")
	hide := true
	require.NoError(t, db.ModifyItem(ctx, "live", data.ItemPatch{IsHidden: &hide}))
	require.Zero(t, embeddingCount(t, client, prefix), "metadata-only patches leave native inline vectors untouched")
	require.Equal(t, int64(0), embeddingLogBytes(t, client, func() { require.NoError(t, db.ModifyItem(ctx, "live", data.ItemPatch{IsHidden: &hide})) }))
	var free int
	require.NoError(t, client.QueryRow("SELECT JSON_STORAGE_FREE(labels) FROM "+prefix+"items WHERE item_id='live'").Scan(&free))
	require.Zero(t, free)
	_, handled, err := db.PatchItemLabelsAtomic(ctx, "live", map[string]any{"embedding": []float64{.75, .875}}, func(data.Item) error { return nil })
	require.NoError(t, err)
	require.True(t, handled)
	item.Labels.(map[string]any)["viewCount"] = int64(3)
	require.NoError(t, db.BatchInsertItems(marked, []data.Item{item}))
	got, err := db.GetItem(ctx, "live")
	require.NoError(t, err)
	require.Equal(t, []any{.75, .875}, got.Labels.(map[string]any)["embedding"])
	require.True(t, got.IsHidden, "count-only source must preserve independent visibility too")
	_, _, err = db.PatchItemLabelsAtomic(ctx, "live", map[string]any{"embedding": nil}, func(data.Item) error { return nil })
	require.NoError(t, err)
	require.Zero(t, embeddingCount(t, client, prefix))
	_, _, err = db.PatchItemLabelsAtomic(ctx, "live", map[string]any{"embedding": []float64{.3, .4}}, func(data.Item) error { return errors.New("reject") })
	require.Error(t, err)
	require.Zero(t, embeddingCount(t, client, prefix))
	require.NoError(t, db.BatchInsertItems(ctx, []data.Item{item}))
	require.Equal(t, 1, embeddingCount(t, client, prefix))
	// New binaries configured off refuse to open converted data after Init.
	off, err := data.Open(os.Getenv("TWITCH_COUNT_MYSQL_URI"), prefix, storage.WithSeparateTwitchViewCounts(true), storage.WithIsolationLevel("READ-COMMITTED"))
	require.NoError(t, err)
	require.Error(t, off.Init())
	require.NoError(t, off.Close())
	replacement := item
	replacement.Labels = map[string]any{"replacement": "no vector"}
	require.NoError(t, compatible.BatchInsertItems(ctx, []data.Item{replacement}))
	require.Zero(t, embeddingCount(t, client, prefix))
	got, err = db.GetItem(ctx, "live")
	require.NoError(t, err)
	require.Equal(t, replacement.Labels, got.Labels)
}

func TestMySQLEmbeddingMigrationRollbackAndExactJSON(t *testing.T) {
	baseline, compatible, db, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	ctx := context.Background()
	labels := []string{`{"embedding":[0.1,-0.20000000000000004],"n":9223372036854775807,"nullable":null}`, `{"embedding":null}`, `{"embedding":[]}`, `["legacy"]`, `null`, `{"no":"vector"}`}
	var ids []string
	for i, raw := range labels {
		id := fmt.Sprint(i)
		ids = append(ids, id)
		_, err := client.Exec("INSERT INTO "+prefix+"items VALUES (?,0,'[]','2026-11-01',?,'synthetic')", id, raw)
		require.NoError(t, err)
	}
	n, err := db.ConvertItemEmbeddings(ctx, ids)
	require.NoError(t, err)
	require.Equal(t, int64(3), n)
	require.Zero(t, embeddingLogBytes(t, client, func() { n, err := db.ConvertItemEmbeddings(ctx, ids); require.NoError(t, err); require.Zero(t, n) }))
	n, err = compatible.RehydrateItemEmbeddings(ctx, ids)
	require.NoError(t, err)
	require.Equal(t, int64(3), n)
	for i, raw := range labels {
		var equal bool
		require.NoError(t, client.QueryRow("SELECT labels=CAST(? AS JSON) FROM "+prefix+"items WHERE item_id=?", raw, fmt.Sprint(i)).Scan(&equal))
		require.True(t, equal)
	}
	got, err := baseline.GetItem(ctx, "0")
	require.NoError(t, err)
	require.Contains(t, got.Labels.(map[string]any), "embedding")
	_, err = db.ConvertItemEmbeddings(ctx, append(ids, make([]string, 101)...))
	require.Error(t, err)
	_, err = db.RehydrateItemEmbeddings(ctx, ids)
	require.Error(t, err)
	_, err = compatible.ConvertItemEmbeddings(ctx, ids)
	require.Error(t, err)
}

func TestMySQLEmbeddingFailureAndConflictRollback(t *testing.T) {
	baseline, compatible, db, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	ctx := context.Background()
	_, err := client.Exec("CREATE TRIGGER " + prefix + "fail BEFORE INSERT ON " + prefix + "item_embeddings FOR EACH ROW SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='synthetic failure'")
	require.NoError(t, err)
	require.Error(t, db.BatchInsertItems(ctx, []data.Item{liveItem("failed", 1)}))
	_, err = db.GetItem(ctx, "failed")
	require.ErrorIs(t, err, storage.ErrNotFound)
	_, err = client.Exec("DROP TRIGGER " + prefix + "fail")
	require.NoError(t, err)
	for _, id := range []string{"a", "b"} {
		require.NoError(t, baseline.BatchInsertItems(ctx, []data.Item{liveItem(id, 1)}))
	}
	_, err = db.ConvertItemEmbeddings(ctx, []string{"a", "b"})
	require.NoError(t, err)
	_, err = client.Exec("UPDATE " + prefix + "items SET labels=JSON_SET(labels,'$.embedding',JSON_ARRAY(99)) WHERE item_id='b'")
	require.NoError(t, err)
	_, err = compatible.RehydrateItemEmbeddings(ctx, []string{"a", "b"})
	require.ErrorContains(t, err, "conflicting")
	require.Equal(t, 2, embeddingCount(t, client, prefix))
	var inline bool
	require.NoError(t, client.QueryRow("SELECT JSON_CONTAINS_PATH(labels,'one','$.embedding') FROM "+prefix+"items WHERE item_id='a'").Scan(&inline))
	require.False(t, inline, "earlier row in failed chunk must roll back")
}

func TestMySQLEmbeddingConcurrentMigrationCountAndVector(t *testing.T) {
	for _, isolation := range []string{"READ-COMMITTED", "REPEATABLE-READ", "SERIALIZABLE"} {
		t.Run(isolation, func(t *testing.T) {
			baseline, _, db, _, _ := embeddingFixture(t, isolation)
			ctx := context.Background()
			marked := data.WithTwitchLiveProjection(ctx)
			require.NoError(t, baseline.BatchInsertItems(marked, []data.Item{liveItem("live", 0)}))
			var wg sync.WaitGroup
			errorsCh := make(chan error, 3)
			wg.Add(3)
			go func() {
				defer wg.Done()
				for i := 1; i <= 20; i++ {
					if err := db.BatchInsertItems(marked, []data.Item{liveItem("live", int64(i))}); err != nil {
						errorsCh <- err
						return
					}
				}
			}()
			go func() {
				defer wg.Done()
				for i := 1; i <= 20; i++ {
					_, _, err := db.PatchItemLabelsAtomic(ctx, "live", map[string]any{"embedding": []float64{float64(i), .5}}, func(data.Item) error { return nil })
					if err != nil {
						errorsCh <- err
						return
					}
				}
			}()
			go func() {
				defer wg.Done()
				for i := 0; i < 5; i++ {
					if _, err := db.ConvertItemEmbeddings(ctx, []string{"live"}); err != nil {
						errorsCh <- err
						return
					}
				}
			}()
			wg.Wait()
			close(errorsCh)
			for err := range errorsCh {
				require.NoError(t, err)
			}
			got, err := db.GetItem(ctx, "live")
			require.NoError(t, err)
			require.Equal(t, float64(20), got.Labels.(map[string]any)["viewCount"])
			require.Equal(t, []any{float64(20), .5}, got.Labels.(map[string]any)["embedding"])
		})
	}
}

func TestMySQLEmbeddingConnectionLossRollsBack(t *testing.T) {
	_, _, db, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	gate := prefix + "gate"
	_, err := client.Exec("CREATE TRIGGER " + prefix + "pause BEFORE INSERT ON " + prefix + "item_embeddings FOR EACH ROW BEGIN DO GET_LOCK('" + gate + "',0); DO SLEEP(20); END")
	require.NoError(t, err)
	t.Cleanup(func() { _, err := client.Exec("DROP TRIGGER IF EXISTS " + prefix + "pause"); require.NoError(t, err) })
	done := make(chan error, 1)
	go func() { done <- db.BatchInsertItems(ctx, []data.Item{liveItem("interrupted", 1)}) }()
	var id int64
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		var owner sql.NullInt64
		require.NoError(t, client.QueryRow("SELECT IS_USED_LOCK(?)", gate).Scan(&owner))
		if owner.Valid {
			id = owner.Int64
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	require.NotZero(t, id, "did not observe this fixture's paused writer")
	_, err = client.Exec("KILL CONNECTION " + strconv.FormatInt(id, 10))
	require.NoError(t, err)
	select {
	case err = <-done:
		require.Error(t, err)
	case <-ctx.Done():
		t.Fatal("interrupted writer did not return")
	}
	_, err = db.GetItem(context.Background(), "interrupted")
	require.ErrorIs(t, err, storage.ErrNotFound)
	require.Zero(t, embeddingCount(t, client, prefix))
	var counts int
	require.NoError(t, client.QueryRow("SELECT COUNT(*) FROM "+prefix+"item_view_counts").Scan(&counts))
	require.Zero(t, counts)
}

func TestMySQLEmbeddingReadersSeeOneCommittedVersion(t *testing.T) {
	_, _, db, _, _ := embeddingFixture(t, "REPEATABLE-READ")
	ctx := context.Background()
	item := func(epoch int) data.Item {
		v := liveItem("snapshot", int64(epoch))
		v.Labels.(map[string]any)["epoch"] = epoch
		v.Labels.(map[string]any)["embedding"] = []float64{float64(epoch), .5}
		v.Comment = strconv.Itoa(epoch)
		return v
	}
	require.NoError(t, db.BatchInsertItems(ctx, []data.Item{item(0)}))
	done := make(chan error, 1)
	go func() {
		for i := 1; i <= 80; i++ {
			if err := db.BatchInsertItems(ctx, []data.Item{item(i)}); err != nil {
				done <- err
				return
			}
		}
		done <- nil
	}()
	for i := 0; i < 160; i++ {
		got, err := db.GetItem(ctx, "snapshot")
		require.NoError(t, err)
		labels := got.Labels.(map[string]any)
		epoch := labels["epoch"].(float64)
		require.Equal(t, epoch, labels["embedding"].([]any)[0])
		require.Equal(t, epoch, labels["viewCount"])
		require.Equal(t, strconv.Itoa(int(epoch)), got.Comment)
	}
	require.NoError(t, <-done)
}
