package data_test

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

// Opt-in real-DAL experiment. The catalog is synthetic: no production item or
// vector payload is copied. Pair order alternates to reduce warm-cache bias.
func TestMySQLEmbeddingRepresentativeWorkload(t *testing.T) {
	if os.Getenv("EMBEDDING_BENCHMARK") != "1" {
		t.Skip("EMBEDDING_BENCHMARK=1 opts into the 5,000-item workload")
	}
	baseline, baselineCompatible, baselineSplit, client, baselinePrefix := embeddingFixture(t, "READ-COMMITTED")
	_, _, split, _, splitPrefix := embeddingFixture(t, "READ-COMMITTED")
	ctx := context.Background()
	n := 5000
	if value := os.Getenv("EMBEDDING_CATALOG_ITEMS"); value != "" {
		var err error
		n, err = strconv.Atoi(value)
		require.NoError(t, err)
		require.Contains(t, []int{5000, 10000, 20000}, n)
	}
	items := make([]data.Item, n)
	var totalJSON int
	for i := range items {
		labels := map[string]any{"platform": "twitch", "externalKind": "Video", "viewCount": i * 13, "creatorName": fmt.Sprintf("creator-%d", i%300), "description": strings.Repeat("synthetic metadata ", 20+20*(i%8)), "gameName": "synthetic game"}
		if i%5 != 0 {
			v := make([]float64, 256)
			for j := range v {
				v[j] = math.Sin(float64(i+j*97+1)) / 16
			}
			labels["embedding"] = v
		}
		if i%10 < 2 {
			labels["externalKind"] = "Live"
		} else if i%10 < 6 {
			labels["platform"] = "youtube"
		}
		comment := "synthetic music"
		if i%7 == 0 {
			comment = "synthetic astronomy nebula"
		}
		items[i] = data.Item{ItemId: fmt.Sprintf("%036d", i), IsHidden: i%13 == 0, Categories: []string{"format:vod", fmt.Sprintf("topic:%d", i%8)}, Timestamp: time.Date(2026, 11, 1, 0, 0, 0, 0, time.UTC).Add(time.Duration(i) * time.Second), Labels: labels, Comment: comment}
		b, err := json.Marshal(labels)
		require.NoError(t, err)
		totalJSON += len(b)
	}
	for start := 0; start < n; start += 100 {
		require.NoError(t, baseline.BatchInsertItems(ctx, items[start:start+100]))
		require.NoError(t, split.BatchInsertItems(ctx, items[start:start+100]))
	}
	search := config.SearchConfig{Columns: []string{"item.Comment", "item.Labels.creatorName"}}
	require.NoError(t, baseline.Reconcile(search))
	require.NoError(t, split.Reconcile(search))
	readAll := func(db data.Database) []data.Item {
		ch, errs := db.GetItemStream(ctx, 500, nil)
		var out []data.Item
		for b := range ch {
			out = append(out, b...)
		}
		require.NoError(t, <-errs)
		return out
	}
	assertCatalogEqual := func(left, right data.Database) {
		expectedCatalog, actualCatalog := readAll(left), readAll(right)
		require.Len(t, actualCatalog, len(expectedCatalog))
		for i := range expectedCatalog {
			require.Equal(t, expectedCatalog[i], actualCatalog[i], "logical catalog item %d", i)
		}
	}
	assertCatalogEqual(baseline, split)
	if os.Getenv("EMBEDDING_EXPLAIN") == "1" {
		// Explicitly opt-in on the isolated synthetic fixture only. Capture the
		// actual prepared DAL statement, stop capture, then explain that query.
		var oldLog int
		var oldOutput string
		require.NoError(t, client.QueryRow("SELECT @@GLOBAL.general_log,@@GLOBAL.log_output").Scan(&oldLog, &oldOutput))
		defer func() {
			_, err := client.Exec("SET GLOBAL general_log=?", oldLog)
			require.NoError(t, err)
			_, err = client.Exec("SET GLOBAL log_output=?", oldOutput)
			require.NoError(t, err)
		}()
		_, err := client.Exec("SET GLOBAL log_output='TABLE'")
		require.NoError(t, err)
		for _, store := range []struct {
			name, prefix string
			db           data.Database
		}{{"baseline", baselinePrefix, baseline}, {"split", splitPrefix, split}} {
			for _, name := range []string{"latest", "search"} {
				_, err = client.Exec("SET GLOBAL general_log=ON")
				require.NoError(t, err)
				if name == "latest" {
					after := time.Date(2026, 11, 1, 0, 0, 0, 0, time.UTC).Add(1000 * time.Second)
					_, err = store.db.GetLatestItems(ctx, 50, []string{"topic:2"}, &after)
				} else {
					_, err = store.db.SearchItems(ctx, "nebula", 30)
				}
				_, stopErr := client.Exec("SET GLOBAL general_log=OFF")
				require.NoError(t, stopErr)
				require.NoError(t, err)
				var query string
				require.NoError(t, client.QueryRow("SELECT argument FROM mysql.general_log WHERE command_type='Execute' AND argument LIKE ? ORDER BY event_time DESC LIMIT 1", "SELECT%FROM `"+store.prefix+"items`%LIMIT%").Scan(&query))
				var plan string
				require.NoError(t, client.QueryRow("EXPLAIN ANALYZE "+query).Scan(&plan))
				t.Logf("QUERY_PLAN %s_%s\n%s", store.name, name, plan)
			}
		}
	}
	ids := make([]string, 500)
	for i := range ids {
		ids[i] = items[(i*997)%n].ItemId
	}
	type result struct {
		Name           string  `json:"name"`
		BaselineMedian float64 `json:"baseline_median_ms"`
		SplitMedian    float64 `json:"split_median_ms"`
		BaselineP95    float64 `json:"baseline_p95_ms"`
		SplitP95       float64 `json:"split_p95_ms"`
		Ratio          float64 `json:"ratio"`
	}
	var results []result
	measure := func(name string, rounds int, read func(data.Database)) {
		if os.Getenv("EMBEDDING_CAPACITY_ONLY") == "1" {
			return
		}
		var old, new []float64
		timed := func(db data.Database) float64 {
			s := time.Now()
			read(db)
			return float64(time.Since(s).Microseconds()) / 1000
		}
		for i := 0; i < rounds+2; i++ {
			var a, b float64
			if i%2 == 0 {
				a = timed(baseline)
				b = timed(split)
			} else {
				b = timed(split)
				a = timed(baseline)
			}
			if i >= 2 {
				old = append(old, a)
				new = append(new, b)
			}
		}
		sort.Float64s(old)
		sort.Float64s(new)
		p95 := int(math.Ceil(.95*float64(rounds))) - 1
		median := func(x []float64) float64 {
			if len(x)%2 == 0 {
				return (x[len(x)/2-1] + x[len(x)/2]) / 2
			}
			return x[len(x)/2]
		}
		a, b := median(old), median(new)
		results = append(results, result{name, a, b, old[p95], new[p95], b / a})
	}
	measure("100_point_reads", 40, func(db data.Database) {
		for _, id := range ids[:100] {
			_, err := db.GetItem(ctx, id)
			require.NoError(t, err)
		}
	})
	measure("batch_100", 40, func(db data.Database) {
		v, err := db.BatchGetItems(ctx, ids[:100], data.GetOptions{})
		require.NoError(t, err)
		require.Len(t, v, 100)
	})
	measure("batch_500", 40, func(db data.Database) {
		v, err := db.BatchGetItems(ctx, ids, data.GetOptions{})
		require.NoError(t, err)
		require.Len(t, v, 500)
	})
	measure("page_500", 40, func(db data.Database) {
		_, v, err := db.GetItems(ctx, "", 500, nil)
		require.NoError(t, err)
		require.Len(t, v, 500)
	})
	measure("latest_50", 40, func(db data.Database) {
		v, err := db.GetLatestItems(ctx, 50, nil, nil)
		require.NoError(t, err)
		require.Len(t, v, 50)
	})
	measure("fulltext_30", 40, func(db data.Database) {
		v, err := db.SearchItems(ctx, "nebula", 30)
		require.NoError(t, err)
		require.Len(t, v, 30)
	})
	measure("stream_5000", 12, func(db data.Database) { require.Len(t, readAll(db), n) })
	measure("ids_only_500", 40, func(db data.Database) {
		v, err := db.BatchGetItems(ctx, ids, data.GetOptions{ReturnId: true})
		require.NoError(t, err)
		require.Len(t, v, 500)
	})
	changed := append([]data.Item(nil), items[:500]...)
	for i := range changed {
		changed[i].IsHidden = !changed[i].IsHidden
	}
	startWrite := time.Now()
	oldBytes := embeddingLogBytes(t, client, func() { require.NoError(t, baseline.BatchInsertItems(ctx, changed)) })
	oldWriteMS := float64(time.Since(startWrite).Microseconds()) / 1000
	startWrite = time.Now()
	newBytes := embeddingLogBytes(t, client, func() { require.NoError(t, split.BatchInsertItems(ctx, changed)) })
	newWriteMS := float64(time.Since(startWrite).Microseconds()) / 1000
	noop := embeddingLogBytes(t, client, func() { require.NoError(t, split.BatchInsertItems(ctx, changed)) })
	require.Zero(t, noop)
	require.Less(t, newBytes, oldBytes)

	vectorChanges := append([]data.Item(nil), changed...)
	for i := range vectorChanges {
		labels := vectorChanges[i].Labels.(map[string]any)
		if v, ok := labels["embedding"].([]float64); ok {
			copyLabels := make(map[string]any, len(labels))
			for k, value := range labels {
				copyLabels[k] = value
			}
			copyVector := append([]float64(nil), v...)
			copyVector[0] += .03125
			copyLabels["embedding"] = copyVector
			vectorChanges[i].Labels = copyLabels
		}
	}
	vectorOldBytes := embeddingLogBytes(t, client, func() { require.NoError(t, baseline.BatchInsertItems(ctx, vectorChanges)) })
	vectorSplitBytes := embeddingLogBytes(t, client, func() { require.NoError(t, split.BatchInsertItems(ctx, vectorChanges)) })
	vectorNoop := embeddingLogBytes(t, client, func() { require.NoError(t, split.BatchInsertItems(ctx, vectorChanges)) })
	require.Zero(t, vectorNoop)
	assertCatalogEqual(baseline, split)
	b, err := json.Marshal(map[string]any{"catalog_items": n, "vector_change_old_bytes": vectorOldBytes, "vector_change_split_bytes": vectorSplitBytes, "vector_repeat_bytes": vectorNoop, "embedding_fraction": .8, "dimensions": 256, "average_logical_labels_bytes": totalJSON / n, "search_generated_column": true, "reads": results, "visibility_old_bytes": oldBytes, "visibility_split_bytes": newBytes, "visibility_old_ms": oldWriteMS, "visibility_split_ms": newWriteMS, "unchanged_projection_bytes": noop, "visibility_reduction_pct": 100 * (1 - float64(newBytes)/float64(oldBytes))})
	require.NoError(t, err)
	t.Log("REPRESENTATIVE_BENCHMARK " + string(b))
	if os.Getenv("EMBEDDING_CAPACITY") == "1" {
		allocation := func(prefix string) map[string]int64 {
			result := map[string]int64{}
			for _, table := range []string{"items", "item_embeddings", "item_view_counts"} {
				var size int64
				require.NoError(t, client.QueryRow("SELECT FILE_SIZE FROM information_schema.INNODB_TABLESPACES WHERE NAME=CONCAT(DATABASE(),'/',?)", prefix+table).Scan(&size))
				result[table] = size
			}
			return result
		}
		before := allocation(baselinePrefix)
		fresh := allocation(splitPrefix)
		var converted, rehydrated int64
		var conversionMS, rollbackMS []float64
		migrationBytes := embeddingLogBytes(t, client, func() {
			for start := 0; start < n; start += 100 {
				ids := make([]string, 100)
				for i := range ids {
					ids[i] = items[start+i].ItemId
				}
				startTime := time.Now()
				c, e := baselineSplit.ConvertItemEmbeddings(ctx, ids)
				require.NoError(t, e)
				conversionMS = append(conversionMS, float64(time.Since(startTime).Microseconds())/1000)
				converted += c
			}
		})
		afterMigration := allocation(baselinePrefix)
		require.Equal(t, int64(n*4/5), converted)
		assertCatalogEqual(baselineSplit, split)
		rollbackBytes := embeddingLogBytes(t, client, func() {
			for start := 0; start < n; start += 100 {
				ids := make([]string, 100)
				for i := range ids {
					ids[i] = items[start+i].ItemId
				}
				startTime := time.Now()
				c, e := baselineCompatible.RehydrateItemEmbeddings(ctx, ids)
				require.NoError(t, e)
				rollbackMS = append(rollbackMS, float64(time.Since(startTime).Microseconds())/1000)
				rehydrated += c
			}
		})
		require.Equal(t, converted, rehydrated)
		assertCatalogEqual(baseline, split)
		capacity, e := json.Marshal(map[string]any{"items": n, "converted": converted, "before_files_bytes": before, "fresh_split_files_bytes": fresh, "after_conversion_files_bytes": afterMigration, "after_rollback_files_bytes": allocation(baselinePrefix), "conversion_binlog_bytes": migrationBytes, "rollback_binlog_bytes": rollbackBytes, "conversion_bytes_per_vector": float64(migrationBytes) / float64(converted), "rollback_bytes_per_vector": float64(rollbackBytes) / float64(converted), "file_measurement_scope": "item,embedding,count tables; excludes FTS auxiliary files, redo, undo and binlogs"})
		require.NoError(t, e)
		t.Log("CAPACITY_BENCHMARK " + string(capacity))
		timing, e := json.Marshal(map[string]any{"items": n, "chunk_ids": 100, "conversion_chunk_ms": conversionMS, "rollback_chunk_ms": rollbackMS})
		require.NoError(t, e)
		t.Log("CAPACITY_TIMING " + string(timing))
	}
}
