package data

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage"
	"github.com/stretchr/testify/require"
)

func TestMySQLEmbeddingSearchRankingWithDistinctScores(t *testing.T) {
	uri := os.Getenv("TWITCH_COUNT_MYSQL_URI")
	if uri == "" {
		t.Skip("MySQL fixture not set")
	}
	v, err := Open(uri, fmt.Sprintf("rank_%d_", time.Now().UnixNano()), storage.WithIsolationLevel("READ-COMMITTED"), storage.WithSeparateTwitchViewCounts(true), storage.WithItemEmbeddingsMode("split"))
	require.NoError(t, err)
	d := v.(*SQLDatabase)
	require.NoError(t, d.Init())
	t.Cleanup(func() { require.NoError(t, d.Purge()); require.NoError(t, d.Close()) })
	ctx := context.Background()
	var items []Item
	for i, comment := range []string{"nebula", "nebula nebula", "nebula nebula nebula nebula", "unrelated quasar", "unrelated music", "unrelated science"} {
		items = append(items, Item{ItemId: fmt.Sprint(i), Comment: comment, Timestamp: time.Now().UTC(), Labels: map[string]any{"embedding": []float64{float64(i), .5}}})
	}
	require.NoError(t, d.BatchInsertItems(ctx, items))
	require.NoError(t, d.Reconcile(config.SearchConfig{Columns: []string{"item.Comment"}}))
	got, err := d.SearchItems(ctx, "nebula", 2)
	require.NoError(t, err)
	require.Len(t, got, 2)
	require.Equal(t, []string{"2", "1"}, []string{got[0].ItemId, got[1].ItemId})
	require.Greater(t, got[0].Score, got[1].Score)
	rows, err := d.gormDB.Raw("SELECT "+d.itemSelectColumns()+",MATCH(gorse_search_document) AGAINST (? IN NATURAL LANGUAGE MODE) AS score FROM "+mysqlIdentifier(d.ItemsTable())+" WHERE MATCH(gorse_search_document) AGAINST (? IN NATURAL LANGUAGE MODE) ORDER BY score DESC LIMIT ?", "nebula", "nebula", 2).Rows()
	require.NoError(t, err)
	defer rows.Close()
	var expected []ScoredItem
	for rows.Next() {
		var value ScoredItem
		require.NoError(t, d.scanScoredItemRow(rows, &value))
		expected = append(expected, value)
	}
	require.NoError(t, rows.Err())
	require.Equal(t, expected, got)
}
