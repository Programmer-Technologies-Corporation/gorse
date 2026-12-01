package data_test

import (
	"context"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

func TestMySQLEmbeddingOrderedMixedRepresentations(t *testing.T) {
	_, compatible, split, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	ctx := context.Background()
	start := time.Date(2026, 11, 4, 0, 0, 0, 0, time.UTC)
	labels := []any{map[string]any{"embedding": []float64{.25, .5}}, map[string]any{"embedding": nil}, map[string]any{"embedding": []any{}}, map[string]any{"other": true}, []string{"legacy"}, nil, map[string]any{"embedding": []float64{.125, .75}}}
	var expected []data.Item
	for i, label := range labels {
		item := data.Item{ItemId: fmt.Sprint(i), Timestamp: start.Add(time.Duration(i) * time.Second), Labels: label, Comment: "synthetic nebula", Categories: []string{"selected"}}
		db := compatible
		if i%2 == 0 && i != 6 {
			db = split
		}
		require.NoError(t, db.BatchInsertItems(ctx, []data.Item{item}))
		expected = append([]data.Item{normalizedItem(t, item)}, expected...)
	}
	// Deliberately conflicting auxiliary value: the legacy inline JSON null
	// remains authoritative, even though SQL NULL means no auxiliary row.
	_, err := client.Exec("INSERT INTO " + prefix + "item_embeddings(item_id,embedding) VALUES('1',JSON_ARRAY(99)),('4',JSON_ARRAY(99)),('5',JSON_ARRAY(99)),('6',JSON_ARRAY(99))")
	require.NoError(t, err)
	for _, id := range []string{"hidden", "wrong-category"} {
		item := data.Item{ItemId: id, Timestamp: start.Add(time.Hour), IsHidden: id == "hidden", Categories: []string{"other"}, Comment: "unrelated"}
		if id == "hidden" {
			item.Categories = []string{"selected"}
		}
		require.NoError(t, split.BatchInsertItems(ctx, []data.Item{item}))
	}
	for _, db := range []*data.SQLDatabase{compatible, split} {
		got, err := db.GetLatestItems(ctx, 100, []string{"selected"}, nil)
		require.NoError(t, err)
		require.Equal(t, expected, got)
		after := start.Add(2 * time.Second)
		got, err = db.GetLatestItems(ctx, 2, []string{"selected"}, &after)
		require.NoError(t, err)
		require.Equal(t, expected[:2], got)
		require.NoError(t, db.Reconcile(config.SearchConfig{Columns: []string{"item.Comment"}}))
		found, err := db.SearchItems(ctx, "nebula", 100)
		require.NoError(t, err)
		require.Len(t, found, len(expected))
		var values []data.Item
		for _, value := range found {
			values = append(values, value.Item)
		}
		require.ElementsMatch(t, expected, values)
	}
}

func TestMySQLEmbeddingOrderedReadersSeeOneVersion(t *testing.T) {
	for _, isolation := range []string{"READ-COMMITTED", "REPEATABLE-READ", "SERIALIZABLE"} {
		t.Run(isolation, func(t *testing.T) {
			_, _, db, _, _ := embeddingFixture(t, isolation)
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			item := func(epoch int) data.Item {
				v := liveItem("snapshot", int64(epoch))
				v.Labels.(map[string]any)["epoch"] = epoch
				v.Labels.(map[string]any)["embedding"] = []float64{float64(epoch), .5}
				v.Comment = fmt.Sprintf("nebula epoch %d", epoch)
				return v
			}
			require.NoError(t, db.BatchInsertItems(ctx, []data.Item{item(0)}))
			// A single-document corpus gives this word zero IDF. Keep a second,
			// unrelated hidden document so full-text selection is meaningful.
			require.NoError(t, db.BatchInsertItems(ctx, []data.Item{{ItemId: "other", IsHidden: true, Timestamp: time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC), Comment: "unrelated quasar", Labels: map[string]any{"creatorName": "quasar"}}}))
			// Keep search membership stable while independently checking that
			// changing base labels/comment/count and the vector share a version.
			require.NoError(t, db.Reconcile(config.SearchConfig{Columns: []string{"item.Labels.creatorName"}}))
			initial, err := db.SearchItems(ctx, "creator", 1)
			require.NoError(t, err)
			require.Len(t, initial, 1)
			stop, done := make(chan struct{}), make(chan error, 1)
			var commits atomic.Int64
			go func() {
				for epoch := 1; ; epoch++ {
					select {
					case <-stop:
						done <- nil
						return
					default:
					}
					if err := db.BatchInsertItems(ctx, []data.Item{item(epoch)}); err != nil {
						done <- err
						return
					}
					commits.Add(1)
				}
			}()
			defer func() { close(stop); require.NoError(t, <-done) }()
			check := func(v data.Item) {
				labels := v.Labels.(map[string]any)
				epoch := labels["epoch"].(float64)
				require.Equal(t, epoch, labels["embedding"].([]any)[0])
				require.Equal(t, epoch, labels["viewCount"])
				require.Equal(t, fmt.Sprintf("nebula epoch %d", int(epoch)), v.Comment)
			}
			latestEpochs, searchEpochs := map[float64]bool{}, map[float64]bool{}
			for round := 0; round < 80; round++ {
				latest, err := db.GetLatestItems(ctx, 1, nil, nil)
				require.NoError(t, err)
				require.Len(t, latest, 1)
				check(latest[0])
				latestEpochs[latest[0].Labels.(map[string]any)["epoch"].(float64)] = true
				found, err := db.SearchItems(ctx, "creator", 1)
				require.NoError(t, err)
				require.Len(t, found, 1)
				check(found[0].Item)
				searchEpochs[found[0].Labels.(map[string]any)["epoch"].(float64)] = true
			}
			require.Positive(t, commits.Load(), "writer must overlap ordered reads")
			require.GreaterOrEqual(t, len(latestEpochs), 2)
			require.GreaterOrEqual(t, len(searchEpochs), 2)
		})
	}
}

func TestMySQLEmbeddingOrderedReadersDuringRepresentationChanges(t *testing.T) {
	_, compatible, split, _, _ := embeddingFixture(t, "REPEATABLE-READ")
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	value := liveItem("moving", 7)
	require.NoError(t, split.BatchInsertItems(ctx, []data.Item{value, {ItemId: "other", IsHidden: true, Comment: "unrelated", Labels: map[string]any{"creatorName": "quasar"}}}))
	require.NoError(t, split.Reconcile(config.SearchConfig{Columns: []string{"item.Labels.creatorName"}}))
	want, err := split.GetItem(ctx, "moving")
	require.NoError(t, err)
	stop, done := make(chan struct{}), make(chan error, 1)
	var cycles atomic.Int64
	go func() {
		for {
			select {
			case <-stop:
				done <- nil
				return
			default:
			}
			if _, e := compatible.RehydrateItemEmbeddings(ctx, []string{"moving"}); e != nil {
				done <- e
				return
			}
			if _, e := split.ConvertItemEmbeddings(ctx, []string{"moving"}); e != nil {
				done <- e
				return
			}
			cycles.Add(1)
		}
	}()
	defer func() { close(stop); require.NoError(t, <-done) }()
	for round := 0; round < 100; round++ {
		values, e := split.GetLatestItems(ctx, 1, nil, nil)
		require.NoError(t, e)
		require.Equal(t, []data.Item{want}, values)
		found, e := split.SearchItems(ctx, "creator", 1)
		require.NoError(t, e)
		require.Len(t, found, 1)
		require.Equal(t, want, found[0].Item)
	}
	require.GreaterOrEqual(t, cycles.Load(), int64(2))
}
