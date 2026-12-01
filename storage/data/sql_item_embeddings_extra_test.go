package data_test

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

func TestMySQLEmbeddingFeedbackAndLogicalExportImport(t *testing.T) {
	_, _, source, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	_, _, target, _, _ := embeddingFixture(t, "READ-COMMITTED")
	ctx := context.Background()
	require.NoError(t, source.BatchInsertFeedback(ctx, []data.Feedback{{FeedbackKey: data.FeedbackKey{FeedbackType: "watch", UserId: "synthetic-user", ItemId: "created-by-feedback"}, Timestamp: time.Now().UTC()}}, true, true, true))
	_, err := source.GetItem(ctx, "created-by-feedback")
	require.NoError(t, err)
	require.Zero(t, embeddingCount(t, client, prefix))
	require.NoError(t, source.BatchInsertItems(ctx, []data.Item{liveItem("created-by-feedback", 8), liveItem("second", 9)}))
	ch, errs := source.GetItemStream(ctx, 1, nil)
	var exported []data.Item
	for batch := range ch {
		exported = append(exported, batch...)
	}
	require.NoError(t, <-errs)
	require.Len(t, exported, 2)
	b, err := json.Marshal(exported)
	require.NoError(t, err)
	require.NotContains(t, string(b), "gorse_embedding_json")
	require.NoError(t, target.BatchInsertItems(ctx, exported))
	for _, item := range exported {
		got, err := target.GetItem(ctx, item.ItemId)
		require.NoError(t, err)
		require.Equal(t, item, got)
	}
	require.NoError(t, source.Purge())
	require.Zero(t, embeddingCount(t, client, prefix))
}

func TestMySQLEmbeddingConcurrentFirstInsertBatches(t *testing.T) {
	for _, isolation := range []string{"READ-COMMITTED", "REPEATABLE-READ", "SERIALIZABLE"} {
		t.Run(isolation, func(t *testing.T) {
			_, _, db, _, _ := embeddingFixture(t, isolation)
			ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			defer cancel()
			for round := 0; round < 4; round++ {
				ids := []string{fmt.Sprintf("a-%d", round), fmt.Sprintf("z-%d", round)}
				start := make(chan struct{})
				errs := make(chan error, 2)
				var wg sync.WaitGroup
				wg.Add(2)
				for actor := 1; actor <= 2; actor++ {
					go func(actor int) {
						defer wg.Done()
						items := []data.Item{liveItem(ids[actor%2], int64(actor)), liveItem(ids[1-actor%2], int64(actor))}
						for i := range items {
							items[i].Comment = fmt.Sprint(actor)
							items[i].Labels.(map[string]any)["embedding"] = []float64{float64(actor), .5}
						}
						<-start
						errs <- db.BatchInsertItems(data.WithTwitchLiveProjection(ctx), items)
					}(actor)
				}
				close(start)
				wg.Wait()
				close(errs)
				for err := range errs {
					require.NoError(t, err)
				}
				items, err := db.BatchGetItems(ctx, ids, data.GetOptions{})
				require.NoError(t, err)
				require.Len(t, items, 2)
				for _, item := range items {
					labels := item.Labels.(map[string]any)
					require.Equal(t, labels["viewCount"], labels["embedding"].([]any)[0])
					require.Equal(t, fmt.Sprint(int(labels["viewCount"].(float64))), item.Comment)
				}
				require.Equal(t, items[0].Comment, items[1].Comment, "batch must commit as a unit")
			}
		})
	}
}

func TestMySQLEmbeddingExactCommentChanges(t *testing.T) {
	for _, mode := range []string{"compatible", "split"} {
		for _, path := range []string{"modify", "marked", "unmarked"} {
			t.Run(mode+"/"+path, func(t *testing.T) {
				_, compatible, split, _, _ := embeddingFixture(t, "READ-COMMITTED")
				db := split
				if mode == "compatible" {
					db = compatible
				}
				ctx := context.Background()
				if path == "marked" {
					ctx = data.WithTwitchLiveProjection(ctx)
				}
				item := liveItem("comment", 3)
				item.Comment = "Nebula résumé"
				require.NoError(t, db.BatchInsertItems(ctx, []data.Item{item}))
				for _, comment := range []string{"nebula résumé", "nebula resume", "nebula resume "} {
					item.Comment = comment
					for repeat := 0; repeat < 2; repeat++ {
						if path == "modify" {
							require.NoError(t, db.ModifyItem(ctx, item.ItemId, data.ItemPatch{Comment: &comment}))
						} else {
							require.NoError(t, db.BatchInsertItems(ctx, []data.Item{item}))
						}
						got, err := db.GetItem(ctx, item.ItemId)
						require.NoError(t, err)
						require.Equal(t, comment, got.Comment)
					}
				}
			})
		}
	}
}

func TestMySQLEmbeddingRejectsIncompatibleTable(t *testing.T) {
	_, _, db, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	_, err := client.Exec("ALTER TABLE " + prefix + "item_embeddings MODIFY embedding JSON NULL")
	require.NoError(t, err)
	require.ErrorContains(t, db.Init(), "schema is incompatible")
	_, err = client.Exec("ALTER TABLE " + prefix + "item_embeddings MODIFY embedding JSON NOT NULL")
	require.NoError(t, err)
	require.NoError(t, db.Init())
	var fk string
	require.NoError(t, client.QueryRow("SELECT constraint_name FROM information_schema.key_column_usage WHERE table_schema=DATABASE() AND table_name=? AND referenced_table_name=?", prefix+"item_embeddings", prefix+"items").Scan(&fk))
	_, err = client.Exec("ALTER TABLE " + prefix + "item_embeddings DROP FOREIGN KEY `" + fk + "`")
	require.NoError(t, err)
	require.ErrorContains(t, db.Init(), "schema is incompatible")
}

func TestMySQLEmbeddingCompatibleModifyAndVectorOnlyWrite(t *testing.T) {
	_, compatible, split, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	ctx := data.WithTwitchLiveProjection(context.Background())
	item := liveItem("live", 8)
	require.NoError(t, split.BatchInsertItems(ctx, []data.Item{item}))
	var fingerprint []byte
	require.NoError(t, client.QueryRow("SELECT projection_hash FROM "+prefix+"item_view_counts WHERE item_id='live'").Scan(&fingerprint))
	comment := "metadata-only edit"
	require.NoError(t, compatible.ModifyItem(ctx, "live", data.ItemPatch{Comment: &comment}))
	require.Zero(t, embeddingCount(t, client, prefix))
	got, err := compatible.GetItem(ctx, "live")
	require.NoError(t, err)
	require.Equal(t, normalizedItem(t, item).Labels, got.Labels)
	var after []byte
	require.NoError(t, client.QueryRow("SELECT projection_hash FROM "+prefix+"item_view_counts WHERE item_id='live'").Scan(&after))
	require.Equal(t, fingerprint, after)
	_, err = split.ConvertItemEmbeddings(ctx, []string{"live"})
	require.NoError(t, err)
	require.NoError(t, split.ModifyItem(ctx, "live", data.ItemPatch{Labels: map[string]any{"tag": "replacement"}}))
	require.Zero(t, embeddingCount(t, client, prefix))

	ordinary := data.Item{ItemId: "ordinary", Labels: map[string]any{"embedding": []float64{.25, .5}, "tag": "same"}}
	require.NoError(t, split.BatchInsertItems(ctx, []data.Item{ordinary}))
	// Fail if the vector-only full replacement changes any base value. No binlog
	// payload is read or copied; native row equality checks the physical layout.
	_, err = client.Exec("CREATE TRIGGER " + prefix + "unchanged_base BEFORE UPDATE ON " + prefix + "items FOR EACH ROW BEGIN IF NEW.item_id='ordinary' AND NOT (NEW.labels=OLD.labels AND CAST(NEW.comment AS BINARY)=CAST(OLD.comment AS BINARY) AND NEW.categories=OLD.categories AND NEW.is_hidden=OLD.is_hidden AND NEW.time_stamp=OLD.time_stamp) THEN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='unexpected base change'; END IF; END")
	require.NoError(t, err)
	ordinary.Labels.(map[string]any)["embedding"] = []float64{.75, .875}
	require.NoError(t, split.BatchInsertItems(ctx, []data.Item{ordinary}))
	got, err = split.GetItem(ctx, "ordinary")
	require.NoError(t, err)
	require.Equal(t, normalizedItem(t, ordinary).Labels, got.Labels)
}

func TestMySQLEmbeddingAdjacentKeyPatchAndBatchConcurrency(t *testing.T) {
	for _, isolation := range []string{"REPEATABLE-READ", "SERIALIZABLE"} {
		t.Run(isolation, func(t *testing.T) {
			_, _, db, _, _ := embeddingFixture(t, isolation)
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			var initial []data.Item
			for i := 0; i < 12; i++ {
				initial = append(initial, liveItem(fmt.Sprintf("key-%02d", i), 1))
			}
			require.NoError(t, db.BatchInsertItems(data.WithTwitchLiveProjection(ctx), initial))
			start := make(chan struct{})
			errs := make(chan error, 3)
			for actor := 0; actor < 3; actor++ {
				go func(actor int) {
					<-start
					for i := 0; i < 40; i++ {
						id := fmt.Sprintf("key-%02d", (i*7+actor)%12)
						var err error
						if actor == 0 {
							_, _, err = db.PatchItemLabelsAtomic(ctx, id, map[string]any{"embedding": []float64{float64(i), .5}, "patched": true}, func(data.Item) error { return nil })
						} else if actor == 1 {
							_, _, err = db.PatchItemLabelsAtomic(ctx, id, map[string]any{"embedding": nil}, func(data.Item) error { return nil })
						} else {
							items := []data.Item{liveItem(id, int64(i+2)), liveItem(fmt.Sprintf("key-%02d", (i*7+actor+1)%12), int64(i+2))}
							err = db.BatchInsertItems(data.WithTwitchLiveProjection(ctx), items)
						}
						if err != nil {
							errs <- err
							return
						}
					}
					errs <- nil
				}(actor)
			}
			close(start)
			for i := 0; i < 3; i++ {
				require.NoError(t, <-errs)
			}
			for _, item := range initial {
				got, err := db.GetItem(ctx, item.ItemId)
				require.NoError(t, err)
				require.NotNil(t, got.Labels.(map[string]any)["viewCount"])
			}
		})
	}
}
