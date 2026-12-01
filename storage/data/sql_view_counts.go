package data

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"time"

	mysqldriver "github.com/go-sql-driver/mysql"
	"github.com/gorse-io/gorse/storage"
	"github.com/pkg/errors"
	"gorm.io/gorm"
	"gorm.io/gorm/clause"
)

// WithTwitchLiveProjection marks a source projection, not a general-purpose
// full replacement. Only this path may preserve independent label patches when
// the source's cold projection is unchanged.
type twitchLiveProjectionKey struct{}

func WithTwitchLiveProjection(ctx context.Context) context.Context {
	return context.WithValue(ctx, twitchLiveProjectionKey{}, true)
}

func IsTwitchLiveProjection(ctx context.Context) bool {
	projection, _ := ctx.Value(twitchLiveProjectionKey{}).(bool)
	return projection
}

// View counts stay numbers in the public labels object, but frequently changing
// Twitch live and YouTube video counts need not rewrite embedding-bearing rows.
type sqlItemViewCount struct {
	ItemId         string `gorm:"column:item_id;primaryKey"`
	ViewCount      int64  `gorm:"column:view_count"`
	ProjectionHash []byte `gorm:"column:projection_hash"`
}

func (d *SQLDatabase) itemViewCountsTable() string { return string(d.TablePrefix) + "item_view_counts" }
func mysqlIdentifier(name string) string           { return "`" + strings.ReplaceAll(name, "`", "``") + "`" }

func (d *SQLDatabase) initItemViewCounts() error {
	return d.gormDB.Exec(fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s (
		item_id VARCHAR(256) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL PRIMARY KEY,
		view_count BIGINT NOT NULL,
 projection_hash BINARY(32) NULL,
		FOREIGN KEY (item_id) REFERENCES %s (item_id) ON DELETE CASCADE
	) ENGINE=InnoDB`, mysqlIdentifier(d.itemViewCountsTable()), mysqlIdentifier(d.ItemsTable()))).Error
}

// A single statement reads metadata and the count from one committed snapshot.
// Legacy labels win during lazy conversion; untouched items need no backfill.
func (d *SQLDatabase) itemSelectColumns() string {
	if !d.separateTwitchViewCounts {
		return "item_id, is_hidden, categories, time_stamp, labels, comment"
	}
	base := mysqlIdentifier(d.ItemsTable())
	counts := mysqlIdentifier(d.itemViewCountsTable())
	embedded := base + ".labels"
	labels := fmt.Sprintf(`CASE WHEN JSON_TYPE(%[1]s.labels) = 'OBJECT'
		AND NOT JSON_CONTAINS_PATH(%[1]s.labels, 'one', '$.viewCount')
		THEN COALESCE((SELECT JSON_SET((%[3]s), '$.viewCount', counts.view_count)
		FROM %[2]s counts WHERE counts.item_id = %[1]s.item_id), (%[3]s))
		ELSE (%[3]s) END AS labels`, base, counts, embedded)
	columns := "item_id, is_hidden, categories, time_stamp, " + labels + ", comment"
	if d.itemEmbeddingsEnabled() {
		columns += fmt.Sprintf(`, CASE WHEN JSON_TYPE(%[1]s.labels)='OBJECT' AND NOT JSON_CONTAINS_PATH(%[1]s.labels,'one','$.embedding') THEN (SELECT e.embedding_json FROM %[2]s e WHERE e.item_id=%[1]s.item_id) ELSE NULL END AS gorse_embedding_json`, base, mysqlIdentifier(d.itemEmbeddingsTable()))
	}
	return columns
}

func splitItemViewCount(item Item) (Item, *int64, error) {
	object, ok := item.Labels.(map[string]any)
	if !ok || !((object["platform"] == "twitch" && object["externalKind"] == "Live") ||
		(object["platform"] == "youtube" && object["externalKind"] == "Video")) {
		return item, nil, nil
	}
	// Parse just the scalar with UseNumber so int64 precision is retained.
	// Other providers and large embedding arrays need no extra JSON round trip.
	encoded, err := json.Marshal(object["viewCount"])
	if err != nil {
		return Item{}, nil, err
	}
	var value any
	decoder := json.NewDecoder(bytes.NewReader(encoded))
	decoder.UseNumber()
	if err = decoder.Decode(&value); err != nil {
		return Item{}, nil, err
	}
	number, ok := value.(json.Number)
	if !ok {
		return item, nil, nil
	}
	count, err := number.Int64()
	if err != nil || count < 0 {
		return item, nil, nil
	}
	// Only a top-level key is removed; shared vectors are read, never changed.
	cold := make(map[string]any, len(object)-1)
	for key, value := range object {
		if key != "viewCount" {
			cold[key] = value
		}
	}
	item.Labels = cold
	return item, &count, nil
}

func (d *SQLDatabase) saveViewCount(tx *gorm.DB, itemId string, count *int64, projectionHash []byte, replaceHash bool) error {
	if count == nil {
		return tx.Table(d.itemViewCountsTable()).Where("item_id = ?", itemId).Delete(&sqlItemViewCount{}).Error
	}
	columns := []string{"view_count"}
	if replaceHash {
		columns = append(columns, "projection_hash")
	}
	return tx.Table(d.itemViewCountsTable()).Clauses(clause.OnConflict{
		Columns:   []clause.Column{{Name: "item_id"}},
		DoUpdates: clause.AssignmentColumns(columns),
	}).Create(&sqlItemViewCount{ItemId: itemId, ViewCount: *count, ProjectionHash: projectionHash}).Error
}

// Compare JSON in MySQL's stored representation. Its binary JSON -> text
// conversion can spell the same double differently from encoding/json, so a
// Go string comparison misclassifies real embedding vectors as changed.
// Returning booleans instead of both JSON documents also bounds response size.
type sqlProjectionComparison struct {
	ItemId          string    `gorm:"column:item_id"`
	IsHidden        bool      `gorm:"column:is_hidden"`
	Timestamp       time.Time `gorm:"column:time_stamp"`
	Comment         string    `gorm:"column:comment"`
	CategoriesEqual bool      `gorm:"column:categories_equal"`
	LabelsEqual     bool      `gorm:"column:labels_equal"`
}

func (d *SQLDatabase) projectionComparisonSelect(ids []string, rows map[string]SQLItem) (string, []any) {
	var categories, labels strings.Builder
	categories.WriteString("CASE item_id")
	labels.WriteString("CASE item_id")
	categoryArgs, labelArgs := make([]any, 0, 2*len(ids)), make([]any, 0, 2*len(ids))
	for _, id := range ids {
		categories.WriteString(" WHEN ? THEN categories = CAST(? AS JSON)")
		labels.WriteString(" WHEN ? THEN (" + d.itemEmbeddingLabelsExpression() + ") = CAST(? AS JSON)")
		categoryArgs = append(categoryArgs, id, rows[id].Categories)
		labelArgs = append(labelArgs, id, rows[id].Labels)
	}
	categories.WriteString(" ELSE FALSE END AS categories_equal")
	labels.WriteString(" ELSE FALSE END AS labels_equal")
	return "item_id, is_hidden, time_stamp, comment, " + categories.String() + ", " + labels.String(), append(categoryArgs, labelArgs...)
}

const ordinaryItemDeadlockRetries = 8

func isMySQLDeadlock(err error) bool {
	var mysqlError *mysqldriver.MySQLError
	return errors.As(err, &mysqlError) && mysqlError.Number == 1213
}

func retryMySQLDeadlocksWithBackoff(ctx context.Context, operation func() error, backoff func(context.Context, int) error) error {
	for attempt := 0; ; attempt++ {
		err := operation()
		if err == nil || !isMySQLDeadlock(err) || attempt == ordinaryItemDeadlockRetries {
			return err
		}
		if err = backoff(ctx, attempt); err != nil {
			return errors.WithStack(err)
		}
	}
}

func retryMySQLDeadlocks(ctx context.Context, operation func() error) error {
	return retryMySQLDeadlocksWithBackoff(ctx, operation, func(ctx context.Context, attempt int) error {
		// Only the deadlock victim retries; a small per-attempt delay and
		// clock jitter keep several victims from immediately colliding again
		// under SERIALIZABLE while keeping the retry window bounded.
		delay := time.Duration(attempt+1)*20*time.Millisecond +
			time.Duration(time.Now().UnixNano()%int64(20*time.Millisecond))
		select {
		case <-time.After(delay):
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	})
}

func (d *SQLDatabase) insertItemsWithViewCounts(ctx context.Context, items []Item) error {
	// Preserve first-duplicate-wins semantics and lock in a consistent order.
	unique := make(map[string]Item, len(items))
	for _, item := range items {
		if _, exists := unique[item.ItemId]; !exists {
			unique[item.ItemId] = item
		}
	}
	ids := make([]string, 0, len(unique))
	for id := range unique {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	// Keep ordinary provider batches bulk writes rather than turning every
	// YouTube ingestion batch into per-item read/write transactions.
	containsTwitchLive := false
	for _, item := range unique {
		labels, ok := item.Labels.(map[string]any)
		if ok && labels["platform"] == "twitch" && labels["externalKind"] == "Live" {
			containsTwitchLive = true
			break
		}
	}
	decisions := viewCountDecisions{}
	if !containsTwitchLive {
		rows := make(map[string]SQLItem, len(ids))
		countRows := make([]sqlItemViewCount, 0, len(ids))
		withoutCount := make([]string, 0, len(ids))
		for _, id := range ids {
			cold, count, err := splitItemViewCount(unique[id])
			if err != nil {
				return err
			}
			row := NewSQLItem(cold)
			row.Timestamp = d.normalizeTimestampForWrite(row.Timestamp)
			rows[id] = row
			if count == nil {
				withoutCount = append(withoutCount, id)
			} else {
				countRows = append(countRows, sqlItemViewCount{ItemId: id, ViewCount: *count})
			}
		}
		decisions.evaluate(ViewCountBranchUnsplittable, len(ids))
		comparisonSelect, comparisonArgs := d.projectionComparisonSelect(ids, rows)
		var committedProjectionDecisions itemProjectionDecisions
		err := retryMySQLDeadlocks(ctx, func() error {
			projectionDecisions := itemProjectionDecisions{}
			err := d.gormDB.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
				lockedIDs := make(map[string]bool)
				if d.itemEmbeddingsEnabled() {
					var locked []SQLItem
					if err := tx.Select("item_id").Clauses(clause.Locking{Strength: "UPDATE"}).Where("item_id IN ?", ids).Order("item_id").Find(&locked).Error; err != nil {
						return err
					}
					for _, row := range locked {
						lockedIDs[row.ItemId] = true
					}
				}
				var existing []sqlProjectionComparison
				if err := tx.Model(&SQLItem{}).Select(comparisonSelect, comparisonArgs...).Clauses(clause.Locking{Strength: "UPDATE"}).
					Where("item_id IN ?", ids).Order("item_id").Find(&existing).Error; err != nil {
					return err
				}
				byID := make(map[string]sqlProjectionComparison, len(existing))
				for _, row := range existing {
					byID[row.ItemId] = row
				}
				changed := make([]SQLItem, 0, len(rows))
				for _, id := range ids {
					current, exists := byID[id]
					switch {
					case !exists:
						projectionDecisions.evaluate(ItemProjectionBranchCreated)
						changed = append(changed, rows[id])
					// A row inserted after pre-lock may be visible to the locking
					// read but absent from its auxiliary subquery's snapshot. Never
					// suppress that full replacement based on an incomplete image.
					case (!d.itemEmbeddingsEnabled() || lockedIDs[id]) && current.CategoriesEqual && current.LabelsEqual &&
						current.IsHidden == rows[id].IsHidden && current.Timestamp.Equal(rows[id].Timestamp) && current.Comment == rows[id].Comment:
						projectionDecisions.evaluate(ItemProjectionBranchUnchanged)
					default:
						projectionDecisions.evaluate(ItemProjectionBranchChanged)
						changed = append(changed, rows[id])
					}
				}
				if len(changed) > 0 {
					if err := d.writeItemRows(tx, changed); err != nil {
						return err
					}
				}
				// Both representations commit together under the base-row locks.
				// Bulk count writes retain the ordinary batch's bounded round trips.
				if len(countRows) > 0 {
					if err := tx.Table(d.itemViewCountsTable()).Clauses(clause.OnConflict{
						Columns:   []clause.Column{{Name: "item_id"}},
						DoUpdates: clause.AssignmentColumns([]string{"view_count", "projection_hash"}),
					}).Create(countRows).Error; err != nil {
						return err
					}
				}
				if len(withoutCount) > 0 {
					return tx.Table(d.itemViewCountsTable()).Where("item_id IN ?", withoutCount).Delete(&sqlItemViewCount{}).Error
				}
				return nil
			})
			if err == nil {
				committedProjectionDecisions = projectionDecisions
			}
			return err
		})
		if err != nil {
			return err
		}
		decisions.committed()
		committedProjectionDecisions.committed()
		return nil
	}
	operation := func() error {
		attemptDecisions := viewCountDecisions{}
		err := d.gormDB.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
			var pendingRows []SQLItem
			var pendingCounts []sqlItemViewCount
			var clearCounts []string
			if d.itemEmbeddingsEnabled() {
				var locked []SQLItem
				if err := tx.Select("item_id").Clauses(clause.Locking{Strength: "UPDATE"}).Where("item_id IN ?", ids).Order("item_id").Find(&locked).Error; err != nil {
					return err
				}
			}
			for _, id := range ids {
				cold, count, err := splitItemViewCount(unique[id])
				if err != nil {
					return err
				}
				row := NewSQLItem(cold)
				row.Timestamp = d.normalizeTimestampForWrite(row.Timestamp)

				encoded, err := json.Marshal(row)
				if err != nil {
					return err
				}
				fingerprint := sha256.Sum256(encoded)
				labels, _ := unique[id].Labels.(map[string]any)
				state := viewCountWriteState{marked: IsTwitchLiveProjection(ctx) && labels["platform"] == "twitch" && labels["externalKind"] == "Live", splittable: count != nil}
				var current SQLItem
				err = tx.Clauses(clause.Locking{Strength: "UPDATE"}).Where("item_id = ?", id).Take(&current).Error
				state.exists = err == nil
				if err != nil && !errors.Is(err, gorm.ErrRecordNotFound) {
					return err
				}
				if state.exists && count != nil {
					var previous sqlItemViewCount
					err = tx.Table(d.itemViewCountsTable()).Where("item_id = ?", id).Take(&previous).Error
					if err != nil && !errors.Is(err, gorm.ErrRecordNotFound) {
						return err
					}
					state.countRow = err == nil
					state.sameFingerprint = state.countRow && bytes.Equal(previous.ProjectionHash, fingerprint[:])
					var currentLabels map[string]any
					if json.Unmarshal([]byte(current.Labels), &currentLabels) == nil {
						_, state.legacyLabel = currentLabels["viewCount"]
					}
				}
				// The branch describes the source/count decision. Native equality
				// can also suppress a non-short-path base rewrite with embeddings on.
				branch := classifyViewCountWrite(state)
				attemptDecisions.evaluate(branch, 1)
				if branch != ViewCountBranchShortPath {
					same := false
					if d.itemEmbeddingsEnabled() && state.exists {
						same, err = d.logicalItemRowEqual(tx, row)
						if err != nil {
							return err
						}
					}
					if !same {
						if d.itemEmbeddingsEnabled() {
							pendingRows = append(pendingRows, row)
						} else {
							if err = d.writeItemRows(tx, []SQLItem{row}); err != nil {
								return err
							}
						}
					}
				}
				if d.itemEmbeddingsEnabled() {
					if count == nil {
						clearCounts = append(clearCounts, id)
					} else {
						pendingCounts = append(pendingCounts, sqlItemViewCount{ItemId: id, ViewCount: *count, ProjectionHash: append([]byte(nil), fingerprint[:]...)})
					}
				} else {
					if err = d.saveViewCount(tx, id, count, fingerprint[:], true); err != nil {
						return err
					}
				}
			}
			if d.itemEmbeddingsEnabled() {
				if err := d.writeItemRows(tx, pendingRows); err != nil {
					return err
				}
				if len(pendingCounts) > 0 {
					if err := tx.Table(d.itemViewCountsTable()).Clauses(clause.OnConflict{Columns: []clause.Column{{Name: "item_id"}}, DoUpdates: clause.AssignmentColumns([]string{"view_count", "projection_hash"})}).Create(pendingCounts).Error; err != nil {
						return err
					}
				}
				if len(clearCounts) > 0 {
					return tx.Table(d.itemViewCountsTable()).Where("item_id IN ?", clearCounts).Delete(&sqlItemViewCount{}).Error
				}
			}
			return nil
		})
		if err == nil {
			decisions = attemptDecisions
		}
		return err
	}
	var err error
	if d.itemEmbeddingsEnabled() {
		err = retryMySQLDeadlocks(ctx, operation)
	} else {
		err = operation()
	}
	if err != nil {
		return err
	}
	decisions.committed()
	return nil
}

func (d *SQLDatabase) modifyItemWithViewCount(ctx context.Context, itemId string, patch ItemPatch) error {
	return d.gormDB.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		var row SQLItem
		if err := tx.Clauses(clause.Locking{Strength: "UPDATE"}).Where("item_id = ?", itemId).Take(&row).Error; err != nil {
			if errors.Is(err, gorm.ErrRecordNotFound) {
				return nil
			} // retain ModifyItem's absent-item semantics
			return err
		}
		cold, count, err := splitItemViewCount(Item{ItemId: itemId, Labels: patch.Labels})
		if err != nil {
			return err
		}
		patch.Labels = cold.Labels
		if err = d.modifyItemColumns(tx, itemId, patch); err != nil {
			return err
		}
		return d.saveViewCount(tx, itemId, count, nil, false)
	})
}

// AtomicItemLabelPatcher is optional. The validator runs against the actual
// merged object while the item row is locked, retaining endpoint size/vector
// checks without a read/modify/write race with a viewer-count projection.
// validate must be repeatable: an embedding transaction may retry a deadlock.
type AtomicItemLabelPatcher interface {
	PatchItemLabelsAtomic(context.Context, string, map[string]any, func(Item) error) (Item, bool, error)
}

func (d *SQLDatabase) PatchItemLabelsAtomic(ctx context.Context, itemId string, patch map[string]any, validate func(Item) error) (Item, bool, error) {
	if !d.separateTwitchViewCounts {
		return Item{}, false, nil
	}
	var item Item
	changed := false
	operation := func() error {
		item = Item{}
		changed = false
		return d.gormDB.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
			// Lock the base row first, matching all full-item/count writers.
			var row SQLItem
			if err := tx.Select("item_id").Clauses(clause.Locking{Strength: "UPDATE"}).Where("item_id = ?", itemId).Take(&row).Error; err != nil {
				if errors.Is(err, gorm.ErrRecordNotFound) {
					return storage.ErrNotFound
				}
				return err
			}
			query := tx.Table(d.ItemsTable()).Select(d.itemSelectColumns()).Where("item_id = ?", itemId)
			if d.itemEmbeddingsEnabled() {
				var row sqlItemRead
				if err := query.Take(&row).Error; err != nil {
					return err
				}
				var err error
				item, err = row.materialize()
				if err != nil {
					return err
				}
			} else {
				if err := query.Take(&item).Error; err != nil {
					return err
				}
			}
			// Seed legacy rows with their pre-patch source fingerprint. Subsequent
			// count-only projections must not overwrite this patch's embedding.
			originalCold, _, err := splitItemViewCount(item)
			if err != nil {
				return err
			}
			originalRow := NewSQLItem(originalCold)
			originalRow.Timestamp = d.normalizeTimestampForWrite(originalRow.Timestamp)
			originalBytes, err := json.Marshal(originalRow)
			if err != nil {
				return err
			}
			originalHash := sha256.Sum256(originalBytes)
			labels, ok := item.Labels.(map[string]any)
			if item.Labels == nil {
				labels = make(map[string]any)
				ok = true
			}
			if !ok {
				return errors.New("item labels are not a JSON object and cannot be merged")
			}
			for key, value := range patch {
				if value == nil {
					delete(labels, key)
				} else {
					labels[key] = value
				}
			}
			item.Labels = labels
			if err := validate(item); err != nil {
				return err
			}
			cold, count, err := splitItemViewCount(item)
			if err != nil {
				return err
			}
			_, replacesEmbedding := patch["embedding"]
			preserveEmbedding := d.itemEmbeddingsEnabled() && !replacesEmbedding
			if preserveEmbedding {
				withoutVector := make(map[string]any)
				for key, value := range cold.Labels.(map[string]any) {
					if key != "embedding" {
						withoutVector[key] = value
					}
				}
				cold.Labels = withoutVector
			}
			encoded, err := json.Marshal(cold.Labels)
			if err != nil {
				return err
			}
			// Let MySQL compare binary JSON instead of its lossy display spelling.
			// The predicate makes an identical patch a zero-row update; RowsAffected
			// stays correct even when the client uses CLIENT_FOUND_ROWS.
			if d.itemEmbeddingsEnabled() {
				changed, err = d.writePatchedLabelsWithEmbeddings(tx, itemId, string(encoded), preserveEmbedding)
				if err != nil {
					return err
				}
			} else {
				update := tx.Model(&SQLItem{}).Where("item_id = ? AND NOT (labels = CAST(? AS JSON))", itemId, string(encoded)).Update("labels", string(encoded))
				if update.Error != nil {
					return update.Error
				}
				changed = update.RowsAffected > 0
			}
			return d.saveViewCount(tx, itemId, count, originalHash[:], false)
		})
	}
	var err error
	if d.itemEmbeddingsEnabled() {
		err = retryMySQLDeadlocks(ctx, operation)
	} else {
		err = operation()
	}
	if err == nil {
		result := "unchanged"
		if changed {
			result = "changed"
		}
		ItemLabelPatchCommitsTotal.WithLabelValues(result).Inc()
	}
	return item, true, errors.WithStack(err)
}
