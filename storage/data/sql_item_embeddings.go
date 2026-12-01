package data

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/pkg/errors"
	"gorm.io/gorm"
	"gorm.io/gorm/clause"
)

type sqlItemEmbedding struct {
	ItemId    string `gorm:"column:item_id;primaryKey"`
	Embedding string `gorm:"column:embedding"`
}

// Internal projection only: the public Item/JSON shape never exposes storage
// details. Reading the vector in the same statement preserves snapshot atomicity
// without rebuilding its large JSON array inside MySQL.
type sqlItemRead struct {
	Item          `gorm:"embedded"`
	EmbeddingJSON []byte  `gorm:"column:gorse_embedding_json"`
	Score         float64 `gorm:"column:score"`
}

func (r *sqlItemRead) materialize() (Item, error) {
	if r.EmbeddingJSON != nil {
		if labels, ok := r.Labels.(map[string]any); ok {
			if _, inline := labels["embedding"]; !inline {
				vector, err := decodeEmbeddingJSON(r.EmbeddingJSON)
				if err != nil {
					return Item{}, err
				}
				labels["embedding"] = vector
			}
		}
	}
	return r.Item, nil
}

func (d *SQLDatabase) scanItemRow(rows *sql.Rows, item *Item) error {
	if !d.itemEmbeddingsEnabled() {
		return d.gormDB.ScanRows(rows, item)
	}
	var row sqlItemRead
	if err := d.gormDB.ScanRows(rows, &row); err != nil {
		return err
	}
	value, err := row.materialize()
	if err != nil {
		return err
	}
	*item = value
	return nil
}

func (d *SQLDatabase) scanScoredItemRow(rows *sql.Rows, item *ScoredItem) error {
	if !d.itemEmbeddingsEnabled() {
		return d.gormDB.ScanRows(rows, item)
	}
	var row sqlItemRead
	if err := d.gormDB.ScanRows(rows, &row); err != nil {
		return err
	}
	value, err := row.materialize()
	if err != nil {
		return err
	}
	item.Item = value
	item.Score = row.Score
	return nil
}

func (d *SQLDatabase) itemEmbeddingsTable() string { return string(d.TablePrefix) + "item_embeddings" }
func (d *SQLDatabase) itemEmbeddingsEnabled() bool {
	return d.driver == MySQL && (d.itemEmbeddingsMode == "compatible" || d.itemEmbeddingsMode == "split")
}

func (d *SQLDatabase) initItemEmbeddings() error {
	if !d.itemEmbeddingsEnabled() {
		var exists bool
		if err := d.gormDB.Raw("SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name=?)", d.itemEmbeddingsTable()).Scan(&exists).Error; err != nil {
			return err
		}
		if exists {
			var populated bool
			if err := d.gormDB.Raw("SELECT EXISTS(SELECT 1 FROM " + mysqlIdentifier(d.itemEmbeddingsTable()) + " LIMIT 1)").Scan(&populated).Error; err != nil {
				return err
			}
			if populated {
				return errors.New("item embeddings exist: use compatible mode or rehydrate before disabling")
			}
		}
		return nil
	}
	if err := d.gormDB.Exec(fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s (
	 item_id VARCHAR(256) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL PRIMARY KEY,
	 embedding JSON NOT NULL,
 embedding_json LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_bin GENERATED ALWAYS AS (CAST(embedding AS CHAR CHARACTER SET utf8mb4)) STORED,
	 FOREIGN KEY(item_id) REFERENCES %s(item_id) ON DELETE CASCADE
	) ENGINE=InnoDB`, mysqlIdentifier(d.itemEmbeddingsTable()), mysqlIdentifier(d.ItemsTable()))).Error; err != nil {
		return err
	}
	return d.verifyItemEmbeddingsSchema()
}

func (d *SQLDatabase) verifyItemEmbeddingsSchema() error {
	// IF NOT EXISTS must not silently accept an unrelated/incomplete table.
	var valid bool
	err := d.gormDB.Raw(`SELECT
	 (SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=DATABASE() AND table_name=? AND
	 ((column_name='item_id' AND data_type='varchar' AND character_maximum_length=256 AND collation_name='utf8mb4_bin' AND is_nullable='NO') OR
	  (column_name='embedding' AND data_type='json' AND is_nullable='NO') OR
 (column_name='embedding_json' AND data_type='longtext' AND collation_name='utf8mb4_bin' AND extra='STORED GENERATED' AND LOWER(REPLACE(REPLACE(generation_expression,CHAR(96),''),' ',''))='cast(embeddingascharcharsetutf8mb4)')))=3
	 AND (SELECT COUNT(*) FROM information_schema.columns WHERE table_schema=DATABASE() AND table_name=?)=3
	 AND EXISTS(SELECT 1 FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name=? AND engine='InnoDB')
	 AND (SELECT COUNT(*) FROM information_schema.statistics WHERE table_schema=DATABASE() AND table_name=? AND index_name='PRIMARY')=1
	 AND EXISTS(SELECT 1 FROM information_schema.statistics WHERE table_schema=DATABASE() AND table_name=? AND index_name='PRIMARY' AND column_name='item_id')
	 AND EXISTS(SELECT 1 FROM information_schema.key_column_usage k JOIN information_schema.referential_constraints r
	 ON r.constraint_schema=k.constraint_schema AND r.table_name=k.table_name AND r.constraint_name=k.constraint_name
	 WHERE k.table_schema=DATABASE() AND k.table_name=? AND k.column_name='item_id'
	 AND k.referenced_table_schema=DATABASE() AND k.referenced_table_name=? AND k.referenced_column_name='item_id' AND r.delete_rule='CASCADE')`,
		d.itemEmbeddingsTable(), d.itemEmbeddingsTable(), d.itemEmbeddingsTable(), d.itemEmbeddingsTable(), d.itemEmbeddingsTable(), d.itemEmbeddingsTable(), d.ItemsTable()).Scan(&valid).Error
	if err != nil {
		return err
	}

	if !valid {
		return errors.New("item embedding table schema is incompatible; verify columns, primary key and cascading item foreign key")
	}
	return nil
}

// A column expression (not an outer JOIN) keeps every existing ID/order/search
// query unambiguous and reads metadata/embedding from the same SQL snapshot.
func (d *SQLDatabase) itemEmbeddingLabelsExpression() string {
	base := mysqlIdentifier(d.ItemsTable())
	if !d.itemEmbeddingsEnabled() {
		return base + ".labels"
	}
	return fmt.Sprintf(`CASE WHEN JSON_TYPE(%[1]s.labels)='OBJECT' AND NOT JSON_CONTAINS_PATH(%[1]s.labels,'one','$.embedding')
	 THEN COALESCE((SELECT JSON_SET(%[1]s.labels,'$.embedding',e.embedding) FROM %[2]s e WHERE e.item_id=%[1]s.item_id),%[1]s.labels)
	 ELSE %[1]s.labels END`, base, mysqlIdentifier(d.itemEmbeddingsTable()))
}

// RawMessage avoids a second float conversion of already serialized inputs.
// Stored-data migration below uses native SQL JSON extraction instead.
func splitSQLItemEmbedding(row SQLItem) (SQLItem, *sqlItemEmbedding, error) {
	var object map[string]json.RawMessage
	if err := json.Unmarshal([]byte(row.Labels), &object); err != nil || object == nil {
		return row, nil, nil
	}
	vector, ok := object["embedding"]
	if !ok {
		return row, nil, nil
	}
	delete(object, "embedding")
	b, err := json.Marshal(object)
	if err != nil {
		return row, nil, err
	}
	row.Labels = string(b)
	return row, &sqlItemEmbedding{ItemId: row.ItemId, Embedding: string(vector)}, nil
}

// Caller owns base-row locks and has selected genuinely changed base rows.
// Count-only and suppressed writes must never call this to convert legacy rows.
func (d *SQLDatabase) writeItemRows(tx *gorm.DB, rows []SQLItem) error {
	if len(rows) == 0 {
		return nil
	}
	physical := append([]SQLItem(nil), rows...)
	var vectors []sqlItemEmbedding
	var clear []string
	if d.itemEmbeddingsEnabled() {
		for i, row := range physical {
			var vector *sqlItemEmbedding
			if d.itemEmbeddingsMode == "split" {
				var err error
				physical[i], vector, err = splitSQLItemEmbedding(row)
				if err != nil {
					return err
				}
			}
			if vector != nil {
				vectors = append(vectors, *vector)
			} else {
				clear = append(clear, row.ItemId)
			}
		}
	}
	if err := tx.Clauses(clause.OnConflict{Columns: []clause.Column{{Name: "item_id"}}, DoUpdates: clause.AssignmentColumns([]string{"is_hidden", "categories", "time_stamp", "labels", "comment"})}).Create(physical).Error; err != nil {
		return err
	}
	if len(vectors) > 0 {
		// GORM's MySQL dialect uses VALUES for its upsert aliases. Native JSON
		// equality suppresses writes even when equivalent numbers print differently.
		// The authoritative native JSON column retains MySQL numeric semantics.
		// MySQL computes the text read cache atomically on the same row.
		if err := tx.Table(d.itemEmbeddingsTable()).Clauses(clause.OnConflict{Columns: []clause.Column{{Name: "item_id"}}, DoUpdates: clause.Assignments(map[string]any{"embedding": gorm.Expr("IF(embedding=VALUES(embedding),embedding,VALUES(embedding))")})}).Create(vectors).Error; err != nil {
			return err
		}
	}
	if len(clear) > 0 {
		return tx.Table(d.itemEmbeddingsTable()).Where("item_id IN ?", clear).Delete(&sqlItemEmbedding{}).Error
	}
	return nil
}

func (d *SQLDatabase) logicalItemRowEqual(tx *gorm.DB, row SQLItem) (bool, error) {
	var same bool
	// Comments are exact API values, regardless of the database's text collation.
	err := tx.Table(d.ItemsTable()).Select("is_hidden=? AND categories=CAST(? AS JSON) AND time_stamp=? AND CAST(comment AS BINARY)=CAST(? AS BINARY) AND ("+d.itemEmbeddingLabelsExpression()+")=CAST(? AS JSON)", row.IsHidden, row.Categories, row.Timestamp, row.Comment, row.Labels).Where("item_id=?", row.ItemId).Scan(&same).Error
	return same, err
}

func (d *SQLDatabase) modifyItemWithEmbeddings(ctx context.Context, id string, patch ItemPatch) error {
	if patch.IsHidden == nil && patch.Categories == nil && patch.Labels == nil && patch.Comment == nil && patch.Timestamp == nil {
		return nil
	}
	return retryMySQLDeadlocks(ctx, func() error {
		return d.gormDB.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
			var row SQLItem
			if err := tx.Clauses(clause.Locking{Strength: "UPDATE"}).Where("item_id=?", id).Take(&row).Error; err != nil {
				if errors.Is(err, gorm.ErrRecordNotFound) {
					return nil
				}
				return err
			}
			if patch.Labels == nil {
				updates := map[string]any{}
				if patch.IsHidden != nil {
					updates["is_hidden"] = *patch.IsHidden
				}
				if patch.Categories != nil {
					b, err := json.Marshal(patch.Categories)
					if err != nil {
						return err
					}
					updates["categories"] = string(b)
				}
				if patch.Comment != nil {
					updates["comment"] = *patch.Comment
				}
				if patch.Timestamp != nil {
					updates["time_stamp"] = d.normalizeTimestampForWrite(*patch.Timestamp)
				}
				if d.itemEmbeddingsMode == "compatible" {
					updates["labels"] = gorm.Expr(d.itemEmbeddingLabelsExpression())
				}
				if err := tx.Table(d.ItemsTable()).Where("item_id=?", id).Updates(updates).Error; err != nil {
					return err
				}
				if d.itemEmbeddingsMode == "compatible" {
					return tx.Table(d.itemEmbeddingsTable()).Where("item_id=?", id).Delete(&sqlItemEmbedding{}).Error
				}
				return nil
			}
			// Labels here are an explicit full replacement, not a merge.
			if patch.IsHidden != nil {
				row.IsHidden = *patch.IsHidden
			}
			if patch.Categories != nil {
				b, err := json.Marshal(patch.Categories)
				if err != nil {
					return err
				}
				row.Categories = string(b)
			}
			if patch.Comment != nil {
				row.Comment = *patch.Comment
			}
			if patch.Timestamp != nil {
				row.Timestamp = d.normalizeTimestampForWrite(*patch.Timestamp)
			}
			var count *int64
			if patch.Labels != nil {
				cold, c, err := splitItemViewCount(Item{ItemId: id, Labels: patch.Labels})
				if err != nil {
					return err
				}
				count = c
				b, err := json.Marshal(cold.Labels)
				if err != nil {
					return err
				}
				row.Labels = string(b)
			}
			same, err := d.logicalItemRowEqual(tx, row)
			if err != nil {
				return err
			}
			if !same {
				if err = d.writeItemRows(tx, []SQLItem{row}); err != nil {
					return err
				}
			}
			if patch.Labels != nil {
				return d.saveViewCount(tx, id, count, nil, false)
			}
			return nil
		})
	})
}

func (d *SQLDatabase) writePatchedLabelsWithEmbeddings(tx *gorm.DB, id, labels string, preserveEmbedding bool) (bool, error) {
	if preserveEmbedding {
		// Preserve the native value, including inline legacy vectors. Reading and
		// re-parsing MySQL's display spelling can change floating-point bits.
		source := "labels"
		if d.itemEmbeddingsMode == "compatible" {
			source = d.itemEmbeddingLabelsExpression()
		}
		expression := "CASE WHEN JSON_TYPE(" + source + ")='OBJECT' AND JSON_CONTAINS_PATH(" + source + ",'one','$.embedding') THEN JSON_SET(CAST(? AS JSON),'$.embedding',JSON_EXTRACT(" + source + ",'$.embedding')) ELSE CAST(? AS JSON) END"
		r := tx.Table(d.ItemsTable()).Where("item_id=? AND NOT(labels=("+expression+"))", id, labels, labels).Update("labels", gorm.Expr(expression, labels, labels))
		if r.Error != nil {
			return false, r.Error
		}
		if d.itemEmbeddingsMode == "compatible" {
			if err := tx.Table(d.itemEmbeddingsTable()).Where("item_id=?", id).Delete(&sqlItemEmbedding{}).Error; err != nil {
				return false, err
			}
		}
		return r.RowsAffected > 0, nil
	}
	var row SQLItem
	if err := tx.Where("item_id=?", id).Take(&row).Error; err != nil {
		return false, err
	}
	row.Labels = labels
	same, err := d.logicalItemRowEqual(tx, row)
	if err != nil || same {
		return false, err
	}
	return true, d.writeItemRows(tx, []SQLItem{row})
}

func (d *SQLDatabase) changeItemEmbeddingRepresentationGuarded(ctx context.Context, ids []string, rollback bool, guard func(*gorm.DB) error) (int64, error) {
	if !d.itemEmbeddingsEnabled() {
		return 0, errors.New("item embeddings are disabled")
	}
	if len(ids) > 100 {
		return 0, errors.New("embedding maintenance chunk exceeds 100 item IDs")
	}
	if len(ids) == 0 {
		return 0, nil
	}
	ordered := append([]string(nil), ids...)
	sort.Strings(ordered)
	base, aux := mysqlIdentifier(d.ItemsTable()), mysqlIdentifier(d.itemEmbeddingsTable())
	var changed int64
	err := retryMySQLDeadlocks(ctx, func() error {
		changed = 0
		return d.gormDB.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
			var locked []SQLItem
			if err := tx.Select("item_id").Clauses(clause.Locking{Strength: "UPDATE"}).Where("item_id IN ?", ordered).Order("item_id").Find(&locked).Error; err != nil {
				return err
			}
			if guard != nil {
				if err := guard(tx); err != nil {
					return err
				}
			}
			for _, row := range locked {
				var conflict bool
				if err := tx.Raw("SELECT EXISTS(SELECT 1 FROM "+base+" i JOIN "+aux+" e ON e.item_id=i.item_id WHERE i.item_id=? AND (JSON_TYPE(i.labels)<>'OBJECT' OR (JSON_CONTAINS_PATH(i.labels,'one','$.embedding') AND NOT(JSON_EXTRACT(i.labels,'$.embedding')=e.embedding))))", row.ItemId).Scan(&conflict).Error; err != nil {
					return err
				}
				if conflict {
					return errors.New("conflicting inline and auxiliary embedding; chunk aborted")
				}
				if rollback {
					if err := tx.Exec("UPDATE "+base+" i JOIN "+aux+" e ON e.item_id=i.item_id SET i.labels=JSON_SET(i.labels,'$.embedding',e.embedding) WHERE i.item_id=? AND NOT JSON_CONTAINS_PATH(i.labels,'one','$.embedding')", row.ItemId).Error; err != nil {
						return err
					}
					r := tx.Exec("DELETE FROM "+aux+" WHERE item_id=?", row.ItemId)
					if r.Error != nil {
						return r.Error
					}
					changed += r.RowsAffected
				} else {
					if err := tx.Exec("INSERT INTO "+aux+" (item_id,embedding) SELECT item_id,JSON_EXTRACT(labels,'$.embedding') FROM "+base+" WHERE item_id=? AND JSON_TYPE(labels)='OBJECT' AND JSON_CONTAINS_PATH(labels,'one','$.embedding') ON DUPLICATE KEY UPDATE embedding=VALUES(embedding)", row.ItemId).Error; err != nil {
						return err
					}
					r := tx.Exec("UPDATE "+base+" SET labels=JSON_MERGE_PRESERVE(JSON_OBJECT(),JSON_REMOVE(labels,'$.embedding')) WHERE item_id=? AND JSON_TYPE(labels)='OBJECT' AND JSON_CONTAINS_PATH(labels,'one','$.embedding')", row.ItemId)
					if r.Error != nil {
						return r.Error
					}
					changed += r.RowsAffected
					if r.RowsAffected > 0 {
						var free int
						if err := tx.Raw("SELECT JSON_STORAGE_FREE(labels) FROM "+base+" WHERE item_id=?", row.ItemId).Scan(&free).Error; err != nil {
							return err
						}
						if free != 0 {
							return errors.New("embedding conversion did not compact base JSON; chunk aborted")
						}
					}
				}
			}
			if guard != nil {
				return guard(tx)
			}
			return nil
		})
	})
	if err != nil {
		return 0, err
	}
	return changed, nil
}
