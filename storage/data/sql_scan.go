// Copyright 2026 gorse Project Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package data

import (
	"database/sql"
	"encoding/json"

	"github.com/pkg/errors"
)

// The driver's []byte is borrowed only for the duration of Scan. In
// particular, cancellation can cause lib/pq to reuse it in Rows.Close
// before GORM's deferred JSON deserialization runs. Decode while Scan
// still holds the row, without copying an entire embedding first.
type jsonColumn struct {
	dest any
}

func (c jsonColumn) Scan(src any) error {
	var raw []byte
	switch value := src.(type) {
	case nil:
		return nil
	case []byte:
		raw = value
	case string:
		raw = []byte(value)
	default:
		// SQLite can return a numeric JSON scalar as a native number.
		var err error
		raw, err = json.Marshal(value)
		if err != nil {
			return err
		}
	}
	if len(raw) == 0 {
		return nil
	}
	return json.Unmarshal(raw, c.dest)
}

// Keep the order in sync with itemSelectColumns, including the projection
// that joins the current view count into labels. Search appends a score.
func itemFields(item *Item) []any {
	return []any{&item.ItemId, &item.IsHidden, jsonColumn{&item.Categories}, &item.Timestamp, jsonColumn{&item.Labels}, &item.Comment}
}

const userColumns = "user_id, labels, comment"

func userFields(user *User) []any {
	return []any{&user.UserId, jsonColumn{&user.Labels}, &user.Comment}
}

const feedbackColumns = "feedback_type, user_id, item_id, value, time_stamp, updated, labels, comment"
const aggregatedFeedbackColumns = "feedback_type, user_id, item_id, sum(value) AS value, min(time_stamp) AS time_stamp, max(updated) AS updated, anyLast(labels) AS labels, anyLast(comment) AS comment"

func feedbackFields(f *Feedback) []any {
	return []any{&f.FeedbackType, &f.UserId, &f.ItemId, &f.Value, &f.Timestamp, &f.Updated, jsonColumn{&f.Labels}, &f.Comment}
}

func readFeedbackRows(rows *sql.Rows) ([]Feedback, error) {
	defer rows.Close()
	feedbacks := make([]Feedback, 0)
	for rows.Next() {
		var f Feedback
		if err := rows.Scan(feedbackFields(&f)...); err != nil {
			return nil, errors.WithStack(err)
		}
		feedbacks = append(feedbacks, f)
	}
	if err := rows.Err(); err != nil {
		return nil, errors.WithStack(err)
	}
	return feedbacks, nil
}
