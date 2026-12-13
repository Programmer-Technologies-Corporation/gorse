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
	"context"

	"github.com/pkg/errors"
)

const bufSize = 1

// The master reconciles deletions after a successful scan. A cursor failure
// after some rows must never look like a complete, shorter dataset.
func readBatches[T any](ctx context.Context, batches chan<- []T, size int,
	next func() bool, cursorErr func() error, scan func(*T) error,
) error {
	batch := make([]T, 0, size)
	for next() {
		var row T
		batch = append(batch, row)
		if err := scan(&batch[len(batch)-1]); err != nil {
			return errors.WithStack(err)
		}
		if len(batch) == size {
			if err := sendBatch(ctx, batches, batch); err != nil {
				return err
			}
			batch = make([]T, 0, size)
		}
	}
	if err := cursorErr(); err != nil {
		return errors.WithStack(err)
	}
	if len(batch) > 0 {
		return sendBatch(ctx, batches, batch)
	}
	return ctx.Err()
}

// A consumer can leave without draining the rest of the stream.
func sendBatch[T any](ctx context.Context, batches chan<- []T, batch []T) error {
	select {
	case batches <- batch:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
