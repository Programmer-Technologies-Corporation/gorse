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

package cluster

import (
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

type trackedDatabase struct {
	data.NoDatabase
	closed atomic.Int32
}

func (d *trackedDatabase) Close() error {
	d.closed.Add(1)
	return nil
}

func TestReleaseWaitsForAllBorrowers(t *testing.T) {
	db := &trackedDatabase{}
	stores := &Stores{Data: db}
	stores.refs.Store(1)
	var wg sync.WaitGroup
	release := make(chan struct{})
	for range 16 {
		borrowed := stores.Acquire()
		wg.Go(func() { <-release; borrowed.Release() })
	}
	stores.Release()
	require.Zero(t, db.closed.Load())
	close(release)
	wg.Wait()
	require.EqualValues(t, 1, db.closed.Load())
}
