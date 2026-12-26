// Copyright 2020 gorse Project Authors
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
package parallel

import (
	"context"
	"fmt"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	mapset "github.com/deckarep/golang-set/v2"
	"github.com/gorse-io/gorse/common/util"
	"github.com/stretchr/testify/assert"
)

func TestParallel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := util.RangeInt(10000)
		b := make([]int, len(a))
		workerIds := make([]int, len(a))
		// multiple threads
		_ = Parallel(t.Context(), len(a), 4, func(workerId, jobId int) error {
			b[jobId] = a[jobId]
			workerIds[jobId] = workerId
			time.Sleep(time.Microsecond)
			return nil
		})
		workersSet := mapset.NewSet(workerIds...)
		assert.Equal(t, a, b)
		assert.GreaterOrEqual(t, 4, workersSet.Cardinality())
		assert.Less(t, 1, workersSet.Cardinality())
		// single thread
		_ = Parallel(t.Context(), len(a), 1, func(workerId, jobId int) error {
			b[jobId] = a[jobId]
			workerIds[jobId] = workerId
			return nil
		})
		workersSet = mapset.NewSet(workerIds...)
		assert.Equal(t, a, b)
		assert.Equal(t, 1, workersSet.Cardinality())
	})
}

func TestFor(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := make([]int, 10000)
		for i := range a {
			a[i] = i + 1
		}
		for _, workers := range []int{1, 4} {
			b := make([]int, len(a))
			err := For(t.Context(), len(a), workers, func(i int) {
				b[i] = a[i]
				time.Sleep(time.Microsecond)
			})
			assert.NoError(t, err)
			assert.Equal(t, a, b)
		}
	})
}

func TestForCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		var count atomic.Int32

		err := For(ctx, 1000, 4, func(jobId int) {
			if jobId == 0 {
				cancel()
			}
			count.Add(1)
			time.Sleep(100 * time.Microsecond)
		})

		assert.ErrorIs(t, err, context.Canceled)
		assert.Less(t, int(count.Load()), 1000)
	})
}

func TestForEach(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := make([]int, 10000)
		for i := range a {
			a[i] = i + 1
		}
		for _, workers := range []int{1, 4} {
			b := make([]int, len(a))
			err := ForEach(t.Context(), a, workers, func(i, v int) {
				b[i] = v
				time.Sleep(time.Microsecond)
			})
			assert.NoError(t, err)
			assert.Equal(t, a, b)
		}
	})
}

func TestForEachCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		var count atomic.Int32

		err := ForEach(ctx, util.RangeInt(1000), 4, func(i, v int) {
			if i == 0 {
				cancel()
			}
			count.Add(1)
			time.Sleep(100 * time.Microsecond)
		})

		assert.ErrorIs(t, err, context.Canceled)
		assert.Less(t, int(count.Load()), 1000)
	})
}

func TestParallelReportsWorkerPanic(t *testing.T) {
	for _, workers := range []int{1, 2} {
		err := Parallel(t.Context(), 1, workers, func(_, _ int) error {
			panic("failed computation")
		})
		assert.ErrorContains(t, err, "job 0: failed computation")
	}
}

func TestParallelWorkerPanicsReleaseProducer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		err := Parallel(context.Background(), chanSize+3, 2, func(_, _ int) error {
			panic("failed computation")
		})
		assert.ErrorContains(t, err, "job 0: failed computation")
	})
}

func TestParallelFail(t *testing.T) {
	// multiple threads
	err := Parallel(t.Context(), 10000, 4, func(workerId, jobId int) error {
		if jobId%2 == 1 {
			return fmt.Errorf("error from %d", jobId)
		}
		return nil
	})
	assert.Error(t, err)
	// single thread
	err = Parallel(t.Context(), 10000, 1, func(workerId, jobId int) error {
		if jobId%2 == 1 {
			return fmt.Errorf("error from %d", jobId)
		}
		return nil
	})
	assert.Error(t, err)
}

func TestParallelCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		var count atomic.Int32

		err := Parallel(ctx, 10000, 4, func(_, jobId int) error {
			if jobId == 0 {
				cancel()
			}
			count.Add(1)
			time.Sleep(time.Second)
			return nil
		})

		assert.ErrorIs(t, err, context.Canceled)
		assert.Less(t, int(count.Load()), 10000)
	})
}

func TestSplitRange(t *testing.T) {
	assert.Equal(t, []Range{{0, 4}, {4, 7}, {7, 10}}, SplitRange(10, 3))
	assert.Equal(t, []Range{{0, 1}, {1, 2}}, SplitRange(2, 4))
	assert.Empty(t, SplitRange(0, 3))
}

func TestSplit(t *testing.T) {
	a := []int{1, 2, 3, 4, 5, 6}
	b := Split(a, 3)
	assert.Equal(t, [][]int{{1, 2}, {3, 4}, {5, 6}}, b)

	a = []int{1, 2, 3, 4, 5, 6, 7}
	b = Split(a, 3)
	assert.Equal(t, [][]int{{1, 2, 3}, {4, 5}, {6, 7}}, b)
}

func TestDetachable(t *testing.T) {
	for _, limit := range []int{10, 100} {
		synctest.Test(t, func(t *testing.T) {
			var completed atomic.Int32
			start := time.Now()
			err := Detachable(t.Context(), 100, 1, limit, func(ctx *Context, jobId int) {
				ctx.Detach()
				time.Sleep(time.Second)
				ctx.Attach()
				completed.Add(1)
			})
			assert.NoError(t, err)
			assert.Equal(t, int32(100), completed.Load())
			assert.Equal(t, time.Duration(100/limit)*time.Second, time.Since(start))
		})
	}
}

func TestDetachableCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		var count atomic.Int32

		err := Detachable(ctx, 100, 4, 10, func(c *Context, jobId int) {
			if jobId == 0 {
				cancel()
			}
			count.Add(1)
			time.Sleep(10 * time.Millisecond)
		})

		assert.ErrorIs(t, err, context.Canceled)
		assert.Less(t, int(count.Load()), 20)
	})
}
