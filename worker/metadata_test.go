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

package worker

import (
	"bytes"
	"context"
	"io"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/expression"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/logics"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/storage/blob"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

func newReloadWorker(t *testing.T) *Worker {
	t.Helper()
	log.SetTestLogger(t)
	w := NewWorker("", 0, "", 0, 1, "", nil, time.Minute)
	t.Cleanup(func() { w.Shutdown(); w.stores.Release() })
	return w
}

type waitingUserStream struct {
	data.Database
	entered chan struct{}
}

func (s *waitingUserStream) GetUserStream(ctx context.Context, _ int) (chan []data.User, chan error) {
	users, errs := make(chan []data.User), make(chan error, 1)
	go func() {
		close(s.entered)
		<-ctx.Done()
		errs <- ctx.Err()
		close(errs)
		close(users)
	}()
	return users, errs
}

func TestWorkerShutdownCancelsUserScan(t *testing.T) {
	w := newReloadWorker(t)
	require.NoError(t, w.applyMeta(&protocol.Meta{Me: "a", Workers: []string{"a"}, Config: marshal(t, config.GetDefaultConfig())}))
	db := &waitingUserStream{entered: make(chan struct{})}
	w.DataClient = db
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.run()
	}()
	select {
	case <-db.entered:
	case <-time.After(5 * time.Second):
		t.Fatal("worker did not start reading users")
	}
	w.Shutdown()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("worker shutdown left the user scan blocked")
	}
}

func TestWorkerWaitsForInitialEmbeddingIndex(t *testing.T) {
	w := newReloadWorker(t)
	meta := &protocol.Meta{Me: "a", Workers: []string{"a"}, Config: marshal(t, config.GetDefaultConfig()), ItemIndexBuilding: true, ClickThroughRateModelId: 2}
	require.NoError(t, w.applyMeta(meta))
	require.Nil(t, w.startRun())
	require.Len(t, w.syncedChan, 1, "download the new model during indexing")
	w.clickThroughRateModelId = 2
	meta.ItemIndexBuilding = false
	require.NoError(t, w.applyMeta(meta))
	require.Len(t, w.recommendChan, 1)
	<-w.recommendChan
	job := w.startRun()
	require.NotNil(t, job)
	job.stores.Release()
	require.NoError(t, w.applyMeta(meta))
	require.Empty(t, w.recommendChan, "ordinary heartbeats must not schedule extra work")
}

func TestIndexReadyDuringFailedModelDownload(t *testing.T) {
	w := newReloadWorker(t)
	meta := &protocol.Meta{Me: "a", Workers: []string{"a"}, Config: marshal(t, config.GetDefaultConfig()), ItemIndexBuilding: true, ClickThroughRateModelId: 3}
	require.NoError(t, w.applyMeta(meta))
	w.blobStore = &blockingModelStore{} // Empty reader for model 3.
	meta.ItemIndexBuilding = false
	require.NoError(t, w.applyMeta(meta))
	require.Empty(t, w.recommendChan, "give the model a chance to load first")
	var wg sync.WaitGroup
	wg.Go(w.Pull)
	defer func() { w.Shutdown(); wg.Wait() }()
	select {
	case <-w.recommendChan:
	case <-time.After(5 * time.Second):
		t.Fatal("failed download consumed the index-ready notification")
	}
	require.Zero(t, w.clickThroughRateModelId)
	require.False(t, w.pullModels(), "a later failure must not trigger another run")
}

func TestWorkerRegistrationAndReload(t *testing.T) {
	w := newReloadWorker(t)
	require.Nil(t, w.startRun())
	cfg := config.GetDefaultConfig()
	cfg.Recommend.DataSource.PositiveFeedbackTypes = []expression.FeedbackTypeExpression{{FeedbackType: "view"}}
	meta := &protocol.Meta{Me: "a", Workers: []string{"b"}, Config: marshal(t, cfg)}
	require.NoError(t, w.applyMeta(meta))
	require.Nil(t, w.startRun())
	old := w.Config
	meta.Workers = []string{"a", "b"}
	require.NoError(t, w.applyMeta(meta))
	job := w.startRun()
	require.NotNil(t, job)
	defer job.stores.Release()
	require.Same(t, old, job.Config)
	require.Equal(t, []string{"a", "b"}, job.peers)

	cfg.Recommend.DataSource.PositiveFeedbackTypes[0].FeedbackType = "like"
	meta.Config = marshal(t, cfg)
	meta.Workers = []string{"a", "c"}
	require.NoError(t, w.applyMeta(meta))
	next := w.startRun()
	require.NotNil(t, next)
	defer next.stores.Release()
	require.Same(t, job.stores, next.stores)
	require.Equal(t, "view", job.Config.Recommend.DataSource.PositiveFeedbackTypes[0].FeedbackType)
	require.Equal(t, "like", next.Config.Recommend.DataSource.PositiveFeedbackTypes[0].FeedbackType)
	require.Equal(t, []string{"a", "b"}, job.peers)
	require.Equal(t, []string{"a", "c"}, next.peers)

	cfg.Blob.URI = "bad://bucket"
	cfg.Database.DataTablePrefix = "other"
	require.Error(t, w.applyMeta(&protocol.Meta{Config: marshal(t, cfg)}))
	require.Same(t, next.Config, w.Config)
	require.Same(t, job.stores, w.stores)
	require.Equal(t, next.peers, w.peers)
}

type blockingModelStore struct {
	blob.Store
	block   string
	entered chan struct{}
	resume  chan struct{}
	data    []byte
	closed  atomic.Int32
}
type modelReader struct {
	*bytes.Reader
	store *blockingModelStore
}

func (r *modelReader) Close() error {
	r.store.closed.Add(1)
	return nil
}

func (s *blockingModelStore) Open(name string) (io.ReadCloser, error) {
	if name == s.block {
		close(s.entered)
		<-s.resume
	}
	if name == "3" {
		return &modelReader{bytes.NewReader(nil), s}, nil
	}
	return &modelReader{bytes.NewReader(s.data), s}, nil
}

func TestWorkerRejectsSupersededDownloads(t *testing.T) {
	w := newReloadWorker(t)
	master := newMockMaster(t)
	meta := &protocol.Meta{Config: master.meta.Config, Me: "worker", Workers: []string{"worker"}, ClickThroughRateModelId: 1}
	require.NoError(t, w.applyMeta(meta))
	blobs := &blockingModelStore{block: "1", entered: make(chan struct{}), resume: make(chan struct{}), data: master.clickModel}
	w.blobStore = blobs
	before := w.startRun()
	require.NotNil(t, before)
	defer before.stores.Release()
	result := make(chan bool, 1)
	go func() { result <- w.pullModels() }()
	<-blobs.entered
	meta.ClickThroughRateModelId = 2
	require.NoError(t, w.applyMeta(meta))
	close(blobs.resume)
	require.False(t, <-result)
	require.Zero(t, w.clickThroughRateModelId)
	require.True(t, w.pullModels())
	after := w.startRun()
	require.NotNil(t, after)
	defer after.stores.Release()
	require.Nil(t, before.ClickThroughRateModel)
	require.NotNil(t, after.ClickThroughRateModel)
	require.EqualValues(t, 2, w.clickThroughRateModelId)
	meta.ClickThroughRateModelId = 3
	require.NoError(t, w.applyMeta(meta))
	require.False(t, w.pullModels())
	require.EqualValues(t, 2, w.clickThroughRateModelId)
	require.Same(t, after.ClickThroughRateModel, w.ClickThroughRateModel)
	require.EqualValues(t, 3, blobs.closed.Load())
}

func TestWorkerReplacesModelStoresDuringDownload(t *testing.T) {
	for _, source := range []string{"database", "blob"} {
		t.Run(source, func(t *testing.T) {
			w := newReloadWorker(t)
			cfg := config.GetDefaultConfig()
			meta := &protocol.Meta{Config: marshal(t, cfg), Me: "a", Workers: []string{"a"}, ClickThroughRateModelId: 2}
			require.NoError(t, w.applyMeta(meta))
			blobs := &blockingModelStore{block: "4", entered: make(chan struct{}), resume: make(chan struct{}), data: newMockMaster(t).clickModel}
			w.blobStore = blobs
			require.True(t, w.pullModels())
			users := logics.NewMatrixFactorizationUsers()
			w.setMatrixFactorization(1, users)
			old := w.startRun()
			require.NotNil(t, old)
			defer old.stores.Release()

			meta.ClickThroughRateModelId = 4
			require.NoError(t, w.applyMeta(meta))
			result := make(chan bool, 1)
			go func() { result <- w.pullModels() }()
			select {
			case <-blobs.entered:
			case <-time.After(5 * time.Second):
				close(blobs.resume)
				t.Fatal("the download never started")
			}
			// The replacement advertises the same numeric ID as the pending download.
			if source == "database" {
				cfg.Database.DataTablePrefix = "replacement"
			} else {
				cfg.Blob.URI = t.TempDir()
			}
			meta.Config = marshal(t, cfg)
			err := w.applyMeta(meta)
			close(blobs.resume)
			require.NoError(t, err)
			require.False(t, <-result)
			require.EqualValues(t, 2, blobs.closed.Load())
			require.Zero(t, w.GetMatrixFactorizationId())
			require.Zero(t, w.clickThroughRateModelId)
			next := w.startRun()
			require.NotNil(t, next)
			defer next.stores.Release()
			require.Nil(t, next.MatrixFactorizationUsers)
			require.Nil(t, next.ClickThroughRateModel)
			require.Same(t, users, old.MatrixFactorizationUsers)
			require.NotNil(t, old.ClickThroughRateModel)
		})
	}
}

func TestWorkerSnapshotsDuringHeartbeats(t *testing.T) {
	w := newReloadWorker(t)
	cfg := config.GetDefaultConfig()
	state := func(name string, n int) *protocol.Meta {
		cfg.Recommend.ContextSize = n
		return &protocol.Meta{Config: marshal(t, cfg), Me: name, Workers: []string{name}}
	}
	a, b := state("a", 1), state("b", 2)
	require.NoError(t, w.applyMeta(a))
	var wg sync.WaitGroup
	wg.Go(w.Pull)
	wg.Go(func() {
		for range 200 {
			job := w.startRun()
			if job == nil {
				t.Error("lost worker registration")
				return
			}
			if job.peers[0] != job.me || (job.me == "a") != (job.Config.Recommend.ContextSize == 1) {
				t.Error("observed mixed settings and membership")
			}
			job.stores.Release()
		}
	})
	for range 5 {
		require.NoError(t, w.applyMeta(b))
		require.NoError(t, w.applyMeta(a))
	}
	w.Shutdown()
	wg.Wait()
}
