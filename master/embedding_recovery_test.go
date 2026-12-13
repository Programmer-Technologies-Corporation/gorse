// Copyright 2026 gorse Project Authors
// SPDX-License-Identifier: Apache-2.0

package master

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/monitor"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/logics"
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/stretchr/testify/require"
)

type unavailableIndex struct {
	vectors.Database
}

func (s unavailableIndex) AddVectors(ctx context.Context, name string, batch []vectors.Vector) error {
	if name == vectors.ItemToItemCollection("offline") || name == vectors.UserToUserCollection("offline") {
		return errors.New("store unavailable")
	}
	return s.Database.AddVectors(ctx, name, batch)
}

func TestFailedIndexDoesNotBlockHealthyRefresh(t *testing.T) {
	log.SetTestLogger(t)
	db, err := vectors.Open(storage.HNSWPrefix+t.TempDir(), "")
	require.NoError(t, err)
	require.NoError(t, db.Init())
	defer db.Close()
	m := &Master{masterState: &masterState{tracer: monitor.NewTracer(t.Name())}}
	m.Config = config.GetDefaultConfig()
	m.VectorClient = unavailableIndex{db}
	m.Config.Recommend.ItemToItem = []config.ItemToItemConfig{
		{Name: "offline", Type: "embedding", Column: "item.Labels.embedding"},
		{Name: "healthy", Type: "embedding", Column: "item.Labels.embedding"},
	}
	m.Config.Recommend.UserToUser = []config.UserToUserConfig{
		{Name: "offline", Type: "embedding", Column: "user.Labels.embedding"},
		{Name: "healthy", Type: "embedding", Column: "user.Labels.embedding"},
	}
	ctx := t.Context()
	d := dataset.NewDataset(time.Now(), 1, 1)
	labels := map[string]any{"embedding": []float32{1, 0}}
	d.AddItem(data.Item{ItemId: "video", Labels: labels})
	d.AddUser(data.User{UserId: "viewer", Labels: labels})
	require.ErrorContains(t, m.updateItemToItem(ctx, d), "offline")
	require.ErrorContains(t, m.updateUserToUser(ctx, d), "offline")
	for _, collection := range []string{vectors.ItemToItemCollection("healthy"), vectors.UserToUserCollection("healthy")} {
		count, err := db.CountVectors(ctx, collection)
		require.NoError(t, err)
		require.Equal(t, int64(1), count)
	}
}

func TestMasterRepairsRolledBackItemEmbeddings(t *testing.T) {
	log.SetTestLogger(t)
	ctx := t.Context()
	root := t.TempDir()
	cfg := config.ItemToItemConfig{Name: "recovery", Type: "embedding", Column: "item.Labels.embedding"}
	collection := vectors.ItemToItemCollection(cfg.Name)
	m := &Master{masterState: &masterState{tracer: monitor.NewTracer(t.Name())}}
	m.Config = config.GetDefaultConfig()
	m.Config.Master.NumJobs = 4
	m.Config.Recommend.ItemToItem = []config.ItemToItemConfig{cfg}
	open := func() {
		db, err := vectors.Open(storage.HNSWPrefix+root, "")
		require.NoError(t, err)
		require.NoError(t, db.Init())
		t.Cleanup(func() { require.NoError(t, db.Close()) })
		m.VectorClient = db
	}
	item := func(id string, x float32) data.Item {
		return data.Item{ItemId: id, Labels: map[string]any{"embedding": []float32{x, 0}}}
	}
	refresh := func(at time.Time, items ...data.Item) {
		d := dataset.NewDataset(at, 0, len(items))
		for _, v := range items {
			d.AddItem(v)
		}
		require.NoError(t, m.updateItemToItem(ctx, d))
	}
	read := func(ids ...string) []vectors.Vector {
		got, err := m.VectorClient.GetVectors(ctx, collection, ids)
		require.NoError(t, err)
		return got
	}

	open()
	start := time.Now().UTC().Truncate(time.Millisecond)
	refresh(start, item("deleted", 1), item("removed", 2), item("changed", 3), item("hidden", 4), item("patched", 5))
	hidden := item("hidden", 4)
	hidden.IsHidden = true
	hidden.Categories = []string{"games"}
	current := []data.Item{{ItemId: "removed"}, item("changed", 6), hidden, item("patched", 5), item("added", 7)}
	refresh(start.Add(time.Minute), current...)
	require.NoError(t, m.VectorClient.Close())

	// Losing the latest snapshot restores both deleted rows and old embeddings.
	dir := filepath.Join(root, collection)
	require.FileExists(t, filepath.Join(dir, "index.bin.old"))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "index.bin"), []byte("torn"), 0o644))
	open()
	require.Len(t, read("deleted", "removed"), 2)
	require.Empty(t, read("added"))

	// The server inserted one item and patched another after the scan started.
	cycle := start.Add(2 * time.Minute)
	newer := cycle.Add(time.Second)
	batch, err := logics.PrepareItemVectors(cfg, []data.Item{item("fresh", 8), item("patched", 9)}, 2)
	require.NoError(t, err)
	indexed, mismatched, err := batch.Index(ctx, m.VectorClient, vectors.VectorConfig{}, newer)
	require.NoError(t, err)
	require.Equal(t, 2, indexed)
	require.Zero(t, mismatched)
	refresh(cycle, current...)
	require.Empty(t, read("deleted", "removed"))
	require.Equal(t, []vectors.Vector{
		{Id: "changed", Values: []float32{6, 0}, Timestamp: cycle},
		{Id: "hidden", Values: []float32{4, 0}, Timestamp: cycle, IsHidden: true, Categories: []string{"games"}},
		{Id: "added", Values: []float32{7, 0}, Timestamp: cycle},
		{Id: "fresh", Values: []float32{8, 0}, Timestamp: newer},
		{Id: "patched", Values: []float32{9, 0}, Timestamp: newer},
	}, read("changed", "hidden", "added", "fresh", "patched"))

	// When even the last embedding disappears, a cycle still has to clean up.
	refresh(newer.Add(time.Minute), data.Item{ItemId: "added"})
	count, err := m.VectorClient.CountVectors(ctx, collection)
	require.NoError(t, err)
	require.Zero(t, count)
}
