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
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"time"

	"github.com/gorse-io/gorse/cmd/version"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/internal/cluster"
	"github.com/gorse-io/gorse/logics"
	"github.com/gorse-io/gorse/model/ctr"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/storage/blob"
	"github.com/samber/lo"
	"go.uber.org/zap"
)

// Sync is the only writer of configuration, membership and requested model IDs.
func (w *Worker) Sync() {
	log.Logger().Info("start meta sync", zap.Duration("meta_timeout", w.Config.Master.MetaTimeout))
	for {
		ctx, cancel := context.WithTimeout(w.ctx, w.Config.Master.MetaTimeout)
		meta, err := w.masterClient.GetMeta(ctx, &protocol.NodeInfo{
			NodeType:      protocol.NodeType_Worker,
			Uuid:          w.workerName,
			BinaryVersion: version.Version,
			Hostname:      lo.Must(os.Hostname()),
		})
		cancel()
		if w.ctx.Err() != nil {
			return
		}
		if err == nil {
			err = w.applyMeta(meta)
		}
		if err != nil {
			log.Logger().Error("failed to sync worker metadata", zap.Error(err))
		}
		if w.testMode {
			return
		}
		select {
		case <-time.After(w.Config.Master.MetaTimeout):
		case <-w.ctx.Done():
			return
		}
	}
}

func (w *Worker) applyMeta(meta *protocol.Meta) error {
	cfg, stores, blobs := w.Config, w.stores, w.blobStore
	changed := stores == nil || w.configJSON != meta.Config
	if changed {
		var err error
		cfg, stores, err = cluster.Connect(meta.Config, stores, w.conn)
		if err != nil {
			return err
		}
		if blobs == nil || cfg.Blob != w.Config.Blob {
			blobs, err = blob.NewStore(cfg.Blob, w.conn)
			if err != nil {
				stores.Release()
				return fmt.Errorf("open blob store: %w", err)
			}
		}
	}

	w.mu.Lock()
	old := w.stores
	if changed {
		if old != nil && (old != stores || cfg.Blob != w.Config.Blob) {
			// A numeric version from the old store need not identify the
			// same model in its replacement.
			w.setMatrixFactorization(0, nil)
			w.ClickThroughRateModel, w.clickThroughRateModelId = nil, 0
			ModelIdVec.WithLabelValues("collaborative_filtering").Set(0)
			ModelIdVec.WithLabelValues("click_through_rate").Set(0)
		}
		w.Config, w.configJSON = cfg, meta.Config
		w.stores, w.blobStore = stores, blobs
		w.DataClient, w.CacheClient, w.VectorClient = stores.Data, stores.Cache, stores.Vectors
	}
	indexReady := (w.itemIndexBuilding || w.runAfterPull) && !meta.ItemIndexBuilding
	w.itemIndexBuilding = meta.ItemIndexBuilding
	w.me, w.peers = meta.Me, meta.Workers
	w.latestCollaborativeFilteringModelId = meta.CollaborativeFilteringModelId
	w.latestClickThroughRateModelId = meta.ClickThroughRateModelId
	needModels := meta.CollaborativeFilteringModelId > w.GetMatrixFactorizationId() ||
		meta.ClickThroughRateModelId > w.clickThroughRateModelId
	// Give a pending download its first chance to supply the ranker. A
	// failed attempt must still wake the worker now that the index is ready.
	w.runAfterPull = indexReady && needModels
	w.mu.Unlock()
	if changed {
		old.Release()
	}
	if needModels {
		select {
		case w.syncedChan <- struct{}{}:
		default:
		}
	} else if indexReady {
		w.scheduleRecommendation()
	}
	return nil
}

type recommendationRun struct {
	*Pipeline
	stores *cluster.Stores
	peers  []string
	me     string
}

func (w *Worker) startRun() *recommendationRun {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.stores == nil || w.itemIndexBuilding || w.me == "" || !slices.Contains(w.peers, w.me) {
		return nil
	}
	users, id := w.GetMatrixFactorization()
	return &recommendationRun{
		stores: w.stores.Acquire(),
		peers:  w.peers,
		me:     w.me,
		Pipeline: &Pipeline{
			Config:                   w.Config,
			DataClient:               w.DataClient,
			CacheClient:              w.CacheClient,
			VectorClient:             w.VectorClient,
			Jobs:                     w.Jobs,
			Tracer:                   w.Tracer,
			MatrixFactorizationId:    id,
			MatrixFactorizationUsers: users,
			ClickThroughRateModel:    w.ClickThroughRateModel,
			dontskipColdStartUsers:   w.dontskipColdStartUsers,
		},
	}
}

// Pull downloads models without holding up registration or a running job.
func (w *Worker) Pull() {
	for {
		select {
		case <-w.ctx.Done():
			return
		case <-w.syncedChan:
		}
		if w.ctx.Err() != nil {
			return
		}
		if w.pullModels() {
			w.scheduleRecommendation()
		}
	}
}

func (w *Worker) scheduleRecommendation() {
	select {
	case w.recommendChan <- struct{}{}:
	default:
	}
}

func (w *Worker) pullModels() bool {
	w.mu.Lock()
	stores, blobs, cfg := w.stores.Acquire(), w.blobStore, w.Config
	rankingID, clickID := w.latestCollaborativeFilteringModelId, w.latestClickThroughRateModelId
	pullRanking := rankingID > w.GetMatrixFactorizationId()
	pullClick := clickID > w.clickThroughRateModelId
	w.mu.Unlock()
	defer stores.Release()

	// Validate the candidate against the same vector store it will use.
	candidate := &Pipeline{VectorClient: stores.Vectors}
	if pullRanking {
		if err := loadRankingModel(candidate, blobs, rankingID); err != nil {
			log.Logger().Error("failed to load collaborative filtering model", zap.Int64("id", rankingID), zap.Error(err))
		}
	}
	if pullClick {
		model, err := loadClickModel(blobs, clickID)
		if err != nil {
			log.Logger().Error("failed to load click-through rate model", zap.Int64("id", clickID), zap.Error(err))
		} else {
			candidate.ClickThroughRateModel = model
		}
	}

	w.mu.Lock()
	defer w.mu.Unlock()
	if w.stores != stores || w.Config.Blob != cfg.Blob {
		return false
	}
	// A later sync may already have requested a different version.
	installed := false
	if candidate.MatrixFactorizationUsers != nil && w.latestCollaborativeFilteringModelId == rankingID {
		w.setMatrixFactorization(rankingID, candidate.MatrixFactorizationUsers)
		ModelIdVec.WithLabelValues("collaborative_filtering").Set(float64(rankingID))
		installed = true
	}
	if candidate.ClickThroughRateModel != nil && w.latestClickThroughRateModelId == clickID {
		w.ClickThroughRateModel, w.clickThroughRateModelId = candidate.ClickThroughRateModel, clickID
		ModelIdVec.WithLabelValues("click_through_rate").Set(float64(clickID))
		installed = true
	}
	resume := w.runAfterPull
	w.runAfterPull = false
	return installed || resume
}

func loadRankingModel(p *Pipeline, blobs blob.Store, id int64) error {
	r, err := blobs.Open(strconv.FormatInt(id, 10))
	if err != nil {
		return err
	}
	defer r.Close()
	users := logics.NewMatrixFactorizationUsers()
	if err := users.Unmarshal(r); err != nil {
		return err
	}
	return p.UpdateMatrixFactorization(context.Background(), id, users)
}

func loadClickModel(blobs blob.Store, id int64) (ctr.FactorizationMachines, error) {
	r, err := blobs.Open(strconv.FormatInt(id, 10))
	if err != nil {
		return nil, err
	}
	defer r.Close()
	return ctr.UnmarshalModel(r)
}
