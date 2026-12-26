package master

import (
	"context"
	"errors"
	"io"
	"strconv"
	"time"

	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/logics"
	"github.com/gorse-io/gorse/model"
	"github.com/gorse-io/gorse/model/ctr"
	"github.com/gorse-io/gorse/storage/blob"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/meta"
	"github.com/samber/lo"
)

type publicationCache struct{ cache.Database }

type interruptedScanCache struct{ cache.Database }

func (c interruptedScanCache) ScanScores(ctx context.Context, visit func(string, string, string, time.Time) error) error {
	if err := visit(cache.Recommend, "doc", "user", time.Now()); err != nil {
		return err
	}
	return errors.New("cursor failed")
}

func (s *MasterTestSuite) TestPartialScanPreservesCacheMetrics() {
	s.CacheClient = interruptedScanCache{s.CacheClient}
	CacheDocumentsTotalVec.WithLabelValues(cache.Recommend).Set(8)
	defer CacheDocumentsTotalVec.Reset()
	err := s.collectGarbage(s.T().Context(), dataset.NewDataset(time.Now(), 0, 0))
	s.Require().ErrorContains(err, "cursor failed")
	s.Equal(float64(8), metricValue(CacheDocumentsTotalVec.WithLabelValues(cache.Recommend)))
}

func (c publicationCache) AddScores(ctx context.Context, collection, subset string, scores []cache.Score) error {
	if subset == "broken" {
		return errors.New("write failed")
	}
	return c.Database.AddScores(ctx, collection, subset, scores)
}

func (c publicationCache) DeleteScores(ctx context.Context, collections []string, condition cache.ScoreCondition) error {
	if *condition.Subset == "stale" {
		return errors.New("cleanup failed")
	}
	return c.Database.DeleteScores(ctx, collections, condition)
}

func (s *MasterTestSuite) TestPublishNonPersonalizedIsolatesFailures() {
	ctx := s.T().Context()
	now := time.Now().UTC().Truncate(time.Second)
	old := now.Add(-time.Hour)
	s.Config.Recommend.NonPersonalized = nil
	var recommenders []*logics.NonPersonalized
	for _, name := range []string{"broken", "stale", "healthy"} {
		cfg := config.NonPersonalizedConfig{Name: name, Score: "item.Timestamp.Unix()"}
		s.Config.Recommend.NonPersonalized = append(s.Config.Recommend.NonPersonalized, cfg)
		r, err := logics.NewNonPersonalized(cfg, 10, now)
		s.Require().NoError(err)
		r.Push(data.Item{ItemId: "new", Timestamp: now}, nil)
		recommenders = append(recommenders, r)
		s.Require().NoError(s.CacheClient.AddScores(ctx, cache.NonPersonalized, name,
			[]cache.Score{{Id: "old", Categories: []string{""}, Timestamp: old}}))
		s.Require().NoError(s.CacheClient.Set(ctx,
			cache.Time(cache.Key(cache.NonPersonalizedUpdateTime, name), old),
			cache.String(cache.Key(cache.NonPersonalizedDigest, name), "previous")))
	}
	s.CacheClient = publicationCache{s.CacheClient}
	err := s.publishNonPersonalized(ctx, recommenders)
	s.Require().ErrorContains(err, "write failed")
	s.Require().ErrorContains(err, "cleanup failed")
	for _, cfg := range s.Config.Recommend.NonPersonalized {
		scores, err := s.CacheClient.SearchScores(ctx, cache.NonPersonalized, cfg.Name, []string{""}, 0, 10)
		s.Require().NoError(err)
		ids := cache.ConvertDocumentsToValues(scores)
		digest, err := s.CacheClient.Get(ctx, cache.Key(cache.NonPersonalizedDigest, cfg.Name)).String()
		s.Require().NoError(err)
		timestamp, err := s.CacheClient.Get(ctx, cache.Key(cache.NonPersonalizedUpdateTime, cfg.Name)).Time()
		s.Require().NoError(err)
		if cfg.Name == "healthy" {
			s.Equal([]string{"new"}, ids)
			s.Equal(cfg.Hash(), digest)
			s.True(now.Equal(timestamp))
		} else {
			s.Contains(ids, "old")
			s.Equal("previous", digest)
			s.True(old.Equal(timestamp))
		}
	}
}

type publicationMeta struct {
	meta.Database
	fail  bool
	value string
}

func (m *publicationMeta) Put(key, value string) error {
	if m.fail {
		return errors.New("metadata unavailable")
	}
	m.value = value
	return nil
}

type publicationBlob struct {
	blob.Store
	closeFunc func() error
}

func (b publicationBlob) Create(name string) (io.WriteCloser, chan struct{}, error) {
	done := make(chan struct{})
	close(done)
	return publicationWriter{io.Discard, b.closeFunc}, done, nil
}

type publicationWriter struct {
	io.Writer
	closeFunc func() error
}

func (w publicationWriter) Close() error { return w.closeFunc() }

func (s *MasterTestSuite) TestUploadClosesWriterOnMarshalError() {
	marshalErr, closeErr := errors.New("marshal failed"), errors.New("close failed")
	s.blobStore = publicationBlob{closeFunc: func() error { return closeErr }}
	err := s.uploadModel(123, func(io.Writer) error { return marshalErr })
	s.ErrorIs(err, marshalErr)
	s.ErrorIs(err, closeErr)
}

type cancelFitIndex struct {
	dataset.UnifiedIndex
	cancel context.CancelFunc
}

func (i cancelFitIndex) Len() int32 {
	i.cancel() // AFM requests the feature count during Fit initialization.
	return i.UnifiedIndex.Len()
}

func (s *MasterTestSuite) TestCTRPublicationRetriesUnchangedDataset() {
	ctx := s.T().Context()
	builder := dataset.NewUnifiedMapIndexBuilder()
	builder.AddUser("u")
	builder.AddItem("i")
	builder.AddItem("j")
	samples := &ctr.Dataset{
		Index: builder.Build(), ItemEmbeddingIndex: dataset.NewMapIndex(),
		UserLabels: make([][]lo.Tuple2[int32, float32], 1),
		ItemLabels: make([][]lo.Tuple2[int32, float32], 2),
		Users:      []int32{0, 0}, Items: []int32{0, 1}, Target: []float32{1, -1},
		PositiveCount: 1, NegativeCount: 1,
	}
	s.Config.Master.NumJobs = 1
	previous := meta.Model[ctr.Score]{ID: 123, Type: "fm", Params: model.Params{model.NEpochs: 1}}
	s.clickThroughRateMeta = previous
	s.clickThroughRateTrainSetSize = 1
	store := &publicationMeta{}
	s.metaStore = store
	checkUnpublished := func() {
		s.Equal(previous, s.clickThroughRateMeta)
		s.Equal(1, s.clickThroughRateTrainSetSize)
		s.Empty(store.value)
		s.False(s.CacheClient.Get(ctx, cache.Key(cache.GlobalMeta, cache.LastFitRankingModelTime)).Exists())
	}
	s.blobStore = publicationBlob{closeFunc: func() error { return errors.New("upload failed") }}
	fitCtx, cancelFit := context.WithCancel(ctx)
	defer cancelFit()
	interrupted := *samples
	interrupted.Index = cancelFitIndex{samples.Index, cancelFit}
	s.Require().ErrorIs(s.trainClickThroughRatePrediction(fitCtx, &interrupted, samples), context.Canceled)
	checkUnpublished()

	s.Require().ErrorContains(s.trainClickThroughRatePrediction(ctx, samples, samples), "upload failed")
	checkUnpublished()

	cancelCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	s.blobStore = publicationBlob{closeFunc: func() error { cancel(); return nil }}
	s.Require().ErrorIs(s.trainClickThroughRatePrediction(cancelCtx, samples, samples), context.Canceled)
	checkUnpublished()

	s.blobStore = blob.NewPOSIX(s.T().TempDir())
	store.fail = true
	s.Require().ErrorContains(s.trainClickThroughRatePrediction(ctx, samples, samples), "metadata unavailable")
	checkUnpublished()

	store.fail = false
	s.Require().NoError(s.trainClickThroughRatePrediction(ctx, samples, samples))
	s.Equal(samples.Count(), s.clickThroughRateTrainSetSize)
	s.NotEqual(previous.ID, s.clickThroughRateMeta.ID)
	s.Equal(s.clickThroughRateMeta.ToJSON(), store.value)
	r, err := s.blobStore.Open(strconv.FormatInt(s.clickThroughRateMeta.ID, 10))
	s.Require().NoError(err)
	defer r.Close()
	_, err = ctr.UnmarshalModel(r)
	s.Require().NoError(err)
}
