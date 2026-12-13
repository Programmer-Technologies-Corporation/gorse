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

package master

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coreos/go-oidc/v3/oidc"
	"github.com/emicklei/go-restful/v3"
	"github.com/fsnotify/fsnotify"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/monitor"
	"github.com/gorse-io/gorse/common/parallel"
	"github.com/gorse-io/gorse/common/util"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/model/cf"
	"github.com/gorse-io/gorse/model/ctr"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/server"
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/blob"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/meta"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/jellydator/ttlcache/v3"
	"github.com/pkg/errors"
	"github.com/sashabaranov/go-openai"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	"go.uber.org/zap"
	"golang.org/x/oauth2"
	"google.golang.org/grpc"
)

const configReloadDebounce = time.Second

type Datasets struct {
	rankingDataset  *dataset.Dataset
	rankingTrainSet dataset.CFSplit
	rankingTestSet  dataset.CFSplit
	clickDataset    *ctr.Dataset
	clickTrainSet   *ctr.Dataset
	clickTestSet    *ctr.Dataset
}

// DatasetSnapshot counts the raw records seen during a successful dataset load.
type DatasetSnapshot struct {
	UserCount     int64
	UserBytes     int64
	ItemCount     int64
	ItemBytes     int64
	FeedbackCount int64
	FeedbackBytes int64
	Timestamp     time.Time
}

// Master is the master node.
type Master struct {
	protocol.UnimplementedMasterServer
	server.RestServer
	*masterState
	handler                http.Handler
	initialItemRefreshDone atomic.Bool
}

// A reload replaces the routes and config together. Models, clients, task
// checkpoints and mutexes belong to the process and outlive each set of routes.
type masterState struct {
	configMu sync.Mutex // serialize persisted overrides and file reloads
	active   atomic.Pointer[Master]

	tracer         *monitor.Monitor
	remoteProgress sync.Map
	cachePath      string
	configPath     string
	standalone     bool
	openAIClient   *openai.Client

	// cluster meta cache
	metaStore  meta.Database
	blobStore  blob.Store
	blobServer *blob.MasterStoreServer

	// collaborative filtering
	collaborativeFilteringModelMutex   sync.RWMutex
	collaborativeFilteringTrainSetSize int
	collaborativeFilteringMeta         meta.Model[cf.Score]
	collaborativeFilteringTarget       meta.Model[cf.Score]
	collaborativeFilteringLastOptimize time.Time

	// click model
	clickThroughRateModelMutex   sync.RWMutex
	clickThroughRateTrainSetSize int
	clickThroughRateMeta         meta.Model[ctr.Score]
	clickThroughRateTarget       meta.Model[ctr.Score]
	clickThroughRateLastOptimize time.Time

	// Optimization checkpoints belong to the serialized task loop. A new master
	// remains eligible for its first search; tests can control only this clock.
	optimizationNow func() time.Time

	// oauth2
	oauth2Config oauth2.Config
	verifier     *oidc.IDTokenVerifier
	tokenCache   *ttlcache.Cache[string, UserInfo]

	// Set before starting the master. Row sizes are measured only when requested.
	OnSnapshot func(DatasetSnapshot)

	// events
	scheduled           chan struct{}
	cancelMu            sync.Mutex
	cancel              context.CancelFunc
	started             atomic.Bool
	stopped             chan struct{}
	backgroundContext   context.Context
	backgroundCancel    context.CancelFunc
	backgroundWaitGroup sync.WaitGroup
	reconciling         atomic.Bool
}

// NewMaster creates a master node.
func NewMaster(cfg *config.Config, cacheFolder string, standalone bool, configPath string) *Master {
	backgroundContext, backgroundCancel := context.WithCancel(context.Background())

	// setup trace provider
	tp, err := cfg.Tracing.NewTracerProvider()
	if err != nil {
		log.Logger().Fatal("failed to create trace provider", zap.Error(err))
	}
	otel.SetTracerProvider(tp)
	otel.SetErrorHandler(log.GetErrorHandler())
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))

	// setup OpenAI client
	clientConfig := openai.DefaultConfig(cfg.OpenAI.AuthToken)
	clientConfig.BaseURL = cfg.OpenAI.BaseURL
	// setup OpenAI logger
	log.InitOpenAILogger(cfg.OpenAI.LogFile)
	// setup OpenAI rate limiter
	parallel.InitChatCompletionLimiters(cfg.OpenAI.ChatCompletionRPM, cfg.OpenAI.ChatCompletionTPM)
	parallel.InitEmbeddingLimiters(cfg.OpenAI.EmbeddingRPM, cfg.OpenAI.EmbeddingTPM)

	m := &Master{
		masterState: &masterState{
			cachePath:         cacheFolder,
			configPath:        configPath,
			standalone:        standalone,
			tracer:            monitor.NewTracer("master"),
			openAIClient:      openai.NewClientWithConfig(clientConfig),
			scheduled:         make(chan struct{}, 1),
			stopped:           make(chan struct{}),
			backgroundContext: backgroundContext,
			backgroundCancel:  backgroundCancel,
		},
		RestServer: server.RestServer{
			Config:       cfg,
			CacheClient:  cache.NoDatabase{},
			DataClient:   data.NoDatabase{},
			VectorClient: vectors.NoDatabase{},
			HttpHost:     cfg.Master.HttpHost,
			HttpPort:     cfg.Master.HttpPort,
			WebService:   new(restful.WebService),
		},
	}
	return m
}

func (m *Master) applyRecommendOverride(cfg *config.Config) error {
	metaStr, err := m.metaStore.Get(meta.RECOMMEND_CONFIG)
	if err != nil && !errors.Is(err, storage.ErrNotFound) {
		return errors.WithStack(err)
	}
	if metaStr == nil {
		return nil
	}
	// The dashboard stores a complete Recommend section. Decode separately:
	// a malformed override must not mutate any of the file's existing slices.
	var override config.RecommendConfig
	if err = json.Unmarshal([]byte(*metaStr), &override); err != nil {
		return errors.WithStack(err)
	}
	candidate := *cfg
	candidate.Recommend = override
	if err = candidate.Validate(); err != nil {
		return errors.WithStack(err)
	}
	cfg.Recommend = override
	return nil
}

// current pins a single configuration for a request, a heartbeat or a task cycle.
func (m *Master) current() *Master {
	if live := m.active.Load(); live != nil {
		return live
	}
	return m
}

// Call with configMu held. Reuse the REST item reservations across reloads.
func (m *Master) publishConfig(cfg *config.Config) {
	live := m.active.Load()
	if live == nil {
		// No HTTP listener has been started yet.
		m.Config = cfg
		return
	}
	next := &Master{RestServer: live.RestServer, masterState: m.masterState}
	next.Config = cfg
	if slices.Equal(live.Config.Recommend.ItemToItem, cfg.Recommend.ItemToItem) {
		next.initialItemRefreshDone.Store(live.initialItemRefreshDone.Load())
	}
	next.WebService = new(restful.WebService)
	next.handler = next.newHandler()
	m.active.Store(next)
}

// The master creates these resources once. Advertising different settings
// would send servers and workers to stores the master is not using.
func validateReload(current, next *config.Config) error {
	a, b := current.Master, next.Master
	switch {
	case current.Database != next.Database || current.Blob != next.Blob:
		return errors.New("database and blob store changes require a master restart")
	case a.MetaTimeout != b.MetaTimeout:
		return errors.New("changing the node registration timeout requires a master restart")
	case a.Host != b.Host || a.Port != b.Port || a.HttpHost != b.HttpHost || a.HttpPort != b.HttpPort ||
		a.SSLMode != b.SSLMode || a.SSLCA != b.SSLCA || a.SSLCert != b.SSLCert || a.SSLKey != b.SSLKey:
		return errors.New("listener and TLS changes require a master restart")
	case current.OIDC != next.OIDC || current.OpenAI != next.OpenAI || current.Tracing != next.Tracing:
		return errors.New("OIDC, OpenAI and tracing changes require a master restart")
	}
	return nil
}

func (m *Master) reloadConfigFromFile() error {
	m.configMu.Lock()
	defer m.configMu.Unlock()
	newConfig, err := config.LoadConfig(m.configPath)
	if err != nil {
		return errors.WithStack(err)
	}
	if err = m.applyRecommendOverride(newConfig); err != nil {
		return errors.WithStack(err)
	}
	live := m.active.Load()
	if live != nil {
		if err = validateReload(live.Config, newConfig); err != nil {
			return err
		}
	}
	m.publishConfig(newConfig)
	if live != nil && !slices.Equal(live.Config.Recommend.ItemToItem, newConfig.Recommend.ItemToItem) {
		// Workers are waiting on a different index. Do not make them wait
		// through training and optimization of the superseded configuration.
		m.reschedule()
		return nil
	}
	select {
	case m.scheduled <- struct{}{}:
	default:
	}
	return nil
}

func (m *Master) watchConfigFile(ctx context.Context, initial os.FileInfo) {
	if m.configPath == "" {
		return
	}
	absPath, err := filepath.Abs(m.configPath)
	if err != nil {
		log.Logger().Error("failed to resolve config path", zap.String("path", m.configPath), zap.Error(err))
		return
	}
	watcher, err := fsnotify.NewWatcher()
	if err != nil {
		log.Logger().Error("failed to create config watcher", zap.Error(err))
		return
	}
	defer watcher.Close()
	if err = watcher.Add(filepath.Dir(absPath)); err != nil {
		log.Logger().Error("failed to watch config directory", zap.String("path", absPath), zap.Error(err))
		return
	}
	log.Logger().Info("watch config file", zap.String("path", absPath))

	timer := time.NewTimer(configReloadDebounce)
	defer timer.Stop()
	// Register before checking for edits made during database or OIDC startup.
	// A later edit will be queued by the watcher even if this check misses it.
	if now, err := os.Stat(absPath); err == nil && initial != nil &&
		os.SameFile(initial, now) && initial.Size() == now.Size() && initial.ModTime().Equal(now.ModTime()) {
		timer.Stop()
	}
	for {
		select {
		case <-ctx.Done():
			return
		case event, ok := <-watcher.Events:
			if !ok {
				return
			}
			eventPath, err := filepath.Abs(event.Name)
			if err != nil || eventPath != absPath {
				continue
			}
			if event.Op&(fsnotify.Write|fsnotify.Create|fsnotify.Rename|fsnotify.Chmod) != 0 {
				timer.Reset(configReloadDebounce)
			}
		case err, ok := <-watcher.Errors:
			if !ok {
				return
			}
			log.Logger().Error("failed to watch config file", zap.Error(err))
		case <-timer.C:
			if err = m.reloadConfigFromFile(); err != nil {
				log.Logger().Error("failed to reload config file", zap.String("path", absPath), zap.Error(err))
			} else {
				log.Logger().Info("reloaded config file", zap.String("path", absPath))
			}
		}
	}
}

// Serve starts the master node.
func (m *Master) Serve() {
	if !m.started.CompareAndSwap(false, true) {
		return
	}
	defer close(m.stopped)
	if m.backgroundContext.Err() != nil {
		return
	}
	var initialConfig os.FileInfo
	if m.configPath != "" {
		initialConfig, _ = os.Stat(m.configPath)
	}
	// connect blob store
	var err error
	if !strings.Contains(m.Config.Blob.URI, "://") {
		m.blobServer = blob.NewMasterStoreServer(m.Config.Blob.URI)
	}
	m.blobStore, err = blob.NewStore(m.Config.Blob, nil)
	if err != nil {
		log.Logger().Fatal("failed to create blob store", zap.Error(err))
	}

	// connect meta database
	m.metaStore, err = meta.Open(fmt.Sprintf("sqlite://%s/meta.sqlite3", m.cachePath), m.Config.Master.MetaTimeout)
	if err != nil {
		log.Logger().Fatal("failed to connect meta database", zap.Error(err))
	}
	if err = m.metaStore.Init(); err != nil {
		log.Logger().Fatal("failed to init meta database", zap.Error(err))
	}

	// connect data database
	dataOpts := m.Config.Database.StorageOptions(m.Config.Database.DataStore)
	m.DataClient, err = data.Open(m.Config.Database.DataStore, m.Config.Database.DataTablePrefix, dataOpts...)
	if err != nil {
		log.Logger().Fatal("failed to connect data database", zap.Error(err),
			zap.String("database", log.RedactDBURL(m.Config.Database.DataStore)))
	}
	if err = m.DataClient.Init(); err != nil {
		log.Logger().Fatal("failed to init database", zap.Error(err))
	}

	// connect cache database
	cacheOpts := m.Config.Database.StorageOptions(m.Config.Database.CacheStore)
	m.CacheClient, err = cache.Open(m.Config.Database.CacheStore, m.Config.Database.CacheTablePrefix, cacheOpts...)
	if err != nil {
		log.Logger().Fatal("failed to connect cache database", zap.Error(err),
			zap.String("database", log.RedactDBURL(m.Config.Database.CacheStore)))
	}
	if err = m.CacheClient.Init(); err != nil {
		log.Logger().Fatal("failed to init database", zap.Error(err))
	}

	// open vector store
	log.Logger().Info("opening vector store", zap.String("path", log.RedactDBURL(m.Config.Database.VectorStore)))
	m.VectorClient, err = vectors.Open(m.Config.Database.VectorStore, m.Config.Database.VectorTablePrefix)
	if err != nil {
		log.Logger().Fatal("failed to connect vector store", zap.Error(err))
	}
	if err = m.VectorClient.Init(); err != nil {
		log.Logger().Fatal("failed to init vector store", zap.Error(err))
	}
	// load config overrides
	if err = m.applyRecommendOverride(m.Config); err != nil {
		log.Logger().Error("ignoring invalid or unavailable dashboard settings, using file configuration", zap.Error(err))
	}

	// load collective filtering model meta
	metaStr, err := m.metaStore.Get(meta.COLLABORATIVE_FILTERING_MODEL)
	if err != nil && !errors.Is(err, storage.ErrNotFound) {
		log.Logger().Error("failed to load collaborative filtering meta", zap.Error(err))
	} else if metaStr != nil {
		if err = m.collaborativeFilteringMeta.FromJSON(*metaStr); err != nil {
			log.Logger().Error("failed to unmarshal collaborative filtering meta", zap.Error(err))
		} else {
			log.Logger().Info("loaded collaborative filtering model",
				zap.String("type", m.collaborativeFilteringMeta.Type),
				zap.Any("params", m.collaborativeFilteringMeta.Params),
				zap.Any("score", m.collaborativeFilteringMeta.Score))
			ModelIdVec.WithLabelValues("collaborative_filtering").Set(float64(m.collaborativeFilteringMeta.ID))
		}
	}

	// load click-through rate model
	metaStr, err = m.metaStore.Get(meta.CLICK_THROUGH_RATE_MODEL)
	if err != nil && !errors.Is(err, storage.ErrNotFound) {
		log.Logger().Error("failed to load click-through rate meta", zap.Error(err))
	} else if metaStr != nil {
		if err = m.clickThroughRateMeta.FromJSON(*metaStr); err != nil {
			log.Logger().Error("failed to unmarshal click-through rate meta", zap.Error(err))
		} else {
			log.Logger().Info("loaded click-through rate model",
				zap.String("type", m.clickThroughRateMeta.Type),
				zap.Any("params", m.clickThroughRateMeta.Params),
				zap.Any("score", m.clickThroughRateMeta.Score))
			ModelIdVec.WithLabelValues("click_through_rate").Set(float64(m.clickThroughRateMeta.ID))
		}
	}

	if m.Config.OIDC.Enable {
		provider, err := oidc.NewProvider(m.backgroundContext, m.Config.OIDC.Issuer)
		if err != nil {
			log.Logger().Error("failed to create oidc provider", zap.Error(err))
		} else {
			m.verifier = provider.Verifier(&oidc.Config{ClientID: m.Config.OIDC.ClientID})
			m.oauth2Config = oauth2.Config{
				ClientID:     m.Config.OIDC.ClientID,
				ClientSecret: m.Config.OIDC.ClientSecret,
				RedirectURL:  m.Config.OIDC.RedirectURL,
				Endpoint:     provider.Endpoint(),
				Scopes:       []string{oidc.ScopeOpenID, "profile", "email"},
			}
			m.tokenCache = ttlcache.New(ttlcache.WithTTL[string, UserInfo](time.Hour))
			go m.tokenCache.Start()
		}
	}

	// Finish initializing both servers before starting listeners or the
	// config watcher. Serve owns shutdown, including early interrupts.
	m.handler = m.newHandler()
	m.active.Store(m)
	httpServer := &http.Server{
		Addr: fmt.Sprintf("%s:%d", m.HttpHost, m.HttpPort),
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			m.current().handler.ServeHTTP(w, r)
		}),
	}
	rpcServer, lis := m.newRPCServer()
	m.backgroundWaitGroup.Go(func() {
		if err := rpcServer.Serve(lis); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
			log.Logger().Fatal("failed to start rpc server", zap.Error(err))
		}
	})
	m.backgroundWaitGroup.Go(func() {
		if err := httpServer.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Logger().Fatal("failed to start http server", zap.Error(err))
		}
	})
	m.backgroundWaitGroup.Go(func() { m.watchConfigFile(m.backgroundContext, initialConfig) })
	m.backgroundWaitGroup.Go(m.RunTasksLoop)

	<-m.backgroundContext.Done()
	if err := httpServer.Shutdown(context.Background()); err != nil {
		log.Logger().Error("failed to shutdown http server", zap.Error(err))
	}
	rpcServer.GracefulStop()
	if m.tokenCache != nil {
		m.tokenCache.Stop()
	}
	m.backgroundWaitGroup.Wait()
	// close databases
	if err = m.metaStore.Close(); err != nil {
		log.Logger().Error("failed to close meta database", zap.Error(err))
	}
	if err = m.DataClient.Close(); err != nil {
		log.Logger().Error("failed to close data database", zap.Error(err))
	}
	if err = m.CacheClient.Close(); err != nil {
		log.Logger().Error("failed to close cache database", zap.Error(err))
	}
	if err = m.VectorClient.Close(); err != nil {
		log.Logger().Error("failed to close vector database", zap.Error(err))
	}
}

func (m *Master) newRPCServer() (*grpc.Server, net.Listener) {
	log.Logger().Info("start rpc server",
		zap.String("host", m.Config.Master.Host),
		zap.Int("port", m.Config.Master.Port),
		zap.Bool("ssl_mode", m.Config.Master.SSLMode),
		zap.String("ssl_ca", m.Config.Master.SSLCA),
		zap.String("ssl_cert", m.Config.Master.SSLCert),
		zap.String("ssl_key", m.Config.Master.SSLKey))
	opts := []grpc.ServerOption{grpc.MaxSendMsgSize(math.MaxInt)}
	if m.Config.Master.SSLMode {
		c, err := util.NewServerCreds(&util.TLSConfig{
			SSLCA:   m.Config.Master.SSLCA,
			SSLCert: m.Config.Master.SSLCert,
			SSLKey:  m.Config.Master.SSLKey,
		})
		if err != nil {
			log.Logger().Fatal("failed to load server TLS", zap.Error(err))
		}
		opts = append(opts, grpc.Creds(c))
	}
	lis, err := net.Listen("tcp", fmt.Sprintf("%s:%d", m.Config.Master.Host, m.Config.Master.Port))
	if err != nil {
		log.Logger().Fatal("failed to listen", zap.Error(err))
	}
	rpcServer := grpc.NewServer(opts...)
	protocol.RegisterMasterServer(rpcServer, m)
	protocol.RegisterCacheStoreServer(rpcServer, cache.NewProxyServer(m.CacheClient))
	protocol.RegisterDataStoreServer(rpcServer, data.NewProxyServer(m.DataClient))
	protocol.RegisterVectorStoreServer(rpcServer, vectors.NewProxyServer(m.VectorClient))
	if m.blobServer != nil {
		protocol.RegisterBlobStoreServer(rpcServer, m.blobServer)
	}
	return rpcServer, lis
}

func (m *Master) Shutdown() {
	m.backgroundCancel()
	if m.started.Load() {
		<-m.stopped
	}
}

// Imports and dashboard changes replace pending work with one fresh cycle.
func (m *Master) reschedule() {
	m.cancelMu.Lock()
	if m.cancel != nil {
		m.cancel()
	}
	m.cancelMu.Unlock()
	select {
	case m.scheduled <- struct{}{}:
	default:
	}
}

func (m *Master) taskPeriod() time.Duration {
	return min(m.Config.Recommend.Collaborative.FitPeriod, m.Config.Recommend.Ranker.FitPeriod)
}

func (m *Master) RunTasksLoop() {
	defer util.CheckPanic()
	period := m.current().taskPeriod()
	ticker := time.NewTicker(period)
	defer ticker.Stop()
	select {
	case m.scheduled <- struct{}{}:
	default:
	}
	for {
		select {
		case <-m.backgroundContext.Done():
			return
		case <-ticker.C:
		case <-m.scheduled:
		}

		if m.backgroundContext.Err() != nil {
			return
		}
		ctx, cancel := context.WithCancel(m.backgroundContext)
		m.cancelMu.Lock()
		m.cancel = cancel
		current := m.current()
		m.cancelMu.Unlock()
		if next := current.taskPeriod(); next != period {
			period = next
			ticker.Reset(period)
		}
		// download dataset
		err := current.runLoadDatasetTask(ctx)
		cancel()
		if m.backgroundContext.Err() != nil {
			return
		}
		if err != nil {
			log.Logger().Error("failed to load ranking dataset", zap.Error(err))
			continue
		}
	}
}
