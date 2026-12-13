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

package worker

import (
	"context"
	"crypto/md5"
	"encoding/hex"
	"encoding/json"
	"math/rand/v2"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/monitor"
	"github.com/gorse-io/gorse/common/util"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/internal/cluster"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/storage/blob"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/lafikl/consistent"
	"github.com/pkg/errors"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/samber/lo"
	"go.uber.org/zap"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

const batchSize = 10000

// Worker manages states of a worker node.
type Worker struct {
	Pipeline
	testMode bool

	clickThroughRateModelId int64

	// worker config
	workerName string
	httpHost   string
	httpPort   int
	masterHost string
	masterPort int
	tlsConfig  *util.TLSConfig
	cacheFile  string

	// Sync publishes settings and membership under mu. Each job retains its
	// own stores and immutable settings while the master keeps polling.
	mu         sync.Mutex
	configJSON string
	stores     *cluster.Stores
	blobStore  blob.Store

	// master connection
	conn         *grpc.ClientConn
	masterClient protocol.MasterClient

	latestCollaborativeFilteringModelId int64
	latestClickThroughRateModelId       int64
	randGenerator                       *rand.Rand

	// peers
	peers             []string
	me                string
	itemIndexBuilding bool
	runAfterPull      bool

	// events
	tickDuration  time.Duration
	ticker        *time.Ticker
	syncedChan    chan struct{} // meta synced events
	recommendChan chan struct{} // model or index ready
	ctx           context.Context
	cancel        context.CancelFunc
	syncWait      sync.WaitGroup
	httpServer    *http.Server
}

// NewWorker creates a new worker node.
func NewWorker(
	masterHost string,
	masterPort int,
	httpHost string,
	httpPort int,
	jobs int,
	cacheFile string,
	tlsConfig *util.TLSConfig,
	interval time.Duration,
) *Worker {
	ctx, cancel := context.WithCancel(context.Background())
	return &Worker{
		Pipeline: Pipeline{
			Config:       config.GetDefaultConfig(),
			CacheClient:  new(cache.NoDatabase),
			DataClient:   new(data.NoDatabase),
			VectorClient: vectors.NoDatabase{},
			Jobs:         jobs,
		},
		randGenerator: util.NewRand(time.Now().UTC().UnixNano()),
		// config
		cacheFile:  cacheFile,
		masterHost: masterHost,
		masterPort: masterPort,
		tlsConfig:  tlsConfig,
		httpHost:   httpHost,
		httpPort:   httpPort,
		// events
		tickDuration:  interval,
		ticker:        time.NewTicker(interval),
		syncedChan:    make(chan struct{}, 1),
		recommendChan: make(chan struct{}, 1),
		ctx:           ctx,
		cancel:        cancel,
	}
}

func (w *Worker) Shutdown() {
	w.cancel()
	w.ticker.Stop()
}

func (w *Worker) close() {
	if w.httpServer != nil {
		if err := w.httpServer.Shutdown(context.TODO()); err != nil {
			log.Logger().Error("failed to shutdown http server", zap.Error(err))
		}
	}
	if w.conn != nil {
		if err := w.conn.Close(); err != nil {
			log.Logger().Error("failed to close master connection", zap.Error(err))
		}
	}
	w.syncWait.Wait()
	w.stores.Release()
}

func writeJSON(w http.ResponseWriter, content any) {
	w.WriteHeader(http.StatusOK)
	bytes, err := json.Marshal(content)
	if err != nil {
		writeError(w, err.Error(), http.StatusInternalServerError)
	}
	if _, err = w.Write(bytes); err != nil {
		writeError(w, err.Error(), http.StatusInternalServerError)
	}
}

func writeError(w http.ResponseWriter, error string, code int) {
	log.Logger().Error(strings.ToLower(http.StatusText(code)), zap.String("error", error))
	http.Error(w, error, code)
}

// Serve as a worker node.
func (w *Worker) Serve() {
	if w.ctx.Err() != nil {
		return
	}
	var err error
	if w.workerName, err = w.WorkerName(); err != nil {
		log.Logger().Fatal("failed to get worker name", zap.Error(err))
	}

	// create progress tracer
	w.Tracer = monitor.NewTracer(w.workerName)

	// connect to master
	var opts []grpc.DialOption
	opts = append(opts, grpc.WithDefaultCallOptions(grpc.MaxCallRecvMsgSize(512*1024*1024)))
	if w.tlsConfig != nil {
		c, err := util.NewClientCreds(w.tlsConfig)
		if err != nil {
			log.Logger().Fatal("failed to create credentials", zap.Error(err))
		}
		opts = append(opts, grpc.WithTransportCredentials(c))
	} else {
		opts = append(opts, grpc.WithTransportCredentials(insecure.NewCredentials()))
	}
	w.conn, err = grpc.NewClient("passthrough:///"+net.JoinHostPort(w.masterHost, strconv.Itoa(w.masterPort)), opts...)
	if err != nil {
		log.Logger().Fatal("failed to connect master", zap.Error(err))
	}
	w.masterClient = protocol.NewMasterClient(w.conn)
	defer w.close()

	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.Handler())
	mux.HandleFunc("/api/health/live", w.checkLive)
	mux.HandleFunc("/api/health/ready", w.checkReady)
	w.httpServer = &http.Server{Addr: net.JoinHostPort(w.httpHost, strconv.Itoa(w.httpPort)), Handler: mux}
	w.syncWait.Go(w.Sync)
	w.syncWait.Go(w.Pull)
	w.syncWait.Go(func() {
		if err := w.httpServer.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Logger().Fatal("failed to start http server", zap.Error(err))
		}
	})

	for {
		select {
		case <-w.ctx.Done():
			return
		case tick := <-w.ticker.C:
			if time.Since(tick) <= w.tickDuration {
				w.run()
			}
		case <-w.recommendChan:
			w.run()
		}
	}
}

func (w *Worker) run() {
	job := w.startRun()
	if job == nil {
		return
	}
	defer job.stores.Release()
	workingUsers, err := job.pullUsers(w.ctx, job.peers, job.me)
	if w.ctx.Err() != nil {
		return
	}
	if err != nil {
		log.Logger().Error("failed to split users", zap.Error(err),
			zap.String("me", job.me), zap.Strings("workers", job.peers))
		return
	}
	job.Recommend(w.ctx, workingUsers, w.reportProgress)
}

// reportProgress runs on each tick and once after the final span ends. Bound
// the RPC independently so cancellation still allows the last report to flush.
func (w *Worker) reportProgress(completed, throughput int) {
	log.Logger().Info("ranking recommendation",
		zap.Int("n_complete_users", completed),
		zap.Int("throughput", throughput))
	if w.masterClient == nil {
		return
	}
	w.mu.Lock()
	timeout := w.Config.Master.MetaTimeout
	w.mu.Unlock()
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	if _, err := w.masterClient.PushProgress(ctx, monitor.EncodeProgress(w.Tracer.List())); err != nil {
		log.Logger().Error("failed to report update task", zap.Error(err))
	}
}

func (w *Worker) WorkerName() (string, error) {
	hostname, err := os.Hostname()
	if err != nil {
		return "", err
	}
	hash := md5.New()
	hash.Write([]byte(hostname))
	hash.Write([]byte(w.httpHost))
	hash.Write([]byte(strconv.Itoa(w.httpPort)))
	b := hash.Sum(nil)
	return hex.EncodeToString(b), nil
}

func (w *Pipeline) pullUsers(ctx context.Context, peers []string, me string) ([]data.User, error) {
	// locate me
	if !lo.Contains(peers, me) {
		return nil, errors.New("current node isn't in worker nodes")
	}
	// create consistent hash ring
	c := consistent.New()
	for _, peer := range peers {
		c.Add(peer)
	}
	// pull users from database
	var users []data.User
	userChan, errChan := w.DataClient.GetUserStream(ctx, batchSize)
	for batchUsers := range userChan {
		for _, user := range batchUsers {
			p, err := c.Get(user.UserId)
			if err != nil {
				return nil, errors.WithStack(err)
			}
			if p == me {
				users = append(users, user)
			}
		}
	}
	if err := <-errChan; err != nil {
		return nil, errors.WithStack(err)
	}
	return users, nil
}

type HealthStatus struct {
	Ready               bool
	DataStoreError      error
	CacheStoreError     error
	DataStoreConnected  bool
	CacheStoreConnected bool
}

func (w *Worker) checkHealth() HealthStatus {
	w.mu.Lock()
	dataClient, cacheClient := w.DataClient, w.CacheClient
	if w.stores != nil {
		defer w.stores.Acquire().Release()
	}
	w.mu.Unlock()
	healthStatus := HealthStatus{}
	healthStatus.DataStoreError = dataClient.Ping()
	healthStatus.CacheStoreError = cacheClient.Ping()
	healthStatus.DataStoreConnected = healthStatus.DataStoreError == nil
	healthStatus.CacheStoreConnected = healthStatus.CacheStoreError == nil
	healthStatus.Ready = healthStatus.DataStoreConnected && healthStatus.CacheStoreConnected
	return healthStatus
}

func (w *Worker) checkLive(writer http.ResponseWriter, _ *http.Request) {
	healthStatus := w.checkHealth()
	writeJSON(writer, healthStatus)
}

func (w *Worker) checkReady(writer http.ResponseWriter, _ *http.Request) {
	healthStatus := w.checkHealth()
	if healthStatus.Ready {
		writeJSON(writer, healthStatus)
	} else {
		errReason, err := json.Marshal(healthStatus)
		if err != nil {
			writeError(writer, err.Error(), http.StatusInternalServerError)
		} else {
			writeError(writer, string(errReason), http.StatusServiceUnavailable)
		}
	}
}
