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

package server

import (
	"context"
	"crypto/md5"
	"encoding/hex"
	"net"
	"net/http"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/emicklei/go-restful/v3"
	"github.com/gorse-io/gorse/cmd/version"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/util"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/internal/cluster"
	"github.com/gorse-io/gorse/protocol"
	"github.com/gorse-io/gorse/storage/cache"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/vectors"
	"github.com/samber/lo"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	"go.uber.org/zap"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

// Server manages states of a server node.
type Server struct {
	RestServer
	// Sync is the sole publisher. Requests take a reference under mu, then
	// use their immutable handler without blocking the next heartbeat.
	mu           sync.Mutex
	handler      http.Handler
	stores       *cluster.Stores
	configJSON   string
	conn         *grpc.ClientConn
	masterClient protocol.MasterClient
	serverName   string
	masterHost   string
	masterPort   int
	tlsConfig    *util.TLSConfig
	testMode     bool
	cacheFile    string
	done         chan struct{}
	started      atomic.Bool
	stopped      chan struct{}
	shutdown     sync.Once
	syncWait     sync.WaitGroup
}

// NewServer creates a server node.
func NewServer(
	masterHost string,
	masterPort int,
	serverHost string,
	serverPort int,
	cacheFile string,
	tlsConfig *util.TLSConfig,
) *Server {
	s := &Server{
		masterHost: masterHost,
		masterPort: masterPort,
		tlsConfig:  tlsConfig,
		cacheFile:  cacheFile,
		done:       make(chan struct{}),
		stopped:    make(chan struct{}),
		RestServer: RestServer{
			Config:       config.GetDefaultConfig(),
			CacheClient:  new(cache.NoDatabase),
			DataClient:   new(data.NoDatabase),
			VectorClient: vectors.NoDatabase{},
			HttpHost:     serverHost,
			HttpPort:     serverPort,
			itemWrites:   new(itemWrites),
		},
	}
	return s
}

// Serve starts a server node.
func (s *Server) Serve() {
	if !s.started.CompareAndSwap(false, true) {
		return
	}
	defer close(s.stopped)
	select {
	case <-s.done:
		return
	default:
	}
	var err error
	s.serverName, err = s.ServerName()
	if err != nil {
		log.Logger().Fatal("failed to get server name", zap.Error(err))
	}

	log.Logger().Info("start server",
		zap.String("server_name", s.serverName),
		zap.String("server_host", s.HttpHost),
		zap.Int("server_port", s.HttpPort),
		zap.String("master_host", s.masterHost),
		zap.Int("master_port", s.masterPort))

	// connect to master
	var opts []grpc.DialOption
	if s.tlsConfig != nil {
		c, err := util.NewClientCreds(s.tlsConfig)
		if err != nil {
			log.Logger().Fatal("failed to create credentials", zap.Error(err))
		}
		opts = append(opts, grpc.WithTransportCredentials(c))
	} else {
		opts = append(opts, grpc.WithTransportCredentials(insecure.NewCredentials()))
	}
	s.conn, err = grpc.NewClient("passthrough:///"+net.JoinHostPort(s.masterHost, strconv.Itoa(s.masterPort)), opts...)
	if err != nil {
		log.Logger().Fatal("failed to connect master", zap.Error(err))
	}
	s.masterClient = protocol.NewMasterClient(s.conn)

	httpServer := &http.Server{
		Addr:    net.JoinHostPort(s.HttpHost, strconv.Itoa(s.HttpPort)),
		Handler: http.HandlerFunc(s.serveHTTP),
	}
	s.syncWait.Go(s.Sync)
	s.syncWait.Go(func() {
		if err := httpServer.ListenAndServe(); err != http.ErrServerClosed {
			log.Logger().Fatal("failed to start http server", zap.Error(err))
		}
	})
	<-s.done
	if err := httpServer.Shutdown(context.Background()); err != nil {
		log.Logger().Error("failed to shutdown http server", zap.Error(err))
	}
	if err := s.conn.Close(); err != nil {
		log.Logger().Error("failed to close master connection", zap.Error(err))
	}
	s.syncWait.Wait()
	s.stores.Release()
}

func (s *Server) serveHTTP(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	handler := s.handler
	if handler == nil {
		s.mu.Unlock()
		// Never expose the default unauthenticated API before registration.
		if r.Method == http.MethodGet && r.URL.Path == "/api/health/live" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"Ready":false}`))
		} else {
			http.Error(w, "waiting for master configuration", http.StatusServiceUnavailable)
		}
		return
	}
	stores := s.stores.Acquire()
	s.mu.Unlock()
	defer stores.Release()
	handler.ServeHTTP(w, r)
}

func (s *Server) ServerName() (string, error) {
	hostname, err := os.Hostname()
	if err != nil {
		return "", err
	}
	hash := md5.New()
	hash.Write([]byte(hostname))
	hash.Write([]byte(s.HttpHost))
	hash.Write([]byte(strconv.Itoa(s.HttpPort)))
	b := hash.Sum(nil)
	return hex.EncodeToString(b), nil
}

func (s *Server) Shutdown() {
	s.shutdown.Do(func() { close(s.done) })
	if s.started.Load() {
		<-s.stopped
	}
}

// Sync this server to the master.
func (s *Server) Sync() {
	defer util.CheckPanic()
	log.Logger().Info("start meta sync", zap.Duration("meta_timeout", s.Config.Master.MetaTimeout))
	for {
		ctx, cancel := context.WithTimeout(context.Background(), s.Config.Master.MetaTimeout)
		meta, err := s.masterClient.GetMeta(ctx, &protocol.NodeInfo{
			NodeType:      protocol.NodeType_Server,
			Uuid:          s.serverName,
			BinaryVersion: version.Version,
			Hostname:      lo.Must(os.Hostname()),
		})
		cancel()
		if err == nil {
			err = s.applyConfig(meta.Config)
		}
		if err != nil {
			log.Logger().Error("failed to sync server metadata", zap.Error(err))
		}
		if s.testMode {
			return
		}
		select {
		case <-time.After(s.Config.Master.MetaTimeout):
		case <-s.done:
			return
		}
	}
}

func (s *Server) applyConfig(raw string) error {
	if s.stores != nil && s.configJSON == raw {
		return nil
	}
	cfg, stores, err := cluster.Connect(raw, s.stores, s.conn)
	if err != nil {
		return err
	}
	if s.stores == nil || !s.Config.Tracing.Equal(cfg.Tracing) {
		tp, err := cfg.Tracing.NewTracerProvider()
		if err != nil {
			stores.Release()
			return err
		}
		otel.SetTracerProvider(tp)
		otel.SetErrorHandler(log.GetErrorHandler())
		otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))
	}

	// Route closures and CORS settings belong to this generation. Share the
	// item reservations so overlapping writes still serialize across a reload.
	next := s.RestServer
	next.Config = cfg
	next.DataClient, next.CacheClient, next.VectorClient = stores.Data, stores.Cache, stores.Vectors
	next.WebService = new(restful.WebService)
	container := restful.NewContainer()
	next.registerRoutes(container)

	s.mu.Lock()
	old := s.stores
	s.RestServer, s.configJSON = next, raw
	s.handler, s.stores = container, stores
	s.mu.Unlock()
	old.Release()
	return nil
}
