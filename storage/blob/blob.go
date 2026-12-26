// Copyright 2024 gorse Project Authors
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

package blob

import (
	"context"
	"io"
	"net/url"
	"os"
	"path"
	"strings"
	"time"

	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/protocol"
	"github.com/pkg/errors"
	"go.uber.org/zap"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/types/known/timestamppb"
)

type Store interface {
	Open(name string) (io.ReadCloser, error)
	// Close waits for persistence and returns its final error. The channel signals completion only.
	Create(name string) (io.WriteCloser, chan struct{}, error)
	List() ([]string, error)
	Remove(name string) error
}

func NewStore(cfg config.BlobConfig, masterConn *grpc.ClientConn) (Store, error) {
	if strings.Contains(cfg.URI, "://") {
		parsed, err := url.Parse(cfg.URI)
		if err != nil {
			return nil, errors.WithStack(err)
		}
		switch parsed.Scheme {
		case "s3":
			if parsed.Host == "" {
				return nil, errors.New("blob.uri must include bucket for s3://")
			}
			store, err := NewS3(cfg.S3, parsed.Host, strings.TrimPrefix(parsed.Path, "/"))
			if err != nil {
				return nil, err
			}
			return store, nil
		case "gs":
			if parsed.Host == "" {
				return nil, errors.New("blob.uri must include bucket for gs://")
			}
			store, err := NewGCS(cfg.GCS, parsed.Host, strings.TrimPrefix(parsed.Path, "/"))
			if err != nil {
				return nil, err
			}
			return store, nil
		case "az":
			if parsed.Host == "" {
				return nil, errors.New("blob.uri must include container for az://")
			}
			store, err := NewAzureBlob(cfg.Azure, parsed.Host, strings.TrimPrefix(parsed.Path, "/"))
			if err != nil {
				return nil, err
			}
			return store, nil
		default:
			return nil, errors.Errorf("unsupported blob.uri scheme: %s", parsed.Scheme)
		}
	}
	if masterConn != nil {
		return NewMasterStoreClient(masterConn), nil
	}
	return NewPOSIX(cfg.URI), nil
}

type MasterStoreServer struct {
	protocol.UnimplementedBlobStoreServer
	dir string
}

func NewMasterStoreServer(dir string) *MasterStoreServer {
	// Create directory if not exists
	err := os.MkdirAll(dir, os.ModePerm)
	if err != nil {
		log.Logger().Fatal("failed to create directory", zap.Error(err))
	}
	return &MasterStoreServer{dir: dir}
}

func (s *MasterStoreServer) UploadBlob(stream grpc.ClientStreamingServer[protocol.UploadBlobRequest, protocol.UploadBlobResponse]) error {
	// Create temp file
	file, err := os.CreateTemp(s.dir, "upload-*")
	if err != nil {
		return err
	}
	renamed := false
	defer func() {
		if !renamed {
			_ = file.Close()
			_ = os.Remove(file.Name())
		}
	}()
	// Write data
	var (
		name      string
		timestamp time.Time
	)
	for {
		req, err := stream.Recv()
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return err
		}
		// Assign name
		if name == "" {
			name = req.Name
		} else if name != req.Name {
			return errors.New("inconsistent name")
		}
		// Assign timestamp
		if timestamp.IsZero() {
			timestamp = req.Timestamp.AsTime()
		} else if !timestamp.Equal(req.Timestamp.AsTime()) {
			return errors.New("inconsistent timestamp")
		}
		// Write data
		_, err = file.Write(req.Data)
		if err != nil {
			return err
		}
	}
	// Close file
	err = file.Close()
	if err != nil {
		return err
	}
	// Rename file
	err = os.Rename(file.Name(), path.Join(s.dir, name))
	if err != nil {
		return err
	}
	renamed = true
	return stream.SendAndClose(&protocol.UploadBlobResponse{})
}

func (s *MasterStoreServer) DownloadBlob(request *protocol.DownloadBlobRequest, stream grpc.ServerStreamingServer[protocol.DownloadBlobResponse]) error {
	// Open file
	file, err := os.Open(path.Join(s.dir, request.Name))
	if err != nil {
		return err
	}
	defer func(file *os.File) {
		err = file.Close()
		if err != nil {
			log.Logger().Error("failed to close file", zap.Error(err))
		}
	}(file)
	// Send data
	for {
		data := make([]byte, 1024*1024*4)
		n, err := file.Read(data)
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return err
		}
		err = stream.Send(&protocol.DownloadBlobResponse{Data: data[:n]})
		if err != nil {
			return err
		}
	}
	return nil
}

func (s *MasterStoreServer) ListBlobs(ctx context.Context, request *protocol.ListBlobsRequest) (*protocol.ListBlobsResponse, error) {
	names, err := NewPOSIX(s.dir).List()
	if err != nil {
		return nil, err
	}
	return &protocol.ListBlobsResponse{Names: names}, nil
}

func (s *MasterStoreServer) RemoveBlob(ctx context.Context, request *protocol.RemoveBlobRequest) (*protocol.RemoveBlobResponse, error) {
	err := os.Remove(path.Join(s.dir, request.Name))
	if err != nil {
		return nil, err
	}
	return &protocol.RemoveBlobResponse{}, nil
}

type MasterStoreClient struct {
	client protocol.BlobStoreClient
}

func NewMasterStoreClient(clientConn *grpc.ClientConn) *MasterStoreClient {
	return &MasterStoreClient{client: protocol.NewBlobStoreClient(clientConn)}
}

func (c *MasterStoreClient) Open(name string) (io.ReadCloser, error) {
	stream, err := c.client.DownloadBlob(context.Background(), &protocol.DownloadBlobRequest{Name: name})
	if err != nil {
		return nil, err
	}
	pr, pw := io.Pipe()
	go func() {
		for {
			resp, err := stream.Recv()
			if err != nil {
				_ = pw.CloseWithError(err)
				return
			}
			_, err = pw.Write(resp.Data)
			if err != nil {
				_ = pw.CloseWithError(err)
				return
			}
		}
	}()
	return pr, nil
}

type uploadWriter struct {
	*io.PipeWriter
	done chan struct{}
	err  error
}

func (w *uploadWriter) Close() error {
	_ = w.PipeWriter.Close()
	<-w.done
	return w.err
}

func startUpload(upload func(io.Reader) error) (io.WriteCloser, chan struct{}, error) {
	reader, writer := io.Pipe()
	w := &uploadWriter{PipeWriter: writer, done: make(chan struct{})}
	go func() {
		w.err = upload(reader)
		// Unblock any active Write if the destination failed before consuming the input.
		_ = reader.CloseWithError(w.err)
		close(w.done)
	}()
	return w, w.done, nil
}

func (c *MasterStoreClient) Create(name string) (io.WriteCloser, chan struct{}, error) {
	ctx, cancel := context.WithCancel(context.Background())
	stream, err := c.client.UploadBlob(ctx)
	if err != nil {
		cancel()
		return nil, nil, err
	}
	return startUpload(func(reader io.Reader) error {
		defer cancel()
		timestamp := timestamppb.Now()
		for {
			// Leave room for the envelope under gRPC's default 4 MiB message limit.
			data := make([]byte, 1024*1024)
			n, err := reader.Read(data)
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				return err
			}
			if err := stream.Send(&protocol.UploadBlobRequest{
				Name: name, Timestamp: timestamp, Data: data[:n],
			}); err != nil {
				if errors.Is(err, io.EOF) {
					// The server's final status is available through CloseAndRecv.
					if _, finalErr := stream.CloseAndRecv(); finalErr != nil {
						return finalErr
					}
					return io.ErrUnexpectedEOF
				}
				return err
			}
		}
		_, err := stream.CloseAndRecv()
		return err
	})
}

func (c *MasterStoreClient) List() ([]string, error) {
	resp, err := c.client.ListBlobs(context.Background(), &protocol.ListBlobsRequest{})
	if err != nil {
		return nil, err
	}
	return resp.Names, nil
}

func (c *MasterStoreClient) Remove(name string) error {
	_, err := c.client.RemoveBlob(context.Background(), &protocol.RemoveBlobRequest{Name: name})
	if err != nil {
		return err
	}
	return nil
}
