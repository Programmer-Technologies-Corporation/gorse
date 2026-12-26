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
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Azure/azure-sdk-for-go/sdk/storage/azblob"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/protocol"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

func TestBlob(t *testing.T) {
	// start server
	lis, err := net.Listen("tcp", "localhost:0")
	require.NoError(t, err)
	grpcServer := grpc.NewServer()
	protocol.RegisterBlobStoreServer(grpcServer, NewMasterStoreServer(path.Join(t.TempDir(), "blob")))
	serveErr := make(chan error, 1)
	go func() {
		serveErr <- grpcServer.Serve(lis)
	}()
	defer func() {
		grpcServer.Stop()
		assert.NoError(t, <-serveErr)
	}()

	// create client
	clientConn, err := grpc.NewClient("passthrough:///"+lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	assert.NoError(t, err)
	defer clientConn.Close()
	client := NewMasterStoreClient(clientConn)

	// write a temp file
	w, done, err := client.Create("test")
	assert.NoError(t, err)
	_, err = w.Write([]byte("hello "))
	assert.NoError(t, err)
	_, err = w.Write([]byte("world"))
	assert.NoError(t, err)
	assert.NoError(t, w.Close())
	<-done

	// read the file
	r, err := client.Open("test")
	assert.NoError(t, err)
	content := make([]byte, 11)
	_, err = r.Read(content)
	assert.NoError(t, err)
	assert.Equal(t, "hello world", string(content))
	_, err = r.Read(content)
	assert.ErrorIs(t, err, io.EOF)

	// The server accepts the data but cannot rename into a missing directory.
	w, done, err = client.Create("missing/model")
	assert.NoError(t, err)
	_, err = w.Write([]byte("model"))
	assert.NoError(t, err)
	assert.Error(t, w.Close())
	<-done

	// list files
	files, err := client.List()
	assert.NoError(t, err)
	assert.Equal(t, []string{"test"}, files)

	// remove the file
	err = client.Remove("test")
	assert.NoError(t, err)
	files, err = client.List()
	assert.NoError(t, err)
	assert.NotContains(t, files, "test")
}

func TestUploadFailureAfterEOF(t *testing.T) {
	failure := errors.New("final flush failed")
	w, done, err := startUpload(func(reader io.Reader) error {
		if _, err := io.Copy(io.Discard, reader); err != nil {
			return err
		}
		return failure
	})
	assert.NoError(t, err)
	_, err = w.Write([]byte("model"))
	assert.NoError(t, err)
	assert.ErrorIs(t, w.Close(), failure)
	select {
	case <-done:
	default:
		t.Fatal("Close returned before upload finished")
	}
}

func TestUploadFailureUnblocksWrite(t *testing.T) {
	failure := errors.New("destination rejected data")
	w, done, err := startUpload(func(reader io.Reader) error {
		if _, err := io.ReadFull(reader, make([]byte, 1)); err != nil {
			return err
		}
		return failure
	})
	assert.NoError(t, err)
	written := make(chan error, 1)
	go func() {
		_, err := w.Write([]byte("model"))
		written <- err
	}()
	select {
	case err := <-written:
		assert.ErrorIs(t, err, failure)
	case <-time.After(5 * time.Second):
		t.Fatal("Write remained blocked after upload failed")
	}
	assert.ErrorIs(t, w.Close(), failure)
	<-done
}

func TestCloudUploadReportsRejection(t *testing.T) {
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		w.WriteHeader(http.StatusForbidden)
	}))
	defer server.Close()

	s3, err := NewS3(config.S3Config{Endpoint: server.Listener.Addr().String()}, "bucket", "")
	require.NoError(t, err)
	azure, err := azblob.NewClientWithNoCredential(server.URL, nil)
	require.NoError(t, err)
	for _, store := range []Store{s3, &AzureBlob{client: azure, container: "bucket"}} {
		t.Run(fmt.Sprintf("%T", store), func(t *testing.T) {
			before := requests.Load()
			w, done, err := store.Create("model")
			require.NoError(t, err)
			// A rejected request may fail before or after the SDK consumes the input.
			_, _ = w.Write([]byte("model"))
			require.Error(t, w.Close())
			require.Greater(t, requests.Load(), before)
			<-done
		})
	}
}
