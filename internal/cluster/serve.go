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

package cluster

import (
	"os"
	"os/signal"
	"syscall"
)

// Serve handles both an interactive interrupt and Docker's default stop signal.
// Wait for Serve to return so the master can finish saving the vector index.
func Serve(node interface {
	Serve()
	Shutdown()
}) {
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		node.Serve()
	}()
	select {
	case <-signals:
		signal.Stop(signals)
		node.Shutdown()
		<-stopped
	case <-stopped:
		signal.Stop(signals)
	}
}
