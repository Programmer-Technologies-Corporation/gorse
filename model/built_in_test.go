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
package model

import (
	"archive/zip"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestUnzip(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		archive := zip.NewWriter(w)
		for _, name := range []string{"train", "test"} {
			file, err := archive.Create("example/" + name + ".txt")
			if !assert.NoError(t, err) {
				return
			}
			_, err = file.Write([]byte(name))
			assert.NoError(t, err)
		}
		assert.NoError(t, archive.Close())
	}))
	defer server.Close()
	oldDataset, oldTemp := DataSetDir, TempDir
	DataSetDir, TempDir = t.TempDir(), t.TempDir()
	builtInDataSets["example"] = _BuiltInDataSet{downloadURL: server.URL, trainFile: "example/train.txt", testFile: "example/test.txt", format: FormatNCF}
	t.Cleanup(func() {
		DataSetDir, TempDir = oldDataset, oldTemp
		delete(builtInDataSets, "example")
	})
	train, test, err := LocateBuiltInDataset("example", FormatNCF)
	require.NoError(t, err)
	for path, want := range map[string]string{train: "train", test: "test"} {
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		assert.Equal(t, want, string(data))
	}
}

func TestLocateBuiltInDataset(t *testing.T) {
	trainFilePath, testFilePath, err := LocateBuiltInDataset("ml-1m", FormatNCF)
	assert.NoError(t, err)
	assert.Equal(t, filepath.Join(DataSetDir, "ml-1m", "train.txt"), trainFilePath)
	assert.Equal(t, filepath.Join(DataSetDir, "ml-1m", "test.txt"), testFilePath)
}
