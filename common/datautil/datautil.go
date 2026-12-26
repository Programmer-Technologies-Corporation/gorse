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

package datautil

import (
	"archive/zip"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/user"
	"path/filepath"

	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/util"
	"go.uber.org/zap"
)

var (
	tempDir    string
	datasetDir string
)

func init() {
	usr, err := user.Current()
	if err != nil {
		log.Logger().Fatal("failed to get user directory", zap.Error(err))
	}
	datasetDir = filepath.Join(usr.HomeDir, ".gorse", "dataset")
	tempDir = filepath.Join(usr.HomeDir, ".gorse", "temp")
}

func LoadIris() ([][]float32, []int, error) {
	path, err := DownloadAndUnzip("iris")
	if err != nil {
		return nil, nil, err
	}
	dataFile := filepath.Join(path, "iris.data")
	f, err := os.Open(dataFile)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	reader := csv.NewReader(f)
	rows, err := reader.ReadAll()
	if err != nil {
		return nil, nil, err
	}
	data := make([][]float32, len(rows))
	target := make([]int, len(rows))
	types := make(map[string]int)
	for i, row := range rows {
		data[i] = make([]float32, 4)
		for j, cell := range row[:4] {
			data[i][j], err = util.ParseFloat[float32](cell)
			if err != nil {
				return nil, nil, err
			}
		}
		if _, exist := types[row[4]]; !exist {
			types[row[4]] = len(types)
		}
		target[i] = types[row[4]]
	}
	return data, target, nil
}

func DownloadAndUnzip(name string) (string, error) {
	url := fmt.Sprintf("https://cdn.gorse.io/datasets/%s.zip", name)
	path := filepath.Join(datasetDir, name)
	if err := EnsureDataset(url, tempDir, datasetDir, path); err != nil {
		return "", err
	}
	return path, nil
}

// EnsureDataset extracts the dataset archive if its expected path is missing.
func EnsureDataset(url, tempDir, datasetDir, expectedPath string) error {
	if _, err := os.Stat(expectedPath); !os.IsNotExist(err) {
		return err
	}
	log.Logger().Info("Download dataset", zap.String("source", url))
	response, err := http.Get(url)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("download %s: %s", url, response.Status)
	}
	if err := os.MkdirAll(tempDir, os.ModePerm); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(tempDir, "dataset-*.zip")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	size, err := io.Copy(tmp, response.Body)
	if err != nil {
		return err
	}
	archive, err := zip.NewReader(tmp, size)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(datasetDir, os.ModePerm); err != nil {
		return err
	}
	root, err := os.OpenRoot(datasetDir)
	if err != nil {
		return err
	}
	defer root.Close()
	for _, f := range archive.File {
		if err := extract(root, f); err != nil {
			return err
		}
	}
	_, err = os.Stat(expectedPath)
	return err
}

func extract(root *os.Root, f *zip.File) error {
	path := filepath.FromSlash(f.Name)
	if f.FileInfo().IsDir() {
		return root.MkdirAll(path, os.ModePerm)
	}
	if err := root.MkdirAll(filepath.Dir(path), os.ModePerm); err != nil {
		return err
	}
	src, err := f.Open()
	if err != nil {
		return err
	}
	defer src.Close()
	dst, err := root.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, f.Mode())
	if err != nil {
		return err
	}
	_, err = io.Copy(dst, src)
	return errors.Join(err, dst.Close())
}
