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
	"fmt"
	"os"
	"os/user"
	"path/filepath"

	"github.com/gorse-io/gorse/common/datautil"
	"github.com/gorse-io/gorse/common/log"
	"go.uber.org/zap"
)

type DatasetFormat int

const (
	FormatNCF DatasetFormat = iota
	FormatLibFM
)

// Built-in Data set
type _BuiltInDataSet struct {
	downloadURL string
	trainFile   string
	testFile    string
	format      DatasetFormat
}

var builtInDataSets = map[string]_BuiltInDataSet{
	"pinterest-20": {
		downloadURL: "https://cdn.gorse.io/datasets/pinterest-20.zip",
		trainFile:   "pinterest-20/train.txt",
		testFile:    "pinterest-20/test.txt",
		format:      FormatNCF,
	},
	"ml-100k": {
		downloadURL: "https://cdn.gorse.io/datasets/ml-100k.zip",
		trainFile:   "ml-100k/train.txt",
		testFile:    "ml-100k/test.txt",
		format:      FormatNCF,
	},
	"ml-1m": {
		downloadURL: "https://cdn.gorse.io/datasets/ml-1m.zip",
		trainFile:   "ml-1m/train.txt",
		testFile:    "ml-1m/test.txt",
		format:      FormatNCF,
	},
	"ml-tag": {
		downloadURL: "https://cdn.gorse.io/datasets/ml-tag.zip",
		trainFile:   "ml-tag/train.libfm",
		testFile:    "ml-tag/test.libfm",
		format:      FormatLibFM,
	},
	"frappe": {
		downloadURL: "https://cdn.gorse.io/datasets/frappe.zip",
		trainFile:   "frappe/train.libfm",
		testFile:    "frappe/test.libfm",
		format:      FormatLibFM,
	},
	"criteo": {
		downloadURL: "https://cdn.gorse.io/datasets/criteo.zip",
		trainFile:   "criteo/train.libfm",
		testFile:    "criteo/test.libfm",
		format:      FormatLibFM,
	},
}

// The Data directories
var (
	GorseDir   string
	DataSetDir string
	TempDir    string
)

func init() {
	usr, err := user.Current()
	if err != nil {
		log.Logger().Fatal("failed to get user directory", zap.Error(err))
	}

	GorseDir = usr.HomeDir + "/.gorse"
	DataSetDir = GorseDir + "/dataset"
	TempDir = GorseDir + "/temp"

	// create all folders
	if err = os.MkdirAll(DataSetDir, os.ModePerm); err != nil {
		log.Logger().Fatal("failed to create directory", zap.Error(err), zap.String("path", DataSetDir))
	}
	if err = os.MkdirAll(TempDir, os.ModePerm); err != nil {
		log.Logger().Fatal("failed to create directory", zap.Error(err), zap.String("path", TempDir))
	}
}

func LocateBuiltInDataset(name string, format DatasetFormat) (string, string, error) {
	// Extract Data set information
	dataSet, exist := builtInDataSets[name]
	if !exist {
		return "", "", fmt.Errorf("no such dataset %v", name)
	}
	if dataSet.format != format {
		return "", "", fmt.Errorf("format not matchs %v != %v", format, dataSet.format)
	}
	// Download if not exists
	trainFilePath := filepath.Join(DataSetDir, dataSet.trainFile)
	testFilePath := filepath.Join(DataSetDir, dataSet.testFile)
	if err := datautil.EnsureDataset(dataSet.downloadURL, TempDir, DataSetDir, trainFilePath); err != nil {
		return "", "", err
	}
	return trainFilePath, testFilePath, nil
}
