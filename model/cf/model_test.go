// Copyright 2021 gorse Project Authors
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
package cf

import (
	"bytes"
	"math"
	"runtime"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/model"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const benchDelta = 0.01

func newFitConfig() *FitConfig {
	return NewFitConfig().SetVerbose(1).SetJobs(runtime.NumCPU())
}

func TestBPRPredictabilityRoundTrip(t *testing.T) {
	train := dataset.NewDataset(time.Now(), 0, 0)
	for _, id := range []string{"a", "b"} {
		train.AddUser(data.User{UserId: id})
		train.AddItem(data.Item{ItemId: id})
	}
	train.AddFeedback("a", "b", time.Time{})
	m := NewBPR(nil)
	m.Init(train)
	var buf bytes.Buffer
	require.NoError(t, MarshalModel(&buf, m))
	restored, err := UnmarshalModel(&buf)
	require.NoError(t, err)
	assert.True(t, restored.IsUserPredictable(restored.GetUserIndex().Id("a")))
	assert.False(t, restored.IsUserPredictable(restored.GetUserIndex().Id("b")))
	assert.False(t, restored.IsItemPredictable(restored.GetItemIndex().Id("a")))
	assert.True(t, restored.IsItemPredictable(restored.GetItemIndex().Id("b")))
}

func TestBPR_MovieLens(t *testing.T) {
	trainSet, testSet, err := dataset.LoadDataFromBuiltIn("ml-1m")
	assert.NoError(t, err)
	m := NewBPR(model.Params{
		model.NFactors:   8,
		model.Reg:        0.01,
		model.Lr:         0.05,
		model.NEpochs:    30,
		model.InitMean:   0,
		model.InitStdDev: 0.001,
	})
	fitConfig := newFitConfig()
	score := m.Fit(t.Context(), trainSet, testSet, fitConfig)
	assert.InDelta(t, 0.36, score.NDCG, benchDelta)
	assert.Equal(t, trainSet.GetUserDict(), m.GetUserIndex())
	assert.Equal(t, testSet.GetItemDict(), m.GetItemIndex())

	// test predict
	assert.Equal(t, m.Predict("1", "1"), m.internalPredict(1, 1))
	assert.Equal(t, m.internalPredict(1, 1), floats.Dot(m.GetUserFactor(1), m.GetItemFactor(1)))
	assert.True(t, m.IsUserPredictable(1))
	assert.True(t, m.IsItemPredictable(1))
	assert.False(t, m.IsUserPredictable(math.MaxInt32))
	assert.False(t, m.IsItemPredictable(math.MaxInt32))

	// test encode/decode model and increment training
	buf := bytes.NewBuffer(nil)
	err = MarshalModel(buf, m)
	assert.NoError(t, err)
	tmp, err := UnmarshalModel(buf)
	assert.NoError(t, err)
	assert.Equal(t, m.Params, tmp.GetParams())
	assert.Equal(t, m.Predict("1", "1"), tmp.Predict("1", "1"))
	assert.True(t, tmp.IsUserPredictable(1))
	assert.True(t, tmp.IsItemPredictable(1))
	assert.False(t, tmp.IsUserPredictable(math.MaxInt32))
	assert.False(t, tmp.IsItemPredictable(math.MaxInt32))

	// test clear
	m.Clear()
	assert.True(t, m.Invalid())
}

func TestCCD_MovieLens(t *testing.T) {
	trainSet, testSet, err := dataset.LoadDataFromBuiltIn("ml-1m")
	assert.NoError(t, err)
	m := NewALS(model.Params{
		model.NFactors: 8,
		model.Reg:      0.015,
		model.NEpochs:  30,
		model.Alpha:    0.05,
	})
	fitConfig := newFitConfig()
	score := m.Fit(t.Context(), trainSet, testSet, fitConfig)
	assert.InDelta(t, 0.36, score.NDCG, benchDelta)

	// test predict
	assert.Equal(t, m.Predict("1", "1"), m.internalPredict(1, 1))
	assert.Equal(t, m.internalPredict(1, 1), floats.Dot(m.GetUserFactor(1), m.GetItemFactor(1)))

	// test encode/decode model and increment training
	buf := bytes.NewBuffer(nil)
	err = MarshalModel(buf, m)
	assert.NoError(t, err)
	tmp, err := UnmarshalModel(buf)
	assert.NoError(t, err)
	assert.Equal(t, m.Params, tmp.GetParams())
	assert.Equal(t, m.Predict("1", "1"), tmp.Predict("1", "1"))

	// test clear
	m.Clear()
	assert.True(t, m.Invalid())
}
