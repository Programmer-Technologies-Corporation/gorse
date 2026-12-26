//go:build cgo && xla

// Copyright 2025 gorse Project Authors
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

package ctr

import (
	"bytes"
	"testing"

	"github.com/gomlx/compute/gobackend"
	"github.com/gorse-io/gorse/model"
	"github.com/samber/lo"
	"github.com/stretchr/testify/require"
)

func TestAFMTrainingParameters(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	data := newSynthesisDataset()
	data.ItemEmbeddings = nil
	data.ItemEmbeddingDimension = nil
	data.ItemEmbeddingIndex = nil
	train := func(optimizer string, mean, reg float32) float32 {
		fm := NewAFM(model.Params{
			model.Optimizer: optimizer, model.InitMean: mean, model.InitStdDev: 0,
			model.Reg: reg, model.NEpochs: 1, model.BatchSize: 4, model.Lr: 0.01,
		})
		fm.backend = backend
		fm.Fit(t.Context(), data, data, NewFitConfig())
		input := []lo.Tuple4[string, string, []Label, []Label]{{A: "u0", B: "i0"}}
		predicted := fm.BatchPredict(input, nil, 1)
		var buf bytes.Buffer
		require.NoError(t, fm.Marshal(&buf))
		restored := &AFM{backend: backend}
		require.NoError(t, restored.Unmarshal(&buf))
		require.Empty(t, buf.Bytes())
		require.Equal(t, predicted, restored.BatchPredict(input, nil, 1))
		return predicted[0]
	}
	baseline := train(model.SGD, 0.5, 0)
	require.NotEqual(t, baseline, train(model.SGD, 0.25, 0))
	require.NotEqual(t, baseline, train(model.SGD, 0.5, 0.1))
	require.NotEqual(t, baseline, train(model.Adam, 0.5, 0))
}
