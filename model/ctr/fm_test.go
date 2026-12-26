//go:build !cgo || !xla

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

package ctr

import (
	"testing"

	"github.com/gorse-io/gorse/model"
	"github.com/stretchr/testify/assert"
)

func TestAFMInitialization(t *testing.T) {
	fm := NewAFM(model.Params{model.InitMean: 2.5, model.InitStdDev: 0})
	fm.Init(newSynthesisDataset())
	for _, weights := range [][]float32{fm.W.Parameters()[0].Data(), fm.V.Parameters()[0].Data()} {
		assert.NotEmpty(t, weights)
		for _, weight := range weights {
			assert.Equal(t, float32(2.5), weight)
		}
	}
}
