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
	"fmt"
	"io"

	"github.com/c-bata/goptuna"
	"github.com/gorse-io/gorse/common/encoding"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/model"
	"github.com/pkg/errors"
	"github.com/samber/lo"
	"go.uber.org/zap"
)

const (
	headerAFM  = "AFM"
	headerAFM2 = "AFM2"
)

func NewAFM(params model.Params) *AFM {
	fm := new(AFM)
	fm.SetParams(params)
	return fm
}

func (fm *AFM) SuggestParams(trial goptuna.Trial) model.Params {
	return model.Params{
		model.NFactors:   16,
		model.Lr:         lo.Must(trial.SuggestLogFloat(string(model.Lr), 0.001, 0.1)),
		model.Reg:        lo.Must(trial.SuggestLogFloat(string(model.Reg), 0.001, 0.1)),
		model.InitMean:   0,
		model.InitStdDev: lo.Must(trial.SuggestLogFloat(string(model.InitStdDev), 0.001, 0.1)),
	}
}

func (fm *AFM) SetParams(params model.Params) {
	fm.BaseFactorizationMachines.SetParams(params)
	fm.batchSize = fm.Params.GetInt(model.BatchSize, 1024)
	fm.nFactors = fm.Params.GetInt(model.NFactors, 16)
	fm.nEpochs = fm.Params.GetInt(model.NEpochs, 50)
	fm.lr = fm.Params.GetFloat32(model.Lr, 0.001)
	fm.reg = fm.Params.GetFloat32(model.Reg, 0.0002)
	fm.initMean = fm.Params.GetFloat32(model.InitMean, 0)
	fm.initStdDev = fm.Params.GetFloat32(model.InitStdDev, 0.01)
	fm.optimizer = fm.Params.GetString(model.Optimizer, model.Adam)
	fm.autoScale = fm.Params.GetBool(model.AutoScale, true)
}

func (fm *AFM) Clear() {
	fm.Index = nil
	fm.Scalers = nil
}

func (fm *AFM) Invalid() bool {
	return fm == nil || fm.Index == nil
}

func (fm *AFM) Predict(_, _ string, _, _ []Label) float32 {
	panic("Predict is unsupported for deep learning models")
}

func (fm *AFM) InternalPredict(_ []int32, _ []float32) float32 {
	panic("InternalPredict is unsupported for deep learning models")
}

func (fm *AFM) BatchPredict(inputs []lo.Tuple4[string, string, []Label, []Label], embeddings [][]Embedding, jobs int) []float32 {
	x := make([]lo.Tuple2[[]int32, []float32], len(inputs))
	for i, input := range inputs {
		if userIndex := fm.Index.EncodeUser(input.A); userIndex != dataset.NotId {
			x[i].A = append(x[i].A, userIndex)
			x[i].B = append(x[i].B, 1)
		}
		if itemIndex := fm.Index.EncodeItem(input.B); itemIndex != dataset.NotId {
			x[i].A = append(x[i].A, itemIndex)
			x[i].B = append(x[i].B, 1)
		}
		for _, userFeature := range input.C {
			if userFeatureIndex := fm.Index.EncodeUserLabel(userFeature.Name); userFeatureIndex != dataset.NotId {
				x[i].A = append(x[i].A, userFeatureIndex)
				x[i].B = append(x[i].B, userFeature.Value)
			}
		}
		for _, itemFeature := range input.D {
			if itemFeatureIndex := fm.Index.EncodeItemLabel(itemFeature.Name); itemFeatureIndex != dataset.NotId {
				x[i].A = append(x[i].A, itemFeatureIndex)
				x[i].B = append(x[i].B, itemFeature.Value)
			}
		}
	}
	e := make([][][]uint16, len(inputs))
	for i := range inputs {
		e[i] = make([][]uint16, len(fm.embeddingDim))
		if fm.embeddingIndex == nil {
			continue
		}
		for _, embedding := range embeddings[i] {
			itemIndex := fm.embeddingIndex.ToNumber(embedding.Name)
			if itemIndex == dataset.NotId {
				SkippedEmbeddingsTotal.WithLabelValues("unknown_name").Inc()
				continue
			}
			index := int(itemIndex)
			if len(embedding.Value) != fm.embeddingDim[index] {
				SkippedEmbeddingsTotal.WithLabelValues("dimension_mismatch").Inc()
				continue
			}
			e[i][index] = embedding.Value
		}
	}
	return fm.BatchInternalPredict(x, e, jobs)
}

// applyScalers applies scalers to numerical features in the input.
func (fm *AFM) applyScalers(x []lo.Tuple2[[]int32, []float32]) []lo.Tuple2[[]int32, []float32] {
	result := make([]lo.Tuple2[[]int32, []float32], len(x))
	for i, sample := range x {
		result[i].A = sample.A
		result[i].B = make([]float32, len(sample.B))
		copy(result[i].B, sample.B)
		for j, idx := range sample.A {
			if scaler, ok := fm.Scalers[idx]; ok {
				result[i].B[j] = scaler.Transform(sample.B[j])
			}
		}
	}
	return result
}

// fitScalers collects numerical feature values and fits AutoScaler for each.
func (fm *AFM) fitScalers(trainSet dataset.CTRSplit) {
	fm.Scalers = make(map[int32]*AutoScaler)

	featureValues := make(map[int32][]float32)
	for i := 0; i < trainSet.Count(); i++ {
		indices, values, _, _ := trainSet.Get(i)
		for j, idx := range indices {
			featureValues[idx] = append(featureValues[idx], values[j])
		}
	}

	// Identify numerical features (values not all equal to 1) and fit scalers
	for idx, values := range featureValues {
		isNumerical := false
		for _, v := range values {
			if v != 1 {
				isNumerical = true
				break
			}
		}
		if isNumerical {
			scaler := NewAutoScaler()
			scaler.Fit(values)
			fm.Scalers[idx] = scaler
		}
	}

	if len(fm.Scalers) > 0 {
		log.Logger().Info("fitted scalers for numerical features",
			zap.Int("num_numerical_features", len(fm.Scalers)))
	}
}

func (fm *AFM) Init(trainSet dataset.CTRSplit) {
	fm.numFeatures = int(trainSet.GetIndex().Len())
	fm.numDimension = 0
	for i := 0; i < trainSet.Count(); i++ {
		_, x, _, _ := trainSet.Get(i)
		fm.numDimension = max(fm.numDimension, len(x))
	}
	fm.embeddingDim = trainSet.GetItemEmbeddingDim()
	fm.embeddingIndex = trainSet.GetItemEmbeddingIndex()

	fm.initBackend()
	if fm.autoScale {
		fm.fitScalers(trainSet)
	}
	fm.BaseFactorizationMachines.Init(trainSet)
}

// Marshal writes the shared feature metadata before the backend-specific weights.
func (fm *AFM) Marshal(w io.Writer) error {
	if err := encoding.WriteGob(w, fm.Params); err != nil {
		return errors.WithStack(err)
	}
	if err := dataset.MarshalUnifiedIndex(w, fm.Index); err != nil {
		return errors.WithStack(err)
	}
	if err := encoding.WriteGob(w, fm.numFeatures); err != nil {
		return errors.WithStack(err)
	}
	if err := encoding.WriteGob(w, fm.numDimension); err != nil {
		return errors.WithStack(err)
	}
	if err := encoding.WriteGob(w, fm.embeddingDim); err != nil {
		return errors.WithStack(err)
	}
	if len(fm.embeddingDim) > 0 {
		if err := dataset.MarshalIndex(w, fm.embeddingIndex); err != nil {
			return errors.WithStack(err)
		}
	}
	if fm.autoScale {
		if err := encoding.WriteGob(w, len(fm.Scalers)); err != nil {
			return errors.WithStack(err)
		}
		for idx, scaler := range fm.Scalers {
			if err := encoding.WriteGob(w, idx); err != nil {
				return errors.WithStack(err)
			}
			if err := scaler.Marshal(w); err != nil {
				return errors.WithStack(err)
			}
		}
	}
	return fm.marshalWeights(w)
}

func (fm *AFM) Unmarshal(r io.Reader) error {
	return fm.unmarshal(r, "")
}

func (fm *AFM) unmarshal(r io.Reader, header string) error {
	var params model.Params
	if err := encoding.ReadGob(r, &params); err != nil {
		return errors.WithStack(err)
	}
	fm.SetParams(params)
	if header != "" && (header == headerAFM2) != fm.autoScale {
		return fmt.Errorf("model header %s conflicts with AutoScale=%t", header, fm.autoScale)
	}
	var err error
	fm.Index, err = dataset.UnmarshalUnifiedIndex(r)
	if err != nil {
		return errors.WithStack(err)
	}
	if err = encoding.ReadGob(r, &fm.numFeatures); err != nil {
		return errors.WithStack(err)
	}
	if err = encoding.ReadGob(r, &fm.numDimension); err != nil {
		return errors.WithStack(err)
	}
	if err = encoding.ReadGob(r, &fm.embeddingDim); err != nil {
		return errors.WithStack(err)
	}
	if len(fm.embeddingDim) > 0 {
		fm.embeddingIndex, err = dataset.UnmarshalIndex(r)
		if err != nil {
			return errors.WithStack(err)
		}
	}
	if fm.autoScale {
		var numScalers int
		if err = encoding.ReadGob(r, &numScalers); err != nil {
			return errors.WithStack(err)
		}
		fm.Scalers = make(map[int32]*AutoScaler, numScalers)
		for i := 0; i < numScalers; i++ {
			var idx int32
			if err = encoding.ReadGob(r, &idx); err != nil {
				return errors.WithStack(err)
			}
			scaler := NewAutoScaler()
			if err = scaler.Unmarshal(r); err != nil {
				return errors.WithStack(err)
			}
			fm.Scalers[idx] = scaler
		}
	}
	return fm.unmarshalWeights(r)
}
