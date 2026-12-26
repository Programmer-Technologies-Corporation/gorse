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
	"context"
	"fmt"
	"io"
	"sync"
	"time"

	"github.com/chewxy/math32"
	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/monitor"
	"github.com/gorse-io/gorse/common/nn"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/model"
	"github.com/pkg/errors"
	"github.com/samber/lo"
	"go.uber.org/zap"
)

type AFM struct {
	BaseFactorizationMachines
	mu sync.RWMutex
	// parameters
	B *nn.Tensor
	W nn.Layer
	V nn.Layer
	A []nn.Layer
	E []nn.Layer
	// hyper parameters
	batchSize  int
	nFactors   int
	nEpochs    int
	lr         float32
	reg        float32
	initMean   float32
	initStdDev float32
	optimizer  string
	autoScale  bool
	// dataset stats
	numFeatures    int
	numDimension   int
	embeddingDim   []int
	embeddingIndex *dataset.Index
	// numerical feature scalers: feature_index -> AutoScaler
	Scalers map[int32]*AutoScaler
}

func (fm *AFM) Forward(indices, values *nn.Tensor, embeddings []*nn.Tensor, jobs int) *nn.Tensor {
	batchSize := indices.Shape()[0]
	numDimension := indices.Shape()[1]
	v := fm.V.Forward(indices)
	x := nn.Reshape(values, batchSize, numDimension, 1)
	vx := nn.BMM(v, x, true, false, jobs)
	sumSquare := nn.Square(vx)
	e2 := nn.Square(v)
	x2 := nn.Square(x)
	squareSum := nn.BMM(e2, x2, true, false, jobs)
	sum := nn.Sub(sumSquare, squareSum)
	sum = nn.Sum(sum, 1)
	sum = nn.Mul(sum, nn.NewScalar(0.5))
	w := fm.W.Forward(indices)
	linear := nn.BMM(w, x, true, false, jobs)
	fmOutput := nn.Add(nn.Reshape(linear, batchSize), nn.Reshape(sum, batchSize), fm.B)
	// Encode the embedding
	for i, embedding := range embeddings {
		encodedNorm := fm.E[i].Forward(fm.A[i].Forward(embedding))
		encodedNorm = nn.Reshape(encodedNorm, batchSize, fm.nFactors, 1)
		fmOutput = nn.Add(fmOutput, nn.Reshape(nn.BMM(vx, encodedNorm, true, false, jobs), batchSize))
	}
	return nn.Flatten(fmOutput)
}

func (fm *AFM) Parameters() []*nn.Tensor {
	var params []*nn.Tensor
	params = append(params, fm.B)
	params = append(params, fm.V.Parameters()...)
	params = append(params, fm.W.Parameters()...)
	for i := range fm.embeddingDim {
		params = append(params, fm.A[i].Parameters()...)
		params = append(params, fm.E[i].Parameters()...)
	}
	return params
}

func (fm *AFM) BatchInternalPredict(x []lo.Tuple2[[]int32, []float32], e [][][]uint16, jobs int) []float32 {
	fm.mu.RLock()
	defer fm.mu.RUnlock()
	predictions := make([]float32, 0, len(x))
	for i := 0; i < len(x); i += fm.batchSize {
		j := min(i+fm.batchSize, len(x))
		batchX := x[i:j]
		if fm.autoScale {
			batchX = fm.applyScalers(batchX)
		}
		var batchE [][][]uint16
		if len(fm.embeddingDim) > 0 {
			batchE = e[i:j]
		}
		indices, values, embeddings, _ := fm.convertToTensors(batchX, batchE, nil)
		output := fm.Forward(indices, values, embeddings, jobs)
		predictions = append(predictions, output.Data()...)
	}
	return predictions[:len(x)]
}

func (fm *AFM) initBackend() {
	fm.B = nn.Zeros()
	fm.W = &nn.EmbeddingLayer{W: nn.Normal(fm.initMean, fm.initStdDev, fm.numFeatures, 1)}
	fm.V = &nn.EmbeddingLayer{W: nn.Normal(fm.initMean, fm.initStdDev, fm.numFeatures, fm.nFactors)}
	fm.A = make([]nn.Layer, len(fm.embeddingDim))
	fm.E = make([]nn.Layer, len(fm.embeddingDim))
	for i, dim := range fm.embeddingDim {
		fm.A[i] = nn.NewAttention(dim, fm.nFactors)
		fm.E[i] = nn.NewLinear(dim, fm.nFactors)
	}
}

func (fm *AFM) Fit(ctx context.Context, trainSet, testSet dataset.CTRSplit, config *FitConfig) Score {
	log.Logger().Info("fit AFM",
		zap.Int("train_set_size", trainSet.Count()),
		zap.Int("test_set_size", testSet.Count()),
		zap.Any("params", fm.GetParams()),
		zap.Any("config", config))
	fm.Init(trainSet)
	fm.W.SetJobs(config.Jobs)
	fm.V.SetJobs(config.Jobs)
	for i := range fm.embeddingDim {
		fm.A[i].SetJobs(config.Jobs)
		fm.E[i].SetJobs(config.Jobs)
	}

	evalStart := time.Now()
	score := EvaluateClassification(fm, testSet, config.Jobs)
	scores := []lo.Tuple2[int, float32]{{A: 0, B: score.AUC}}
	evalTime := time.Since(evalStart)
	fields := append([]zap.Field{zap.String("eval_time", evalTime.String())}, score.ZapFields()...)
	log.Logger().Info(fmt.Sprintf("fit AFM %v/%v", 0, fm.nEpochs), fields...)

	var optimizer nn.Optimizer
	switch fm.optimizer {
	case model.SGD:
		optimizer = nn.NewSGD(fm.Parameters(), fm.lr)
	case model.Adam:
		optimizer = nn.NewAdam(fm.Parameters(), fm.lr)
	default:
		panic("unknown optimizer")
	}
	optimizer.SetWeightDecay(fm.reg)
	optimizer.SetJobs(config.Jobs)
	_, span := monitor.Start(ctx, "FM.Fit", fm.nEpochs)
	defer span.End()
	for epoch := 1; epoch <= fm.nEpochs; epoch++ {
		fitStart := time.Now()
		cost := float32(0)
		for i := 0; i < trainSet.Count(); i += fm.batchSize {
			if ctx.Err() != nil {
				log.Logger().Info("fit AFM canceled", zap.Error(ctx.Err()))
				return Score{}
			}
			j := min(i+fm.batchSize, trainSet.Count())
			// Materialize only this batch; repeated item embeddings must not be
			// expanded into FP32 tensors for the entire training set.
			x := make([]lo.Tuple2[[]int32, []float32], j-i)
			e := make([][][]uint16, j-i)
			y := make([]float32, j-i)
			for k := i; k < j; k++ {
				x[k-i].A, x[k-i].B, e[k-i], y[k-i] = trainSet.Get(k)
			}
			if len(fm.Scalers) > 0 {
				x = fm.applyScalers(x)
			}
			batchIndices, batchValues, batchEmbedding, batchTarget := fm.convertToTensors(x, e, y)
			batchOutput := fm.Forward(batchIndices, batchValues, batchEmbedding, config.Jobs)
			batchLoss := nn.BCEWithLogits(batchTarget, batchOutput, nil)
			cost += batchLoss.Data()[0]
			optimizer.ZeroGrad()
			batchLoss.Backward()
			optimizer.Step()
		}

		fitTime := time.Since(fitStart)
		// Cross validation
		if epoch%config.Verbose == 0 || epoch == fm.nEpochs {
			evalStart = time.Now()
			score = EvaluateClassification(fm, testSet, config.Jobs)
			scores = append(scores, lo.Tuple2[int, float32]{A: epoch, B: score.AUC})
			evalTime = time.Since(evalStart)
			fields = append([]zap.Field{
				zap.String("fit_time", fitTime.String()),
				zap.String("eval_time", evalTime.String()),
				zap.Float32("loss", cost),
			}, score.ZapFields()...)
			log.Logger().Info(fmt.Sprintf("fit AFM %v/%v", epoch, fm.nEpochs), fields...)
			// check NaN
			if math32.IsNaN(cost) || math32.IsNaN(score.GetValue()) {
				log.Logger().Warn("model diverged", zap.Float32("lr", fm.lr))
				break
			}
			// early stopping if no improvement in last `patience` epochs
			if config.Patience > 0 && epoch > config.Patience {
				epochScore := lo.MaxBy(scores, func(a, b lo.Tuple2[int, float32]) bool { return a.B > b.B })
				if epochScore.A <= epoch-config.Patience {
					log.Logger().Info("early stopping",
						zap.Int("best_epoch", epochScore.A),
						zap.Float32("best_auc", epochScore.B),
						zap.Int("patience", config.Patience))
					break
				}
			}
		}
		span.Add(1)
	}
	return score
}

func (fm *AFM) marshalWeights(w io.Writer) error {
	// write parameters
	if err := nn.Save(fm.Parameters(), w); err != nil {
		return errors.WithStack(err)
	}
	return nil
}

func (fm *AFM) unmarshalWeights(r io.Reader) error {
	// read parameters
	fm.B = nn.Zeros()
	fm.W = nn.NewEmbedding(fm.numFeatures, 1)
	fm.V = nn.NewEmbedding(fm.numFeatures, fm.nFactors)
	fm.A = make([]nn.Layer, len(fm.embeddingDim))
	fm.E = make([]nn.Layer, len(fm.embeddingDim))
	for i, dim := range fm.embeddingDim {
		fm.A[i] = nn.NewAttention(dim, fm.nFactors)
		fm.E[i] = nn.NewLinear(dim, fm.nFactors)
	}
	if err := nn.Load(fm.Parameters(), r); err != nil {
		return errors.WithStack(err)
	}
	return nil
}

func (fm *AFM) convertToTensors(x []lo.Tuple2[[]int32, []float32], e [][][]uint16, y []float32) (
	indicesTensor, valuesTensor *nn.Tensor,
	embeddingTensor []*nn.Tensor,
	targetTensor *nn.Tensor,
) {
	if y != nil && len(x) != len(y) {
		panic("length of x and y must be equal")
	}

	numDimension := fm.numDimension
	for i := range x {
		numDimension = max(numDimension, len(x[i].A))
	}
	alignedIndices := make([]float32, len(x)*numDimension)
	alignedValues := make([]float32, len(x)*numDimension)
	alignedEmbeddings := make([][]float32, len(fm.embeddingDim))
	for i := range fm.embeddingDim {
		alignedEmbeddings[i] = make([]float32, 0, len(x)*fm.embeddingDim[i])
	}
	alignedTarget := make([]float32, len(x))
	for i := range x {
		if len(x[i].A) != len(x[i].B) {
			panic("length of indices and values must be equal")
		}
		for j := range x[i].A {
			alignedIndices[i*numDimension+j] = float32(x[i].A[j])
			alignedValues[i*numDimension+j] = x[i].B[j]
		}
		for j := range fm.embeddingDim {
			if len(e[i]) > j && len(e[i][j]) == fm.embeddingDim[j] {
				alignedEmbeddings[j] = append(alignedEmbeddings[j], floats.ToFloat32(e[i][j])...)
			} else {
				alignedEmbeddings[j] = append(alignedEmbeddings[j], make([]float32, fm.embeddingDim[j])...)
			}
		}
		if y != nil {
			alignedTarget[i] = y[i]
		}
	}

	indicesTensor = nn.NewTensor(alignedIndices, len(x), numDimension)
	valuesTensor = nn.NewTensor(alignedValues, len(x), numDimension)
	embeddingTensor = make([]*nn.Tensor, len(fm.embeddingDim))
	for i := range fm.embeddingDim {
		embeddingTensor[i] = nn.NewTensor(alignedEmbeddings[i], len(x), fm.embeddingDim[i])
	}
	if y != nil {
		targetTensor = nn.NewTensor(alignedTarget, len(x))
	}
	return
}
