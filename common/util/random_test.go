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
package util

import (
	"testing"

	"github.com/chewxy/math32"
	mapset "github.com/deckarep/golang-set/v2"
	"github.com/samber/lo"
	"github.com/stretchr/testify/assert"
)

const randomEpsilon = 0.1

func TestRandomGenerator_MakeNormalMatrix(t *testing.T) {
	rng := NewRandomGenerator(0)
	vec := rng.NormalMatrix(1, 1000, 1, 2)[0]
	assert.Len(t, vec, 1000)
	assert.InDelta(t, 1, mean(vec), randomEpsilon)
	assert.InDelta(t, 2, stdDev(vec), randomEpsilon)
}

func TestRandomGenerator_MakeUniformMatrix(t *testing.T) {
	rng := NewRandomGenerator(0)
	vec := rng.UniformMatrix(1, 1000, 1, 2)[0]
	assert.Len(t, vec, 1000)
	assert.GreaterOrEqual(t, lo.Min(vec), float32(1))
	assert.LessOrEqual(t, lo.Max(vec), float32(2))
	assert.InDelta(t, 1.5, mean(vec), 0.04)
	assert.InDelta(t, 1/math32.Sqrt(12), stdDev(vec), 0.02)
}

func TestRandomGenerator_Sample(t *testing.T) {
	excludeSet := mapset.NewSet(0, 1, 2, 3, 4)
	rng := NewRandomGenerator(0)
	for i := 1; i <= 10; i++ {
		sampled := rng.Sample(0, 10, i, excludeSet)
		assert.Len(t, sampled, min(i, 5))
		assert.Equal(t, len(sampled), mapset.NewSet(sampled...).Cardinality())
		for _, v := range sampled {
			assert.True(t, v >= 5 && v < 10)
		}
	}
}

func TestRandomGenerator_SampleInt32(t *testing.T) {
	excludeSet := mapset.NewSet[int32](0, 1, 2, 3, 4)
	rng := NewRandomGenerator(0)
	for i := 1; i <= 10; i++ {
		sampled := rng.SampleInt32(0, 10, i, excludeSet)
		assert.Len(t, sampled, min(i, 5))
		assert.Equal(t, len(sampled), mapset.NewSet(sampled...).Cardinality())
		for _, v := range sampled {
			assert.True(t, v >= 5 && v < 10)
		}
	}
}

// mean of a slice of 32-bit floats.
func mean(x []float32) float32 {
	return lo.Sum(x) / float32(len(x))
}

// stdDev returns the sample standard deviation.
func stdDev(x []float32) float32 {
	_, variance := meanVariance(x)
	return math32.Sqrt(variance)
}

// meanVariance returns the sample mean and unbiased sample variance.
func meanVariance(x []float32) (m, variance float32) {
	// This uses the corrected two-pass algorithm (1.7), from "Algorithms for computing
	// the sample variance: Analysis and recommendations" by Chan, Tony F., Gene H. Golub,
	// and Randall J. LeVeque.

	m = mean(x)
	var (
		ss           float32
		compensation float32
	)
	for _, v := range x {
		d := v - m
		ss += d * d
		compensation += d
	}
	variance = (ss - compensation*compensation/float32(len(x))) / float32(len(x)-1)
	return
}
