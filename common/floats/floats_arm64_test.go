//go:build !noasm

// Copyright 2022 gorse Project Authors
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

package floats

import (
	"runtime"
	"runtime/trace"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/suite"
)

var supportedFeatures = []Feature{0}
var matrixFeatures = supportedFeatures

func init() {
	if runtime.GOOS == "darwin" {
		matrixFeatures = []Feature{0, AMX}
	}
}

func TestASIMD(t *testing.T) {
	suite.Run(t, &SIMDTestSuite{})
}

func TestAMX(t *testing.T) {
	if runtime.GOOS != "darwin" {
		t.Skip("AMX is only supported on macOS ARM64")
	}
	suite.Run(t, &SIMDTestSuite{Feature: AMX})
}

func TestFlightRecorder(t *testing.T) {
	fr := trace.NewFlightRecorder(trace.FlightRecorderConfig{})
	assert.NoError(t, fr.Start())
	defer fr.Stop()

	var feat Feature
	a := make([]float32, 64)
	b := make([]float32, 64)
	c := make([]float32, 64)
	dst := make([]float32, 64)
	u16 := make([]uint16, 64)
	for i := range a {
		a[i] = float32(i + 1)
		b[i] = float32(i + 2)
		c[i] = float32(i + 3)
	}

	feat.fromFloat32(a, u16)
	runtime.GC()
	feat.toFloat32(u16, dst)
	runtime.GC()
	feat.mulConstAddTo(a, 2, c, dst)
	runtime.GC()
	feat.mulConstAdd(a, 2, c)
	runtime.GC()
	feat.mulConstTo(a, 2, dst)
	runtime.GC()
	feat.mulConst(a, 2)
	runtime.GC()
	feat.addConst(a, 2)
	runtime.GC()
	feat.subTo(a, b, dst)
	runtime.GC()
	feat.sub(a, b)
	runtime.GC()
	feat.mulTo(a, b, dst)
	runtime.GC()
	feat.divTo(a, b, dst)
	runtime.GC()
	feat.sqrtTo(a, dst)
	runtime.GC()
	_ = feat.dot(a, b)
	runtime.GC()
	_ = feat.euclidean(a, b)
	runtime.GC()
	feat.mm(false, false, 8, 8, 8, a, 8, b, 8, dst, 8)
	runtime.GC()
}
