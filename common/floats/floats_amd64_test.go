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
	"testing"

	"github.com/stretchr/testify/suite"
	"golang.org/x/sys/cpu"
)

var supportedFeatures, matrixFeatures []Feature

func init() {
	supportedFeatures = []Feature{0}
	if cpu.X86.HasAVX {
		supportedFeatures = append(supportedFeatures, AVX)
	}
	if cpu.X86.HasAVX && cpu.X86.HasFMA && cpu.X86.HasAVX512F {
		supportedFeatures = append(supportedFeatures, AVX512)
	}
	matrixFeatures = supportedFeatures
}

func TestAVX(t *testing.T) {
	suite.Run(t, &SIMDTestSuite{Feature: AVX | F16C})
}

func TestAVX512(t *testing.T) {
	suite.Run(t, &SIMDTestSuite{Feature: AVX512})
}
