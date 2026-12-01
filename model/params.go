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
	"encoding/json"
	"fmt"
	"maps"
	"strconv"

	"github.com/gorse-io/gorse/common/log"
	"go.uber.org/zap"
)

/* ParamName */

// ParamName is the type of hyper-parameter names.
type ParamName string

// Predefined hyper-parameter names
const (
	Lr           ParamName = "Lr"          // learning rate
	Reg          ParamName = "Reg"         // regularization strength
	NEpochs      ParamName = "NEpochs"     // number of epochs
	NFactors     ParamName = "NFactors"    // number of factors
	RandomState  ParamName = "RandomState" // random state (seed)
	InitMean     ParamName = "InitMean"    // mean of gaussian initial parameter
	InitStdDev   ParamName = "InitStdDev"  // standard deviation of gaussian initial parameter
	Alpha        ParamName = "Alpha"       // weight for negative samples in ALS
	Similarity   ParamName = "Similarity"
	UseFeature   ParamName = "UseFeature"
	BatchSize    ParamName = "BatchSize"
	HiddenLayers ParamName = "HiddenLayers"
	Optimizer    ParamName = "Optimizer"
	AutoScale    ParamName = "AutoScale"

	SGD  = "sgd"
	Adam = "adam"
)

// Params stores hyper-parameters for an model. It is a map between strings
// (names) and anys (values). For example, hyper-parameters for SVD
// is given by:
//
//	 base.Params{
//			base.Lr:       0.007,
//			base.NEpochs:  100,
//			base.NFactors: 80,
//			base.Reg:      0.1,
//		}
type Params map[ParamName]any

// UnmarshalJSON restores the integer types of parameters consumed by the models.
// Gob decoding intentionally keeps its historical behavior: old model files can
// contain float64 parameters whose actual trained dimensions used the fallback.
// Changing their interpretation at load time would invalidate those tensors.
func (parameters *Params) UnmarshalJSON(data []byte) error {
	var raw map[ParamName]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	if raw == nil {
		*parameters = nil
		return nil
	}
	decoded := make(Params, len(raw))
	for name, encoded := range raw {
		var value any
		if err := json.Unmarshal(encoded, &value); err != nil {
			return err
		}
		if _, numeric := value.(float64); numeric {
			bits := 0
			switch name {
			case NFactors, NEpochs, BatchSize:
				bits = strconv.IntSize
			case RandomState:
				bits = 64
			}
			if bits != 0 {
				// Integer literals retain exact int64 precision. Fractions,
				// exponent notation and overflow retain the old getter fallback.
				if integer, err := strconv.ParseInt(string(encoded), 10, bits); err == nil {
					if name == RandomState {
						value = integer
					} else {
						value = int(integer)
					}
				}
			}
		}
		decoded[name] = value
	}
	if *parameters == nil {
		*parameters = make(Params, len(decoded))
	}
	maps.Copy(*parameters, decoded)
	return nil
}

// Copy hyper-parameters.
func (parameters Params) Copy() Params {
	newParams := make(Params)
	maps.Copy(newParams, parameters)
	return newParams
}

// GetBool gets a boolean parameter by name. Returns _default if not exists or type doesn't match.
func (parameters Params) GetBool(name ParamName, _default bool) bool {
	if val, exist := parameters[name]; exist {
		switch val := val.(type) {
		case bool:
			return val
		default:
			log.Logger().Error("type mismatch",
				zap.String("param_name", string(name)),
				zap.String("actual_type", fmt.Sprintf("%T", val)))
		}
	}
	return _default
}

// GetInt gets an integer parameter. Returns _default if absent or of another type.
func (parameters Params) GetInt(name ParamName, _default int) int {
	if val, exist := parameters[name]; exist {
		switch val := val.(type) {
		case int:
			return val
		}
		log.Logger().Error("type mismatch",
			zap.String("param_name", string(name)),
			zap.String("actual_type", fmt.Sprintf("%T", val)))
	}
	return _default
}

// GetInt64 gets an int64 parameter, converting int values as well.
// Returns _default if absent or of another type.
func (parameters Params) GetInt64(name ParamName, _default int64) int64 {
	if val, exist := parameters[name]; exist {
		switch val := val.(type) {
		case int64:
			return val
		case int:
			return int64(val)
		}
		log.Logger().Error("type mismatch",
			zap.String("param_name", string(name)),
			zap.String("actual_type", fmt.Sprintf("%T", val)))
	}
	return _default
}

func (parameters Params) GetFloat32(name ParamName, _default float32) float32 {
	if val, exist := parameters[name]; exist {
		switch val := val.(type) {
		case float32:
			return val
		case float64:
			return float32(val)
		case int:
			return float32(val)
		default:
			log.Logger().Error("type mismatch",
				zap.String("param_name", string(name)),
				zap.String("actual_type", fmt.Sprintf("%T", val)))
		}
	}
	return _default
}

// GetString gets a string parameter
func (parameters Params) GetString(name ParamName, _default string) string {
	if val, exist := parameters[name]; exist {
		return val.(string)
	}
	return _default
}

func (parameters Params) GetIntSlice(name ParamName, _default []int) []int {
	if val, exist := parameters[name]; exist {
		switch val := val.(type) {
		case []int:
			return val
		default:
			log.Logger().Error("type mismatch",
				zap.String("param_name", string(name)),
				zap.String("actual_type", fmt.Sprintf("%T", val)))
		}
	}
	return _default
}

func (parameters Params) Overwrite(params Params) Params {
	merged := make(Params)
	maps.Copy(merged, parameters)
	maps.Copy(merged, params)
	return merged
}

// ParamsGrid contains candidate for grid search.
type ParamsGrid map[ParamName][]any

func (grid ParamsGrid) Len() int {
	return len(grid)
}

func (grid ParamsGrid) NumCombinations() int {
	count := 1
	for _, values := range grid {
		count *= len(values)
	}
	return count
}

func (grid ParamsGrid) Fill(_default ParamsGrid) {
	for param, values := range _default {
		if _, exist := grid[param]; !exist {
			grid[param] = values
		}
	}
}
