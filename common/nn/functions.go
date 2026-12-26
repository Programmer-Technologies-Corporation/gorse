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

package nn

import (
	"fmt"
	"slices"
)

func Neg(x *Tensor) *Tensor {
	return apply(&neg{}, x)
}

func requireShapeSuffix(shape, suffix []int) {
	offset := len(shape) - len(suffix)
	if offset < 0 || !slices.Equal(shape[offset:], suffix) {
		panic(fmt.Sprintf("shape %v must be a suffix of %v", suffix, shape))
	}
}

// Add sums tensors element-wise, broadcasting the shorter shape at each step.
func Add(x0 *Tensor, x ...*Tensor) *Tensor {
	output := x0
	for _, x1 := range x {
		if len(output.shape) < len(x1.shape) {
			output, x1 = x1, output
		}
		requireShapeSuffix(output.shape, x1.shape)
		output = apply(&add{}, output, x1)
	}
	return output
}

// Sub subtracts x1 element-wise. Its shape must be a suffix of x0's shape.
func Sub(x0, x1 *Tensor) *Tensor {
	requireShapeSuffix(x0.shape, x1.shape)
	return apply(&sub{}, x0, x1)
}

// Mul multiplies element-wise, broadcasting the shorter shape.
func Mul(x0, x1 *Tensor) *Tensor {
	if len(x0.shape) < len(x1.shape) {
		x0, x1 = x1, x0
	}
	requireShapeSuffix(x0.shape, x1.shape)
	return apply(&mul{}, x0, x1)
}

// Div divides by x1 element-wise. Its shape must be a suffix of x0's shape.
func Div(x0, x1 *Tensor) *Tensor {
	requireShapeSuffix(x0.shape, x1.shape)
	return apply(&div{}, x0, x1)
}

// Square returns the element-wise square of a tensor.
func Square(x *Tensor) *Tensor {
	return apply(&square{}, x)
}

// Pow returns the element-wise power of a tensor. The shape of the second tensor must be a suffix sequence of the shape of the first tensor.
func Pow(x *Tensor, n *Tensor) *Tensor {
	requireShapeSuffix(x.shape, n.shape)
	return apply(&pow{}, x, n)
}

// Exp returns the element-wise exponential of a tensor.
func Exp(x *Tensor) *Tensor {
	return apply(&exp{}, x)
}

// Log returns the element-wise natural logarithm of a tensor.
func Log(x *Tensor) *Tensor {
	return apply(&log{}, x)
}

// Sin returns the element-wise sine of a tensor.
func Sin(x *Tensor) *Tensor {
	return apply(&sin{}, x)
}

func Cos(x *Tensor) *Tensor {
	return apply(&cos{}, x)
}

func Abs(x *Tensor) *Tensor {
	return apply(&abs{}, x)
}

// Sum returns the sum of all elements in a tensor.
func Sum(x *Tensor, along ...int) *Tensor {
	if len(along) > 1 {
		panic("only one along is allowed")
	} else if len(along) == 1 {
		return apply(&partialSum{along: int64(along[0])}, x)
	}
	return apply(&sum{}, x)
}

// Mean returns the mean of all elements in a tensor.
func Mean(x *Tensor) *Tensor {
	return apply(&mean{}, x)
}

func MatMul(x, y *Tensor, transpose1, transpose2 bool, jobs int) *Tensor {
	op := &matMul{
		transpose1: transpose1,
		transpose2: transpose2,
		jobs:       jobs,
	}
	return apply(op, x, y)
}

func BMM(x, y *Tensor, transpose1, transpose2 bool, jobs int) *Tensor {
	op := &batchMatMul{
		transpose1: transpose1,
		transpose2: transpose2,
		jobs:       jobs,
	}
	return apply(op, x, y)
}

func Broadcast(x *Tensor, shape ...int) *Tensor {
	return apply(&broadcast{shape: shape}, x)
}

func Flatten(x *Tensor) *Tensor {
	return apply(&flatten{}, x)
}

func Reshape(x *Tensor, shape ...int) *Tensor {
	size1 := 1
	for i := range x.shape {
		size1 *= x.shape[i]
	}
	size2 := 1
	for i := range shape {
		size2 *= shape[i]
	}
	if size1 != size2 {
		panic("the size of the tensor must be equal to the size of the new shape")
	}
	return apply(&reshape{shape: shape}, x)
}

func Embedding(w, x *Tensor) *Tensor {
	return apply(&embedding{}, w, x)
}

func Sigmoid(x *Tensor) *Tensor {
	return apply(&sigmoid{}, x)
}

func ReLu(x *Tensor) *Tensor {
	return apply(&relu{}, x)
}

func Softmax(x *Tensor, axis int) *Tensor {
	return apply(&softmax{axis: axis}, x)
}

func MeanSquareError(x, y *Tensor) *Tensor {
	return Mean(Square(Sub(x, y)))
}

func SoftmaxCrossEntropy(x, y *Tensor) *Tensor {
	if len(x.shape) != 2 {
		panic("the shape of the first tensor must be 2-D")
	}
	if len(y.shape) != 1 {
		panic("the shape of the second tensor must be 1-D")
	}
	if x.shape[0] != y.shape[0] {
		panic("the size of the first tensor must be equal to the size of the second tensor")
	}
	return apply(&softmaxCrossEntropy{}, x, y)
}

// BCEWithLogits calculates the binary cross-entropy loss between target and prediction
// with logits. This implementation is numerically stable.
// It is equivalent to the formula:
//
//	max(prediction, 0) - prediction*y + log(1 + exp(-|prediction|))
//
// where y = (target + 1) / 2, target is -1 or 1.
func BCEWithLogits(target, prediction, weights *Tensor) *Tensor {
	// To prevent overflow, we use the mathematically equivalent and more stable formula.
	// This avoids calculating exp(x) where x is a large positive number.

	// term1 = max(prediction, 0)
	term1 := ReLu(prediction)

	// y = (target + 1) / 2
	y := Div(Add(NewScalar(1), target), NewScalar(2))

	// term2 = prediction * y
	term2 := Mul(prediction, y)

	// term3 = log(1 + exp(-|prediction|))
	absPrediction := Abs(prediction)
	expTerm := Exp(Neg(absPrediction))
	logTerm := Log(Add(NewScalar(1), expTerm))

	// loss = max(prediction, 0) - prediction*y + log(1 + exp(-|prediction|))
	loss := Add(Sub(term1, term2), logTerm)

	if weights != nil {
		loss = Mul(loss, weights)
	}
	return Mean(loss)
}
