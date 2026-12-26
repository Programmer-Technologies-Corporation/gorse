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
	"github.com/stretchr/testify/assert"
	"testing"
)

func TestTensor_Slice(t *testing.T) {
	x := Rand(nil, 3, 4, 5)
	y := x.Slice(1, 3)
	assert.Equal(t, []int{2, 4, 5}, y.Shape())
	for i := range 2 {
		for j := range 4 {
			for k := range 5 {
				assert.Equal(t, x.Get(i+1, j, k), y.Get(i, j, k))
			}
		}
	}
}

func TestTensor_SliceIndices(t *testing.T) {
	x := NewTensor([]float32{1, 2, 3, 4, 5, 6}, 3, 2)
	y := x.SliceIndices(2, 0)
	assert.Equal(t, []int{2, 2}, y.Shape())
	assert.Equal(t, []float32{5, 6, 1, 2}, y.Data())
}

func TestTensor_Max(t *testing.T) {
	x := NewTensor([]float32{3, 2, 5, 6, 0, 0}, 6)
	y := x.max(0, false)
	assert.Len(t, y.shape, 0)
	assert.Equal(t, []float32{6}, y.data)

	assert.Panics(t, func() { x.max(-1, false) })
	assert.Panics(t, func() { x.max(2, false) })

	x = NewTensor([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 3, 2, 2)
	y = x.max(1, false)
	assert.Equal(t, []int{3, 2}, y.shape)
	assert.Equal(t, []float32{3, 4, 7, 8, 11, 12}, y.data)
	y = x.max(1, true)
	assert.Equal(t, []int{3, 1, 2}, y.shape)
	assert.Equal(t, []float32{3, 4, 7, 8, 11, 12}, y.data)
}

func TestTensor_Sum(t *testing.T) {
	x := NewTensor([]float32{1, 2, 3, 4, 5, 6}, 6)
	y := x.sum(0, false)
	assert.Len(t, y.shape, 0)
	assert.Equal(t, []float32{21}, y.data)

	assert.Panics(t, func() { x.sum(-1, false) })
	assert.Panics(t, func() { x.sum(2, false) })

	x = NewTensor([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 3, 2, 2)
	y = x.sum(1, false)
	assert.Equal(t, []int{3, 2}, y.shape)
	assert.Equal(t, []float32{4, 6, 12, 14, 20, 22}, y.data)
	y = x.sum(1, true)
	assert.Equal(t, []int{3, 1, 2}, y.shape)
	assert.Equal(t, []float32{4, 6, 12, 14, 20, 22}, y.data)
}

func (t *Tensor) matMulLegacy(other *Tensor, transpose1, transpose2 bool) *Tensor {
	if !transpose1 && !transpose2 {
		if len(t.shape) != 2 || len(other.shape) != 2 {
			panic("matMul requires 2-D tensors")
		}
		if t.shape[1] != other.shape[0] {
			panic("matMul requires the shapes of tensors are compatible")
		}
		m, n, p := t.shape[0], t.shape[1], other.shape[1]
		result := make([]float32, m*p)
		for i := range m {
			for j := range p {
				for k := range n {
					result[i*p+j] += t.data[i*n+k] * other.data[k*p+j]
				}
			}
		}
		return &Tensor{
			data:  result,
			shape: []int{m, p},
		}
	} else if transpose1 && !transpose2 {
		if len(t.shape) != 2 || len(other.shape) != 2 {
			panic("matMul requires 2-D tensors")
		}
		if t.shape[0] != other.shape[0] {
			panic("matMul requires the shapes of tensors are compatible")
		}
		m, n, p := t.shape[1], t.shape[0], other.shape[1]
		result := make([]float32, m*p)
		for i := range m {
			for j := range p {
				for k := range n {
					result[i*p+j] += t.data[k*m+i] * other.data[k*p+j]
				}
			}
		}
		return &Tensor{
			data:  result,
			shape: []int{m, p},
		}
	} else if !transpose1 && transpose2 {
		if len(t.shape) != 2 || len(other.shape) != 2 {
			panic("matMul requires 2-D tensors")
		}
		if t.shape[1] != other.shape[1] {
			panic("matMul requires the shapes of tensors are compatible")
		}
		m, n, p := t.shape[0], t.shape[1], other.shape[0]
		result := make([]float32, m*p)
		for i := range m {
			for j := range p {
				for k := range n {
					result[i*p+j] += t.data[i*n+k] * other.data[j*n+k]
				}
			}
		}
		return &Tensor{
			data:  result,
			shape: []int{m, p},
		}
	} else {
		if len(t.shape) != 2 || len(other.shape) != 2 {
			panic("matMul requires 2-D tensors")
		}
		if t.shape[0] != other.shape[1] {
			panic("matMul requires the shapes of tensors are compatible")
		}
		m, n, p := t.shape[1], t.shape[0], other.shape[0]
		result := make([]float32, m*p)
		for i := range m {
			for j := range p {
				for k := range n {
					result[i*p+j] += t.data[k*m+i] * other.data[j*n+k]
				}
			}
		}
		return &Tensor{
			data:  result,
			shape: []int{m, p},
		}
	}
}

func (t *Tensor) batchMatMulLegacy(other *Tensor, transpose1, transpose2 bool) *Tensor {
	if !transpose1 && !transpose2 {
		if len(t.shape) != 3 || len(other.shape) != 3 {
			panic("BatchMatMul requires 3-D tensors")
		}
		if t.shape[0] != other.shape[0] || t.shape[2] != other.shape[1] {
			panic("BatchMatMul requires the shapes of tensors are compatible")
		}
		m, n, p := t.shape[0], t.shape[1], other.shape[2]
		result := make([]float32, m*n*p)
		for i := range m {
			for j := range n {
				for k := range p {
					for l := 0; l < t.shape[2]; l++ {
						result[i*n*p+j*p+k] += t.data[i*n*t.shape[2]+j*t.shape[2]+l] * other.data[i*other.shape[1]*other.shape[2]+l*other.shape[2]+k]
					}
				}
			}
		}
		return &Tensor{
			data:  result,
			shape: []int{m, n, p},
		}
	} else if transpose1 && !transpose2 {
		if len(t.shape) != 3 || len(other.shape) != 3 {
			panic("batchMatMul requires 3-D tensors")
		}
		if t.shape[0] != other.shape[0] || t.shape[1] != other.shape[1] {
			panic("batchMatMul requires the shapes of tensors are compatible")
		}
		m, n, p := t.shape[0], t.shape[2], other.shape[2]
		result := make([]float32, m*n*p)
		for i := range m {
			for j := range n {
				for k := range p {
					for l := 0; l < t.shape[1]; l++ {
						result[i*n*p+j*p+k] += t.data[i*t.shape[1]*t.shape[2]+l*t.shape[2]+j] * other.data[i*other.shape[1]*other.shape[2]+l*other.shape[2]+k]
					}
				}
			}
		}
		return &Tensor{
			data:  result,
			shape: []int{m, n, p},
		}
	} else if !transpose1 && transpose2 {
		if len(t.shape) != 3 || len(other.shape) != 3 {
			panic("batchMatMul requires 3-D tensors")
		}
		if t.shape[0] != other.shape[0] || t.shape[2] != other.shape[2] {
			panic("batchMatMul requires the shapes of tensors are compatible")
		}
		m, n, p := t.shape[0], t.shape[1], other.shape[1]
		result := make([]float32, m*n*p)
		for i := range m {
			for j := range n {
				for k := range p {
					for l := 0; l < t.shape[2]; l++ {
						result[i*n*p+j*p+k] += t.data[i*n*t.shape[2]+j*t.shape[2]+l] * other.data[i*other.shape[1]*other.shape[2]+k*other.shape[2]+l]
					}
				}
			}
		}
		return &Tensor{
			data:  result,
			shape: []int{m, n, p},
		}
	} else {
		if len(t.shape) != 3 || len(other.shape) != 3 {
			panic("batchMatMul requires 3-D tensors")
		}
		if t.shape[0] != other.shape[0] || t.shape[2] != other.shape[2] {
			panic("batchMatMul requires the shapes of tensors are compatible")
		}
		m, n, p := t.shape[1], t.shape[2], other.shape[2]
		result := make([]float32, m*n*p)
		for i := range m {
			for j := range n {
				for k := range p {
					for l := 0; l < t.shape[0]; l++ {
						result[i*n*p+j*p+k] += t.data[l*t.shape[1]*t.shape[2]+i*t.shape[2]+j] * other.data[l*other.shape[1]*other.shape[2]+j*other.shape[2]+k]
					}
				}
			}
		}
		return &Tensor{
			data:  result,
			shape: []int{m, n, p},
		}
	}
}

func BenchmarkMatMulLegacy64(b *testing.B) {
	x := Rand(nil, 64, 64)
	y := Rand(nil, 64, 64)
	for t1 := range 2 {
		for t2 := range 2 {
			b.Run(fmt.Sprintf("(%d,%d)", t1, t2), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					x.matMulLegacy(y, t1 == 1, t2 == 1)
				}
			})
		}
	}
}

func BenchmarkMatMul64(b *testing.B) {
	x := Rand(nil, 64, 64)
	y := Rand(nil, 64, 64)
	for t1 := range 2 {
		for t2 := range 2 {
			b.Run(fmt.Sprintf("(%d,%d)", t1, t2), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					x.matMul(y, t1 == 1, t2 == 1, 0)
				}
			})
		}
	}
}

func TestMatMulRanges(t *testing.T) {
	for _, ta := range []bool{false, true} {
		for _, tb := range []bool{false, true} {
			a, b := LinSpace(1, 15, 5, 3), LinSpace(1, 12, 3, 4)
			if ta {
				a = NewTensor(a.data, 3, 5)
			}
			if tb {
				b = NewTensor(b.data, 4, 3)
			}
			want := a.matMulLegacy(b, ta, tb)
			for _, jobs := range []int{-1, 2, 7} {
				got := a.matMul(b, ta, tb, jobs)
				assert.Equal(t, want.data, got.data, "transpose=%t,%t jobs=%d", ta, tb, jobs)
			}
		}
	}
}

func TestBatchMatMulRanges(t *testing.T) {
	// Use unequal dimensions so an incorrect leading dimension is visible.
	matrix := func(rows, cols int, transpose bool) *Tensor {
		if transpose {
			rows, cols = cols, rows
		}
		values := make([]float32, 5*rows*cols)
		for i := range values {
			values[i] = float32(i + 1)
		}
		return NewTensor(values, 5, rows, cols)
	}
	for _, ta := range []bool{false, true} {
		for _, tb := range []bool{false, true} {
			a, b := matrix(2, 3, ta), matrix(3, 4, tb)
			var want []float32
			for i := range 5 {
				x := NewTensor(a.data[i*6:(i+1)*6], a.shape[1:]...)
				y := NewTensor(b.data[i*12:(i+1)*12], b.shape[1:]...)
				want = append(want, x.matMul(y, ta, tb, 1).data...)
			}
			for _, jobs := range []int{0, 2, 8} {
				got := a.batchMatMul(b, ta, tb, jobs)
				assert.Equal(t, []int{5, 2, 4}, got.shape)
				assert.Equal(t, want, got.data, "transpose=(%t,%t) jobs=%d", ta, tb, jobs)
			}
		}
	}
}

func BenchmarkBatchMatMulLegacy64(b *testing.B) {
	x := Rand(nil, 64, 64, 64)
	y := Rand(nil, 64, 64, 64)
	for t1 := range 2 {
		for t2 := range 2 {
			b.Run(fmt.Sprintf("(%d,%d)", t1, t2), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					x.batchMatMulLegacy(y, t1 == 1, t2 == 1)
				}
			})
		}
	}
}

func BenchmarkBatchMatMul64(b *testing.B) {
	x := Rand(nil, 64, 64, 64)
	y := Rand(nil, 64, 64, 64)
	for t1 := range 2 {
		for t2 := range 2 {
			b.Run(fmt.Sprintf("(%d,%d)", t1, t2), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					x.batchMatMul(y, t1 == 1, t2 == 1, 0)
				}
			})
		}
	}
}
