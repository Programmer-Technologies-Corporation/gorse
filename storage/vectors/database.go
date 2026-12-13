// Copyright 2026 gorse Project Authors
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

package vectors

import (
	"context"
	"encoding/binary"
	"net/url"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/parallel"
	"github.com/gorse-io/gorse/storage"
	"github.com/pkg/errors"
)

type Distance int

const (
	Cosine Distance = iota
	Euclidean
	Dot
)

// Remote search responses omit the metric. Bound the lifetime of a cached
// distance because another process may recreate the collection.
const collectionDistanceTTL = time.Minute

type cachedDistance struct {
	distance Distance
	expires  time.Time
}

type collectionDistances struct {
	parallel.Map[cachedDistance]
}

func (distances *collectionDistances) get(ctx context.Context, db Database, name string) (Distance, error) {
	cached, err := distances.LoadOrRefresh(ctx, name, func(v cachedDistance) bool {
		return time.Now().Before(v.expires)
	}, func(ctx context.Context) (cachedDistance, error) {
		info, err := db.DescribeCollection(ctx, name)
		if err != nil {
			return cachedDistance{}, err
		}
		return cachedDistance{distance: info.Distance, expires: time.Now().Add(collectionDistanceTTL)}, nil
	})
	return cached.distance, err
}

// QuantizationType represents a vector quantization type.
type QuantizationType string

const (
	QuantizationNone QuantizationType = ""   // No quantization (float32)
	QuantizationSQ   QuantizationType = "sq" // Scalar quantization
	QuantizationPQ   QuantizationType = "pq" // Product quantization
	QuantizationRQ   QuantizationType = "rq" // Rotational quantization/RaBitQ/TurboQuant

	CollaborativeFiltering = "collaborative_filtering"
	ItemToItemPrefix       = "item_to_item"
	UserToUserPrefix       = "user_to_user"
)

func CollaborativeFilteringCollection(id int64) string {
	return CollaborativeFiltering + "_" + strconv.FormatInt(id, 10)
}

func ItemToItemCollection(name string) string {
	return ItemToItemPrefix + "_" + name
}

func UserToUserCollection(name string) string {
	return UserToUserPrefix + "_" + name
}

func (q QuantizationType) String() string {
	switch q {
	case QuantizationNone:
		return ""
	case QuantizationSQ:
		return "sq"
	case QuantizationPQ:
		return "pq"
	case QuantizationRQ:
		return "rq"
	default:
		return "unknown"
	}
}

// VectorConfig configures vector storage.
type VectorConfig struct {
	// Type configures the vector quantization type.
	Type QuantizationType // "" | sq | pq | rq
	// Bits is the number of quantization bits. 0 uses the backend default.
	Bits int
}

// CollectionInfo describes a vector collection.
type CollectionInfo struct {
	Name      string
	Dimension int
	Distance  Distance
	VectorConfig
}

type Vector struct {
	Id         string
	Values     []float32
	HValues    []uint16 // IEEE 754 FP16 bits; takes precedence over Values when non-empty.
	Indices    []uint32
	IsHidden   bool      `json:"-"`
	Categories []string  `json:"-" gorm:"type:text;serializer:json"`
	Timestamp  time.Time `json:"-"`
}

// Float32Values returns dense vector values as FP32.
func (v Vector) Float32Values() []float32 {
	if len(v.HValues) > 0 {
		return floats.ToFloat32(v.HValues)
	}
	return v.Values
}

// Float16Values returns dense vector values as IEEE 754 FP16 bits.
func (v Vector) Float16Values() []uint16 {
	if len(v.HValues) > 0 {
		return v.HValues
	}
	return floats.FromFloat32(v.Values)
}

// IsSparse reports whether the vector contains sparse values.
func (v Vector) IsSparse() bool {
	return len(v.HValues) == 0 && len(v.Indices) > 0
}

// Len returns the number of vector dimensions.
func (v Vector) Len() int {
	if len(v.HValues) > 0 {
		return len(v.HValues)
	}
	return len(v.Values)
}

// Float16Bytes reinterprets IEEE 754 FP16 bits as bytes.
func Float16Bytes(values []uint16) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(values))), len(values)*2)
}

// Float16Values reinterprets bytes as IEEE 754 FP16 bits.
func Float16Values(values []byte) []uint16 {
	return unsafe.Slice((*uint16)(unsafe.Pointer(unsafe.SliceData(values))), len(values)/2)
}

// FiniteFloat16 reports whether every FP16 value is finite.
func FiniteFloat16(values []uint16) bool {
	// Check four exponents per word, ignoring signs and mantissas. Adding
	// one to a five-bit exponent sets its sign bit only for Inf/NaN. The
	// largest sum is 0x8000 per lane, so no carry can cross into the next.
	buf := Float16Bytes(values)
	for len(buf) >= 8 {
		exponents := binary.NativeEndian.Uint64(buf) & 0x7c007c007c007c00
		if (exponents+0x0400040004000400)&0x8000800080008000 != 0 {
			return false
		}
		buf = buf[8:]
	}
	for _, bits := range values[len(values)/4*4:] {
		if bits&0x7c00 == 0x7c00 {
			return false
		}
	}
	return true
}

// ScoredVector uses larger scores for nearer neighbors. Score is the inner
// product for Dot, cosine similarity for Cosine and negative squared distance
// for Euclidean. The embedding ranker converts the latter to 1 / (1 + d²).
type ScoredVector struct {
	Vector
	Score float32
}

type Database interface {
	Init() error
	Optimize(ctx context.Context, name string) error
	Close() error
	ListCollections(ctx context.Context) ([]string, error)
	DescribeCollection(ctx context.Context, name string) (*CollectionInfo, error)
	AddCollection(ctx context.Context, name string, dimensions int, distance Distance, config VectorConfig) error
	DeleteCollection(ctx context.Context, name string) error
	CountVectors(ctx context.Context, collection string) (int64, error)
	AddVectors(ctx context.Context, collection string, vectors []Vector) error
	GetVectors(ctx context.Context, collection string, ids []string) ([]Vector, error)
	DeleteVectors(ctx context.Context, collection string, timestamp time.Time) error
	QueryVectors(ctx context.Context, collection string, q Vector, categories []string, topK int) ([]ScoredVector, error)
}

// Purge deletes all collections from a vector database.
func Purge(ctx context.Context, database Database) error {
	collections, err := database.ListCollections(ctx)
	if err != nil {
		return errors.WithStack(err)
	}
	for _, collection := range collections {
		if err = database.DeleteCollection(ctx, collection); err != nil {
			return errors.WithStack(err)
		}
	}
	return nil
}

func orderVectors(ids []string, vectors []Vector) []Vector {
	byID := make(map[string]Vector, len(vectors))
	for _, vector := range vectors {
		byID[vector.Id] = vector
	}
	ordered := make([]Vector, 0, len(vectors))
	seen := make(map[string]struct{}, len(ids))
	for _, id := range ids {
		if _, exists := seen[id]; exists {
			continue
		}
		seen[id] = struct{}{}
		if vector, exists := byID[id]; exists {
			ordered = append(ordered, vector)
		}
	}
	return ordered
}

// Creator creates a database instance.
type Creator func(path, tablePrefix string, opts ...storage.Option) (Database, error)

var creators = make(map[string]Creator)

// Register a database creator.
func Register(prefixes []string, creator Creator) {
	for _, p := range prefixes {
		creators[p] = creator
	}
}

// Open a connection to a database.
func Open(path, tablePrefix string, opts ...storage.Option) (Database, error) {
	for prefix, creator := range creators {
		if strings.HasPrefix(path, prefix) {
			return creator(path, tablePrefix, opts...)
		}
	}
	return nil, errors.New("unknown vector database")
}

// Parsing errors from net/url can include the full connection string. Never
// include credentials from the authority or query in an error sent to logs.
func parseRemoteURL(path string) (*url.URL, url.Values, error) {
	u, err := url.Parse(path)
	if err != nil || u.Hostname() == "" {
		return nil, nil, errors.New("invalid vector store URL")
	}
	if port := u.Port(); port != "" {
		if value, err := strconv.ParseUint(port, 10, 16); err != nil || value == 0 {
			return nil, nil, errors.New("invalid vector store port")
		}
	}
	query, err := url.ParseQuery(u.RawQuery)
	if err != nil {
		return nil, nil, errors.New("invalid vector store query parameters")
	}
	return u, query, nil
}
