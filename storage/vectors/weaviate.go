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
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/go-openapi/strfmt"
	"github.com/google/uuid"
	"github.com/gorse-io/gorse/storage"
	"github.com/pkg/errors"
	"github.com/weaviate/weaviate-go-client/v4/weaviate"
	"github.com/weaviate/weaviate-go-client/v4/weaviate/auth"
	"github.com/weaviate/weaviate-go-client/v4/weaviate/fault"
	"github.com/weaviate/weaviate-go-client/v4/weaviate/filters"
	"github.com/weaviate/weaviate-go-client/v4/weaviate/graphql"
	"github.com/weaviate/weaviate/entities/models"
)

const (
	weaviatePayloadCategoriesKey = "categories"
	weaviatePayloadHiddenKey     = "hidden"
	weaviatePayloadTimestampKey  = "timestamp"
	weaviateDimensionPrefix      = "gorse.dimensions="
)

func init() {
	Register([]string{storage.WeaviatePrefix, storage.WeaviatesPrefix}, func(path, tablePrefix string, opts ...storage.Option) (Database, error) {
		database := new(Weaviate)
		cfg, err := weaviateConfig(path)
		if err != nil {
			return nil, err
		}
		database.client, err = weaviate.NewClient(*cfg)
		if err != nil {
			return nil, errors.WithStack(err)
		}
		return database, nil
	})
}

func weaviateConfig(path string) (*weaviate.Config, error) {
	u, query, err := parseRemoteURL(path)
	if err != nil {
		return nil, err
	}
	scheme := "http"
	if strings.HasPrefix(path, storage.WeaviatesPrefix) {
		scheme = "https"
	}
	config := &weaviate.Config{Host: u.Host, Scheme: scheme}
	if apiKey := query.Get("apiKey"); apiKey != "" {
		config.AuthConfig = auth.ApiKey{Value: apiKey}
	}
	for key, target := range map[string]*time.Duration{
		"timeout":        &config.Timeout,
		"startupTimeout": &config.StartupTimeout,
	} {
		if query.Has(key) {
			value, err := time.ParseDuration(query.Get(key))
			if err != nil {
				return nil, errors.Wrap(err, key)
			}
			*target = value
		}
	}
	return config, nil
}

type Weaviate struct {
	client    *weaviate.Client
	distances collectionDistances
}

func (db *Weaviate) Init() error {
	return nil
}

func (db *Weaviate) Optimize(_ context.Context, _ string) error {
	return nil
}

func (db *Weaviate) Close() error {
	return nil
}

func (db *Weaviate) ListCollections(ctx context.Context) ([]string, error) {
	s, err := db.client.Schema().Getter().Do(ctx)
	if err != nil {
		return nil, errors.WithStack(err)
	}
	var names []string
	for _, class := range s.Classes {
		names = append(names, uncapitalize(class.Class))
	}
	return names, nil
}

func (db *Weaviate) DescribeCollection(ctx context.Context, name string) (*CollectionInfo, error) {
	class, err := db.client.Schema().ClassGetter().WithClassName(capitalize(name)).Do(ctx)
	if err != nil {
		var clientErr *fault.WeaviateClientError
		if errors.As(err, &clientErr) && clientErr.StatusCode == http.StatusNotFound {
			return nil, fmt.Errorf("collection %s: %w", name, storage.ErrNotFound)
		}
		return nil, errors.WithStack(err)
	}
	return weaviateCollectionInfo(name, class)
}

func weaviateCollectionInfo(name string, class *models.Class) (*CollectionInfo, error) {
	if class == nil {
		return nil, errors.Errorf("missing Weaviate schema for collection %s", name)
	}
	vectorIndexConfig, ok := class.VectorIndexConfig.(map[string]any)
	if !ok {
		return nil, errors.Errorf("failed to parse vector index config for collection %s", name)
	}
	var distance Distance
	distanceValue, ok := vectorIndexConfig["distance"].(string)
	if !ok {
		return nil, errors.Errorf("invalid Weaviate distance for collection %s", name)
	}
	switch distanceValue {
	case "", "cosine":
		distance = Cosine
	case "l2-squared":
		distance = Euclidean
	case "dot":
		distance = Dot
	default:
		return nil, fmt.Errorf("distance method %s %w", distanceValue, storage.ErrNotSupported)
	}
	config, err := weaviateVectorConfig(vectorIndexConfig)
	if err != nil {
		return nil, errors.WithStack(err)
	}
	// Weaviate infers dimensions from the first write and omits them from
	// schema reads. Preserve the declared size so other processes can safely
	// validate incremental writes and reuse the collection on the next scan.
	var dimensions int
	if value, ok := strings.CutPrefix(class.Description, weaviateDimensionPrefix); ok {
		dimensions, err = strconv.Atoi(value)
		if err != nil || dimensions < 0 {
			return nil, errors.Errorf("invalid dimension for Weaviate collection %s", name)
		}
	}
	return &CollectionInfo{
		Name:         name,
		Dimension:    dimensions,
		Distance:     distance,
		VectorConfig: config,
	}, nil
}

func (db *Weaviate) AddCollection(ctx context.Context, name string, dimensions int, distance Distance, config VectorConfig) error {
	var weaviateDistance string
	switch distance {
	case Cosine:
		weaviateDistance = "cosine"
	case Euclidean:
		weaviateDistance = "l2-squared"
	case Dot:
		weaviateDistance = "dot"
	default:
		return fmt.Errorf("distance method %w", storage.ErrNotSupported)
	}

	// Build VectorIndexConfig.
	vectorIndexConfig := map[string]any{
		"distance": weaviateDistance,
	}
	if err := weaviateApplyQuantization(vectorIndexConfig, config); err != nil {
		return errors.WithStack(err)
	}

	class := &models.Class{
		Class:       capitalize(name),
		Description: weaviateDimensionPrefix + strconv.Itoa(dimensions),
		Vectorizer:  "none",
		Properties: []*models.Property{
			{
				Name:     "originalId",
				DataType: []string{"string"},
			},
			{
				Name:     weaviatePayloadCategoriesKey,
				DataType: []string{"string[]"},
			},
			{
				Name:            weaviatePayloadHiddenKey,
				DataType:        []string{"boolean"},
				IndexFilterable: new(true),
			},
			{
				Name:              weaviatePayloadTimestampKey,
				DataType:          []string{"date"},
				IndexFilterable:   new(true),
				IndexRangeFilters: new(true),
			},
		},
		VectorIndexConfig: vectorIndexConfig,
	}
	err := db.client.Schema().ClassCreator().WithClass(class).Do(ctx)
	db.distances.Delete(class.Class)
	return errors.WithStack(err)
}

func weaviateApplyQuantization(vectorIndexConfig map[string]any, config VectorConfig) error {
	switch config.Type {
	case QuantizationNone:
		return nil
	case QuantizationSQ:
		vectorIndexConfig["sq"] = map[string]any{
			"enabled": true,
		}
		if config.Bits != 0 {
			return fmt.Errorf("quantization bits for SQ %w", storage.ErrNotSupported)
		}
		return nil
	case QuantizationPQ:
		vectorIndexConfig["pq"] = map[string]any{
			"enabled": true,
		}
		if config.Bits != 0 {
			return fmt.Errorf("quantization bits for PQ %w", storage.ErrNotSupported)
		}
		return nil
	case QuantizationRQ:
		rq := map[string]any{
			"enabled": true,
		}
		if config.Bits != 0 {
			rq["bits"] = config.Bits
		}
		vectorIndexConfig["rq"] = rq
		return nil
	default:
		return fmt.Errorf("quantization type %s for Weaviate %w", config.Type, storage.ErrNotSupported)
	}
}

func weaviateVectorConfig(vectorIndexConfig map[string]any) (VectorConfig, error) {
	for _, kind := range []QuantizationType{QuantizationRQ, QuantizationPQ, QuantizationSQ} {
		raw, present := vectorIndexConfig[string(kind)]
		if !present {
			continue
		}
		settings, ok := raw.(map[string]any)
		if !ok {
			return VectorConfig{}, errors.Errorf("invalid Weaviate %s configuration", kind)
		}
		enabled, ok := settings["enabled"].(bool)
		if !ok {
			return VectorConfig{}, errors.Errorf("invalid Weaviate %s enabled flag", kind)
		}
		if !enabled {
			continue
		}
		config := VectorConfig{Type: kind}
		if kind == QuantizationRQ {
			bits, ok := settings["bits"].(float64)
			if !ok || int(bits) <= 0 || float64(int(bits)) != bits {
				return VectorConfig{}, errors.New("invalid Weaviate RQ bit count")
			}
			config.Bits = int(bits)
		}
		return config, nil
	}
	return VectorConfig{}, nil
}

func (db *Weaviate) DeleteCollection(ctx context.Context, name string) error {
	defer db.distances.Delete(capitalize(name))
	exists, err := db.client.Schema().ClassExistenceChecker().WithClassName(capitalize(name)).Do(ctx)
	if err != nil {
		return errors.WithStack(err)
	}
	if !exists {
		return fmt.Errorf("collection %s: %w", name, storage.ErrNotFound)
	}
	err = db.client.Schema().ClassDeleter().WithClassName(capitalize(name)).Do(ctx)
	return errors.WithStack(err)
}

func (db *Weaviate) CountVectors(ctx context.Context, collection string) (int64, error) {
	result, err := db.client.GraphQL().Aggregate().
		WithClassName(capitalize(collection)).
		WithFields(graphql.Field{
			Name:   "meta",
			Fields: []graphql.Field{{Name: "count"}},
		}).
		Do(ctx)
	if err != nil {
		return 0, errors.WithStack(err)
	}
	if len(result.Errors) > 0 {
		return 0, errors.New(result.Errors[0].Message)
	}
	aggregate, ok := result.Data["Aggregate"].(map[string]any)
	if !ok {
		return 0, errors.Errorf("failed to parse aggregate response for collection %s", collection)
	}
	groups, ok := aggregate[capitalize(collection)].([]any)
	if !ok || len(groups) == 0 {
		return 0, errors.Errorf("failed to parse aggregate response for collection %s", collection)
	}
	group, ok := groups[0].(map[string]any)
	if !ok {
		return 0, errors.Errorf("failed to parse aggregate response for collection %s", collection)
	}
	meta, ok := group["meta"].(map[string]any)
	if !ok {
		return 0, errors.Errorf("failed to parse aggregate response for collection %s", collection)
	}
	count, ok := meta["count"].(float64)
	if !ok {
		return 0, errors.Errorf("failed to parse aggregate response for collection %s", collection)
	}
	return int64(count), nil
}

func (db *Weaviate) AddVectors(ctx context.Context, collection string, vectors []Vector) error {
	if len(vectors) == 0 {
		return nil
	}
	objects := make([]*models.Object, 0, len(vectors))
	for _, vector := range vectors {
		objects = append(objects, &models.Object{
			Class: capitalize(collection),
			ID:    strfmt.UUID(uuid.NewMD5(uuid.NameSpaceURL, []byte(vector.Id)).String()),
			Properties: map[string]any{
				"originalId":                 vector.Id,
				weaviatePayloadCategoriesKey: vector.Categories,
				weaviatePayloadHiddenKey:     vector.IsHidden,
				weaviatePayloadTimestampKey:  vector.Timestamp,
			},
			Vector: models.C11yVector(vector.Float32Values()),
		})
	}
	_, err := db.client.Batch().ObjectsBatcher().WithObjects(objects...).Do(ctx)
	return errors.WithStack(err)
}

func (db *Weaviate) getObjects(ctx context.Context, collection string, builder *graphql.GetBuilder) ([]any, error) {
	// With no classes left Weaviate can reject the entire GraphQL request,
	// while a missing class in a nonempty database is a GraphQL error.
	name := capitalize(collection)
	result, err := builder.Do(ctx)
	if err != nil {
		if ctx.Err() == nil {
			db.distances.Delete(name)
		}
		return nil, errors.WithStack(err)
	}
	if len(result.Errors) > 0 {
		db.distances.Delete(name)
		return nil, errors.New(result.Errors[0].Message)
	}
	data, _ := result.Data["Get"].(map[string]any)
	items, ok := data[name].([]any)
	if !ok {
		db.distances.Delete(name)
		return nil, errors.Errorf("failed to parse vectors for collection %s", collection)
	}
	return items, nil
}

func (db *Weaviate) GetVectors(ctx context.Context, collection string, ids []string) ([]Vector, error) {
	if len(ids) == 0 {
		return []Vector{}, nil
	}
	objectIDs := make([]string, len(ids))
	for i, id := range ids {
		objectIDs[i] = uuid.NewMD5(uuid.NameSpaceURL, []byte(id)).String()
	}
	fields := []graphql.Field{
		{Name: "originalId"},
		{Name: weaviatePayloadCategoriesKey},
		{Name: weaviatePayloadHiddenKey},
		{Name: weaviatePayloadTimestampKey},
		{Name: "_additional", Fields: []graphql.Field{{Name: "vector"}}},
	}
	builder := db.client.GraphQL().Get().
		WithClassName(capitalize(collection)).
		WithFields(fields...).
		WithWhere(filters.Where().
			WithPath([]string{"id"}).
			WithOperator(filters.ContainsAny).
			WithValueString(objectIDs...)).
		WithLimit(len(ids))
	items, err := db.getObjects(ctx, collection, builder)
	if err != nil {
		return nil, err
	}
	vectors := make([]Vector, 0, len(items))
	for _, item := range items {
		properties, ok := item.(map[string]any)
		if !ok {
			return nil, errors.Errorf("failed to parse vector for collection %s", collection)
		}
		vector := Vector{
			Id:       properties["originalId"].(string),
			IsHidden: properties[weaviatePayloadHiddenKey].(bool),
		}
		if categories, ok := properties[weaviatePayloadCategoriesKey].([]any); ok {
			vector.Categories = make([]string, len(categories))
			for i, category := range categories {
				vector.Categories[i] = category.(string)
			}
		}
		if timestamp, ok := properties[weaviatePayloadTimestampKey].(string); ok {
			vector.Timestamp, err = time.Parse(time.RFC3339Nano, timestamp)
			if err != nil {
				return nil, errors.WithStack(err)
			}
		}
		additional, ok := properties["_additional"].(map[string]any)
		if !ok {
			return nil, errors.Errorf("failed to parse vector values for collection %s", collection)
		}
		values, ok := additional["vector"].([]any)
		if !ok {
			return nil, errors.Errorf("failed to parse vector values for collection %s", collection)
		}
		vector.Values = make([]float32, len(values))
		for i, value := range values {
			vector.Values[i] = float32(value.(float64))
		}
		vectors = append(vectors, vector)
	}
	return orderVectors(ids, vectors), nil
}

func (db *Weaviate) DeleteVectors(ctx context.Context, collection string, timestamp time.Time) error {
	_, err := db.client.Batch().ObjectsBatchDeleter().
		WithClassName(capitalize(collection)).
		WithWhere(filters.Where().
			WithPath([]string{weaviatePayloadTimestampKey}).
			WithOperator(filters.LessThan).
			WithValueDate(timestamp)).
		Do(ctx)
	return errors.WithStack(err)
}

func (db *Weaviate) QueryVectors(ctx context.Context, collection string, q Vector, categories []string, topK int) ([]ScoredVector, error) {
	if topK <= 0 {
		return []ScoredVector{}, nil
	}

	fields := []graphql.Field{
		{Name: "originalId"},
		{Name: weaviatePayloadCategoriesKey},
		{Name: weaviatePayloadHiddenKey},
		{Name: "_additional", Fields: []graphql.Field{{Name: "distance"}}},
	}
	metric, err := db.distances.get(ctx, db, capitalize(collection))
	if err != nil {
		return nil, err
	}

	explore := db.client.GraphQL().NearVectorArgBuilder().WithVector(q.Float32Values())
	builder := db.client.GraphQL().Get().
		WithClassName(capitalize(collection)).
		WithFields(fields...).
		WithNearVector(explore).
		WithLimit(topK)

	where := filters.Where().
		WithPath([]string{weaviatePayloadHiddenKey}).
		WithOperator(filters.Equal).
		WithValueBoolean(false)
	if len(categories) > 0 {
		categoriesWhere := filters.Where().
			WithPath([]string{weaviatePayloadCategoriesKey}).
			WithOperator(filters.ContainsAll).
			WithValueString(categories...)
		where = filters.Where().
			WithOperator(filters.And).
			WithOperands([]*filters.WhereBuilder{where, categoriesWhere})
	}
	items, err := db.getObjects(ctx, collection, builder.WithWhere(where))
	if err != nil {
		return nil, err
	}
	results := make([]ScoredVector, 0, len(items))
	for _, item := range items {
		m := item.(map[string]any)
		id := m["originalId"].(string)
		var cats []string
		if m[weaviatePayloadCategoriesKey] != nil {
			for _, c := range m[weaviatePayloadCategoriesKey].([]any) {
				cats = append(cats, c.(string))
			}
		}
		additional := m["_additional"].(map[string]any)
		distance := additional["distance"].(float64)
		score := -distance // Weaviate reports squared L2 or negative dot product.
		if metric == Cosine {
			score = 1 - distance
		}
		results = append(results, ScoredVector{
			Vector: Vector{
				Id:         id,
				IsHidden:   m[weaviatePayloadHiddenKey].(bool),
				Categories: cats,
			},
			Score: float32(score),
		})
	}
	return results, nil
}

func capitalize(s string) string {
	if len(s) == 0 {
		return s
	}
	return strings.ToUpper(s[:1]) + s[1:]
}

func uncapitalize(s string) string {
	if len(s) == 0 {
		return s
	}
	return strings.ToLower(s[:1]) + s[1:]
}
