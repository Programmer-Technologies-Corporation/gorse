package data_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

func TestMySQLEmbeddingLabelAndCountPatchValidation(t *testing.T) {
	_, compatible, split, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	require.NoError(t, split.BatchInsertItems(t.Context(), []data.Item{liveItem("mixed", 1)}))
	before, e := split.GetItem(t.Context(), "mixed")
	require.NoError(t, e)
	vector := before.Labels.(map[string]any)["embedding"]
	for pass, target := range []*data.SQLDatabase{split, compatible} {
		calls := 0
		validate := func(item data.Item) error {
			calls++
			require.Equal(t, vector, item.Labels.(map[string]any)["embedding"])
			return nil
		}
		title := fmt.Sprint("patched-", pass)
		_, _, e = target.PatchItemLabelsAtomic(t.Context(), "mixed", map[string]any{"title": title, "viewCount": 17 + pass}, validate)
		require.NoError(t, e)
		require.Greater(t, calls, 0)
		got, e := split.GetItem(t.Context(), "mixed")
		require.NoError(t, e)
		require.Equal(t, title, got.Labels.(map[string]any)["title"])
		require.EqualValues(t, 17+pass, got.Labels.(map[string]any)["viewCount"])
		require.Equal(t, vector, got.Labels.(map[string]any)["embedding"])
		var n int
		require.NoError(t, client.QueryRow("SELECT COUNT(*) FROM "+prefix+"item_embeddings WHERE item_id='mixed'").Scan(&n))
		require.Equal(t, 1-pass, n)
		require.Zero(t, embeddingLogBytes(t, client, func() {
			_, _, err := target.PatchItemLabelsAtomic(t.Context(), "mixed", map[string]any{"title": "rejected", "viewCount": 99}, func(item data.Item) error {
				require.Equal(t, vector, item.Labels.(map[string]any)["embedding"])
				return errors.New("reject hydrated patch")
			})
			require.ErrorContains(t, err, "reject hydrated patch")
		}))
		after, e := split.GetItem(t.Context(), "mixed")
		require.NoError(t, e)
		require.Equal(t, got, after)
	}
}

func TestMySQLEmbeddingCachedReadsPreserveNativeFloatBits(t *testing.T) {
	baseline, _, _, _, _ := embeddingFixture(t, "READ-COMMITTED")
	_, compatible, split, client, prefix := embeddingFixture(t, "READ-COMMITTED")
	values := []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat64, math.MaxFloat64, math.Nextafter(1, 2), math.Nextafter(1, 0), 1e-307, -1e-307, 1e100, -1e100}
	rng := rand.New(rand.NewSource(728190))
	for len(values) < 4096 {
		v := math.Float64frombits(rng.Uint64())
		if !math.IsNaN(v) && !math.IsInf(v, 0) {
			values = append(values, v)
		}
	}
	rawDifferences := 0
	cacheDifferences := 0
	accepted := 0
	for start := 0; start < len(values); start += 64 {
		vector := values[start:min(start+64, len(values))]
		item := data.Item{ItemId: fmt.Sprint(start), Timestamp: time.Date(2026, 11, 4, 0, 0, 0, 0, time.UTC), Labels: map[string]any{"embedding": vector}}
		oldErr := baseline.BatchInsertItems(t.Context(), []data.Item{item})
		newErr := split.BatchInsertItems(t.Context(), []data.Item{item})
		require.Equal(t, oldErr == nil, newErr == nil, "native JSON acceptance must match at %d", start)
		if oldErr != nil {
			continue
		}
		accepted += len(vector)
		old, e := baseline.GetItem(t.Context(), item.ItemId)
		require.NoError(t, e)
		now, e := split.GetItem(t.Context(), item.ItemId)
		require.NoError(t, e)
		a, b := old.Labels.(map[string]any)["embedding"].([]any), now.Labels.(map[string]any)["embedding"].([]any)
		require.Len(t, b, len(a))
		for i := range a {
			if math.Float64bits(a[i].(float64)) != math.Float64bits(b[i].(float64)) {
				cacheDifferences++
			}
			require.Equal(t, math.Float64bits(a[i].(float64)), math.Float64bits(b[i].(float64)), "native float bits differ at %d", start+i)
			if math.Float64bits(vector[i]) != math.Float64bits(a[i].(float64)) {
				rawDifferences++
			}
		}
		// Repeated full replacements must retain the same logical values.
		require.NoError(t, split.BatchInsertItems(t.Context(), []data.Item{item}))
		again, e := split.GetItem(t.Context(), item.ItemId)
		require.NoError(t, e)
		x, _ := json.Marshal(now)
		y, _ := json.Marshal(again)
		require.Equal(t, string(x), string(y))
		comment := "metadata-only change"
		require.NoError(t, baseline.ModifyItem(t.Context(), item.ItemId, data.ItemPatch{Comment: &comment}))
		require.NoError(t, split.ModifyItem(t.Context(), item.ItemId, data.ItemPatch{Comment: &comment}))
		old, e = baseline.GetItem(t.Context(), item.ItemId)
		require.NoError(t, e)
		now, e = split.GetItem(t.Context(), item.ItemId)
		require.NoError(t, e)
		a, b = old.Labels.(map[string]any)["embedding"].([]any), now.Labels.(map[string]any)["embedding"].([]any)
		for i := range a {
			require.Equal(t, math.Float64bits(a[i].(float64)), math.Float64bits(b[i].(float64)), "metadata edit changed native float bits at %d", start+i)
		}

		for pass, target := range []*data.SQLDatabase{split, compatible, split} {
			// Split auxiliary, compatible hydration, and legacy inline paths must
			// preserve vectors when only unrelated labels change.
			patch := map[string]any{"title": fmt.Sprintf("title-%d-%d", start, pass)}
			_, _, e = target.PatchItemLabelsAtomic(t.Context(), item.ItemId, patch, func(data.Item) error { return nil })
			require.NoError(t, e)
			now, e = split.GetItem(t.Context(), item.ItemId)
			require.NoError(t, e)
			require.Equal(t, patch["title"], now.Labels.(map[string]any)["title"])
			var auxCount int
			require.NoError(t, client.QueryRow("SELECT COUNT(*) FROM "+prefix+"item_embeddings WHERE item_id=?", item.ItemId).Scan(&auxCount))
			if pass == 0 {
				require.Equal(t, 1, auxCount)
			} else {
				require.Zero(t, auxCount)
			}
			b = now.Labels.(map[string]any)["embedding"].([]any)
			for i := range a {
				require.Equal(t, math.Float64bits(a[i].(float64)), math.Float64bits(b[i].(float64)), "label patch changed native float bits at %d", start+i)
			}
			require.Zero(t, embeddingLogBytes(t, client, func() {
				_, _, e = target.PatchItemLabelsAtomic(t.Context(), item.ItemId, patch, func(data.Item) error { return nil })
				require.NoError(t, e)
			}), "identical unrelated-label patch must write no binlog bytes")
		}
		comment = "compatible metadata change"
		require.NoError(t, compatible.ModifyItem(t.Context(), item.ItemId, data.ItemPatch{Comment: &comment}))
		now, e = split.GetItem(t.Context(), item.ItemId)
		require.NoError(t, e)
		b = now.Labels.(map[string]any)["embedding"].([]any)
		for i := range a {
			require.Equal(t, math.Float64bits(a[i].(float64)), math.Float64bits(b[i].(float64)), "compatible metadata edit changed native float bits at %d", start+i)
		}
	}
	require.Greater(t, accepted, 3000)
	t.Logf("FLOAT_BITS accepted=%d raw_client_vs_mysql_differences=%d generated_cache_vs_native_differences=%d", accepted, rawDifferences, cacheDifferences)
}
