//go:build !cgo || !xla

package ctr

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/gorse-io/gorse/model"
	"github.com/gorse-io/gorse/storage/meta"
	"github.com/stretchr/testify/require"
)

func TestAFMCrossVersionFixture(t *testing.T) {
	dir := os.Getenv("NF_MODEL_FIXTURE_DIR")
	mode := os.Getenv("NF_MODEL_FIXTURE_MODE")
	if dir == "" || (mode != "write" && mode != "read") {
		t.Skip("requires an explicit local synthetic cross-version fixture directory and mode")
	}
	ds := newSynthesisDataset()
	for _, n := range []int{16, 32} {
		name := filepath.Join(dir, fmt.Sprintf("afm-%d", n))
		if mode == "write" {
			metadata := meta.Model[Score]{Params: model.Params{model.NFactors: n, model.NEpochs: 1, model.RandomState: 123}}
			var restored meta.Model[Score]
			require.NoError(t, restored.FromJSON(metadata.ToJSON()))
			m := NewAFM(restored.Params)
			m.Fit(t.Context(), ds, ds, NewFitConfig().SetJobs(1))
			f, err := os.Create(name + ".model")
			require.NoError(t, err)
			require.NoError(t, MarshalModel(f, m))
			require.NoError(t, f.Close())
			score := EvaluateClassification(m, ds, 1)
			b, err := json.Marshal(score)
			require.NoError(t, err)
			require.NoError(t, os.WriteFile(name+".json", b, 0600))
			t.Logf("wrote synthetic factors_requested=%d factors_effective=%d params_type=%T", n, m.nFactors, m.Params[model.NFactors])
		} else {
			b, err := os.ReadFile(name + ".json")
			require.NoError(t, err)
			var expected Score
			require.NoError(t, json.Unmarshal(b, &expected))
			f, err := os.Open(name + ".model")
			require.NoError(t, err)
			loaded, err := UnmarshalModel(f)
			require.NoError(t, err)
			require.NoError(t, f.Close())
			require.NotPanics(t, func() { require.Equal(t, expected, EvaluateClassification(loaded, ds, 1)) })
			t.Logf("read synthetic factors_requested=%d factors_effective=%d params_type=%T", n, loaded.(*AFM).nFactors, loaded.GetParams()[model.NFactors])
		}
	}
}
