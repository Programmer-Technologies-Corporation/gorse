//go:build !cgo || !xla

package ctr

import (
	"bytes"
	"fmt"
	"testing"

	"github.com/gorse-io/gorse/model"
	"github.com/gorse-io/gorse/storage/meta"
	"github.com/stretchr/testify/require"
)

func TestAFMMetadataFactorsModelRoundTrip(t *testing.T) {
	for _, n := range []int{8, 16, 32} {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			metadata := meta.Model[Score]{Params: model.Params{model.NFactors: n, model.NEpochs: 1, model.RandomState: 123}}
			var restored meta.Model[Score]
			require.NoError(t, restored.FromJSON(metadata.ToJSON()))
			m := NewAFM(restored.Params)
			require.Equal(t, n, m.nFactors)
			ds := newSynthesisDataset()
			m.Fit(t.Context(), ds, ds, NewFitConfig().SetJobs(1))
			before := EvaluateClassification(m, ds, 1)
			var buffer bytes.Buffer
			require.NoError(t, MarshalModel(&buffer, m))
			cloned, err := UnmarshalModel(&buffer)
			require.NoError(t, err)
			require.Equal(t, n, cloned.(*AFM).nFactors)
			require.Equal(t, before, EvaluateClassification(cloned, ds, 1))
		})
	}
}

func TestAFMLegacyFloatMetadataModelRemainsReadable(t *testing.T) {
	// Exact state created by the old getter: the persisted Params claim 32,
	// while the trained tensor dimensions use the fallback of 16.
	m := NewAFM(model.Params{model.NFactors: 16, model.NEpochs: 1})
	ds := newSynthesisDataset()
	m.Fit(t.Context(), ds, ds, NewFitConfig().SetJobs(1))
	m.Params[model.NFactors] = float64(32)
	before := EvaluateClassification(m, ds, 1)
	var buffer bytes.Buffer
	require.NoError(t, MarshalModel(&buffer, m))
	cloned, err := UnmarshalModel(&buffer)
	require.NoError(t, err)
	require.NotPanics(t, func() { require.Equal(t, before, EvaluateClassification(cloned, ds, 1)) })
}
