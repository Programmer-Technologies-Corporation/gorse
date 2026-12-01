package meta

import (
	"bytes"
	"encoding/gob"
	"testing"

	"github.com/gorse-io/gorse/model"
	"github.com/stretchr/testify/require"
)

func TestModelParamsMetadataToWorkerRoundTrip(t *testing.T) {
	original := Model[float64]{ID: 123, Type: "afm", Params: model.Params{
		model.NFactors: 32, model.NEpochs: 75, model.RandomState: int64(12345), model.Lr: 0.125,
	}, Score: 0.5}
	var restored Model[float64]
	require.NoError(t, restored.FromJSON(original.ToJSON()))
	require.Equal(t, 32, restored.Params.GetInt(model.NFactors, 16))
	require.Equal(t, 75, restored.Params.GetInt(model.NEpochs, 50))
	require.Equal(t, int64(12345), restored.Params.GetInt64(model.RandomState, -1))
	var transport bytes.Buffer
	require.NoError(t, gob.NewEncoder(&transport).Encode(restored.Params))
	var worker model.Params
	require.NoError(t, gob.NewDecoder(&transport).Decode(&worker))
	require.Equal(t, 32, worker.GetInt(model.NFactors, 16))
	require.Equal(t, float32(0.125), worker.GetFloat32(model.Lr, 0))
}
