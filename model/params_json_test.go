package model

import (
	"bytes"
	"encoding/gob"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestParamsIntegerJSONGobRoundTrip(t *testing.T) {
	for _, factors := range []int{16, 32, 128} {
		t.Run(strconv.Itoa(factors), func(t *testing.T) {
			original := Params{NFactors: factors, NEpochs: 75, BatchSize: 64, RandomState: int64(9223372036854775807), Lr: 0.125}
			encoded, err := json.Marshal(original)
			require.NoError(t, err)
			var restored Params
			require.NoError(t, json.Unmarshal(encoded, &restored))
			require.IsType(t, int(0), restored[NFactors])
			require.IsType(t, int64(0), restored[RandomState])
			var transport bytes.Buffer
			require.NoError(t, gob.NewEncoder(&transport).Encode(restored))
			var worker Params
			require.NoError(t, gob.NewDecoder(&transport).Decode(&worker))
			require.Equal(t, factors, worker.GetInt(NFactors, 16))
			require.Equal(t, 75, worker.GetInt(NEpochs, 50))
			require.Equal(t, 64, worker.GetInt(BatchSize, 1024))
			require.Equal(t, int64(math.MaxInt64), worker.GetInt64(RandomState, -1))
			require.Equal(t, float32(0.125), worker.GetFloat32(Lr, 0))
		})
	}
}
func TestParamsJSONIntegerSyntaxAndRange(t *testing.T) {
	for _, literal := range []string{`null`, `"32"`, `true`, `3.5`, `32.0`, `3.2e1`, `9223372036854775808`, `-9223372036854775809`} {
		var p Params
		require.NoError(t, json.Unmarshal([]byte(`{"NFactors":`+literal+`,"RandomState":`+literal+`}`), &p))
		require.Equal(t, -7, p.GetInt(NFactors, -7), literal)
		require.Equal(t, int64(-7), p.GetInt64(RandomState, -7), literal)
	}
	for _, seed := range []int64{math.MinInt64, -9007199254740993, 0, 9007199254740993, math.MaxInt64} {
		var p Params
		require.NoError(t, json.Unmarshal([]byte(fmt.Sprintf(`{"RandomState":%d}`, seed)), &p))
		require.Equal(t, seed, p.GetInt64(RandomState, -7))
	}
	maxInt := int(^uint(0) >> 1)
	minInt := -maxInt - 1
	for _, n := range []int{minInt, -32, 0, 32, maxInt} {
		var p Params
		require.NoError(t, json.Unmarshal([]byte(fmt.Sprintf(`{"NFactors":%d}`, n)), &p))
		require.Equal(t, n, p.GetInt(NFactors, -7))
	}
	if strconv.IntSize == 32 {
		var p Params
		require.NoError(t, json.Unmarshal([]byte(`{"NFactors":2147483648}`), &p))
		require.Equal(t, -7, p.GetInt(NFactors, -7))
	}
}
func TestParamsJSONMapSemantics(t *testing.T) {
	p := Params{NFactors: 16, NEpochs: 75}
	require.NoError(t, json.Unmarshal([]byte(` { "NFactors" : 32, "NFactors":64,"Unknown":3,"InitMean":0} `), &p))
	require.Equal(t, 64, p.GetInt(NFactors, 16))
	require.Equal(t, 75, p.GetInt(NEpochs, 50))
	require.Equal(t, float64(3), p["Unknown"])
	require.Equal(t, float32(0), p.GetFloat32(InitMean, -1))
	require.NoError(t, json.Unmarshal([]byte(`{}`), &p))
	require.Equal(t, 64, p.GetInt(NFactors, 16))
	require.Error(t, json.Unmarshal([]byte(`{"NFactors":`), &p))
	require.Equal(t, 64, p.GetInt(NFactors, 16))
	require.NoError(t, json.Unmarshal([]byte(`null`), &p))
	require.Nil(t, p)
}
func TestParamsLegacyGobRetainsStrictFallback(t *testing.T) {
	original := Params{NFactors: float64(32), RandomState: float64(123)}
	var transport bytes.Buffer
	require.NoError(t, gob.NewEncoder(&transport).Encode(original))
	var decoded Params
	require.NoError(t, gob.NewDecoder(&transport).Decode(&decoded))
	require.Equal(t, 16, decoded.GetInt(NFactors, 16))
	require.Equal(t, int64(0), decoded.GetInt64(RandomState, 0))
	for _, val := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), math.Copysign(0, -1)} {
		require.Equal(t, -7, (Params{NFactors: val}).GetInt(NFactors, -7))
	}
}
