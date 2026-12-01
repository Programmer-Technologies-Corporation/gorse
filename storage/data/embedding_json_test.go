package data

import (
	"encoding/json"
	"math"
	"reflect"
	"testing"
)

func FuzzDecodeEmbeddingJSON(f *testing.F) {
	for _, s := range []string{"[]", "[1,-0,0.13,1e3]", "[null,1]", "[[1],2]", "[01]", "[+1]", "[1e400]", "null", "{}", "[true]", "[\"NaN\"]", "[-1e-999]", "[1,]", "[1\u00a0]", "[\"\xff\"]"} {
		f.Add([]byte(s))
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		var want any
		wantErr := json.Unmarshal(b, &want)
		got, err := decodeEmbeddingJSON(b)
		if (wantErr == nil) != (err == nil) {
			t.Fatalf("different validity for %q: %v / %v", b, wantErr, err)
		}
		if err == nil && !reflect.DeepEqual(want, got) {
			t.Fatalf("different result for %q", b)
		}
		if a, ok := want.([]any); ok && err == nil {
			for i, v := range a {
				if n, ok := v.(float64); ok && math.Float64bits(n) != math.Float64bits(got.([]any)[i].(float64)) {
					t.Fatal("different float bits")
				}
			}
		}
	})
}

func BenchmarkDecodeEmbeddingJSON(b *testing.B) {
	v := make([]float64, 256)
	for i := range v {
		v[i] = math.Sin(float64(i)) / 16
	}
	raw, _ := json.Marshal(v)
	b.Run("standard", func(b *testing.B) {
		for b.Loop() {
			var out any
			if err := json.Unmarshal(raw, &out); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("numeric", func(b *testing.B) {
		for b.Loop() {
			if _, err := decodeEmbeddingJSON(raw); err != nil {
				b.Fatal(err)
			}
		}
	})
}
