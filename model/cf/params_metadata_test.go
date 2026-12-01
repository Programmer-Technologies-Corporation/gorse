package cf

import (
	"bytes"
	"fmt"
	"testing"
	"time"

	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/model"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/gorse-io/gorse/storage/meta"
	"github.com/stretchr/testify/require"
)

func TestCFMetadataFactorsRoundTrip(t *testing.T) {
	ds := dataset.NewDataset(time.Time{}, 2, 2)
	for i := range 2 {
		ds.AddUser(data.User{UserId: fmt.Sprint(i)})
		ds.AddItem(data.Item{ItemId: fmt.Sprint(i)})
	}
	ds.AddFeedback("0", "0", time.Time{})
	ds.AddFeedback("1", "1", time.Time{})
	var train dataset.CFSplit = ds
	for _, kind := range []string{"bpr", "als"} {
		for _, legacy := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/legacy=%v", kind, legacy), func(t *testing.T) {
				metadata := meta.Model[Score]{Params: model.Params{model.NFactors: 32, model.NEpochs: 1, model.RandomState: 123}}
				var restored meta.Model[Score]
				require.NoError(t, restored.FromJSON(metadata.ToJSON()))
				if legacy {
					restored.Params[model.NFactors] = float64(32)
				}
				var m MatrixFactorization
				if kind == "bpr" {
					x := NewBPR(restored.Params)
					x.Init(train)
					m = x
				} else {
					x := NewALS(restored.Params)
					x.Init(train)
					m = x
				}
				want := 32
				if legacy {
					want = 16
				}
				require.Len(t, m.GetItemFactor(0), want)
				before := m.Predict("0", "0")
				var buf bytes.Buffer
				require.NoError(t, MarshalModel(&buf, m))
				cloned, err := UnmarshalModel(&buf)
				require.NoError(t, err)
				require.Len(t, cloned.GetItemFactor(0), want)
				require.Equal(t, before, cloned.(MatrixFactorization).Predict("0", "0"))
			})
		}
	}
}
