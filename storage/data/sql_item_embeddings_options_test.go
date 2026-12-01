package data_test

import (
	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestItemEmbeddingModeFailsBeforeConnectingOnInvalidOptions(t *testing.T) {
	_, err := data.Open("mysql://unused", "", storage.WithItemEmbeddingsMode("typo"))
	require.ErrorContains(t, err, "mode must be")
	_, err = data.Open("mysql://unused", "", storage.WithItemEmbeddingsMode("split"))
	require.ErrorContains(t, err, "coordinated")
	_, err = data.Open("mysql://unused", "", storage.WithItemEmbeddingsMode("compatible"), storage.WithSeparateTwitchViewCounts(true))
	require.ErrorContains(t, err, "READ-COMMITTED")
}
