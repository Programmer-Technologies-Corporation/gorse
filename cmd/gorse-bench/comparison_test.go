package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"
)

func TestCompareRankersWaitsForAFMExport(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		exported := false
		afm, reranker, err := compareRankers(func() (float64, error) {
			defer func() {
				time.Sleep(time.Second)
				exported = true
			}()
			return 0.75, nil
		}, func() (float64, error) { return 0, nil })
		require.NoError(t, err)
		require.True(t, exported)
		require.Equal(t, 0.75, afm)
		require.Zero(t, reranker)
	})
}

func TestGAUC(t *testing.T) {
	name := filepath.Join(t.TempDir(), "ranker")
	score, err := newGAUC(name, true)
	require.NoError(t, err)
	score.add(1, 2, 0)
	score.add(2, 6, 1)
	value, err := score.finish()
	require.NoError(t, err)
	require.Equal(t, 0.75, value)
	contents, err := os.ReadFile(name + ".csv")
	require.NoError(t, err)
	require.Equal(t, "Feedback,Candidates,AUC\n1,2,0.0000\n2,6,1.0000\n", string(contents))
}

func TestGAUCRequiresRankings(t *testing.T) {
	score, err := newGAUC("", false)
	require.NoError(t, err)
	_, err = score.finish()
	require.ErrorContains(t, err, "no users")
}

func TestGAUCFlushFailure(t *testing.T) {
	score, err := newGAUC(filepath.Join(t.TempDir(), "ranker"), true)
	require.NoError(t, err)
	score.add(1, 2, 0)
	require.NoError(t, score.file.Close())
	_, err = score.finish()
	require.ErrorIs(t, err, os.ErrClosed)
	require.ErrorIs(t, score.writer.Error(), os.ErrClosed)
}

func TestCompareRankersPreservesErrors(t *testing.T) {
	first, second := errors.New("AFM export"), errors.New("reranker export")
	_, _, err := compareRankers(func() (float64, error) { return 0, first }, func() (float64, error) { return 0, second })
	require.ErrorIs(t, err, first)
	require.ErrorIs(t, err, second)
}
