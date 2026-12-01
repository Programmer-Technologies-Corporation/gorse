//go:build !linux

package main

import (
	"errors"
	"github.com/gorse-io/gorse/storage/data"
)

func verifyManifest(string, data.EmbeddingMaintenancePlan) error {
	return errors.New("protected maintenance manifests require Linux")
}

func readProtectedFile(string, int64, bool) ([]byte, error) {
	return nil, errors.New("protected maintenance files require Linux")
}
