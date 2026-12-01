//go:build !linux

package data

import "errors"

func embeddingFilesystemFree(string) (uint64, error) {
	return 0, errors.New("verified storage capacity requires Linux")
}
func embeddingCheckpointSupported() bool { return false }
func verifyEmbeddingMySQLNamespace(string) error {
	return errors.New("MySQL namespace verification requires Linux")
}
