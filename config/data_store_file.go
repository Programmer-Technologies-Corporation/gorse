package config

import (
	"errors"
	"io"
	"os"
	"strings"
)

// This separate secret channel is intentionally unknown to old binaries. The
// legacy environment/config must retain a retired account or an invalid DSN;
// the deployment fence must verify that it cannot reach the active database.
func loadDataStoreFile(conf *Config) error {
	path := os.Getenv("GORSE_DATA_STORE_FILE")
	if path == "" {
		return nil
	}
	f, err := os.Open(path)
	if err != nil {
		return errors.New("cannot open data store secret file")
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() > 16384 {
		return errors.New("invalid data store secret file")
	}
	b, err := io.ReadAll(io.LimitReader(f, 16385))
	if err != nil || len(b) > 16384 {
		return errors.New("cannot read data store secret file")
	}
	value := strings.TrimSuffix(strings.TrimSuffix(string(b), "\n"), "\r")
	if value == "" || strings.ContainsAny(value, "\r\n\x00") || !strings.HasPrefix(value, "mysql://") {
		return errors.New("invalid data store secret value")
	}
	if value == conf.Database.DataStore {
		return errors.New("data store secret must not be present in the legacy configuration")
	}
	conf.Database.DataStore = value
	return nil
}
