package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestDataStoreSecretFile(t *testing.T) {
	for _, s := range []string{"mysql://new:synthetic@tcp(localhost)/fixture\n", "", "mysql://synthetic\nsecond", strings.Repeat("x", 16385), "postgres://synthetic", "mysql://old"} {
		t.Run(s[:min(len(s), 20)], func(t *testing.T) {
			p := filepath.Join(t.TempDir(), "dsn")
			require.NoError(t, os.WriteFile(p, []byte(s), 0600))
			t.Setenv("GORSE_DATA_STORE_FILE", p)
			cfg := GetDefaultConfig()
			cfg.Database.DataStore = "mysql://old"
			err := loadDataStoreFile(cfg)
			if strings.HasPrefix(s, "mysql://new:") {
				require.NoError(t, err)
				require.Equal(t, strings.TrimSpace(s), cfg.Database.DataStore)
			} else {
				require.Error(t, err)
				require.NotContains(t, err.Error(), "synthetic")
				require.Equal(t, "mysql://old", cfg.Database.DataStore)
			}
		})
	}
	t.Setenv("GORSE_DATA_STORE_FILE", filepath.Join(t.TempDir(), "absent"))
	require.Error(t, loadDataStoreFile(GetDefaultConfig()))
	t.Setenv("GORSE_DATA_STORE_FILE", t.TempDir())
	require.Error(t, loadDataStoreFile(GetDefaultConfig()))
}
