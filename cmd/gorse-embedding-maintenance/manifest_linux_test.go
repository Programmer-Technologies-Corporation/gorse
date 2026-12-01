//go:build linux

package main

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"golang.org/x/sys/unix"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gorse-io/gorse/storage/data"
	"github.com/stretchr/testify/require"
)

//go:embed testdata/embedding-manifest.json
var sharedManifest []byte

func TestProtectedManifest(t *testing.T) {
	if os.Getuid() != 0 {
		t.Skip("isolated root-owned filesystem fixture required")
	}
	p := data.EmbeddingMaintenancePlan{ServerUUID: "fixture-uuid", Database: "synthetic", Prefix: "ops_", MaintenanceAccount: "maintenance@localhost", ExpiresUTC: time.Now().UTC().Add(time.Minute)}
	raw := append([]byte(nil), sharedManifest...)
	var e error
	sum := sha256.Sum256(raw)
	p.ManifestSHA256 = hex.EncodeToString(sum[:])
	path := filepath.Join(t.TempDir(), "manifest.json")
	require.NoError(t, os.WriteFile(path, raw, 0644))
	require.NoError(t, verifyManifest(path, p))
	wrong := p
	wrong.Prefix = "different"
	require.Error(t, verifyManifest(path, wrong))
	wrong = p
	wrong.ManifestSHA256 = "wrong"
	require.Error(t, verifyManifest(path, wrong))
	wrong = p
	wrong.ExpiresUTC = time.Date(2100, 1, 1, 0, 0, 0, 0, time.UTC)
	require.Error(t, verifyManifest(path, wrong))
	link := path + ".link"
	require.NoError(t, os.Symlink(path, link))
	require.Error(t, verifyManifest(link, p))
	require.NoError(t, os.Chmod(path, 0666))
	require.Error(t, verifyManifest(path, p))
	require.NoError(t, os.Chmod(path, 0644))
	parentLink := filepath.Join(t.TempDir(), "directory-link")
	require.NoError(t, os.Symlink(filepath.Dir(path), parentLink))
	require.Error(t, verifyManifest(filepath.Join(parentLink, "manifest.json"), p))
	require.NoError(t, os.Chmod(filepath.Dir(path), 0777))
	require.Error(t, verifyManifest(path, p))
	require.NoError(t, os.Chmod(filepath.Dir(path), 0700))
	_, e = readProtectedFile(path, 65536, true)
	require.Error(t, e, "secret must not be group/world readable")
	require.NoError(t, os.Chmod(path, 0600))
	_, e = readProtectedFile(path, 65536, true)
	require.NoError(t, e)
	var unknown map[string]any
	require.NoError(t, json.Unmarshal(raw, &unknown))
	unknown["unexpected"] = true
	extra, e := json.Marshal(unknown)
	require.NoError(t, e)
	extraSum := sha256.Sum256(extra)
	wrong = p
	wrong.ManifestSHA256 = hex.EncodeToString(extraSum[:])
	require.NoError(t, os.WriteFile(path, extra, 0600))
	require.Error(t, verifyManifest(path, wrong))
	require.NoError(t, os.WriteFile(path, raw, 0600))
	fifo := filepath.Join(t.TempDir(), "fifo")
	require.NoError(t, unix.Mkfifo(fifo, 0600))
	_, e = readProtectedFile(fifo, 100, false)
	require.Error(t, e)
	require.NoError(t, os.Chown(path, 999, 999))
	require.Error(t, verifyManifest(path, p))
}

func TestManifestCanonicalKeys(t *testing.T) {
	require.NoError(t, verifyManifestKeys(sharedManifest))
	for _, raw := range [][]byte{append([]byte(`{"server_uuid":"duplicate",`), sharedManifest[1:]...), bytes.Replace(sharedManifest, []byte(`"server_uuid"`), []byte(`"SERVER_UUID"`), 1), []byte(`{}`)} {
		require.Error(t, verifyManifestKeys(raw))
	}
}
func TestProtectedSecretOwnedByRunner(t *testing.T) {
	path := filepath.Join(t.TempDir(), "secret")
	require.NoError(t, os.WriteFile(path, []byte("synthetic"), 0600))
	raw, e := readProtectedFile(path, 100, true)
	require.NoError(t, e)
	require.Equal(t, "synthetic", string(raw))
}
