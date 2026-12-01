//go:build linux

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/gorse-io/gorse/storage/data"
	"golang.org/x/sys/unix"
)

// Walk with directory handles so no path component can redirect the protected
// file. Root-owned sticky directories (such as /tmp) protect their owned entries.
func readProtectedFile(path string, limit int64, secret bool) ([]byte, error) {
	if !filepath.IsAbs(path) {
		return nil, errors.New("protected file path must be absolute")
	}
	parts := strings.Split(strings.TrimPrefix(filepath.Clean(path), "/"), "/")
	fd, e := unix.Open("/", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if e != nil {
		return nil, errors.New("cannot open protected directory")
	}
	defer func() { _ = unix.Close(fd) }()
	for i, part := range parts {
		flags := unix.O_RDONLY | unix.O_NOFOLLOW | unix.O_CLOEXEC | unix.O_NONBLOCK
		if i < len(parts)-1 {
			flags |= unix.O_DIRECTORY
		}
		next, err := unix.Openat(fd, part, flags, 0)
		if err != nil {
			return nil, errors.New("cannot open protected path")
		}
		_ = unix.Close(fd)
		fd = next
		var st unix.Stat_t
		if unix.Fstat(fd, &st) != nil {
			return nil, errors.New("cannot inspect protected path")
		}
		owner := st.Uid == 0 || (secret && st.Uid == uint32(os.Geteuid()))
		if i < len(parts)-1 {
			stickyRoot := st.Uid == 0 && st.Mode&unix.S_ISVTX != 0
			if !owner || (st.Mode&0022 != 0 && !stickyRoot) {
				return nil, errors.New("unprotected parent directory")
			}
		} else if !owner || st.Mode&unix.S_IFMT != unix.S_IFREG || st.Size > limit || st.Mode&0022 != 0 || (secret && st.Mode&0077 != 0) {
			return nil, errors.New("protected file ownership, permissions or size invalid")
		}
	}
	dup, e := unix.Dup(fd)
	if e != nil {
		return nil, errors.New("cannot read protected file")
	}
	f := os.NewFile(uintptr(dup), path)
	defer f.Close()
	raw, e := io.ReadAll(io.LimitReader(f, limit+1))
	if e != nil || int64(len(raw)) > limit {
		return nil, errors.New("invalid protected file size")
	}
	return raw, nil
}

func verifyManifest(path string, p data.EmbeddingMaintenancePlan) error {
	raw, e := readProtectedFile(path, 65536, false)
	if e != nil {
		return errors.New("cannot open protected manifest")
	}
	sum := sha256.Sum256(raw)
	if hex.EncodeToString(sum[:]) != p.ManifestSHA256 {
		return errors.New("manifest hash does not match the approved plan")
	}
	if e = verifyManifestKeys(raw); e != nil {
		return e
	}
	var m struct {
		Version          int               `json:"version"`
		Epoch            int               `json:"storage_epoch"`
		Capability       string            `json:"storage_capability"`
		Expires          time.Time         `json:"expires_utc"`
		UUID             string            `json:"server_uuid"`
		Database         string            `json:"database"`
		Prefix           string            `json:"prefix"`
		Account          string            `json:"maintenance_account"`
		DockerEngineID   string            `json:"docker_engine_id"`
		DockerContext    string            `json:"docker_context"`
		Images           map[string]string `json:"images"`
		ComposeProject   string            `json:"compose_project"`
		MasterDSNFile    string            `json:"master_dsn_file"`
		RetiredDSNSHA256 string            `json:"retired_dsn_sha256"`
		MySQLContainerID string            `json:"mysql_container_id"`
		MySQLImageID     string            `json:"mysql_image_id"`
		MySQLVolume      string            `json:"mysql_volume"`
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if decoder.Decode(&m) != nil || decoder.Decode(new(any)) != io.EOF || m.Version != 1 || m.Epoch != 1 || m.Capability != "embedding-cache-v1" || m.UUID != p.ServerUUID || m.Database != p.Database || m.Prefix != p.Prefix || m.Account != p.MaintenanceAccount || !time.Now().Before(m.Expires) || p.ExpiresUTC.After(m.Expires) {
		return errors.New("manifest identity, capability or expiry mismatch")
	}
	return nil
}

func verifyManifestKeys(raw []byte) error {
	allowed := map[string]bool{}
	for _, key := range []string{"version", "storage_epoch", "storage_capability", "expires_utc", "server_uuid", "database", "prefix", "maintenance_account", "docker_engine_id", "docker_context", "images", "compose_project", "master_dsn_file", "retired_dsn_sha256", "mysql_container_id", "mysql_image_id", "mysql_volume"} {
		allowed[key] = true
	}
	seen := map[string]bool{}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	opening, e := decoder.Token()
	if e != nil || opening != json.Delim('{') {
		return errors.New("manifest must be an object")
	}
	for decoder.More() {
		key, e := decoder.Token()
		name, ok := key.(string)
		if e != nil || !ok || !allowed[name] || seen[name] {
			return errors.New("manifest has unknown, duplicate or noncanonical keys")
		}
		seen[name] = true
		var value json.RawMessage
		if decoder.Decode(&value) != nil {
			return errors.New("invalid manifest value")
		}
	}
	closing, e := decoder.Token()
	if e != nil || closing != json.Delim('}') || decoder.Decode(new(any)) != io.EOF || len(seen) != len(allowed) {
		return errors.New("incomplete manifest")
	}
	return nil
}
