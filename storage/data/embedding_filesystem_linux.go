//go:build linux

package data

import (
	"errors"
	"golang.org/x/sys/unix"
	"os"
	"strconv"
	"strings"
)

func embeddingFilesystemFree(path string) (uint64, error) {
	var stat unix.Statfs_t
	err := unix.Statfs(path, &stat)
	if err != nil || stat.Frsize <= 0 {
		return 0, errors.New("filesystem fragment size cannot be verified")
	}
	return stat.Bavail * uint64(stat.Frsize), nil
}
func embeddingCheckpointSupported() bool { return true }

func verifyEmbeddingMySQLNamespace(pidFile string) error {
	b, e := os.ReadFile(pidFile)
	if e != nil {
		return errors.New("cannot verify local MySQL PID")
	}
	pid, e := strconv.Atoi(strings.TrimSpace(string(b)))
	if e != nil || pid <= 0 {
		return errors.New("invalid MySQL PID")
	}
	proc := "/proc/" + strconv.Itoa(pid)
	comm, e := os.ReadFile(proc + "/comm")
	if e != nil || strings.TrimSpace(string(comm)) != "mysqld" {
		return errors.New("local MySQL process not identified")
	}
	mine, e := os.Readlink("/proc/self/ns/mnt")
	if e != nil {
		return errors.New("cannot inspect runner mount namespace")
	}
	theirs, e := os.Readlink(proc + "/ns/mnt")
	if e != nil || mine != theirs {
		return errors.New("runner must execute in MySQL's mount namespace as an authorized OS user")
	}
	return nil
}
