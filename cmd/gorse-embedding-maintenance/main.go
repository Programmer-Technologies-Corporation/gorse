package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/gorse-io/gorse/storage"
	"github.com/gorse-io/gorse/storage/data"
)

func run() error {
	planPath := flag.String("plan", "", "approved expiring plan JSON")
	manifest := flag.String("manifest-file", "", "root-owned host-verified deployment manifest")
	checkpoint := flag.String("checkpoint", "", "durable checkpoint file outside MySQL data")
	secret := flag.String("dsn-file", "", "maintenance DSN file; never pass a DSN on the command line")
	resume := flag.Bool("resume", false, "require and resume the exact existing checkpoint")
	flag.Parse()
	if flag.NArg() != 0 || *planPath == "" || *checkpoint == "" || *secret == "" || *manifest == "" {
		return fmt.Errorf("plan, manifest file, checkpoint and DSN file are required")
	}
	planBytes, e := readProtectedFile(*planPath, 1<<20, false)
	if e != nil {
		return fmt.Errorf("cannot open plan")
	}
	p, e := data.DecodeEmbeddingMaintenancePlan(bytes.NewReader(planBytes))
	if e != nil {
		return e
	}
	if e = verifyManifest(*manifest, p); e != nil {
		return e
	}
	b, e := readProtectedFile(*secret, 16384, true)
	if e != nil {
		return fmt.Errorf("cannot read DSN file")
	}
	dsn := strings.TrimSpace(string(b))
	if !strings.HasPrefix(dsn, "mysql://") || strings.ContainsAny(dsn, "\r\n\x00") {
		return fmt.Errorf("invalid maintenance DSN")
	}
	mode := "split"
	if p.Operation == "rehydrate" {
		mode = "compatible"
	}
	database, e := data.Open(dsn, p.Prefix, storage.WithIsolationLevel("READ-COMMITTED"), storage.WithMaxOpenConns(1), storage.WithMaxIdleConns(1), storage.WithSeparateTwitchViewCounts(true), storage.WithItemEmbeddingsMode(mode))
	if e != nil {
		return fmt.Errorf("cannot open maintenance database")
	}
	defer database.Close()
	sqlDB, ok := database.(*data.SQLDatabase)
	if !ok {
		return fmt.Errorf("MySQL maintenance database required")
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	cp, e := sqlDB.RunEmbeddingMaintenance(ctx, p, *checkpoint, *resume)
	if e != nil {
		return e
	}
	return json.NewEncoder(os.Stdout).Encode(cp)
}
func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}
