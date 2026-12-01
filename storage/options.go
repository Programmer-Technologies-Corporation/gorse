package storage

import (
	"database/sql"
	"time"
)

type Options struct {
	SeparateTwitchViewCounts bool
	ItemEmbeddingsMode       string
	IsolationLevel           string
	MaxOpenConns             int
	MaxIdleConns             int
	ConnMaxLifetime          time.Duration
	MaxSearchResults         int
	RedisClientName          string
}

type Option func(*Options)

func WithIsolationLevel(isolationLevel string) Option {
	return func(o *Options) {
		o.IsolationLevel = isolationLevel
	}
}

func WithMaxOpenConns(maxOpenConns int) Option {
	return func(o *Options) {
		o.MaxOpenConns = maxOpenConns
	}
}

func WithMaxIdleConns(maxIdleConns int) Option {
	return func(o *Options) {
		o.MaxIdleConns = maxIdleConns
	}
}

func WithConnMaxLifetime(connMaxLifetime time.Duration) Option {
	return func(o *Options) {
		o.ConnMaxLifetime = connMaxLifetime
	}
}

func WithMaxSearchResults(limit int) Option {
	return func(o *Options) {
		o.MaxSearchResults = limit
	}
}

func WithRedisClientName(clientName string) Option {
	return func(o *Options) {
		o.RedisClientName = clientName
	}
}

func ApplySQLPool(db *sql.DB, opt Options) {
	if opt.MaxOpenConns > 0 {
		db.SetMaxOpenConns(opt.MaxOpenConns)
	}
	if opt.MaxIdleConns > 0 {
		db.SetMaxIdleConns(opt.MaxIdleConns)
	}
	if opt.ConnMaxLifetime > 0 {
		db.SetConnMaxLifetime(opt.ConnMaxLifetime)
	}
}

func NewOptions(opts ...Option) Options {
	opt := Options{
		IsolationLevel:   "READ-UNCOMMITTED",
		MaxSearchResults: 10000,
	}
	for _, o := range opts {
		o(&opt)
	}
	return opt
}

// WithSeparateTwitchViewCounts opts into the coordinated MySQL storage layout.
func WithSeparateTwitchViewCounts(enabled bool) Option {
	return func(o *Options) { o.SeparateTwitchViewCounts = enabled }
}

// WithItemEmbeddingsMode selects off, compatible (read/rehydrate), or split.
// Enabling split requires a separately established fence against old binaries.
func WithItemEmbeddingsMode(mode string) Option {
	return func(o *Options) { o.ItemEmbeddingsMode = mode }
}
