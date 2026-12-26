// Copyright 2021 gorse Project Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package data

import (
	"database/sql"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/storage"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/stretchr/testify/suite"
)

var (
	mySqlDSN      string
	postgresDSN   string
	clickhouseDSN string
)

func init() {
	// os.Setenv("MYSQL_URI", "mysql://root:password@tcp(127.0.0.1:3306)/")
	// os.Setenv("POSTGRES_URI", "postgres://gorse:gorse_pass@127.0.0.1/")
	// os.Setenv("CLICKHOUSE_URI", "clickhouse://127.0.0.1:8123/")
	mySqlDSN = os.Getenv("MYSQL_URI")
	postgresDSN = os.Getenv("POSTGRES_URI")
	clickhouseDSN = os.Getenv("CLICKHOUSE_URI")
}

type MySQLTestSuite struct {
	baseTestSuite
}

func (suite *MySQLTestSuite) SetupSuite() {
	log.SetTestLogger(suite.T())
	// create database
	databaseComm, err := sql.Open("mysql", mySqlDSN[len(storage.MySQLPrefix):])
	suite.NoError(err)
	const dbName = "gorse_data_test"
	_, err = databaseComm.Exec("DROP DATABASE IF EXISTS " + dbName)
	suite.NoError(err)
	_, err = databaseComm.Exec("CREATE DATABASE " + dbName)
	suite.NoError(err)
	err = databaseComm.Close()
	suite.NoError(err)
	// connect database
	suite.Database, err = Open(mySqlDSN+dbName, "gorse_")
	suite.NoError(err)
	// create schema
	err = suite.Init()
	suite.NoError(err)
}

func (suite *MySQLTestSuite) TestInit() {
	name, err := storage.ProbeMySQLIsolationVariableName(mySqlDSN[len(storage.MySQLPrefix):])
	suite.NoError(err)
	connection := suite.Database.(*SQLDatabase).client
	assertQuery(suite.T(), connection, fmt.Sprintf("SELECT @@%s", name), "READ-UNCOMMITTED")
	assertQuery(suite.T(), connection, "SELECT @@sql_mode", "ONLY_FULL_GROUP_BY,STRICT_TRANS_TABLES,ERROR_FOR_DIVISION_BY_ZERO,NO_ENGINE_SUBSTITUTION")
}

func TestMySQL(t *testing.T) {
	if mySqlDSN == "" {
		t.Skip("MYSQL_URI is not set, skipping MySQL test")
	}
	suite.Run(t, new(MySQLTestSuite))
}

type PostgresTestSuite struct {
	baseTestSuite
}

func (suite *PostgresTestSuite) SetupSuite() {
	log.SetTestLogger(suite.T())
	var err error
	// create database
	databaseComm, err := sql.Open("postgres", postgresDSN+"?sslmode=disable")
	suite.NoError(err)
	const dbName = "gorse_data_test"
	_, err = databaseComm.Exec("DROP DATABASE IF EXISTS " + dbName)
	suite.NoError(err)
	_, err = databaseComm.Exec("CREATE DATABASE " + dbName)
	suite.NoError(err)
	err = databaseComm.Close()
	suite.NoError(err)
	// connect database
	suite.Database, err = Open(postgresDSN+strings.ToLower(dbName)+"?sslmode=disable", "gorse_")
	suite.NoError(err)
	// create schema
	err = suite.Init()
	suite.NoError(err)
}

func TestPostgres(t *testing.T) {
	if postgresDSN == "" {
		t.Skip("POSTGRES_URI is not set, skipping PostgreSQL test")
	}
	suite.Run(t, new(PostgresTestSuite))
}

type ClickHouseTestSuite struct {
	baseTestSuite
}

func (suite *ClickHouseTestSuite) SetupSuite() {
	log.SetTestLogger(suite.T())
	var err error
	// create database
	databaseComm, err := sql.Open("chhttp", "http://"+clickhouseDSN[len(storage.ClickhousePrefix):])
	suite.NoError(err)
	const dbName = "gorse_data_test"
	_, err = databaseComm.Exec("DROP DATABASE IF EXISTS " + dbName)
	suite.NoError(err)
	_, err = databaseComm.Exec("CREATE DATABASE " + dbName)
	suite.NoError(err)
	err = databaseComm.Close()
	suite.NoError(err)
	// connect database
	suite.Database, err = Open(clickhouseDSN+dbName+"?mutations_sync=2", "gorse_")
	suite.NoError(err)
	// create schema
	err = suite.Init()
	suite.NoError(err)
}

func TestClickHouse(t *testing.T) {
	if clickhouseDSN == "" {
		t.Skip("CLICKHOUSE_URI is not set, skipping ClickHouse test")
	}
	suite.Run(t, new(ClickHouseTestSuite))
}

type SQLiteTestSuite struct {
	baseTestSuite
}

func (suite *SQLiteTestSuite) SetupSuite() {
	log.SetTestLogger(suite.T())
	var err error
	// create database
	path := fmt.Sprintf("sqlite://%s/sqlite.db", suite.T().TempDir())
	suite.Database, err = Open(path, "gorse_")
	suite.NoError(err)
	// create schema
	err = suite.Init()
	suite.NoError(err)
}

func (suite *SQLiteTestSuite) TearDownSuite() {
	suite.NoError(suite.Close())
}

func TestFailedItemCursorDoesNotReportACompleteScan(t *testing.T) {
	db, err := Open("sqlite://"+t.TempDir()+"/cursor.db", "")
	require.NoError(t, err)
	defer db.Close()
	require.NoError(t, db.Init())
	require.NoError(t, db.BatchInsertItems(t.Context(), []Item{{ItemId: "valid"}}))
	// The first row is valid. Advancing to the second SELECT fails inside
	// SQLite, after both the query and the first Scan call succeeded.
	conn := db.(*SQLDatabase).client
	_, err = conn.Exec("ALTER TABLE items RENAME TO originals")
	require.NoError(t, err)
	_, err = conn.Exec("CREATE VIEW items AS SELECT * FROM originals UNION ALL SELECT * FROM originals WHERE abs(-9223372036854775808) > 0")
	require.NoError(t, err)
	stream, failures := db.GetItemStream(t.Context(), 1, nil)
	var ids []string
	for batch := range stream {
		for _, item := range batch {
			ids = append(ids, item.ItemId)
		}
	}
	require.Equal(t, []string{"valid"}, ids)
	require.ErrorContains(t, <-failures, "integer overflow")

	_, items, err := db.GetItems(t.Context(), "", 10, nil)
	require.ErrorContains(t, err, "integer overflow")
	require.Empty(t, items)
}

func TestBatchInsertFeedbackAcrossLookupBatches(t *testing.T) {
	ctx := t.Context()
	db, err := Open("sqlite://"+t.TempDir()+"/lookup.db", "gorse_")
	require.NoError(t, err)
	defer db.Close()
	require.NoError(t, db.Init())

	feedback := make([]Feedback, 501)
	for i := range feedback {
		feedback[i].FeedbackKey = FeedbackKey{"read", fmt.Sprintf("user%d", i), fmt.Sprintf("item%d", i)}
	}
	require.NoError(t, db.BatchInsertFeedback(ctx, feedback, true, true, true))
	for i := range feedback {
		feedback[i].FeedbackType = "like"
	}
	feedback = append(feedback,
		Feedback{FeedbackKey: FeedbackKey{"like", "missing", "item0"}},
		Feedback{FeedbackKey: FeedbackKey{"like", "user0", "missing"}},
	)
	require.NoError(t, db.BatchInsertFeedback(ctx, feedback, false, false, true))
	_, likes, err := db.GetFeedback(ctx, "", len(feedback), nil, nil, "like")
	require.NoError(t, err)
	require.Len(t, likes, 501)
	for _, like := range likes {
		require.NotEqual(t, "missing", like.UserId)
		require.NotEqual(t, "missing", like.ItemId)
	}
}

func TestBatchInsertFeedbackLookupFailure(t *testing.T) {
	for _, table := range []string{"users", "items"} {
		t.Run(table, func(t *testing.T) {
			ctx := t.Context()
			db, err := Open("sqlite://"+t.TempDir()+"/lookup.db", "")
			require.NoError(t, err)
			defer db.Close()
			require.NoError(t, db.Init())
			require.NoError(t, db.BatchInsertUsers(ctx, []User{{UserId: "viewer"}}))
			require.NoError(t, db.BatchInsertItems(ctx, []Item{{ItemId: "video"}}))

			conn := db.(*SQLDatabase).client
			_, err = conn.Exec("ALTER TABLE " + table + " RENAME TO originals")
			require.NoError(t, err)
			// The query returns one eligible ID before iteration fails.
			_, err = conn.Exec("CREATE VIEW " + table + " AS SELECT * FROM originals UNION ALL SELECT * FROM originals WHERE abs(-9223372036854775808) > 0")
			require.NoError(t, err)
			feedback := []Feedback{{FeedbackKey: FeedbackKey{"like", "viewer", "video"}}}
			err = db.BatchInsertFeedback(ctx, feedback, false, false, true)
			require.ErrorContains(t, err, "integer overflow")
			count, err := db.CountFeedback(ctx)
			require.NoError(t, err)
			require.Zero(t, count)
		})
	}
}

func (suite *SQLiteTestSuite) TestRejectInvalidLabels() {
	ctx := suite.T().Context()
	labels := map[string]any{"score": math.NaN()}
	suite.ErrorContains(suite.BatchInsertItems(ctx, []Item{{ItemId: "first"}, {ItemId: "bad", Labels: labels}}), "marshal item labels")
	_, err := suite.GetItem(ctx, "first")
	suite.ErrorIs(err, storage.ErrNotFound)
	suite.ErrorContains(suite.BatchInsertUsers(ctx, []User{{UserId: "first"}, {UserId: "bad", Labels: labels}}), "marshal user labels")
	_, err = suite.GetUser(ctx, "first")
	suite.ErrorIs(err, storage.ErrNotFound)
}

func TestSQLJSONReads(t *testing.T) {
	ctx := t.Context()
	db, err := Open("sqlite://"+t.TempDir()+"/labels.db", "")
	require.NoError(t, err)
	defer db.Close()
	require.NoError(t, db.Init())
	labels := map[string]any{"embedding": []any{1.5, -2.0}, "language": "en"}
	item := Item{ItemId: "video", Categories: []string{"live", "games"}, Labels: labels, Comment: "title"}
	require.NoError(t, db.BatchInsertItems(ctx, []Item{item}))
	got, err := db.GetItem(ctx, item.ItemId)
	require.NoError(t, err)
	require.Equal(t, item, got)

	// SQLite returns bare numeric JSON as a native number. A nullable
	// feedback column can also contain SQL NULL instead of JSON null.
	conn := db.(*SQLDatabase).client
	_, err = conn.Exec("INSERT INTO users(user_id, labels) VALUES ('viewer', 42)")
	require.NoError(t, err)
	user, err := db.GetUser(ctx, "viewer")
	require.NoError(t, err)
	require.Equal(t, float64(42), user.Labels)
	_, err = conn.Exec("INSERT INTO feedback(feedback_type, user_id, item_id, labels) VALUES ('like', 'viewer', 'video', NULL)")
	require.NoError(t, err)
	feedback, err := db.GetItemFeedback(ctx, item.ItemId)
	require.NoError(t, err)
	require.Len(t, feedback, 1)
	require.Equal(t, FeedbackKey{"like", "viewer", "video"}, feedback[0].FeedbackKey)
	require.Nil(t, feedback[0].Labels)

	_, err = conn.Exec("UPDATE items SET labels = '{broken'")
	require.NoError(t, err)
	_, err = db.GetItem(ctx, item.ItemId)
	require.ErrorContains(t, err, "labels")
	stream, failures := db.GetItemStream(ctx, 1, nil)
	for range stream {
		t.Error("item with invalid JSON reached the consumer")
	}
	require.ErrorContains(t, <-failures, "labels")
}

func TestSQLite(t *testing.T) {
	suite.Run(t, new(SQLiteTestSuite))
}

func assertQuery(t *testing.T, connection *sql.DB, sql string, expected string) {
	rows, err := connection.Query(sql)
	assert.NoError(t, err)
	assert.True(t, rows.Next())
	var result string
	err = rows.Scan(&result)
	assert.NoError(t, err)
	assert.Equal(t, expected, result)
}

func BenchmarkMySQL_CountItems(b *testing.B) {
	if mySqlDSN == "" {
		b.Skip("MYSQL_URI is not set, skipping MySQL benchmark")
	}
	// create database
	database, err := Open(mySqlDSN, "gorse_")
	require.NoError(b, err)
	dbName := "gorse_data_test"
	databaseComm := database.(*SQLDatabase)
	_, err = databaseComm.client.Exec("DROP DATABASE IF EXISTS " + dbName)
	require.NoError(b, err)
	_, err = databaseComm.client.Exec("CREATE DATABASE " + dbName)
	require.NoError(b, err)
	database, err = Open(mySqlDSN+dbName, "gorse_")
	require.NoError(b, err)
	err = database.Init()
	require.NoError(b, err)
	// benchmark
	benchmarkCountItems(b, database)
	// close database
	err = database.Close()
	require.NoError(b, err)
}

func BenchmarkPostgres_CountItems(b *testing.B) {
	if postgresDSN == "" {
		b.Skip("POSTGRES_URI is not set, skipping PostgreSQL benchmark")
	}
	// create database
	database, err := Open(postgresDSN+"gorse_data_test?sslmode=disable", "gorse_")
	require.NoError(b, err)
	err = database.Init()
	require.NoError(b, err)
	// benchmark
	benchmarkCountItems(b, database)
	// close database
	err = database.Close()
	require.NoError(b, err)
}

func BenchmarkClickHouse_CountItems(b *testing.B) {
	if clickhouseDSN == "" {
		b.Skip("CLICKHOUSE_URI is not set, skipping ClickHouse benchmark")
	}
	// create database
	databaseComm, err := sql.Open("chhttp", "http://"+clickhouseDSN[len(storage.ClickhousePrefix):])
	require.NoError(b, err)
	const dbName = "gorse_data_test"
	_, err = databaseComm.Exec("DROP DATABASE IF EXISTS " + dbName)
	require.NoError(b, err)
	_, err = databaseComm.Exec("CREATE DATABASE " + dbName)
	require.NoError(b, err)
	err = databaseComm.Close()
	require.NoError(b, err)
	database, err := Open(clickhouseDSN+"gorse_data_test?mutations_sync=2", "gorse_")
	require.NoError(b, err)
	err = database.Init()
	require.NoError(b, err)
	// benchmark
	benchmarkCountItems(b, database)
	// close database
	err = database.Close()
	require.NoError(b, err)
}

func BenchmarkSQLite_CountItems(b *testing.B) {
	// create database
	database, err := Open("sqlite://"+os.TempDir()+"/sqlite.db", "gorse_")
	require.NoError(b, err)
	err = database.Init()
	require.NoError(b, err)
	// benchmark
	benchmarkCountItems(b, database)
	// close database
	err = database.Close()
	require.NoError(b, err)
}
