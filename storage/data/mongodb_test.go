// Copyright 2020 gorse Project Authors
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
	"os"
	"testing"

	"github.com/gorse-io/gorse/common/log"
	"github.com/stretchr/testify/require"
	"github.com/stretchr/testify/suite"
	"go.mongodb.org/mongo-driver/bson"
	"go.mongodb.org/mongo-driver/mongo/integration/mtest"
)

var (
	mongoUri string
)

func init() {
	// os.Setenv("MONGO_URI", "mongodb://root:password@127.0.0.1:27017/")
	mongoUri = os.Getenv("MONGO_URI")
}

type MongoTestSuite struct {
	baseTestSuite
}

func (suite *MongoTestSuite) SetupSuite() {
	log.SetTestLogger(suite.T())
	ctx := suite.T().Context()
	var err error
	// create database
	suite.Database, err = Open(mongoUri, "gorse_")
	suite.NoError(err)
	dbName := "gorse_data_test"
	databaseComm := suite.getMongoDB()
	suite.Require().NoError(databaseComm.client.Database(dbName).Drop(ctx))
	err = suite.Close()
	suite.NoError(err)
	// create schema
	suite.Database, err = Open(mongoUri+dbName+"?authSource=admin&connect=direct", "gorse_")
	suite.NoError(err)
	err = suite.Init()
	suite.NoError(err)
}

func (suite *MongoTestSuite) getMongoDB() *MongoDB {
	var mongoDatabase *MongoDB
	var ok bool
	mongoDatabase, ok = suite.Database.(*MongoDB)
	suite.True(ok)
	return mongoDatabase
}

func TestMongoListReadsRejectTruncatedCursor(t *testing.T) {
	mt := mtest.New(t, mtest.NewOptions().ClientType(mtest.Mock))
	mt.Run("failed getMore", func(mt *mtest.T) {
		ctx := mt.Context()
		db := &MongoDB{client: mt.Client, dbName: "test"}
		failAfterFirst := func(collection string) {
			mt.ClearMockResponses()
			mt.AddMockResponses(
				mtest.CreateCursorResponse(42, "test."+collection, mtest.FirstBatch, bson.D{{Key: "userid", Value: "u"}, {Key: "itemid", Value: "i"}}),
				mtest.CreateCommandErrorResponse(mtest.CommandError{Code: 43, Message: "lost cursor"}),
			)
		}
		failAfterFirst(db.ItemsTable())
		cursor, items, err := db.GetItems(ctx, "", 2, nil)
		require.ErrorContains(mt, err, "lost cursor")
		require.Empty(mt, cursor)
		require.Empty(mt, items)

		failAfterFirst(db.UsersTable())
		cursor, users, err := db.GetUsers(ctx, "", 2)
		require.ErrorContains(mt, err, "lost cursor")
		require.Empty(mt, cursor)
		require.Empty(mt, users)

		failAfterFirst(db.FeedbackTable())
		cursor, feedback, err := db.GetFeedback(ctx, "", 2, nil, nil)
		require.ErrorContains(mt, err, "lost cursor")
		require.Empty(mt, cursor)
		require.Empty(mt, feedback)

		failAfterFirst(db.ItemsTable())
		items, err = db.BatchGetItems(ctx, []string{"i", "j"}, GetOptions{})
		require.ErrorContains(mt, err, "lost cursor")
		require.Empty(mt, items)
		failAfterFirst(db.ItemsTable())
		items, err = db.GetLatestItems(ctx, 2, nil, nil)
		require.ErrorContains(mt, err, "lost cursor")
		require.Empty(mt, items)

		failAfterFirst(db.FeedbackTable())
		feedback, err = db.GetItemFeedback(ctx, "i")
		require.ErrorContains(mt, err, "lost cursor")
		require.Empty(mt, feedback)
		failAfterFirst(db.FeedbackTable())
		feedback, err = db.GetUserFeedback(ctx, "u", nil)
		require.ErrorContains(mt, err, "lost cursor")
		require.Empty(mt, feedback)
		failAfterFirst(db.FeedbackTable())
		feedback, err = db.GetUserItemFeedback(ctx, "u", "i")
		require.ErrorContains(mt, err, "lost cursor")
		require.Empty(mt, feedback)
	})
}

func TestMongo(t *testing.T) {
	if mongoUri == "" {
		t.Skip("MONGO_URI is not set, skipping MongoDB test")
	}
	suite.Run(t, new(MongoTestSuite))
}

func (suite *MongoTestSuite) TestBatchGetVisibleIDsLegacyVisibility() {
	ctx := suite.T().Context()
	db := suite.getMongoDB()
	collection := db.client.Database(db.dbName).Collection(db.ItemsTable())
	_, err := collection.InsertMany(ctx, []any{
		bson.M{"itemid": "missing-flag", "categories": bson.A{"a", "b"}},
		bson.M{"itemid": "null-flag", "ishidden": nil, "categories": bson.A{"a", "b"}},
		bson.M{"itemid": "visible", "ishidden": false, "categories": bson.A{"a", "b"}},
		bson.M{"itemid": "hidden", "ishidden": true, "categories": bson.A{"a", "b"}},
		bson.M{"itemid": "wrong-category", "categories": bson.A{"a"}},
	})
	suite.Require().NoError(err)
	ids := []string{"missing-flag", "null-flag", "visible", "hidden", "wrong-category", "absent"}
	// Establish the legacy full-read interpretation before comparing projection.
	full, err := db.BatchGetItems(ctx, ids, GetOptions{})
	suite.Require().NoError(err)
	var expected []Item
	for _, item := range full {
		if !item.IsHidden && len(item.Categories) == 2 {
			expected = append(expected, Item{ItemId: item.ItemId})
		}
	}
	projected, err := db.BatchGetItems(ctx, ids, GetOptions{Categories: []string{"a", "b"}, SkipHidden: true, ReturnId: true})
	suite.Require().NoError(err)
	suite.ElementsMatch([]Item{{ItemId: "missing-flag"}, {ItemId: "null-flag"}, {ItemId: "visible"}}, expected)
	suite.ElementsMatch(expected, projected)
}

func BenchmarkMongo_CountItems(b *testing.B) {
	if mongoUri == "" {
		b.Skip("MONGO_URI is not set, skipping MongoDB benchmark")
	}
	ctx := b.Context()
	var err error

	// create database
	database, err := Open(mongoUri, "gorse_")
	require.NoError(b, err)
	dbName := "gorse_data_test"
	databaseComm := database.(*MongoDB)
	err = databaseComm.client.Database(dbName).Drop(ctx)
	require.NoError(b, err)
	database, err = Open(mongoUri+dbName+"?authSource=admin&connect=direct", "gorse_")
	require.NoError(b, err)
	err = database.Init()
	require.NoError(b, err)

	// benchmark
	benchmarkCountItems(b, database)

	// close database
	err = database.Close()
	require.NoError(b, err)
}
