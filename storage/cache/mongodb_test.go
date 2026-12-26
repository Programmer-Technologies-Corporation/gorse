// Copyright 2022 gorse Project Authors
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

package cache

import (
	"context"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/gorse-io/gorse/common/log"
	"github.com/stretchr/testify/require"
	"github.com/stretchr/testify/suite"
)

var (
	mongoUri string
)

func init() {
	mongoUri = os.Getenv("MONGO_URI")
}

type MongoTestSuite struct {
	baseTestSuite
}

func (suite *MongoTestSuite) SetupSuite() {
	log.SetTestLogger(suite.T())
	suite.Database = resetMongo(suite.T(), "gorse_cache_test")
}

func resetMongo(t testing.TB, dbName string) Database {
	t.Helper()
	database, err := Open(mongoUri+dbName+"?authSource=admin&connect=direct", "gorse_")
	require.NoError(t, err)
	if err := database.(*MongoDB).client.Database(dbName).Drop(t.Context()); err != nil {
		_ = database.Close()
		t.Fatalf("drop %s: %v", dbName, err)
	}
	require.NoError(t, database.Init())
	return database
}

func (suite *MongoTestSuite) TestScanScoresCancelledBetweenBatches() {
	// MongoDB returns 101 small documents in the initial find batch.
	const firstBatch = 101
	ctx, cancel := context.WithCancel(suite.T().Context())
	defer cancel()
	scores := make([]Score, firstBatch+1)
	for i := range scores {
		scores[i].Id = strconv.Itoa(i)
	}
	suite.Require().NoError(suite.AddScores(ctx, "collection", "subset", scores))
	scanned := 0
	err := suite.ScanScores(ctx, func(string, string, string, time.Time) error {
		scanned++
		if scanned == firstBatch {
			cancel()
		}
		return nil
	})
	suite.Equal(firstBatch, scanned)
	suite.ErrorIs(err, context.Canceled)
}

func TestMongo(t *testing.T) {
	if mongoUri == "" {
		t.Skip("MONGO_URI is not set, skipping MongoDB test")
	}
	suite.Run(t, new(MongoTestSuite))
}

func BenchmarkMongo(b *testing.B) {
	if mongoUri == "" {
		b.Skip("MONGO_URI is not set, skipping MongoDB benchmark")
	}
	log.CloseLogger()
	database := resetMongo(b, "gorse_cache_benchmark")
	defer database.Close()
	benchmark(b, database)
}
