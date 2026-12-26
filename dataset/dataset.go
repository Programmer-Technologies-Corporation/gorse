// Copyright 2025 gorse Project Authors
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

package dataset

import (
	"bufio"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/chewxy/math32"
	mapset "github.com/deckarep/golang-set/v2"
	"github.com/gorse-io/gorse/common/floats"
	"github.com/gorse-io/gorse/common/util"
	"github.com/gorse-io/gorse/model"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/pkg/errors"
	"github.com/samber/lo"
	"modernc.org/strutil"
)

type ID int32

// CFSplit is the dataset split for collaborative filtering.
type CFSplit interface {
	// CountUsers returns the number of users.
	CountUsers() int
	// CountItems returns the number of items.
	CountItems() int
	// CountFeedback returns the number of (positive) feedback.
	CountFeedback() int
	// GetItems returns the items.
	GetItems() []data.Item
	// GetUserDict returns the frequency dictionary of users.
	GetUserDict() *FreqDict
	// GetItemDict returns the frequency dictionary of items.
	GetItemDict() *FreqDict
	// GetUserFeedback returns the (positive) feedback of users.
	GetUserFeedback() [][]int32
	// GetItemFeedback returns the (positive) feedback of items.
	GetItemFeedback() [][]int32
	// SampleUserNegatives samples negative (feedback) for users.
	SampleUserNegatives(excludeSet CFSplit, numCandidates int) [][]int32
}

// CTRSplit is the dataset split for click-through rate prediction.
type CTRSplit interface {
	Count() int
	CountUsers() int
	CountItems() int
	CountUserLabels() int
	CountItemLabels() int
	CountContextLabels() int
	CountPositive() int
	CountNegative() int
	GetIndex() UnifiedIndex
	GetTarget(i int) float32
	Get(i int) ([]int32, []float32, [][]uint16, float32)
	GetItemEmbeddingDim() []int
	GetItemEmbeddingIndex() *Index
}

type Dataset struct {
	timestamp    time.Time
	users        []data.User
	items        []data.Item
	userLabels   *Labels
	itemLabels   *Labels
	userFeedback [][]int32
	itemFeedback [][]int32
	timestamps   [][]time.Time
	negatives    [][]int32
	userDict     *FreqDict
	itemDict     *FreqDict
	numFeedback  atomic.Int64
	categories   map[string]int
}

func NewDataset(timestamp time.Time, userCount, itemCount int) *Dataset {
	return &Dataset{
		timestamp:    timestamp,
		users:        make([]data.User, 0, userCount),
		items:        make([]data.Item, 0, itemCount),
		userLabels:   NewLabels(),
		itemLabels:   NewLabels(),
		userFeedback: make([][]int32, userCount),
		itemFeedback: make([][]int32, itemCount),
		timestamps:   make([][]time.Time, userCount),
		userDict:     NewFreqDict(),
		itemDict:     NewFreqDict(),
		categories:   make(map[string]int),
	}
}

func (d *Dataset) GetTimestamp() time.Time {
	return d.timestamp
}

func (d *Dataset) CountFeedback() int {
	return int(d.numFeedback.Load())
}

func (d *Dataset) GetUsers() []data.User {
	return d.users
}

func (d *Dataset) GetUserDict() *FreqDict {
	return d.userDict
}

func (d *Dataset) CountUsers() int {
	return len(d.users)
}

func (d *Dataset) GetItems() []data.Item {
	return d.items
}

func (d *Dataset) GetItemDict() *FreqDict {
	return d.itemDict
}

func (d *Dataset) CountItems() int {
	return len(d.items)
}

func (d *Dataset) GetUserFeedback() [][]int32 {
	return d.userFeedback
}

func (d *Dataset) GetItemFeedback() [][]int32 {
	return d.itemFeedback
}

func (d *Dataset) GetCategories() map[string]int {
	return d.categories
}

func inverseFrequencies(dict *FreqDict, population int) []float32 {
	idf := make([]float32, dict.Count())
	for i := range dict.Count() {
		idf[i] = math32.Log(1 + float32(population)/float32(dict.Freq(i)))
	}
	return idf
}

// GetUserIDF returns the IDF of users.
//
//	IDF(u) = log(1 + I/freq(u))
//
// I is the number of items.
// freq(u) is the frequency of user u in all feedback.
func (d *Dataset) GetUserIDF() []float32 {
	return inverseFrequencies(d.userDict, len(d.items))
}

// GetItemIDF returns the IDF of items.
//
//	IDF(i) = log(1 + U/freq(i))
//
// U is the number of users.
// freq(i) is the frequency of item i in all feedback.
func (d *Dataset) GetItemIDF() []float32 {
	return inverseFrequencies(d.itemDict, len(d.users))
}

func (d *Dataset) GetUserColumnValuesIDF() []float32 {
	return inverseFrequencies(d.userLabels.values, len(d.users))
}

func (d *Dataset) GetItemColumnValuesIDF() []float32 {
	return inverseFrequencies(d.itemLabels.values, len(d.items))
}

func (d *Dataset) AddUser(user data.User) {
	d.users = append(d.users, data.User{
		UserId:  user.UserId,
		Labels:  d.userLabels.processLabels(user.Labels, ""),
		Comment: user.Comment,
	})
	d.userDict.AddNoCount(user.UserId)
	if len(d.userFeedback) < len(d.users) {
		d.userFeedback = append(d.userFeedback, nil)
	}
	if len(d.timestamps) < len(d.users) {
		d.timestamps = append(d.timestamps, nil)
	}
}

func (d *Dataset) AddItem(item data.Item) {
	d.items = append(d.items, data.Item{
		ItemId:     item.ItemId,
		IsHidden:   item.IsHidden,
		Categories: item.Categories,
		Timestamp:  item.Timestamp,
		Labels:     d.itemLabels.processLabels(item.Labels, ""),
		Comment:    item.Comment,
	})
	d.itemDict.AddNoCount(item.ItemId)
	if len(d.itemFeedback) < len(d.items) {
		d.itemFeedback = append(d.itemFeedback, nil)
	}
	for _, category := range item.Categories {
		d.categories[category]++
	}
}

func (d *Dataset) AddFeedback(userId, itemId string, timestamp time.Time) {
	d.AddFeedbackByIndex(d.userDict.AddNoCount(userId), d.itemDict.AddNoCount(itemId), timestamp)
}

// AddFeedbackByIndex accepts rows concurrently after user and item registration
// is complete. Keep each frequency and its feedback list under the same lock.
func (d *Dataset) AddFeedbackByIndex(userIndex, itemIndex int32, timestamp time.Time) {
	d.itemDict.Lock(itemIndex)
	d.itemDict.cnt[itemIndex]++
	d.itemFeedback[itemIndex] = append(d.itemFeedback[itemIndex], userIndex)
	d.itemDict.Unlock(itemIndex)

	d.userDict.Lock(userIndex)
	d.userDict.cnt[userIndex]++
	d.userFeedback[userIndex] = append(d.userFeedback[userIndex], itemIndex)
	d.timestamps[userIndex] = append(d.timestamps[userIndex], timestamp)
	d.userDict.Unlock(userIndex)
	d.numFeedback.Add(1)
}

func (d *Dataset) SampleUserNegatives(excludeSet CFSplit, numCandidates int) [][]int32 {
	if len(d.negatives) == 0 {
		rng := util.NewRandomGenerator(0)
		d.negatives = make([][]int32, d.CountUsers())
		for userIndex := 0; userIndex < d.CountUsers(); userIndex++ {
			s1 := mapset.NewSet(d.GetUserFeedback()[userIndex]...)
			s2 := mapset.NewSet(excludeSet.GetUserFeedback()[userIndex]...)
			d.negatives[userIndex] = rng.SampleInt32(0, int32(d.CountItems()), numCandidates, s1, s2)
		}
	}
	return d.negatives
}

func (d *Dataset) emptySplit() *Dataset {
	return &Dataset{
		users: d.users, items: d.items,
		userDict: d.userDict, itemDict: d.itemDict,
		userFeedback: make([][]int32, d.CountUsers()),
		itemFeedback: make([][]int32, d.CountItems()),
		timestamps:   make([][]time.Time, d.CountUsers()),
	}
}

// Splits share dictionaries with the source, so copying a row must not increment dictionary frequencies.
func (d *Dataset) appendSplitFeedback(user, item int32, timestamp time.Time) {
	d.userFeedback[user] = append(d.userFeedback[user], item)
	d.itemFeedback[item] = append(d.itemFeedback[item], user)
	d.timestamps[user] = append(d.timestamps[user], timestamp)
	d.numFeedback.Add(1)
}

// SplitCF holds out one random interaction per selected user. A nonpositive
// sample size or one at least as large as the population selects everyone.
func (d *Dataset) SplitCF(numTestUsers int, seed int64) (CFSplit, CFSplit) {
	trainSet, testSet := d.emptySplit(), d.emptySplit()
	rng := util.NewRandomGenerator(seed)
	splitUser := func(user int32, holdOut bool) {
		items := d.userFeedback[user]
		held := -1
		if holdOut && len(items) > 0 {
			held = rng.IntN(len(items))
		}
		for i, item := range items {
			dst := trainSet
			if i == held {
				dst = testSet
			}
			dst.appendSplitFeedback(user, item, d.timestamps[user][i])
		}
	}
	if numTestUsers >= d.CountUsers() || numTestUsers <= 0 {
		for user := range int32(d.CountUsers()) {
			splitUser(user, true)
		}
	} else {
		testUsers := rng.SampleInt32(0, int32(d.CountUsers()), numTestUsers)
		for _, user := range testUsers {
			splitUser(user, true)
		}
		selected := mapset.NewSet(testUsers...)
		for user := range int32(d.CountUsers()) {
			if !selected.Contains(user) {
				splitUser(user, false)
			}
		}
	}
	return trainSet, testSet
}

// SplitLatest holds out each user's most recently touched item. Other signals
// on that item must not leak into the history or use up the shot budget.
func (d *Dataset) SplitLatest(shots int) (CFSplit, CFSplit) {
	trainSet, testSet := d.emptySplit(), d.emptySplit()
	for userIndex := range int32(d.CountUsers()) {
		if len(d.userFeedback[userIndex]) == 0 {
			continue
		}
		idxs := lo.Range(len(d.userFeedback[userIndex]))
		sort.Slice(idxs, func(i, j int) bool {
			a, b := idxs[i], idxs[j]
			if t := d.timestamps[userIndex][a].Compare(d.timestamps[userIndex][b]); t != 0 {
				return t > 0
			}
			// Parallel feedback readers can deliver equal timestamps in either order.
			return d.items[d.userFeedback[userIndex][a]].ItemId < d.items[d.userFeedback[userIndex][b]].ItemId
		})
		target := d.userFeedback[userIndex][idxs[0]]
		testSet.appendSplitFeedback(userIndex, target, d.timestamps[userIndex][idxs[0]])
		seen := map[int32]bool{target: true}
		for _, i := range idxs[1:] {
			if len(trainSet.userFeedback[userIndex]) >= shots {
				break
			}
			itemIndex := d.userFeedback[userIndex][i]
			if seen[itemIndex] {
				continue
			}
			seen[itemIndex] = true
			trainSet.appendSplitFeedback(userIndex, itemIndex, d.timestamps[userIndex][i])
		}
	}
	return trainSet, testSet
}

type Labels struct {
	fields *strutil.Pool
	values *FreqDict
}

func NewLabels() *Labels {
	return &Labels{
		fields: strutil.NewPool(),
		values: NewFreqDict(),
	}
}

func (l *Labels) processLabels(labels any, parent string) any {
	switch typed := labels.(type) {
	case map[string]any:
		o := make(map[string]any)
		for k, v := range typed {
			o[l.fields.Align(k)] = l.processLabels(v, parent+"."+k)
		}
		return o
	case []any:
		if values, ok := floats.FromAny(typed); ok {
			return values
		} else if isSliceOf[string](typed) {
			return lo.Map(typed, func(e any, _ int) ID {
				return ID(l.values.Add(parent + ":" + e.(string)))
			})
		}
		return typed
	case string:
		return ID(l.values.Add(parent + ":" + typed))
	default:
		return labels
	}
}

func isSliceOf[T any](v []any) bool {
	for _, e := range v {
		if _, ok := e.(T); !ok {
			return false
		}
	}
	return true
}

func LoadDataFromBuiltIn(dataSetName string) (*Dataset, *Dataset, error) {
	trainFilePath, testFilePath, err := model.LocateBuiltInDataset(dataSetName, model.FormatNCF)
	if err != nil {
		return nil, nil, err
	}
	train, err := loadTrain(trainFilePath)
	if err != nil {
		return nil, nil, err
	}
	test := NewDataset(train.GetTimestamp(), 0, 0)
	test.users, test.items = train.users, train.items
	test.userDict, test.itemDict = train.userDict, train.itemDict
	test.userFeedback = make([][]int32, len(train.userFeedback))
	test.itemFeedback = make([][]int32, len(train.itemFeedback))
	test.timestamps = make([][]time.Time, len(train.userFeedback))
	test.negatives = make([][]int32, len(train.userFeedback))
	err = loadTest(test, testFilePath)
	if err != nil {
		return nil, nil, err
	}
	return train, test, nil
}

func loadTrain(path string) (*Dataset, error) {
	dataset := NewDataset(time.Now(), 0, 0)
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := scanner.Text()
		fields := strings.Split(line, "\t")
		userId, err := util.ParseInt[int32](fields[0])
		if err != nil {
			return nil, err
		}
		for i := dataset.userDict.Count(); i <= userId; i++ {
			dataset.AddUser(data.User{UserId: util.FormatInt(i)})
		}
		itemId, err := util.ParseInt[int32](fields[1])
		if err != nil {
			return nil, err
		}
		for i := dataset.itemDict.Count(); i <= itemId; i++ {
			dataset.AddItem(data.Item{ItemId: util.FormatInt(i)})
		}
		dataset.AddFeedback(fields[0], fields[1], time.Time{})
	}
	return dataset, scanner.Err()
}

func loadTest(dataset *Dataset, path string) error {
	file, err := os.Open(path)
	if err != nil {
		return errors.WithStack(err)
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := scanner.Text()
		fields := strings.Split(line, "\t")
		positive, negatives := fields[0], fields[1:]
		if positive[0] != '(' || positive[len(positive)-1] != ')' {
			return fmt.Errorf("wrong foramt: %v", line)
		}
		positive = positive[1 : len(positive)-1]
		fields = strings.Split(positive, ",")
		dataset.AddFeedback(fields[0], fields[1], time.Time{})
		userId, err := strconv.Atoi(fields[0])
		if err != nil {
			return err
		}
		dataset.negatives[userId] = make([]int32, len(negatives))
		for i, negative := range negatives {
			dataset.negatives[userId][i] = dataset.itemDict.Add(negative)
		}
	}
	return scanner.Err()
}
