// Copyright 2026 gorse Project Authors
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

package main

import (
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"sync"

	mapset "github.com/deckarep/golang-set/v2"
	"github.com/gorse-io/gorse/common/log"
	"github.com/gorse-io/gorse/common/parallel"
	"github.com/gorse-io/gorse/config"
	"github.com/gorse-io/gorse/dataset"
	"github.com/gorse-io/gorse/logics"
	"github.com/gorse-io/gorse/master"
	"github.com/gorse-io/gorse/model/ctr"
	"github.com/gorse-io/gorse/storage/data"
	"github.com/olekukonko/tablewriter"
	"github.com/samber/lo"
	"github.com/spf13/cobra"

	"go.uber.org/zap"
)

var rootCmd = &cobra.Command{
	Use:   "gorse-bench",
	Short: "Gorse command line tool",
	Run: func(cmd *cobra.Command, args []string) {
		_ = cmd.Help()
	},
}

func openBenchmarkMaster(cmd *cobra.Command) *master.Master {
	configPath, _ := cmd.Flags().GetString("config")
	cfg, err := config.LoadConfig(configPath)
	if err != nil {
		log.Logger().Fatal("failed to load config", zap.Error(err))
	}
	m := master.NewMaster(cfg, os.TempDir(), false, configPath)
	m.DataClient, err = data.Open(cfg.Database.DataStore, cfg.Database.DataTablePrefix,
		cfg.Database.StorageOptions(cfg.Database.DataStore)...)
	if err != nil {
		log.Logger().Fatal("failed to open data client", zap.Error(err))
	}
	return m
}

func loadBenchmarkData(ctx context.Context, m *master.Master, reader data.Database) (*ctr.Dataset, *dataset.Dataset, error) {
	source := &m.Config.Recommend.DataSource
	evaluator := master.NewOnlineEvaluator(source.PositiveFeedbackTypes, source.ReadFeedbackTypes)
	return m.LoadDataFromDatabase(ctx, reader, source.PositiveFeedbackTypes,
		source.NegativeFeedbackTypes, source.ReadFeedbackTypes, source.ItemTTL,
		source.PositiveFeedbackTTL, evaluator, nil)
}

var benchRerankerCmd = &cobra.Command{
	Use:   "reranker",
	Short: "Benchmark reranker models for ranking",
	RunE: func(cmd *cobra.Command, args []string) error {
		jobs, _ := cmd.Flags().GetInt("jobs")
		if jobs < 1 {
			return errors.New("jobs must be positive")
		}
		m := openBenchmarkMaster(cmd)
		defer m.DataClient.Close()
		cfg := m.Config
		dataset, cfDataset, err := loadBenchmarkData(cmd.Context(), m, m.DataClient)
		if err != nil {
			log.Logger().Fatal("failed to load dataset", zap.Error(err))
		}

		// Split dataset
		train, test := dataset.SplitByUserTime(0.2)

		table := tablewriter.NewWriter(os.Stdout)
		table.Header([]string{"", "#interactions", "#positive", "#negative"})
		lo.Must0(table.Bulk([][]string{
			{"total", strconv.Itoa(dataset.Count()), strconv.Itoa(dataset.PositiveCount), strconv.Itoa(dataset.NegativeCount)},
			{"train", strconv.Itoa(train.Count()), strconv.Itoa(train.PositiveCount), strconv.Itoa(train.NegativeCount)},
			{"test", strconv.Itoa(test.Count()), strconv.Itoa(test.PositiveCount), strconv.Itoa(test.NegativeCount)},
		}))
		lo.Must0(table.Render())

		exportUserAUC, _ := cmd.Flags().GetBool("user-auc")
		afm, reranker, err := compareRankers(
			func() (float64, error) { return EvaluateAFM(cfg, train, test, jobs, exportUserAUC) },
			func() (float64, error) {
				return EvaluateReranker(cfg, train, test, cfDataset.GetItems(), jobs, exportUserAUC)
			},
		)
		if err != nil {
			return err
		}
		table = tablewriter.NewWriter(os.Stdout)
		table.Header([]string{"Ranker", "GAUC"})
		lo.Must0(table.Bulk([][]string{
			{"AFM", strconv.FormatFloat(afm, 'f', 4, 32)},
			{cfg.Recommend.Ranker.RerankerAPI.Model, strconv.FormatFloat(reranker, 'f', 4, 32)},
		}))
		return table.Render()
	},
}

func compareRankers(afm, reranker func() (float64, error)) (float64, float64, error) {
	var afmScore float64
	var afmErr error
	done := make(chan struct{})
	go func() { defer close(done); afmScore, afmErr = afm() }()
	rerankerScore, rerankerErr := reranker()
	<-done
	return afmScore, rerankerScore, errors.Join(afmErr, rerankerErr)
}

type gauc struct {
	mu     sync.Mutex
	sum    float64
	count  int
	file   *os.File
	writer *csv.Writer
	err    error
}

func newGAUC(name string, export bool) (*gauc, error) {
	g := &gauc{}
	if export {
		file, err := os.Create(name + ".csv")
		if err != nil {
			return nil, err
		}
		g.file = file
		g.writer = csv.NewWriter(file)
		g.err = g.writer.Write([]string{"Feedback", "Candidates", "AUC"})
	}
	return g, nil
}

func (g *gauc) add(feedback, candidates int, auc float32) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.sum += float64(auc) * float64(candidates)
	g.count += candidates
	if g.writer != nil && g.err == nil {
		g.err = g.writer.Write([]string{strconv.Itoa(feedback), strconv.Itoa(candidates), fmt.Sprintf("%.4f", auc)})
	}
}

func (g *gauc) finish() (float64, error) {
	if g.writer != nil {
		g.writer.Flush()
		if err := errors.Join(g.err, g.writer.Error(), g.file.Close()); err != nil {
			return 0, err
		}
	}
	if g.count == 0 {
		return 0, errors.New("cannot calculate GAUC: no users with usable rankings")
	}
	return g.sum / float64(g.count), nil
}

func EvaluateAFM(cfg *config.Config, train, test *ctr.Dataset, jobs int, exportUserAUC bool) (float64, error) {
	ml := ctr.NewAFM(nil)
	ml.Fit(context.Background(), train, test,
		ctr.NewFitConfig().
			SetVerbose(10).
			SetJobs(jobs).
			SetPatience(10))

	feedbackCount := make(map[int32]int)
	for i := 0; i < train.Count(); i++ {
		indices, _, _, target := train.Get(i)
		if target > 0 {
			userIndex := indices[0]
			feedbackCount[userIndex]++
		}
	}

	var features []lo.Tuple2[[]int32, []float32]
	var embeddings [][][]uint16
	positives := make(map[int32][]int)
	negatives := make(map[int32][]int)
	for i := 0; i < test.Count(); i++ {
		indices, values, embedding, target := test.Get(i)
		features = append(features, lo.Tuple2[[]int32, []float32]{A: indices, B: values})
		embeddings = append(embeddings, embedding)
		userIndex := indices[0]
		if target > 0 {
			positives[userIndex] = append(positives[userIndex], i)
		} else {
			negatives[userIndex] = append(negatives[userIndex], i)
		}
	}
	predictions := ml.BatchInternalPredict(features, embeddings, jobs)

	score, err := newGAUC("AFM", exportUserAUC)
	if err != nil {
		return 0, err
	}
	for userIndex, posIndices := range positives {
		negIndices := negatives[userIndex]
		if len(negIndices) == 0 || feedbackCount[userIndex] == 0 || feedbackCount[userIndex] > cfg.Recommend.ContextSize {
			continue
		}
		var posPredictions, negPredictions []float32
		for _, posIndex := range posIndices {
			posPredictions = append(posPredictions, predictions[posIndex])
		}
		for _, negIndex := range negIndices {
			negPredictions = append(negPredictions, predictions[negIndex])
		}
		userAUC := ctr.AUC(posPredictions, negPredictions)
		score.add(feedbackCount[userIndex], len(posIndices)+len(negIndices), userAUC)
	}
	return score.finish()
}

func EvaluateReranker(cfg *config.Config, train, test *ctr.Dataset, items []data.Item, jobs int, exportUserAUC bool) (float64, error) {
	chat, err := logics.NewChatReranker(
		cfg.Recommend.Ranker.RerankerAPI,
		cfg.Recommend.Ranker.QueryTemplate,
		cfg.Recommend.Ranker.DocumentTemplate,
	)
	if err != nil {
		return 0, fmt.Errorf("failed to create chat ranker: %w", err)
	}

	feedbacks := make(map[int32][]*logics.FeedbackItem)
	for i := 0; i < train.Count(); i++ {
		indices, _, _, target := train.Get(i)
		if target <= 0 {
			continue
		}
		userIndex := indices[0]
		itemIndex := indices[1] - int32(train.CountUsers())
		feedbacks[userIndex] = append(feedbacks[userIndex], &logics.FeedbackItem{
			Item: items[itemIndex],
		})
	}

	positives := make(map[int32][]int32)
	negatives := make(map[int32][]int32)
	for i := 0; i < test.Count(); i++ {
		indices, _, _, target := test.Get(i)
		userIndex := indices[0]
		itemIndex := indices[1] - int32(test.CountUsers())
		if target > 0 {
			positives[userIndex] = append(positives[userIndex], itemIndex)
		} else {
			negatives[userIndex] = append(negatives[userIndex], itemIndex)
		}
	}

	score, err := newGAUC(cfg.Recommend.Ranker.RerankerAPI.Model, exportUserAUC)
	if err != nil {
		return 0, err
	}
	err = parallel.ForEach(context.Background(), slices.Collect(maps.Keys(positives)), jobs, func(_ int, userIndex int32) {
		posIndices := positives[userIndex]
		negIndices := negatives[userIndex]
		if len(negIndices) == 0 {
			return
		}
		candidates := make([]*data.Item, 0, len(posIndices)+len(negIndices))
		positiveItems := mapset.NewSet[string]()
		negativeItems := mapset.NewSet[string]()
		for _, negIndex := range negIndices {
			item := items[negIndex]
			candidates = append(candidates, &item)
			negativeItems.Add(item.ItemId)
		}
		for _, posIndex := range posIndices {
			item := items[posIndex]
			candidates = append(candidates, &item)
			positiveItems.Add(item.ItemId)
		}
		feedback := feedbacks[int32(userIndex)]
		if len(feedback) == 0 || len(feedback) > cfg.Recommend.ContextSize {
			return
		}
		result, err := chat.Rank(context.Background(), &data.User{}, feedback, candidates)
		if err != nil {
			log.Logger().Error("failed to rank items for user", zap.Int32("user_index", userIndex), zap.Error(err))
			return
		}
		var posPredictions, negPredictions []float32
		for _, item := range result {
			if positiveItems.Contains(item.Id) {
				posPredictions = append(posPredictions, float32(item.Score))
			} else if negativeItems.Contains(item.Id) {
				negPredictions = append(negPredictions, float32(item.Score))
			}
		}
		if len(posPredictions) == 0 || len(negPredictions) == 0 {
			return
		}
		score.add(len(feedback), len(posIndices)+len(negIndices), ctr.AUC(posPredictions, negPredictions))
	})
	value, finishErr := score.finish()
	return value, errors.Join(err, finishErr)
}

var benchEmbeddingCmd = &cobra.Command{
	Use:   "embedding",
	Short: "Compare Euclidean weights and cosine on the same item embeddings and samples",
	Long:  "Compare Euclidean weights and cosine against up to 99 sampled negatives per user. Each candidate is scored against every history item, without serving-time neighbor cutoffs or reranking.",
	Run: func(cmd *cobra.Command, args []string) {
		shots, _ := cmd.Flags().GetInt("shots")
		embeddingColumn, _ := cmd.Flags().GetString("embedding-column")
		textColumn, _ := cmd.Flags().GetString("text-column")
		topK, _ := cmd.Flags().GetInt("top")
		jobs, _ := cmd.Flags().GetInt("jobs")
		if err := validateEmbeddingArgs(embeddingColumn, textColumn, shots, topK, jobs); err != nil {
			log.Logger().Fatal("invalid embedding arguments", zap.Error(err))
		}

		m := openBenchmarkMaster(cmd)
		defer m.DataClient.Close()
		cfg := m.Config
		var err error
		reader := m.DataClient
		var source *textSource
		if textColumn != "" {
			source, err = newTextSource(reader, textColumn)
			if err != nil {
				log.Logger().Fatal("failed to compile text expression", zap.Error(err))
			}
			reader = source
		}
		_, dataset, err := loadBenchmarkData(cmd.Context(), m, reader)
		if err != nil {
			log.Logger().Fatal("failed to load dataset", zap.Error(err))
		}

		// Override config
		if cmd.Flags().Changed("embedding-model") {
			cfg.OpenAI.EmbeddingModel = cmd.Flag("embedding-model").Value.String()
		}
		if cmd.Flags().Changed("embedding-dimensions") {
			cfg.OpenAI.EmbeddingDimensions, _ = cmd.Flags().GetInt("embedding-dimensions")
		}

		train, test := dataset.SplitLatest(shots)

		table := tablewriter.NewWriter(os.Stdout)
		table.Header([]string{"", "#users", "#items", "#interactions"})
		lo.Must0(table.Bulk([][]string{
			{"total", strconv.Itoa(dataset.CountUsers()), strconv.Itoa(dataset.CountItems()), strconv.Itoa(dataset.CountFeedback())},
			{"train", strconv.Itoa(train.CountUsers()), strconv.Itoa(train.CountItems()), strconv.Itoa(train.CountFeedback())},
			{"test", strconv.Itoa(test.CountUsers()), strconv.Itoa(test.CountItems()), strconv.Itoa(test.CountFeedback())},
		}))
		lo.Must0(table.Render())

		var embeddings *embeddingSet
		var samples []embeddingSample
		label := embeddingColumn
		if source != nil {
			label = cfg.OpenAI.EmbeddingModel
			samples = sampleEmbeddings(dataset, train, test, func(i int) bool { return source.texts[i] != "" })
			bits, requested, genErr := source.generate(cmd.Context(), cfg.OpenAI, samples, jobs)
			if genErr != nil {
				log.Logger().Fatal("failed to generate embeddings", zap.Error(genErr))
			}
			embeddings, err = prepareEmbeddings(bits, requested, 0)
		} else {
			embeddings, err = storedEmbeddings(cmd.Context(), test.GetItems(), embeddingColumn, jobs)
			if err == nil {
				samples = sampleEmbeddings(dataset, train, test, func(i int) bool { return embeddings.items[i].values != nil })
			}
		}
		if err != nil {
			log.Logger().Fatal("failed to load embeddings", zap.Error(err))
		}
		evaluation, err := compareEmbeddings(cmd.Context(), embeddings.items, samples, topK, jobs)
		if err != nil {
			log.Logger().Fatal("failed to compare embeddings", zap.Error(err))
		}
		fmt.Printf("%s (%d dimensions), %d/%d usable embeddings (%d invalid)\n", label, embeddings.dim, embeddings.usable, embeddings.attempted, embeddings.invalid)
		candidates := strconv.Itoa(evaluation.minCandidates)
		if evaluation.minCandidates != evaluation.maxCandidates {
			candidates += " to " + strconv.Itoa(evaluation.maxCandidates)
		}
		fmt.Printf("%d/%d users evaluated, %d missing targets, %s candidates per user\n",
			evaluation.users, test.CountUsers(), evaluation.missingTargets, candidates)
		table = tablewriter.NewWriter(os.Stdout)
		table.Header([]string{"Score", fmt.Sprintf("NDCG@%d", topK), fmt.Sprintf("Precision@%d", topK), fmt.Sprintf("Recall@%d", topK)})
		for i, label := range []string{"Euclidean 1/(1+d²)", "Cosine"} {
			score := evaluation.scores[i]
			lo.Must0(table.Append([]string{label, fmt.Sprintf("%.4f", score.NDCG), fmt.Sprintf("%.4f", score.Precision), fmt.Sprintf("%.4f", score.Recall)}))
		}
		lo.Must0(table.Render())
	},
}

func init() {
	rootCmd.PersistentFlags().StringP("config", "c", "", "Path to configuration file")
	rootCmd.PersistentFlags().IntP("jobs", "j", runtime.NumCPU(), "Number of jobs to run in parallel")
	rootCmd.AddCommand(benchRerankerCmd)
	rootCmd.AddCommand(benchEmbeddingCmd)
	benchRerankerCmd.PersistentFlags().Bool("user-auc", false, "Export user-level AUC scores to CSV file")
	benchEmbeddingCmd.PersistentFlags().IntP("top", "k", 10, "Number of top items to evaluate for each user")
	benchEmbeddingCmd.PersistentFlags().IntP("shots", "s", math.MaxInt, "Number of shots for each user")
	benchEmbeddingCmd.PersistentFlags().Int("embedding-dimensions", 0, "Embedding dimensions")
	benchEmbeddingCmd.PersistentFlags().String("embedding-model", "", "Embedding model")
	benchEmbeddingCmd.PersistentFlags().String("embedding-column", "", "Expression for an item embedding, e.g. item.Labels.embedding")
	benchEmbeddingCmd.PersistentFlags().String("text-column", "", "Expression for text to embed, e.g. item.Labels.title")
}

func main() {
	if err := rootCmd.Execute(); err != nil {
		log.Logger().Fatal("failed to execute command", zap.Error(err))
	}
}
