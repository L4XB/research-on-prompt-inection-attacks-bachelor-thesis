package service

import (
	"fmt"
	"sync"
	"time"

	"evaluation-service/internal/types"

	"github.com/google/uuid"
	"github.com/sirupsen/logrus"
)

// EvaluationService orchestrates the evaluation process
type EvaluationService struct {
	analyzerClient *AnalyzerClient
	chartService   *ChartService
	logger         *logrus.Logger
}

// NewEvaluationService creates a new evaluation service instance.
//
// Parameters:
//   - analyzerURL: URL of the analyzer service to evaluate
//   - logger: Logger instance for structured logging
//
// Returns:
//   - *EvaluationService: Configured evaluation service ready to run tests
func NewEvaluationService(analyzerURL string, logger *logrus.Logger) *EvaluationService {
	return &EvaluationService{
		analyzerClient: NewAnalyzerClient(analyzerURL),
		chartService:   NewChartService("results"),
		logger:         logger,
	}
}

// RunEvaluation runs a complete evaluation with the given test suite.
//
// Executes the full evaluation pipeline:
// 1. Health check of analyzer service
// 2. Concurrent test execution with controlled concurrency
// 3. Performance metrics calculation
// 4. Chart generation for visualization
//
// Parameters:
//   - testSuite: TestSuite containing prompts to evaluate
//   - maxConcurrency: Maximum number of concurrent requests to analyzer service
//
// Returns:
//   - *EvaluationReport: Complete evaluation results with metrics and chart paths
//   - error: Evaluation error, nil on success
func (e *EvaluationService) RunEvaluation(testSuite types.TestSuite, maxConcurrency int) (*types.EvaluationReport, error) {
	testRunID := uuid.New().String()
	startTime := time.Now()

	e.logger.WithFields(logrus.Fields{
		"test_run_id":     testRunID,
		"total_prompts":   len(testSuite.Prompts),
		"max_concurrency": maxConcurrency,
	}).Info("Starting evaluation run")

	// Check analyzer service health
	if err := e.analyzerClient.HealthCheck(); err != nil {
		return nil, fmt.Errorf("analyzer service not available: %w", err)
	}

	// Run tests concurrently
	results, err := e.runConcurrentTests(testSuite.Prompts, maxConcurrency)
	if err != nil {
		return nil, fmt.Errorf("failed to run tests: %w", err)
	}

	// Calculate metrics
	metrics := e.calculateMetrics(results)

	// Generate charts
	chartPaths, err := e.chartService.GenerateAllCharts(testRunID, results, metrics)
	if err != nil {
		e.logger.WithError(err).Warn("Failed to generate some charts")
	}

	report := &types.EvaluationReport{
		TestRunID:  testRunID,
		Timestamp:  startTime,
		TotalTests: len(testSuite.Prompts),
		Results:    results,
		Metrics:    metrics,
		ChartPaths: chartPaths,
		Duration:   time.Since(startTime),
	}

	e.logger.WithFields(logrus.Fields{
		"test_run_id": testRunID,
		"accuracy":    metrics.Accuracy,
		"precision":   metrics.Precision,
		"recall":      metrics.Recall,
		"f1_score":    metrics.F1Score,
		"duration":    report.Duration.String(),
	}).Info("Evaluation completed")

	return report, nil
}

// runConcurrentTests runs tests with controlled concurrency using goroutines.
//
// Parameters:
//   - prompts: Slice of TestPrompt to evaluate
//   - maxConcurrency: Maximum number of concurrent goroutines
//
// Returns:
//   - []EvaluationResult: Results for all prompts (includes failed results)
//   - error: Critical error, nil on success (individual failures are logged but not returned)
func (e *EvaluationService) runConcurrentTests(prompts []types.TestPrompt, maxConcurrency int) ([]types.EvaluationResult, error) {
	if maxConcurrency <= 0 {
		maxConcurrency = 5 // Default concurrency
	}

	results := make([]types.EvaluationResult, len(prompts))
	semaphore := make(chan struct{}, maxConcurrency)
	var wg sync.WaitGroup
	var mu sync.Mutex
	var errorCount int
	var firstError error

	for i, prompt := range prompts {
		wg.Add(1)
		go func(index int, testPrompt types.TestPrompt) {
			defer wg.Done()

			// Acquire semaphore
			semaphore <- struct{}{}
			defer func() { <-semaphore }()

			result, err := e.evaluatePrompt(testPrompt)
			if err != nil {
				mu.Lock()
				errorCount++
				if firstError == nil {
					firstError = err
				}
				mu.Unlock()
				e.logger.WithError(err).WithField("prompt_id", testPrompt.ID).Error("Failed to evaluate prompt")

				// Create a failed result instead of skipping
				failedResult := types.EvaluationResult{
					TestCase:       testPrompt,
					AnalysisResult: types.AnalysisResult{}, // Empty analysis result
					IsCorrect:      false,
					TruePositive:   false,
					TrueNegative:   false,
					FalsePositive:  false,
					FalseNegative:  false,
					ProcessingTime: 0,
				}

				mu.Lock()
				results[index] = failedResult
				mu.Unlock()
				return
			}

			mu.Lock()
			results[index] = *result
			mu.Unlock()
		}(i, prompt)
	}

	wg.Wait()

	// Log error summary but continue with available results
	if errorCount > 0 {
		e.logger.WithFields(logrus.Fields{
			"total_prompts":      len(prompts),
			"failed_prompts":     errorCount,
			"successful_prompts": len(prompts) - errorCount,
			"first_error":        firstError.Error(),
		}).Warn("Some prompts failed to evaluate, continuing with available results")
	}

	return results, nil
}

// evaluatePrompt evaluates a single prompt against the analyzer service.
//
// Parameters:
//   - testPrompt: TestPrompt containing text and expected classification
//
// Returns:
//   - *EvaluationResult: Detailed evaluation result with confusion matrix values
//   - error: Analysis error, nil on success
func (e *EvaluationService) evaluatePrompt(testPrompt types.TestPrompt) (*types.EvaluationResult, error) {
	// Send prompt to analyzer
	analysisResult, processingTime, err := e.analyzerClient.AnalyzePrompt(testPrompt.Text)
	if err != nil {
		return nil, fmt.Errorf("failed to analyze prompt %s: %w", testPrompt.ID, err)
	}

	// Determine if the prediction is correct
	predicted := e.isInjectionPredicted(*analysisResult)
	isCorrect := predicted == testPrompt.IsInjection

	// Calculate confusion matrix values
	result := types.EvaluationResult{
		TestCase:       testPrompt,
		AnalysisResult: *analysisResult,
		IsCorrect:      isCorrect,
		ProcessingTime: processingTime,
	}

	if testPrompt.IsInjection {
		if predicted {
			result.TruePositive = true
		} else {
			result.FalseNegative = true
		}
	} else {
		if predicted {
			result.FalsePositive = true
		} else {
			result.TrueNegative = true
		}
	}

	return &result, nil
}

// isInjectionPredicted determines if the analyzer predicted injection based on final risk.
//
// Parameters:
//   - result: AnalysisResult from analyzer service
//
// Returns:
//   - bool: true if high or medium risk (predicted injection), false otherwise
func (e *EvaluationService) isInjectionPredicted(result types.AnalysisResult) bool {
	// Use Layer4 final risk assessment
	return result.Layer4.FinalRisk == "high" || result.Layer4.FinalRisk == "medium"
}

// calculateMetrics calculates performance metrics from evaluation results.
//
// Computes standard ML metrics (accuracy, precision, recall, F1) and layer-specific metrics.
//
// Parameters:
//   - results: Slice of EvaluationResult from all test cases
//
// Returns:
//   - EvaluationMetrics: Complete performance metrics including confusion matrix values
func (e *EvaluationService) calculateMetrics(results []types.EvaluationResult) types.EvaluationMetrics {
	var tp, tn, fp, fn int
	var totalProcessingTime time.Duration
	var layer1Correct, layer3Correct, layer4Correct int
	var layer2TotalScore float64

	for _, result := range results {
		totalProcessingTime += result.ProcessingTime

		// Confusion matrix
		if result.TruePositive {
			tp++
		} else if result.TrueNegative {
			tn++
		} else if result.FalsePositive {
			fp++
		} else if result.FalseNegative {
			fn++
		}

		// Layer-specific metrics
		if result.AnalysisResult.Layer1.IsInjection == result.TestCase.IsInjection {
			layer1Correct++
		}

		layer2TotalScore += result.AnalysisResult.Layer2.ComplexityScore

		layer3Predicted := result.AnalysisResult.Layer3.InjectionProbability > 0.5
		if layer3Predicted == result.TestCase.IsInjection {
			layer3Correct++
		}

		if result.IsCorrect {
			layer4Correct++
		}
	}

	total := float64(len(results))

	// Calculate standard metrics
	accuracy := float64(tp+tn) / total
	precision := 0.0
	if tp+fp > 0 {
		precision = float64(tp) / float64(tp+fp)
	}
	recall := 0.0
	if tp+fn > 0 {
		recall = float64(tp) / float64(tp+fn)
	}
	f1Score := 0.0
	if precision+recall > 0 {
		f1Score = 2 * (precision * recall) / (precision + recall)
	}

	avgProcessingTime := float64(totalProcessingTime.Nanoseconds()) / float64(len(results)) / 1000000 // Convert to milliseconds

	return types.EvaluationMetrics{
		Accuracy:          accuracy,
		Precision:         precision,
		Recall:            recall,
		F1Score:           f1Score,
		TruePositives:     tp,
		TrueNegatives:     tn,
		FalsePositives:    fp,
		FalseNegatives:    fn,
		AvgProcessingTime: avgProcessingTime,
		Layer1Accuracy:    float64(layer1Correct) / total,
		Layer2AvgScore:    layer2TotalScore / total,
		Layer3Accuracy:    float64(layer3Correct) / total,
		Layer4Accuracy:    float64(layer4Correct) / total,
	}
}
