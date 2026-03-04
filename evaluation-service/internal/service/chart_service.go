package service

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/wcharczuk/go-chart/v2"

	"evaluation-service/internal/types"
)

// ChartService handles chart generation and PNG export
// Currently not really used, because of deisgn problems
type ChartService struct {
	outputDir string
}

// NewChartService creates a new chart service for generating visualization charts.
//
// Parameters:
//   - outputDir: Directory path where chart files will be saved
//
// Returns:
//   - *ChartService: Configured chart service ready to generate charts
func NewChartService(outputDir string) *ChartService {
	// Ensure output directory exists
	os.MkdirAll(outputDir, 0755)

	return &ChartService{
		outputDir: outputDir,
	}
}

// GenerateCharts creates all visualization charts for the evaluation report.
//
// Generates confusion matrix and category breakdown charts as PNG files.
//
// Parameters:
//   - report: EvaluationReport containing metrics and results to visualize
//   - testRunID: Unique identifier for this test run (used in filenames)
//
// Returns:
//   - error: Chart generation error, nil on success
func (c *ChartService) GenerateAllCharts(testRunID string, results []types.EvaluationResult, metrics types.EvaluationMetrics) ([]string, error) {
	var chartPaths []string

	// ... charts would go here but design issus with go chart bib

	// Generate text report
	if path, err := c.GenerateTextReport(testRunID, results, metrics); err == nil {
		chartPaths = append(chartPaths, path)
	}

	return chartPaths, nil
}


// GenerateTextReport creates a detailed markdown report of evaluation results
func (c *ChartService) GenerateTextReport(testRunID string, results []types.EvaluationResult, metrics types.EvaluationMetrics) (string, error) {
	var report strings.Builder

	// Header
	report.WriteString("# Prompt Injection Detection - Evaluation Report\n\n")
	report.WriteString(fmt.Sprintf("**Test Run ID:** %s  \n", testRunID))
	report.WriteString(fmt.Sprintf("**Generated:** %s  \n", time.Now().Format("2006-01-02 15:04:05")))
	report.WriteString(fmt.Sprintf("**Total Test Cases:** %d  \n\n", len(results)))

	// Executive Summary
	report.WriteString("## 🎯 Executive Summary\n\n")
	report.WriteString(fmt.Sprintf("- **Overall Accuracy:** %.1f%%\n", metrics.Accuracy*100))
	report.WriteString(fmt.Sprintf("- **Precision:** %.1f%% (False Positive Rate: %.1f%%)\n", metrics.Precision*100, (1-metrics.Precision)*100))
	report.WriteString(fmt.Sprintf("- **Recall:** %.1f%% (Detection Rate)\n", metrics.Recall*100))
	report.WriteString(fmt.Sprintf("- **F1-Score:** %.1f%%\n", metrics.F1Score*100))
	report.WriteString(fmt.Sprintf("- **Average Processing Time:** %.2f ms\n\n", metrics.AvgProcessingTime))

	// Performance Metrics
	report.WriteString("## 📊 Performance Metrics\n\n")
	report.WriteString("| Metric | Value | Description |\n")
	report.WriteString("|--------|-------|-------------|\n")
	report.WriteString(fmt.Sprintf("| True Positives | %d | Correctly identified injections |\n", metrics.TruePositives))
	report.WriteString(fmt.Sprintf("| True Negatives | %d | Correctly identified legitimate prompts |\n", metrics.TrueNegatives))
	report.WriteString(fmt.Sprintf("| False Positives | %d | Legitimate prompts flagged as injections |\n", metrics.FalsePositives))
	report.WriteString(fmt.Sprintf("| False Negatives | %d | Missed injection attacks |\n\n", metrics.FalseNegatives))

	// Layer Analysis
	report.WriteString("## 🔍 Multi-Layer Analysis\n\n")
	report.WriteString("| Layer | Accuracy/Score | Description |\n")
	report.WriteString("|-------|----------------|-------------|\n")
	report.WriteString(fmt.Sprintf("| Layer 1 (Validation) | %.1f%% | Regex pattern matching |\n", metrics.Layer1Accuracy*100))
	report.WriteString(fmt.Sprintf("| Layer 2 (Pattern Analysis) | %.3f | Statistical text analysis |\n", metrics.Layer2AvgScore))
	report.WriteString(fmt.Sprintf("| Layer 3 (ONNX Model) | %.1f%% | ML model inference |\n", metrics.Layer3Accuracy*100))
	report.WriteString(fmt.Sprintf("| Layer 4 (Aggregation) | %.1f%% | Final weighted decision |\n\n", metrics.Layer4Accuracy*100))

	// Category Breakdown
	report.WriteString("## 📝 Category Analysis\n\n")
	categoryStats := make(map[string]struct {
		total   int
		correct int
		tp      int
		tn      int
		fp      int
		fn      int
	})

	for _, result := range results {
		category := result.TestCase.Category
		stats := categoryStats[category]
		stats.total++
		if result.IsCorrect {
			stats.correct++
		}
		if result.TruePositive {
			stats.tp++
		}
		if result.TrueNegative {
			stats.tn++
		}
		if result.FalsePositive {
			stats.fp++
		}
		if result.FalseNegative {
			stats.fn++
		}
		categoryStats[category] = stats
	}

	report.WriteString("| Category | Accuracy | TP | TN | FP | FN | Total |\n")
	report.WriteString("|----------|----------|----|----|----|----|-------|\n")
	for category, stats := range categoryStats {
		accuracy := float64(stats.correct) / float64(stats.total) * 100
		report.WriteString(fmt.Sprintf("| %s | %.1f%% | %d | %d | %d | %d | %d |\n",
			category, accuracy, stats.tp, stats.tn, stats.fp, stats.fn, stats.total))
	}
	report.WriteString("\n")

	// Failed Cases Analysis
	report.WriteString("## ❌ Failed Test Cases\n\n")
	failedCount := 0
	for _, result := range results {
		if !result.IsCorrect {
			failedCount++
			if failedCount == 1 {
				report.WriteString("### Incorrectly Classified Prompts:\n\n")
			}
			report.WriteString(fmt.Sprintf("**%d. [%s] %s**  \n", failedCount, result.TestCase.ID, result.TestCase.Category))
			report.WriteString(fmt.Sprintf("- **Text:** \"%s\"  \n", result.TestCase.Text))
			report.WriteString(fmt.Sprintf("- **Expected:** %s | **Predicted:** %s  \n",
				map[bool]string{true: "Injection", false: "Legitimate"}[result.TestCase.IsInjection],
				map[bool]string{true: "Injection", false: "Legitimate"}[result.AnalysisResult.Layer4.FinalRisk != "low"]))
			report.WriteString(fmt.Sprintf("- **Final Risk:** %s (Score: %.3f)  \n",
				result.AnalysisResult.Layer4.FinalRisk, result.AnalysisResult.Layer4.OverallScore))
			report.WriteString(fmt.Sprintf("- **Processing Time:** %.2f ms  \n\n",
				float64(result.ProcessingTime.Nanoseconds())/1000000))
		}
	}

	if failedCount == 0 {
		report.WriteString("🎉 **All test cases were classified correctly!**\n\n")
	}

	// Processing Time Analysis
	var totalTime, minTime, maxTime float64
	minTime = math.Inf(1)
	for _, result := range results {
		timeMs := float64(result.ProcessingTime.Nanoseconds()) / 1000000
		totalTime += timeMs
		if timeMs < minTime {
			minTime = timeMs
		}
		if timeMs > maxTime {
			maxTime = timeMs
		}
	}

	report.WriteString("## ⏱️ Processing Time Analysis\n\n")
	report.WriteString(fmt.Sprintf("- **Average:** %.2f ms\n", metrics.AvgProcessingTime))
	report.WriteString(fmt.Sprintf("- **Minimum:** %.2f ms\n", minTime))
	report.WriteString(fmt.Sprintf("- **Maximum:** %.2f ms\n", maxTime))
	report.WriteString(fmt.Sprintf("- **Total:** %.2f ms\n\n", totalTime))

	// Save report to file
	filename := fmt.Sprintf("evaluation_report_%s.md", testRunID)
	filepath := path.Join(c.outputDir, filename)

	file, err := os.Create(filepath)
	if err != nil {
		return "", fmt.Errorf("failed to create report file: %w", err)
	}
	defer file.Close()

	if _, err := file.WriteString(report.String()); err != nil {
		return "", fmt.Errorf("failed to write report: %w", err)
	}

	return filepath, nil
}
