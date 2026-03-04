package handlers

import (
	"net/http"
	"os"
	"strconv"

	"evaluation-service/internal/service"
	"evaluation-service/internal/testdata"
	"evaluation-service/internal/types"

	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"
)

// APIHandler handles HTTP requests for evaluation service
type APIHandler struct {
	evaluationService *service.EvaluationService
	logger            *logrus.Logger
}

// NewAPIHandler creates a new API handler instance.
//
// Parameters:
//   - evaluationService: EvaluationService instance for processing evaluation requests
//   - logger: Logger instance for structured logging
//
// Returns:
//   - *APIHandler: Configured handler ready to serve HTTP requests
func NewAPIHandler(evaluationService *service.EvaluationService, logger *logrus.Logger) *APIHandler {
	return &APIHandler{
		evaluationService: evaluationService,
		logger:            logger,
	}
}

// StartEvaluation handles POST requests to start an evaluation run.
//
// Endpoint: POST /api/v1/evaluate
// Content-Type: application/json
//
// Request Body:
//   - test_suite_name: string (optional, currently uses default test suite)
//   - analyzer_url: string (optional, analyzer service URL)
//   - generate_charts: bool (whether to generate visualization charts)
//   - max_concurrency: int (optional, defaults to 5, max concurrent requests)
//
// Response Codes:
//   - 200: Evaluation completed successfully with results
//   - 400: Invalid request format
//   - 500: Internal server error during evaluation
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) StartEvaluation(c *gin.Context) {
	var request types.EvaluationRequest

	// Bind JSON request
	if err := c.ShouldBindJSON(&request); err != nil {
		h.logger.WithError(err).Error("Invalid request format")
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "Invalid request format",
			"details": err.Error(),
		})
		return
	}

	// Set defaults
	if request.MaxConcurrency == 0 {
		request.MaxConcurrency = 5
	}

	// Log incoming request
	h.logger.WithFields(logrus.Fields{
		"client_ip":       c.ClientIP(),
		"user_agent":      c.GetHeader("User-Agent"),
		"test_suite":      request.TestSuiteName,
		"analyzer_url":    request.AnalyzerURL,
		"generate_charts": request.GenerateCharts,
		"max_concurrency": request.MaxConcurrency,
	}).Info("Received evaluation request")

	// Get test suite (for now, use the default one)
	testSuite := testdata.GetTestSuite()

	// Run evaluation
	report, err := h.evaluationService.RunEvaluation(testSuite, request.MaxConcurrency)
	if err != nil {
		h.logger.WithError(err).Error("Failed to run evaluation")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Internal server error during evaluation",
			"details": err.Error(),
		})
		return
	}

	// Return successful response
	c.JSON(http.StatusOK, report)
}

// GetResults handles GET requests to retrieve evaluation results.
//
// Endpoint: GET /api/v1/results
//
// Response: Always returns 200 OK with placeholder message
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) GetResults(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"message": "Results endpoint - implementation depends on storage backend",
		"note":    "Use POST /api/v1/evaluate to run new evaluations",
	})
}

// DownloadChart handles GET requests to download chart images.
//
// Endpoint: GET /api/v1/charts/:filename
//
// Path Parameters:
//   - filename: string (required, name of the chart file to download)
//
// Response Codes:
//   - 200: Chart file served successfully
//   - 400: Missing or invalid filename parameter
//   - 404: Chart file not found
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) DownloadChart(c *gin.Context) {
	filename := c.Param("filename")
	if filename == "" {
		c.JSON(http.StatusBadRequest, gin.H{
			"error": "Filename parameter required",
		})
		return
	}

	chartPath := "results/" + filename

	c.Header("Content-Disposition", "attachment; filename="+filename)
	c.Header("Content-Type", "image/png")
	c.File(chartPath)
}

// GetTestSuite handles GET requests to retrieve the current test suite.
//
// Endpoint: GET /api/v1/test-suite
//
// Response: Always returns 200 OK with test suite data
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) GetTestSuite(c *gin.Context) {
	testSuite := testdata.GetTestSuite()
	c.JSON(http.StatusOK, testSuite)
}

// HealthCheck handles GET requests to check service health status.
//
// Endpoint: GET /health
//
// Response: Always returns 200 OK with service status information
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) HealthCheck(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"status":  "healthy",
		"service": "evaluation-service",
		"version": getServiceVersion(),
	})
}

// GetMetrics returns basic service metrics -> Not implemented yet
//
// Endpoint: GET /metrics
//
// Response: Always returns 200 OK with placeholder metrics structure
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) GetMetrics(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"service": "evaluation-service",
		"metrics": gin.H{
			"uptime":                  "runtime metrics would go here",
			"evaluations_run":         "counter would go here",
			"average_evaluation_time": "timing metrics would go here",
			"total_prompts_tested":    "counter would go here",
			"charts_generated":        "counter would go here",
		},
	})
}

// ReadinessCheck handles GET requests to check if service is ready to serve requests.
//
// Endpoint: GET /ready
//
// Response: Always returns 200 OK with readiness status of all components
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) ReadinessCheck(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"status": "ready",
		"service": "evaluation-service",
		"dependencies": gin.H{
			"analyzer_service": "connection checked during evaluation",
			"chart_service":    "ready",
			"test_data":        "ready",
		},
	})
}

// getServiceVersion retrieves service version from environment variable
func getServiceVersion() string {
	version := os.Getenv("SERVICE_VERSION")
	if version == "" {
		version = "1.0.0" // fallback
	}
	return version
}

// QuickEvaluation handles GET requests for a quick evaluation with default settings.
//
// Endpoint: GET /api/v1/quick-eval
//
// Query Parameters:
//   - concurrency: int (optional, defaults to 3, max concurrent requests)
//   - analyzer_url: string (optional, defaults to http://analyzer-service:8080)
//
// Response Codes:
//   - 200: Evaluation completed successfully with results
//   - 500: Internal server error during evaluation
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) QuickEvaluation(c *gin.Context) {
	// Parse optional query parameters
	maxConcurrencyStr := c.DefaultQuery("concurrency", "3")
	maxConcurrency, err := strconv.Atoi(maxConcurrencyStr)
	if err != nil || maxConcurrency <= 0 {
		maxConcurrency = 3
	}

	analyzerURL := c.DefaultQuery("analyzer_url", "http://analyzer-service:8080")

	h.logger.WithFields(logrus.Fields{
		"client_ip":       c.ClientIP(),
		"analyzer_url":    analyzerURL,
		"max_concurrency": maxConcurrency,
	}).Info("Starting quick evaluation")

	// Get default test suite
	testSuite := testdata.GetTestSuite()

	// Create evaluation service with the provided analyzer URL
	evalService := service.NewEvaluationService(analyzerURL, h.logger)

	// Run evaluation
	report, err := evalService.RunEvaluation(testSuite, maxConcurrency)
	if err != nil {
		h.logger.WithError(err).Error("Failed to run quick evaluation")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Failed to run evaluation",
			"details": err.Error(),
		})
		return
	}

	// Return successful response
	c.JSON(http.StatusOK, report)
}
