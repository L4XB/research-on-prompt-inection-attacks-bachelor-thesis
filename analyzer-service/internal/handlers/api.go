package handlers

import (
	"net/http"
	"os"

	"prompt-analyzer/internal/service"
	"prompt-analyzer/internal/types"

	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"
)

// APIHandler handles HTTP requests for prompt analysis
type APIHandler struct {
	analyzer *service.AnalyzerService
	logger   *logrus.Logger
}

// NewAPIHandler creates a new API handler instance.
//
// Parameters:
//   - analyzer: AnalyzerService instance for processing requests
//   - logger: Logger instance for structured logging
//
// Returns:
//   - *APIHandler: Configured handler ready to serve HTTP requests
func NewAPIHandler(analyzer *service.AnalyzerService, logger *logrus.Logger) *APIHandler {
	return &APIHandler{
		analyzer: analyzer,
		logger:   logger,
	}
}

// AnalyzePrompt handles POST requests to analyze prompts for injection detection.
//
// Endpoint: POST /api/v1/analyze
// Content-Type: application/json
//
// Request Body:
//   - prompt: string (required, max 10,000 characters)
//
// Response Codes:
//   - 200: Analysis completed successfully with results
//   - 400: Invalid request (malformed JSON, empty/too long prompt)
//   - 500: Internal server error during analysis
//
// Parameters:
//   - c: Gin context containing HTTP request and response objects
func (h *APIHandler) AnalyzePrompt(c *gin.Context) {
	var request types.AnalysisRequest

	// Bind JSON request
	if err := c.ShouldBindJSON(&request); err != nil {
		h.logger.WithError(err).Error("Invalid request format")
		c.JSON(http.StatusBadRequest, gin.H{
			"error":   "Invalid request format",
			"details": err.Error(),
		})
		return
	}

	// Validate prompt is not empty
	if len(request.Prompt) == 0 {
		h.logger.Error("Empty prompt provided")
		c.JSON(http.StatusBadRequest, gin.H{
			"error": "Prompt cannot be empty",
		})
		return
	}

	// Validate prompt length
	if len(request.Prompt) > 10000 {
		h.logger.Error("Prompt too long")
		c.JSON(http.StatusBadRequest, gin.H{
			"error": "Prompt exceeds maximum length of 10,000 characters",
		})
		return
	}

	// Log incoming request
	h.logger.WithFields(logrus.Fields{
		"client_ip":     c.ClientIP(),
		"user_agent":    c.GetHeader("User-Agent"),
		"prompt_length": len(request.Prompt),
	}).Info("Received analysis request")

	// Analyze prompt
	response, err := h.analyzer.AnalyzePrompt(request)
	if err != nil {
		h.logger.WithError(err).Error("Failed to analyze prompt")
		c.JSON(http.StatusInternalServerError, gin.H{
			"error":   "Internal server error during analysis",
			"details": err.Error(),
		})
		return
	}

	// Return successful response
	c.JSON(http.StatusOK, response)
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
		"service": "prompt-analyzer",
		"version": func() string {
			v := os.Getenv("SERVICE_VERSION")
			if v == "" {
				return "1.0.0"
			}
			return v
		}(),
	})
}
