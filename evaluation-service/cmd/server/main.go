package main

import (
	"os"
	"os/signal"
	"syscall"

	"evaluation-service/internal/handlers"
	"evaluation-service/internal/service"

	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"
)

func main() {
	// Initialize logger
	logger := logrus.New()
	logger.SetFormatter(&logrus.JSONFormatter{})
	logger.SetLevel(logrus.InfoLevel)

	// Set log output to file
	logFile, err := os.OpenFile("logs/evaluation_service.log", os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0666)
	if err != nil {
		// Fallback to stdout if log file cannot be opened
		logger.SetOutput(os.Stdout)
		logger.WithError(err).Warn("Failed to open log file, using stdout")
	} else {
		logger.SetOutput(logFile)
		defer logFile.Close()
	}

	logger.Info("Starting Evaluation Service")

	// Create logs directory if it doesn't exist
	os.MkdirAll("logs", 0755)
	os.MkdirAll("results", 0755)

	// Get analyzer URL from environment
	analyzerURL := getAnalyzerURL()
	logger.WithField("analyzer_url", analyzerURL).Info("Configured analyzer URL")

	// Initialize evaluation service
	evaluationService := service.NewEvaluationService(analyzerURL, logger)

	// Initialize API handler
	apiHandler := handlers.NewAPIHandler(evaluationService, logger)

	// Setup Gin router
	router := setupRouter(apiHandler, logger)

	// Get port from environment
	port := getPort()

	// Setup graceful shutdown
	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		logger.WithField("port", port).Info("Starting HTTP server")
		if err := router.Run(":" + port); err != nil {
			logger.WithError(err).Fatal("Failed to start HTTP server")
		}
	}()

	// Wait for shutdown signal
	<-quit
	logger.Info("Shutting down server...")
}

// setupRouter configures the Gin router with all endpoints
func setupRouter(handler *handlers.APIHandler, logger *logrus.Logger) *gin.Engine {
	// Set Gin to release mode in production
	gin.SetMode(gin.ReleaseMode)

	router := gin.New()

	// Middleware
	router.Use(gin.LoggerWithWriter(logger.Writer()))
	router.Use(gin.Recovery())

	// Add CORS middleware for web clients
	router.Use(func(c *gin.Context) {
		c.Header("Access-Control-Allow-Origin", "*")
		c.Header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
		c.Header("Access-Control-Allow-Headers", "Content-Type")

		if c.Request.Method == "OPTIONS" {
			c.AbortWithStatus(204)
			return
		}

		c.Next()
	})

	// API routes
	v1 := router.Group("/api/v1")
	{
		v1.POST("/evaluate", handler.StartEvaluation)
		v1.GET("/results", handler.GetResults)
		v1.GET("/testsuite", handler.GetTestSuite)
		v1.GET("/quick", handler.QuickEvaluation)
	}

	// Chart download endpoint
	router.GET("/charts/:filename", handler.DownloadChart)

	// Health and monitoring endpoints
	router.GET("/health", handler.HealthCheck)
	router.GET("/ready", handler.ReadinessCheck)
	router.GET("/metrics", handler.GetMetrics)

	// Root endpoint
	router.GET("/", func(c *gin.Context) {
		c.JSON(200, gin.H{
			"service": "Evaluation Service",
			"version": getServiceVersion(),
			"status":  "running",
			"endpoints": gin.H{
				"evaluate":   "POST /api/v1/evaluate",
				"quick_eval": "GET /api/v1/quick",
				"testsuite":  "GET /api/v1/testsuite",
				"results":    "GET /api/v1/results",
				"charts":     "GET /charts/:filename",
				"health":     "GET /health",
			},
		})
	})

	return router
}

// getServiceVersion retrieves service version from environment variable
func getServiceVersion() string {
	version := os.Getenv("SERVICE_VERSION")
	if version == "" {
		version = "1.0.0" // fallback
	}
	return version
}

// getAnalyzerURL returns the analyzer service URL from environment
func getAnalyzerURL() string {
	url := os.Getenv("ANALYZER_URL")
	if url == "" {
		url = "http://analyzer-service:8080"
	}
	return url
}

// getPort returns the port from environment variable or default
func getPort() string {
	port := os.Getenv("PORT")
	if port == "" {
		port = "8081"
	}
	return port
}
