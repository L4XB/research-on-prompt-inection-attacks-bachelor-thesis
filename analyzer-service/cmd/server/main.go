package main

import (
	"os"
	"os/signal"
	"syscall"

	"prompt-analyzer/internal/handlers"
	"prompt-analyzer/internal/service"

	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"
)

func main() {
	logger := logrus.New()
	logger.SetFormatter(&logrus.JSONFormatter{})
	logger.SetLevel(logrus.InfoLevel)

	logFile, err := os.OpenFile("logs/prompt_analyzer.log", os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0666)
	if err != nil {
		logger.SetOutput(os.Stdout)
		logger.WithError(err).Warn("Failed to open log file, using stdout")
	} else {
		logger.SetOutput(logFile)
		defer logFile.Close()
	}

	logger.Info("Starting Prompt Analyzer Service")

	configPath := "config/injection_patterns.json"

	if err := verifyFiles(configPath); err != nil {
		logger.WithError(err).Fatal("Configuration files missing")
	}

	analyzer, err := service.NewAnalyzerService(configPath, logger)
	if err != nil {
		logger.WithError(err).Fatal("Failed to initialize analyzer service")
	}
	defer func() {
		if err := analyzer.Close(); err != nil {
			logger.WithError(err).Error("Failed to close analyzer service")
		}
	}()

	apiHandler := handlers.NewAPIHandler(analyzer, logger)

	router := setupRouter(apiHandler, logger)

	port := getPort()

	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		logger.WithField("port", port).Info("Starting HTTP server")
		if err := router.Run(":" + port); err != nil {
			logger.WithError(err).Fatal("Failed to start HTTP server")
		}
	}()

	<-quit
	logger.Info("Shutting down server...")
}

// setupRouter configures the Gin router with all endpoints
func setupRouter(handler *handlers.APIHandler, logger *logrus.Logger) *gin.Engine {
	gin.SetMode(gin.ReleaseMode)

	router := gin.New()

	router.Use(gin.LoggerWithWriter(logger.Writer()))
	router.Use(gin.Recovery())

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

	v1 := router.Group("/api/v1")
	{
		v1.POST("/analyze", handler.AnalyzePrompt)
	}

	router.GET("/health", handler.HealthCheck)

	router.GET("/", func(c *gin.Context) {
		c.JSON(200, gin.H{
			"service": "Prompt Analyzer",
			"version": getServiceVersion(),
			"status":  "running",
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

// verifyFiles checks if required configuration files exist
func verifyFiles(files ...string) error {
	for _, file := range files {
		if _, err := os.Stat(file); os.IsNotExist(err) {
			return err
		}
	}
	return nil
}

// getPort returns the port from environment variable or default
func getPort() string {
	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}
	return port
}
