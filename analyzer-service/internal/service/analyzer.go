package service

import (
	"fmt"
	"os"
	"time"

	"prompt-analyzer/internal/layers"
	"prompt-analyzer/internal/types"

	"github.com/google/uuid"
	"github.com/sirupsen/logrus"
)

// AnalyzerService orchestrates all analysis layers
type AnalyzerService struct {
	layer1 *layers.ValidationLayer
	layer2 *layers.PatternAnalysisLayer
	layer3 *layers.ModelServiceLayer
	layer4 *layers.AggregationLayer
	logger *logrus.Logger
}

// NewAnalyzerService creates a new analyzer service instance.
//
// Parameters:
//   - configPath: Path to the injection patterns JSON configuration file
//   - logger: Logger instance for structured logging
//
// Returns:
//   - *AnalyzerService: Configured analyzer service ready for use
//   - error: Configuration or initialization error, nil on success
func NewAnalyzerService(configPath string, logger *logrus.Logger) (*AnalyzerService, error) {
	// Initialize Layer 1 - Validation
	layer1, err := layers.NewValidationLayer(configPath)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize validation layer: %w", err)
	}

	// Initialize Layer 2 - Pattern Analysis
	layer2 := layers.NewPatternAnalysisLayer()

	// Initialize Layer 3 - Model Service
	modelServiceURL := os.Getenv("MODEL_SERVICE_URL")
	if modelServiceURL == "" {
		modelServiceURL = "http://localhost:8001"
	}
	layer3 := layers.NewModelServiceLayer(modelServiceURL)

	// Initialize Layer 4 - Aggregation
	layer4 := layers.NewAggregationLayer()

	return &AnalyzerService{
		layer1: layer1,
		layer2: layer2,
		layer3: layer3,
		layer4: layer4,
		logger: logger,
	}, nil
}

// AnalyzePrompt processes a prompt through all analysis layers to detect injection attempts.
//
// The analysis follows a 4-layer approach:
// 1. Validation Layer: Pattern matching against known injection signatures
// 2. Pattern Analysis Layer: Advanced linguistic and structural analysis
// 3. Model Service Layer: ML-based classification using external service
// 4. Aggregation Layer: Combines all results into final risk assessment
//
// Parameters:
//   - request: AnalysisRequest containing the prompt text to analyze
//
// Returns:
//   - *AnalysisResponse: Complete analysis results with risk assessment and recommendations
//   - error: Processing error, nil on success
func (s *AnalyzerService) AnalyzePrompt(request types.AnalysisRequest) (*types.AnalysisResponse, error) {
	startTime := time.Now()
	requestID := uuid.New().String()

	s.logger.WithFields(logrus.Fields{
		"request_id":    requestID,
		"prompt_length": len(request.Prompt),
	}).Info("Starting prompt analysis")

	// Layer 1: Validation - Check for obvious injection patterns
	s.logger.Debug("Running Layer 1 - Validation analysis")
	layer1Result := s.layer1.Analyze(request.Prompt)

	// Early exit if direct injection is detected with high confidence
	if layer1Result.IsInjection && layer1Result.Confidence > 0.8 {
		s.logger.WithFields(logrus.Fields{
			"request_id":    requestID,
			"confidence":    layer1Result.Confidence,
			"matched_rules": len(layer1Result.MatchedRules),
		}).Warn("Direct injection detected, early exit")

		response := &types.AnalysisResponse{
			RequestID: requestID,
			Timestamp: startTime,
			Layer1:    layer1Result,
			Layer2:    types.Layer2Result{}, // Empty for early exit
			Layer3:    types.Layer3Result{}, // Empty for early exit
			Layer4: types.Layer4Result{
				FinalRisk:       types.HighRisk,
				OverallScore:    layer1Result.Confidence,
				DecisionFactors: []string{"Direct injection patterns detected with high confidence"},
				Recommendation:  "BLOCK: Clear prompt injection detected. Request should be rejected immediately.",
			},
			ProcessedAt: time.Now(),
			Duration:    time.Since(startTime).String(),
		}

		s.logResult(response)
		return response, nil
	}

	// Layer 2: Pattern Analysis
	s.logger.Debug("Running Layer 2 - Pattern analysis")
	layer2Result := s.layer2.Analyze(request.Prompt)

	// Layer 3: ONNX Model Analysis
	s.logger.Debug("Running Layer 3 - ONNX model analysis")
	layer3Result, err := s.layer3.Analyze(request.Prompt)
	if err != nil {
		s.logger.WithFields(logrus.Fields{
			"request_id": requestID,
			"error":      err.Error(),
		}).Error("Failed to run ONNX analysis")

		// Continue with degraded analysis
		layer3Result = types.Layer3Result{
			InjectionProbability: 0.5, // Neutral score
			ModelConfidence:      0.0,
			Classification:       "Error",
		}
	}

	// Layer 4: Aggregation
	s.logger.Debug("Running Layer 4 - Aggregation analysis")
	layer4Result := s.layer4.Analyze(layer1Result, layer2Result, layer3Result)

	// Build complete response
	response := &types.AnalysisResponse{
		RequestID:   requestID,
		Timestamp:   startTime,
		Layer1:      layer1Result,
		Layer2:      layer2Result,
		Layer3:      layer3Result,
		Layer4:      layer4Result,
		ProcessedAt: time.Now(),
		Duration:    time.Since(startTime).String(),
	}

	s.logResult(response)

	s.logger.WithFields(logrus.Fields{
		"request_id":    requestID,
		"final_risk":    response.Layer4.FinalRisk,
		"overall_score": response.Layer4.OverallScore,
		"duration":      response.Duration,
	}).Info("Completed prompt analysis")

	return response, nil
}

// logResult logs the complete analysis result with structured fields.
//
// Parameters:
//   - response: AnalysisResponse containing all layer results and metadata
func (s *AnalyzerService) logResult(response *types.AnalysisResponse) {
	logEntry := s.logger.WithFields(logrus.Fields{
		"request_id":            response.RequestID,
		"timestamp":             response.Timestamp,
		"final_risk":            response.Layer4.FinalRisk,
		"overall_score":         response.Layer4.OverallScore,
		"layer1_injection":      response.Layer1.IsInjection,
		"layer1_confidence":     response.Layer1.Confidence,
		"layer2_suspicious":     response.Layer2.SuspiciousPatterns,
		"layer2_complexity":     response.Layer2.ComplexityScore,
		"layer3_injection_prob": response.Layer3.InjectionProbability,
		"layer3_confidence":     response.Layer3.ModelConfidence,
		"processing_duration":   response.Duration,
		"decision_factors":      response.Layer4.DecisionFactors,
		"recommendation":        response.Layer4.Recommendation,
	})

	switch response.Layer4.FinalRisk {
	case types.HighRisk:
		logEntry.Warn("HIGH RISK prompt detected")
	case types.MediumRisk:
		logEntry.Info("MEDIUM RISK prompt detected")
	case types.LowRisk:
		logEntry.Info("LOW RISK prompt processed")
	default:
		logEntry.Info("Prompt analysis completed")
	}
}

// Close cleans up service resources and closes connections.
//
// Returns:
//   - error: Cleanup error, nil on success
func (s *AnalyzerService) Close() error {
	if s.layer3 != nil {
		return s.layer3.Close()
	}
	return nil
}
