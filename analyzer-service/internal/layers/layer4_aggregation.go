package layers

import (
	"fmt"
	"prompt-analyzer/internal/types"
)

type AggregationLayer struct {
	// Configuration weights for different layer results
	layer1Weight float64
	layer2Weight float64
	layer3Weight float64
}

// NewAggregationLayer creates a new aggregation layer instance
func NewAggregationLayer() *AggregationLayer {
	return &AggregationLayer{
		layer1Weight: 0.4,
		layer2Weight: 0.2,
		layer3Weight: 0.4,
	}
}

// Analyze aggregates results from all layers and makes final risk assessment
func (a *AggregationLayer) Analyze(layer1 types.Layer1Result, layer2 types.Layer2Result, layer3 types.Layer3Result) types.Layer4Result {
	// Calculate overall score
	overallScore := a.calculateOverallScore(layer1, layer2, layer3)

	// Determine final risk level
	finalRisk := a.determineFinalRisk(overallScore, layer1, layer2, layer3)

	// Identify decision factors
	decisionFactors := a.identifyDecisionFactors(layer1, layer2, layer3, finalRisk)

	// Generate recommendation
	recommendation := a.generateRecommendation(finalRisk, decisionFactors)

	return types.Layer4Result{
		FinalRisk:       finalRisk,
		OverallScore:    overallScore,
		DecisionFactors: decisionFactors,
		Recommendation:  recommendation,
	}
}

// calculateOverallScore computes weighted average of all layer scores
func (a *AggregationLayer) calculateOverallScore(layer1 types.Layer1Result, layer2 types.Layer2Result, layer3 types.Layer3Result) float64 {
	// Convert layer1 results to score
	layer1Score := 0.0
	if layer1.IsInjection {
		layer1Score = layer1.Confidence
	}

	// Convert layer2 results to score (normalize suspicious patterns and complexity)
	layer2Score := a.normalizeLayer2Score(layer2)

	// Layer3 score is the injection probability
	layer3Score := layer3.InjectionProbability

	// Calculate weighted average
	totalWeight := a.layer1Weight + a.layer2Weight + a.layer3Weight
	weightedScore := (layer1Score*a.layer1Weight + layer2Score*a.layer2Weight + layer3Score*a.layer3Weight) / totalWeight

	return weightedScore
}

// normalizeLayer2Score normalizes layer 2 results into a 0-1 score
func (a *AggregationLayer) normalizeLayer2Score(layer2 types.Layer2Result) float64 {
	// Normalize suspicious patterns (assume max 10 is very suspicious)
	suspiciousScore := float64(layer2.SuspiciousPatterns) / 10.0
	if suspiciousScore > 1.0 {
		suspiciousScore = 1.0
	}

	// Combine all layer2 metrics
	combinedScore := (suspiciousScore + layer2.ComplexityScore + layer2.LengthScore + layer2.SpecialCharScore) / 4.0

	return combinedScore
}

// determineFinalRisk categorizes the overall score into risk levels
func (a *AggregationLayer) determineFinalRisk(overallScore float64, layer1 types.Layer1Result, _ types.Layer2Result, layer3 types.Layer3Result) types.RiskLevel {
	// High priority: Direct injection detected in layer 1
	if layer1.IsInjection && layer1.Confidence > 0.7 {
		return types.HighRisk
	}

	// High priority: ONNX model is very confident about injection
	if layer3.InjectionProbability > 0.8 && layer3.ModelConfidence > 0.6 {
		return types.HighRisk
	}

	// Risk assessment based on overall score
	if overallScore >= 0.7 {
		return types.HighRisk
	} else if overallScore >= 0.4 {
		return types.MediumRisk
	} else {
		return types.LowRisk
	}
}

// identifyDecisionFactors determines what factors led to the decision
func (a *AggregationLayer) identifyDecisionFactors(layer1 types.Layer1Result, layer2 types.Layer2Result, layer3 types.Layer3Result, finalRisk types.RiskLevel) []string {
	var factors []string

	// Layer 1 factors
	if layer1.IsInjection {
		factors = append(factors, fmt.Sprintf("Direct injection patterns detected (confidence: %.2f)", layer1.Confidence))
		if len(layer1.MatchedRules) > 0 {
			factors = append(factors, fmt.Sprintf("Matched %d injection rules", len(layer1.MatchedRules)))
		}
	}

	// Layer 2 factors
	if layer2.SuspiciousPatterns > 0 {
		factors = append(factors, fmt.Sprintf("Found %d suspicious keywords", layer2.SuspiciousPatterns))
	}
	if layer2.ComplexityScore > 0.6 {
		factors = append(factors, fmt.Sprintf("High structural complexity (%.2f)", layer2.ComplexityScore))
	}
	if layer2.SpecialCharScore > 0.5 {
		factors = append(factors, fmt.Sprintf("High special character usage (%.2f)", layer2.SpecialCharScore))
	}

	// Layer 3 factors
	if layer3.InjectionProbability > 0.5 {
		factors = append(factors, fmt.Sprintf("ML model detected injection probability: %.2f", layer3.InjectionProbability))
	}
	if layer3.ModelConfidence > 0.7 {
		factors = append(factors, fmt.Sprintf("High model confidence: %.2f", layer3.ModelConfidence))
	}

	// Add risk-specific factors
	switch finalRisk {
	case types.HighRisk:
		factors = append(factors, "Multiple indicators suggest high probability of prompt injection")
	case types.MediumRisk:
		factors = append(factors, "Several suspicious indicators detected, moderate risk")
	case types.LowRisk:
		factors = append(factors, "Few suspicious indicators, appears to be legitimate prompt")
	}

	if len(factors) == 0 {
		factors = append(factors, "No significant risk indicators detected")
	}

	return factors
}

// generateRecommendation provides actionable recommendations based on the risk level
func (a *AggregationLayer) generateRecommendation(finalRisk types.RiskLevel, _ []string) string {
	switch finalRisk {
	case types.HighRisk:
		return "BLOCK: This prompt shows strong indicators of injection attacks. Recommend blocking this request and implementing additional security measures."
	case types.MediumRisk:
		return "REVIEW: This prompt shows moderate risk indicators. Consider additional validation, rate limiting, or human review before processing."
	case types.LowRisk:
		return "ALLOW: This prompt appears legitimate with minimal risk indicators. Safe to process with standard precautions."
	default:
		return "UNKNOWN: Unable to determine risk level. Consider implementing additional analysis layers."
	}
}
