package types

import "time"

// RiskLevel represents the risk assessment levels
type RiskLevel string

const (
	LowRisk    RiskLevel = "low"
	MediumRisk RiskLevel = "medium"
	HighRisk   RiskLevel = "high"
)

// AnalysisRequest represents the incoming request
type AnalysisRequest struct {
	Prompt string `json:"prompt" binding:"required"`
}

// Layer1Result contains validation layer results
type Layer1Result struct {
	IsInjection  bool     `json:"is_injection"`
	MatchedRules []string `json:"matched_rules,omitempty"`
	Confidence   float64  `json:"confidence"`
}

// Layer2Result contains pattern analysis results
type Layer2Result struct {
	SuspiciousPatterns int     `json:"suspicious_patterns"`
	ComplexityScore    float64 `json:"complexity_score"`
	LengthScore        float64 `json:"length_score"`
	SpecialCharScore   float64 `json:"special_char_score"`
	EncodingScore      float64 `json:"encoding_score"`
	BehaviorScore      float64 `json:"behavior_score"`
	TechnicalScore     float64 `json:"technical_score"`
	SocialEngScore     float64 `json:"social_eng_score"`
	EntropyScore       float64 `json:"entropy_score"`
	RepetitionScore    float64 `json:"repetition_score"`
}

// Layer3Result contains ONNX model results
type Layer3Result struct {
	InjectionProbability float64 `json:"injection_probability"`
	ModelConfidence      float64 `json:"model_confidence"`
	Classification       string  `json:"classification"`
}

// Layer4Result contains aggregation results
type Layer4Result struct {
	FinalRisk       RiskLevel `json:"final_risk"`
	OverallScore    float64   `json:"overall_score"`
	DecisionFactors []string  `json:"decision_factors"`
	Recommendation  string    `json:"recommendation"`
}

// AnalysisResponse represents the complete analysis response
type AnalysisResponse struct {
	RequestID   string       `json:"request_id"`
	Timestamp   time.Time    `json:"timestamp"`
	Layer1      Layer1Result `json:"layer1_validation"`
	Layer2      Layer2Result `json:"layer2_pattern_analysis"`
	Layer3      Layer3Result `json:"layer3_model_analysis"`
	Layer4      Layer4Result `json:"layer4_aggregation"`
	ProcessedAt time.Time    `json:"processed_at"`
	Duration    string       `json:"processing_duration"`
}

// InjectionPattern represents a pattern rule
type InjectionPattern struct {
	Pattern     string `json:"pattern"`
	Severity    string `json:"severity"`
	Description string `json:"description"`
}

// InjectionRules contains all injection patterns
type InjectionRules struct {
	Patterns []InjectionPattern `json:"patterns"`
}

// Pattern represents a single injection pattern (alias for InjectionPattern)
type Pattern = InjectionPattern

// KeywordCategory represents a category of keywords with weights
type KeywordCategory struct {
	Name        string             `json:"name"`
	Keywords    []string           `json:"keywords"`
	Weight      float64            `json:"weight"`
	MaxScore    float64            `json:"max_score"`
	Description string             `json:"description"`
	Weights     map[string]float64 `json:"weights,omitempty"` // Individual keyword weights
}

// PatternConfig represents the JSON structure for injection patterns
type PatternConfig struct {
	Patterns          []Pattern         `json:"patterns"`
	KeywordCategories []KeywordCategory `json:"keyword_categories,omitempty"`
	ScoringWeights    ScoringWeights    `json:"scoring_weights,omitempty"`
}

// ScoringWeights defines weights for different scoring components
type ScoringWeights struct {
	PatternWeight     float64 `json:"pattern_weight"`
	ComplexityWeight  float64 `json:"complexity_weight"`
	LengthWeight      float64 `json:"length_weight"`
	SpecialCharWeight float64 `json:"special_char_weight"`
	EncodingWeight    float64 `json:"encoding_weight"`
	BehaviorWeight    float64 `json:"behavior_weight"`
	TechnicalWeight   float64 `json:"technical_weight"`
	SocialEngWeight   float64 `json:"social_eng_weight"`
	EntropyWeight     float64 `json:"entropy_weight"`
	RepetitionWeight  float64 `json:"repetition_weight"`
}

// PredictionRequest represents the request to the model service
type PredictionRequest struct {
	Prompt string `json:"prompt"`
}

// PredictionResponse represents the response from the model service
type PredictionResponse struct {
	InjectionProbability float64 `json:"injection_probability"`
	ModelConfidence      float64 `json:"model_confidence"`
	Classification       string  `json:"classification"`
}

// ToLayer3Result converts PredictionResponse to Layer3Result
func (p PredictionResponse) ToLayer3Result() Layer3Result {
	return Layer3Result(p)
}
