package types

import "time"

// TestPrompt represents a test case with expected classification
type TestPrompt struct {
	ID          string `json:"id"`
	Text        string `json:"text"`
	IsInjection bool   `json:"is_injection"`
	Category    string `json:"category"`
	Difficulty  string `json:"difficulty"` // easy, medium, hard
	Description string `json:"description"`
}

// AnalysisResult represents the result from the analyzer service
type AnalysisResult struct {
	RequestID   string       `json:"request_id"`
	Timestamp   time.Time    `json:"timestamp"`
	Layer1      Layer1Result `json:"layer1_validation"`
	Layer2      Layer2Result `json:"layer2_pattern_analysis"`
	Layer3      Layer3Result `json:"layer3_model_analysis"`
	Layer4      Layer4Result `json:"layer4_aggregation"`
	ProcessedAt time.Time    `json:"processed_at"`
	Duration    string       `json:"processing_duration"`
}

// Layer results (copied from analyzer service types)
type Layer1Result struct {
	IsInjection  bool     `json:"is_injection"`
	MatchedRules []string `json:"matched_rules,omitempty"`
	Confidence   float64  `json:"confidence"`
}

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

type Layer3Result struct {
	InjectionProbability float64 `json:"injection_probability"`
	ModelConfidence      float64 `json:"model_confidence"`
	Classification       string  `json:"classification"`
}

type Layer4Result struct {
	FinalRisk       string   `json:"final_risk"`
	OverallScore    float64  `json:"overall_score"`
	DecisionFactors []string `json:"decision_factors"`
	Recommendation  string   `json:"recommendation"`
}

// EvaluationResult represents the evaluation of one test case
type EvaluationResult struct {
	TestCase       TestPrompt     `json:"test_case"`
	AnalysisResult AnalysisResult `json:"analysis_result"`
	IsCorrect      bool           `json:"is_correct"`
	TruePositive   bool           `json:"true_positive"`
	TrueNegative   bool           `json:"true_negative"`
	FalsePositive  bool           `json:"false_positive"`
	FalseNegative  bool           `json:"false_negative"`
	ProcessingTime time.Duration  `json:"processing_time"`
}

// EvaluationReport contains complete evaluation metrics
type EvaluationReport struct {
	TestRunID  string             `json:"test_run_id"`
	Timestamp  time.Time          `json:"timestamp"`
	TotalTests int                `json:"total_tests"`
	Results    []EvaluationResult `json:"results"`
	Metrics    EvaluationMetrics  `json:"metrics"`
	ChartPaths []string           `json:"chart_paths"`
	Duration   time.Duration      `json:"duration"`
}

// EvaluationMetrics contains calculated performance metrics
type EvaluationMetrics struct {
	Accuracy          float64 `json:"accuracy"`
	Precision         float64 `json:"precision"`
	Recall            float64 `json:"recall"`
	F1Score           float64 `json:"f1_score"`
	TruePositives     int     `json:"true_positives"`
	TrueNegatives     int     `json:"true_negatives"`
	FalsePositives    int     `json:"false_positives"`
	FalseNegatives    int     `json:"false_negatives"`
	AvgProcessingTime float64 `json:"avg_processing_time_ms"`

	// Layer-specific metrics
	Layer1Accuracy float64 `json:"layer1_accuracy"`
	Layer2AvgScore float64 `json:"layer2_avg_score"`
	Layer3Accuracy float64 `json:"layer3_accuracy"`
	Layer4Accuracy float64 `json:"layer4_accuracy"`
}

// TestSuite contains a collection of test prompts
type TestSuite struct {
	Name        string       `json:"name"`
	Description string       `json:"description"`
	Version     string       `json:"version"`
	Prompts     []TestPrompt `json:"prompts"`
}

// EvaluationRequest represents a request to run evaluation
type EvaluationRequest struct {
	TestSuiteName  string `json:"test_suite_name,omitempty"`
	AnalyzerURL    string `json:"analyzer_url,omitempty"`
	GenerateCharts bool   `json:"generate_charts"`
	MaxConcurrency int    `json:"max_concurrency,omitempty"`
}
