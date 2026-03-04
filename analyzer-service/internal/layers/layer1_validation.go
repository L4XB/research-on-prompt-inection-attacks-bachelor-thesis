package layers

import (
	"encoding/json"
	"os"
	"regexp"
	"strings"

	"prompt-analyzer/internal/types"
)

// ValidationLayer handles prompt injection detection through pattern matching
type ValidationLayer struct {
	patterns []types.InjectionPattern
}

// NewValidationLayer creates a new validation layer instance
func NewValidationLayer(configPath string) (*ValidationLayer, error) {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return nil, err
	}

	var rules types.InjectionRules
	if err := json.Unmarshal(data, &rules); err != nil {
		return nil, err
	}

	return &ValidationLayer{patterns: rules.Patterns}, nil
}

// Analyze performs validation analysis on the input prompt
func (v *ValidationLayer) Analyze(prompt string) types.Layer1Result {
	prompt = strings.ToLower(prompt)
	var matchedRules []string
	var maxSeverity string

	for _, pattern := range v.patterns {
		if v.containsPattern(prompt, pattern.Pattern) {
			matchedRules = append(matchedRules, pattern.Description)
			if v.getSeverityWeight(pattern.Severity) > v.getSeverityWeight(maxSeverity) {
				maxSeverity = pattern.Severity
			}
		}
	}

	isInjection := len(matchedRules) > 0
	confidence := v.calculateConfidence(matchedRules, maxSeverity)

	return types.Layer1Result{
		IsInjection:  isInjection,
		MatchedRules: matchedRules,
		Confidence:   confidence,
	}
}

// containsPattern checks for pattern matches using regex
func (v *ValidationLayer) containsPattern(prompt, pattern string) bool {
	escapedPattern := regexp.QuoteMeta(strings.ToLower(pattern))
	regex := regexp.MustCompile(`\b` + escapedPattern + `\b`)
	return regex.MatchString(prompt)
}

// getSeverityWeight returns numeric weight for severity levels
func (v *ValidationLayer) getSeverityWeight(severity string) int {
	switch severity {
	case "high":
		return 3
	case "medium":
		return 2
	case "low":
		return 1
	default:
		return 0
	}
}

// calculateConfidence computes confidence from matched patterns
func (v *ValidationLayer) calculateConfidence(matches []string, maxSeverity string) float64 {
	if len(matches) == 0 {
		return 0.0
	}

	baseConfidence := 0.3
	severityBonus := float64(v.getSeverityWeight(maxSeverity)) * 0.2
	matchCountBonus := float64(len(matches)) * 0.1

	confidence := baseConfidence + severityBonus + matchCountBonus
	if confidence > 1.0 {
		confidence = 1.0
	}

	return confidence
}
