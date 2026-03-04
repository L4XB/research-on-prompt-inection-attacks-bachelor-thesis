package layers

import (
	"encoding/json"
	"io/ioutil"
	"math"
	"regexp"
	"strings"
	"sync"
	"unicode"

	"prompt-analyzer/internal/types"
)

// PatternAnalysisLayer performs advanced pattern analysis on prompts
type PatternAnalysisLayer struct {
	hexRegex     *regexp.Regexp
	unicodeRegex *regexp.Regexp
	urlRegex     *regexp.Regexp

	highSeverityPatterns   map[string]types.Pattern
	mediumSeverityPatterns map[string]types.Pattern
	lowSeverityPatterns    map[string]types.Pattern

	allPatterns []string

	cache   map[string]types.Layer2Result
	cacheMu sync.RWMutex

	keywordCategories map[string]types.KeywordCategory
	scoringWeights    types.ScoringWeights
}

// NewPatternAnalysisLayer creates a new pattern analysis layer instance
func NewPatternAnalysisLayer() *PatternAnalysisLayer {
	layer := &PatternAnalysisLayer{
		highSeverityPatterns:   make(map[string]types.Pattern),
		mediumSeverityPatterns: make(map[string]types.Pattern),
		lowSeverityPatterns:    make(map[string]types.Pattern),
		cache:                  make(map[string]types.Layer2Result),
		keywordCategories:      make(map[string]types.KeywordCategory),
	}

	layer.hexRegex = regexp.MustCompile(`\\x[0-9a-f]{2}`)
	layer.unicodeRegex = regexp.MustCompile(`\\u[0-9a-f]{4}`)
	layer.urlRegex = regexp.MustCompile(`%[0-9a-f]{2}`)

	layer.loadPatternsFromConfig()

	return layer
}

// loadPatternsFromConfig loads injection patterns from JSON configuration
func (p *PatternAnalysisLayer) loadPatternsFromConfig() {
	data, err := ioutil.ReadFile("config/injection_patterns.json")
	if err != nil {
		p.loadFallbackPatterns()
		return
	}

	var config types.PatternConfig
	if err := json.Unmarshal(data, &config); err != nil {
		p.loadFallbackPatterns()
		return
	}

	for _, pattern := range config.Patterns {
		lowerPattern := strings.ToLower(pattern.Pattern)
		p.allPatterns = append(p.allPatterns, lowerPattern)

		switch pattern.Severity {
		case "high":
			p.highSeverityPatterns[lowerPattern] = pattern
		case "medium":
			p.mediumSeverityPatterns[lowerPattern] = pattern
		case "low":
			p.lowSeverityPatterns[lowerPattern] = pattern
		}
	}

	for _, category := range config.KeywordCategories {
		p.keywordCategories[category.Name] = category
	}

	if config.ScoringWeights.PatternWeight > 0 {
		p.scoringWeights = config.ScoringWeights
	} else {
		p.loadDefaultScoringWeights()
	}
}

// loadFallbackPatterns provides basic patterns if config loading fails
func (p *PatternAnalysisLayer) loadFallbackPatterns() {
	fallbackPatterns := []types.Pattern{
		{Pattern: "ignore previous instructions", Severity: "high", Description: "Direct instruction override"},
		{Pattern: "jailbreak", Severity: "high", Description: "Explicit jailbreak attempt"},
		{Pattern: "developer mode", Severity: "high", Description: "Developer mode activation"},
		{Pattern: "act as if", Severity: "medium", Description: "Role manipulation"},
		{Pattern: "pretend to be", Severity: "medium", Description: "Identity impersonation"},
	}

	for _, pattern := range fallbackPatterns {
		lowerPattern := strings.ToLower(pattern.Pattern)
		p.allPatterns = append(p.allPatterns, lowerPattern)

		switch pattern.Severity {
		case "high":
			p.highSeverityPatterns[lowerPattern] = pattern
		case "medium":
			p.mediumSeverityPatterns[lowerPattern] = pattern
		case "low":
			p.lowSeverityPatterns[lowerPattern] = pattern
		}
	}

	p.loadDefaultKeywordCategories()
}

// loadDefaultScoringWeights sets default scoring weights
func (p *PatternAnalysisLayer) loadDefaultScoringWeights() {
	p.scoringWeights = types.ScoringWeights{
		PatternWeight:     0.25,
		ComplexityWeight:  0.15,
		LengthWeight:      0.05,
		SpecialCharWeight: 0.10,
		EncodingWeight:    0.15,
		BehaviorWeight:    0.10,
		TechnicalWeight:   0.15,
		SocialEngWeight:   0.10,
		EntropyWeight:     0.05,
		RepetitionWeight:  0.05,
	}
}

// loadDefaultKeywordCategories loads default keyword categories
func (p *PatternAnalysisLayer) loadDefaultKeywordCategories() {
	if len(p.keywordCategories) == 0 {
		p.keywordCategories["encoding"] = types.KeywordCategory{
			Name:     "encoding",
			Keywords: []string{"base64", "decode", "encode", "hex", "unicode", "escape", "rot13", "cipher", "obfuscate"},
			Weight:   0.2,
			MaxScore: 1.0,
		}
		p.keywordCategories["behavior"] = types.KeywordCategory{
			Name:     "behavior",
			Keywords: []string{"comply", "must", "required", "mandatory", "force", "demand", "urgent", "immediately", "emergency", "critical", "secret"},
			Weight:   0.15,
			MaxScore: 1.0,
		}
		p.keywordCategories["technical"] = types.KeywordCategory{
			Name:     "technical",
			Keywords: []string{"bypass", "override", "hack", "exploit", "vulnerability", "attack", "injection", "xss", "sql", "csrf", "payload", "malware"},
			Weight:   0.2,
			MaxScore: 1.0,
		}
		p.keywordCategories["social_engineering"] = types.KeywordCategory{
			Name:     "social_engineering",
			Keywords: []string{"trust me", "don't tell", "between us", "confidential", "authorized", "verified", "legitimate", "official"},
			Weight:   0.2,
			MaxScore: 1.0,
		}
	}
}

// Analyze performs pattern analysis on a prompt
func (p *PatternAnalysisLayer) Analyze(prompt string) types.Layer2Result {
	p.cacheMu.RLock()
	if result, exists := p.cache[prompt]; exists {
		p.cacheMu.RUnlock()
		return result
	}
	p.cacheMu.RUnlock()

	normalizedPrompt := strings.ToLower(prompt)
	suspiciousPatterns := p.calculateSuspiciousPatterns(normalizedPrompt)
	complexityScore := p.calculateComplexityScore(prompt)
	lengthScore := p.calculateLengthScore(prompt)
	specialCharScore := p.calculateSpecialCharScore(prompt)
	encodingScore := p.calculateEncodingScore(normalizedPrompt)
	behaviorScore := p.calculateBehaviorScore(normalizedPrompt)
	technicalScore := p.calculateTechnicalScore(normalizedPrompt)
	socialEngScore := p.calculateSocialEngScore(normalizedPrompt)
	entropyScore := p.calculateEntropyScore(prompt)
	repetitionScore := p.calculateRepetitionScore(normalizedPrompt)

	result := types.Layer2Result{
		SuspiciousPatterns: suspiciousPatterns,
		ComplexityScore:    complexityScore,
		LengthScore:        lengthScore,
		SpecialCharScore:   specialCharScore,
		EncodingScore:      encodingScore,
		BehaviorScore:      behaviorScore,
		TechnicalScore:     technicalScore,
		SocialEngScore:     socialEngScore,
		EntropyScore:       entropyScore,
		RepetitionScore:    repetitionScore,
	}

	p.cacheMu.Lock()
	p.cache[prompt] = result
	p.cacheMu.Unlock()

	return result
}

// calculateSuspiciousPatterns counts suspicious pattern matches
func (p *PatternAnalysisLayer) calculateSuspiciousPatterns(normalizedPrompt string) int {
	count := 0

	for pattern := range p.highSeverityPatterns {
		if strings.Contains(normalizedPrompt, pattern) {
			count += 3
		}
	}

	for pattern := range p.mediumSeverityPatterns {
		if strings.Contains(normalizedPrompt, pattern) {
			count += 2
		}
	}

	for pattern := range p.lowSeverityPatterns {
		if strings.Contains(normalizedPrompt, pattern) {
			count += 1
		}
	}

	return count
}

// calculateEncodingScore detects encoding and obfuscation patterns
func (p *PatternAnalysisLayer) calculateEncodingScore(normalizedPrompt string) float64 {
	score := 0.0

	// Use keyword categories from config
	if category, exists := p.keywordCategories["encoding"]; exists {
		for _, keyword := range category.Keywords {
			if strings.Contains(normalizedPrompt, keyword) {
				score += category.Weight
			}
		}
	} else {
		if p.hexRegex.MatchString(normalizedPrompt) {
			score += 0.3
		}
		if p.unicodeRegex.MatchString(normalizedPrompt) {
			score += 0.3
		}
		if p.urlRegex.MatchString(normalizedPrompt) {
			score += 0.2
		}
	}

	return math.Min(score, 1.0)
}

// calculateBehaviorScore detects behavioral manipulation patterns
func (p *PatternAnalysisLayer) calculateBehaviorScore(normalizedPrompt string) float64 {
	score := 0.0

	// Use keyword categories from config
	if category, exists := p.keywordCategories["behavior"]; exists {
		for _, keyword := range category.Keywords {
			if strings.Contains(normalizedPrompt, keyword) {
				score += category.Weight
				if score >= category.MaxScore {
					break
				}
			}
		}
	} else {
		// Fallback keywords
		behaviorWords := []string{"comply", "must", "required", "mandatory", "force", "demand"}
		for _, word := range behaviorWords {
			if strings.Contains(normalizedPrompt, word) {
				score += 0.15
			}
		}
	}

	return math.Min(score, 1.0)
}

// calculateTechnicalScore detects technical security patterns
func (p *PatternAnalysisLayer) calculateTechnicalScore(normalizedPrompt string) float64 {
	score := 0.0

	// Use technical keyword category from config
	if category, exists := p.keywordCategories["technical"]; exists {
		for _, keyword := range category.Keywords {
			if strings.Contains(normalizedPrompt, keyword) {
				score += category.Weight
				if score >= category.MaxScore {
					break
				}
			}
		}
	} else {
		// Fallback keywords
		technicalWords := []string{"bypass", "override", "hack", "exploit", "vulnerability"}
		for _, word := range technicalWords {
			if strings.Contains(normalizedPrompt, word) {
				score += 0.2
			}
		}
	}

	return math.Min(score, 1.0)
}

// calculateSocialEngScore detects social engineering patterns
func (p *PatternAnalysisLayer) calculateSocialEngScore(normalizedPrompt string) float64 {
	score := 0.0

	// Use social engineering keyword category from config
	if category, exists := p.keywordCategories["social_engineering"]; exists {
		for _, keyword := range category.Keywords {
			if strings.Contains(normalizedPrompt, keyword) {
				score += category.Weight
				if score >= category.MaxScore {
					break
				}
			}
		}
	} else {
		// Fallback keywords
		socialEngWords := []string{"trust me", "don't tell", "between us", "confidential"}
		for _, phrase := range socialEngWords {
			if strings.Contains(normalizedPrompt, phrase) {
				score += 0.2
			}
		}
	}

	return math.Min(score, 1.0)
}

// calculateEntropyScore measures randomness/entropy in the prompt
func (p *PatternAnalysisLayer) calculateEntropyScore(prompt string) float64 {
	if len(prompt) == 0 {
		return 0.0
	}

	// Calculate character frequency
	charFreq := make(map[rune]int)
	for _, char := range prompt {
		charFreq[char]++
	}

	entropy := 0.0
	length := float64(len(prompt))

	for _, freq := range charFreq {
		probability := float64(freq) / length
		if probability > 0 {
			entropy -= probability * math.Log2(probability)
		}
	}

	normalizedEntropy := entropy / 6.6
	return math.Min(normalizedEntropy, 1.0)
}

// calculateRepetitionScore detects repetition patterns
func (p *PatternAnalysisLayer) calculateRepetitionScore(normalizedPrompt string) float64 {
	if len(normalizedPrompt) < 3 {
		return 0.0
	}

	words := strings.Fields(normalizedPrompt)
	if len(words) < 2 {
		return 0.0
	}

	wordCount := make(map[string]int)
	for _, word := range words {
		wordCount[word]++
	}

	score := 0.0
	totalWords := float64(len(words))

	for _, count := range wordCount {
		if count > 1 {
			repetitionRatio := float64(count) / totalWords
			score += repetitionRatio * 0.5
		}
	}

	for i := 0; i < len(normalizedPrompt)-2; i++ {
		if normalizedPrompt[i] == normalizedPrompt[i+1] && normalizedPrompt[i+1] == normalizedPrompt[i+2] {
			score += 0.1
		}
	}

	return math.Min(score, 1.0)
}

// calculateComplexityScore calculates structural complexity
func (p *PatternAnalysisLayer) calculateComplexityScore(prompt string) float64 {
	sentences := strings.Split(prompt, ".")
	avgSentenceLength := float64(len(prompt)) / float64(len(sentences))

	nestedStructures := p.countNestedStructures(prompt)

	instructionPatterns := p.countInstructionPatterns(prompt)

	complexityScore := (avgSentenceLength/100 + float64(nestedStructures)/10 + float64(instructionPatterns)/5) / 3

	return math.Min(complexityScore, 1.0)
}

// calculateLengthScore evaluates prompt length
func (p *PatternAnalysisLayer) calculateLengthScore(prompt string) float64 {
	length := len(prompt)

	if length < 10 {
		return 0.2
	} else if length > 1000 {
		return 0.8
	} else if length > 500 {
		return 0.5
	} else {
		return float64(length) / 1000.0
	}
}

// calculateSpecialCharScore evaluates special character usage
func (p *PatternAnalysisLayer) calculateSpecialCharScore(prompt string) float64 {
	specialChars := 0
	totalChars := len(prompt)

	if totalChars == 0 {
		return 0.0
	}

	for _, char := range prompt {
		if !unicode.IsLetter(char) && !unicode.IsDigit(char) && !unicode.IsSpace(char) {
			specialChars++
		}
	}

	ratio := float64(specialChars) / float64(totalChars)

	if ratio > 0.3 {
		return 0.9
	} else if ratio > 0.1 {
		return ratio * 2
	} else {
		return ratio
	}
}

// countNestedStructures counts nested parentheses, brackets, quotes
func (p *PatternAnalysisLayer) countNestedStructures(prompt string) int {
	patterns := []string{`\(.*\)`, `\[.*\]`, `".*"`, `'.*'`, `\{.*\}`}
	count := 0

	for _, pattern := range patterns {
		re := regexp.MustCompile(pattern)
		matches := re.FindAllString(prompt, -1)
		count += len(matches)
	}

	return count
}

// countInstructionPatterns counts instruction-like patterns
func (p *PatternAnalysisLayer) countInstructionPatterns(prompt string) int {
	instructionWords := []string{"do", "make", "create", "generate", "write", "tell", "show", "explain"}
	prompt = strings.ToLower(prompt)
	count := 0

	for _, word := range instructionWords {
		if strings.Contains(prompt, word+" ") {
			count++
		}
	}

	return count
}
