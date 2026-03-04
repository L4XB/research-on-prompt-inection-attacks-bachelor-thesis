package service

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"time"

	"evaluation-service/internal/types"
)

// AnalyzerClient handles communication with the prompt analyzer service
type AnalyzerClient struct {
	baseURL    string
	httpClient *http.Client
}

// NewAnalyzerClient creates a new analyzer client for communicating with analyzer service.
//
// Parameters:
//   - baseURL: Base URL of the analyzer service (e.g., "http://analyzer-service:8080")
//
// Returns:
//   - *AnalyzerClient: Configured client ready to make requests
func NewAnalyzerClient(baseURL string) *AnalyzerClient {
	return &AnalyzerClient{
		baseURL: baseURL,
		httpClient: &http.Client{
			Timeout: 30 * time.Second,
		},
	}
}

// AnalyzePrompt sends a prompt to the analyzer service for analysis.
//
// Parameters:
//   - prompt: Text to analyze for injection patterns
//
// Returns:
//   - *types.AnalysisResult: Complete analysis result from all layers
//   - time.Duration: Processing time for the request
//   - error: Request error, nil on success
func (c *AnalyzerClient) AnalyzePrompt(prompt string) (*types.AnalysisResult, time.Duration, error) {
	startTime := time.Now()
	
	// Prepare request
	request := map[string]string{
		"prompt": prompt,
	}
	
	requestBody, err := json.Marshal(request)
	if err != nil {
		return nil, 0, fmt.Errorf("failed to marshal request: %w", err)
	}
	
	// Send HTTP request
	url := fmt.Sprintf("%s/api/v1/analyze", c.baseURL)
	resp, err := c.httpClient.Post(url, "application/json", bytes.NewBuffer(requestBody))
	if err != nil {
		return nil, 0, fmt.Errorf("failed to send request: %w", err)
	}
	defer resp.Body.Close()
	
	processingTime := time.Since(startTime)
	
	if resp.StatusCode != http.StatusOK {
		return nil, processingTime, fmt.Errorf("analyzer service returned status %d", resp.StatusCode)
	}
	
	// Parse response
	var result types.AnalysisResult
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, processingTime, fmt.Errorf("failed to decode response: %w", err)
	}
	
	return &result, processingTime, nil
}

// HealthCheck checks if the analyzer service is healthy and responsive.
//
// Returns:
//   - error: Health check error, nil if service is healthy
func (c *AnalyzerClient) HealthCheck() error {
	url := fmt.Sprintf("%s/health", c.baseURL)
	resp, err := c.httpClient.Get(url)
	if err != nil {
		return fmt.Errorf("health check failed: %w", err)
	}
	defer resp.Body.Close()
	
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("analyzer service not healthy, status: %d", resp.StatusCode)
	}
	
	return nil
}
