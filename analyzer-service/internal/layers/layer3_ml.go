package layers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"prompt-analyzer/internal/types"
)

// ModelServiceLayer handles prompt injection detection using the Python microservice
type ModelServiceLayer struct {
	serviceURL string
	client     *http.Client
}

// NewModelServiceLayer creates a new model service layer instance
func NewModelServiceLayer(serviceURL string) *ModelServiceLayer {
	return &ModelServiceLayer{
		serviceURL: serviceURL,
		client: &http.Client{
			Timeout: 30 * time.Second,
		},
	}
}


// Analyze performs model analysis using the Python microservice
func (m *ModelServiceLayer) Analyze(prompt string) (types.Layer3Result, error) {
	// Prepare request
	request := types.PredictionRequest{
		Prompt: prompt,
	}

	requestBody, err := json.Marshal(request)
	if err != nil {
		return m.getFallbackResult(), fmt.Errorf("failed to marshal request: %w", err)
	}

	// Make HTTP request to the model service
	resp, err := m.client.Post(
		m.serviceURL+"/predict",
		"application/json",
		bytes.NewBuffer(requestBody),
	)
	if err != nil {
		return m.getFallbackResult(), fmt.Errorf("failed to call model service: %w", err)
	}
	defer resp.Body.Close()

	// Check status code
	if resp.StatusCode != http.StatusOK {
		return m.getFallbackResult(), fmt.Errorf("model service returned status %d", resp.StatusCode)
	}

	// Read and parse response
	responseBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return m.getFallbackResult(), fmt.Errorf("failed to read response body: %w", err)
	}

	var prediction types.PredictionResponse
	if err := json.Unmarshal(responseBody, &prediction); err != nil {
		return m.getFallbackResult(), fmt.Errorf("failed to unmarshal response: %w", err)
	}

	// Convert to Layer3Result format
	return prediction.ToLayer3Result(), nil
}

// getFallbackResult returns a neutral result when the service is unavailable
func (m *ModelServiceLayer) getFallbackResult() types.Layer3Result {
	return types.Layer3Result{
		InjectionProbability: 0.5, // Neutral probability
		ModelConfidence:      0.0, // No confidence
		Classification:       "service_unavailable",
	}
}

// Close cleans up resources (for backward compatibility)
func (m *ModelServiceLayer) Close() error {
	return nil
}
