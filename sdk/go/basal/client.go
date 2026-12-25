package basal

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Client is a zero-cgo HTTP client for a local or sidecar `basal serve` instance.
type Client struct {
	baseURL    string
	httpClient *http.Client
}

// Option customizes a Client.
type Option func(*Client)

// WithHTTPClient sets a custom http.Client.
func WithHTTPClient(hc *http.Client) Option {
	return func(c *Client) {
		if hc != nil {
			c.httpClient = hc
		}
	}
}

// WithTimeout configures the default HTTP client timeout.
func WithTimeout(d time.Duration) Option {
	return func(c *Client) {
		c.httpClient.Timeout = d
	}
}

// NewClient creates a new basal HTTP client targeting baseURL (e.g. "http://127.0.0.1:7979").
func NewClient(baseURL string, opts ...Option) *Client {
	c := &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		httpClient: &http.Client{
			Timeout: 5 * time.Second,
		},
	}
	for _, opt := range opts {
		opt(c)
	}
	return c
}

// Healthz checks whether the basal server is ready.
func (c *Client) Healthz(ctx context.Context) error {
	var resp struct {
		Status string `json:"status"`
	}
	if err := c.doJSON(ctx, http.MethodGet, "/healthz", nil, &resp); err != nil {
		return err
	}
	if resp.Status != "ok" {
		return fmt.Errorf("unexpected healthz status: %q", resp.Status)
	}
	return nil
}

// Decide evaluates candidate actions for an entity and returns a Pass, Steer, or Veto decision.
func (c *Client) Decide(ctx context.Context, req DecideRequest) (Decision, error) {
	var out Decision
	if err := c.doJSON(ctx, http.MethodPost, "/v1/decide", req, &out); err != nil {
		return Decision{}, err
	}
	return out, nil
}

// Outcome records an observed reward for a previous trace_id.
func (c *Client) Outcome(ctx context.Context, req OutcomeRequest) (bool, error) {
	var resp struct {
		Applied bool `json:"applied"`
	}
	if err := c.doJSON(ctx, http.MethodPost, "/v1/outcome", req, &resp); err != nil {
		return false, err
	}
	return resp.Applied, nil
}

// BumpVersion increments an entity's context_version and immediately rehabilitates stale vetoes.
func (c *Client) BumpVersion(ctx context.Context, entityID string) (uint32, error) {
	req := struct {
		EntityID string `json:"entity_id"`
	}{EntityID: entityID}
	var resp struct {
		Version uint32 `json:"entity_context_version"`
	}
	if err := c.doJSON(ctx, http.MethodPost, "/v1/bump-version", req, &resp); err != nil {
		return 0, err
	}
	return resp.Version, nil
}

// AuditOPE fetches the honest SN-Switch-DR off-policy evaluation report.
func (c *Client) AuditOPE(ctx context.Context) (OpeReport, error) {
	var out OpeReport
	if err := c.doJSON(ctx, http.MethodGet, "/v1/ope", nil, &out); err != nil {
		return OpeReport{}, err
	}
	return out, nil
}

// Stats returns runtime diagnostics from the engine.
func (c *Client) Stats(ctx context.Context) (Stats, error) {
	var out Stats
	if err := c.doJSON(ctx, http.MethodGet, "/v1/stats", nil, &out); err != nil {
		return Stats{}, err
	}
	return out, nil
}

func (c *Client) doJSON(ctx context.Context, method, path string, in any, out any) error {
	var body io.Reader
	if in != nil {
		raw, err := json.Marshal(in)
		if err != nil {
			return fmt.Errorf("basal marshal %s: %w", path, err)
		}
		body = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, body)
	if err != nil {
		return fmt.Errorf("basal request %s: %w", path, err)
	}
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("basal http %s: %w", path, err)
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if err != nil {
		return fmt.Errorf("basal read %s: %w", path, err)
	}
	if resp.StatusCode >= 400 {
		var apiErr struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(respBytes, &apiErr) == nil && apiErr.Error != "" {
			return fmt.Errorf("basal api %d: %s", resp.StatusCode, apiErr.Error)
		}
		return fmt.Errorf("basal api %d: %s", resp.StatusCode, string(respBytes))
	}
	if out != nil {
		if err := json.Unmarshal(respBytes, out); err != nil {
			return fmt.Errorf("basal unmarshal %s: %w", path, err)
		}
	}
	return nil
}
