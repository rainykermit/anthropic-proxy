package proxy

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"time"
)

// retryBaseDelay is the first backoff interval; each further attempt doubles it.
const retryBaseDelay = 250 * time.Millisecond

// doUpstream sends one upstream request, retrying transient failures.
//
// Local model servers are usually supervised with automatic restarts, and they are also
// restarted deliberately whenever a model or flag changes. Without a retry, any of those
// turns a user's in-flight request into a hard error and ends the turn. Retrying is safe
// here because nothing has been written to the client yet: the response body is only
// consumed, and the SSE headers only sent, after a successful attempt is returned.
func (p *Proxy) doUpstream(ctx context.Context, body []byte, acceptSSE bool, reqID uint64) (*http.Response, error) {
	attempts := 1
	if p.cfg != nil && p.cfg.UpstreamRetries > 0 {
		attempts += p.cfg.UpstreamRetries
	}

	var lastErr error
	for attempt := 0; attempt < attempts; attempt++ {
		if attempt > 0 {
			delay := retryBaseDelay << (attempt - 1)
			p.warnf("[#%d] retrying upstream in %s (attempt %d of %d)", reqID, delay, attempt+1, attempts)
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(delay):
			}
		}

		req, err := http.NewRequestWithContext(ctx, "POST", p.cfg.UpstreamURL, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		setUpstreamAuthHeader(req, p.cfg.UpstreamKey)
		if acceptSSE {
			req.Header.Set("Accept", "text/event-stream")
		}

		resp, err := p.client.Do(req)
		if err != nil {
			// A cancelled or timed-out request is the caller's decision, not a transient
			// upstream fault, so it must not be retried.
			if ctx.Err() != nil {
				return nil, err
			}
			lastErr = err
			continue
		}

		// On the final attempt the response is returned whatever its status, so the
		// caller can forward the upstream's own status and error text to the client.
		if !isRetryableStatus(resp.StatusCode) || attempt == attempts-1 {
			return resp, nil
		}

		// Drain and close so the connection can be reused by the next attempt.
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 8<<10))
		_ = resp.Body.Close()
		p.warnf("[#%d] upstream returned retryable status=%d", reqID, resp.StatusCode)
	}

	return nil, lastErr
}

// isRetryableStatus reports whether an upstream status is worth another attempt.
// Only failures that are plausibly transient qualify: a 4xx means the request itself is
// wrong and replaying it would fail identically.
func isRetryableStatus(status int) bool {
	switch status {
	case http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
		return true
	}
	return false
}
