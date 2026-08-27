package proxy

import (
	"context"
	"net/http"

	"github.com/thomas-illiet/anthropic-proxy/internal/anthropic"
	"github.com/thomas-illiet/anthropic-proxy/internal/convert"
)

// handleStream forwards a converted request upstream and translates OpenAI SSE into Anthropic SSE.
func (p *Proxy) handleStream(w http.ResponseWriter, ctx context.Context, areq *anthropic.Request, oreq *convert.OpenAIRequest, reqID uint64, inputTokens int, metricLabels messageMetricLabels) {
	result := metricsResultError
	usage := anthropic.Usage{}
	defer func() {
		p.metrics.recordMessage(metricLabels, result, usage)
	}()

	ctx, cancel := context.WithTimeout(ctx, p.cfg.RequestTimeout)
	defer cancel()

	resp, err := p.openUpstreamStream(ctx, oreq, reqID)
	if err != nil {
		p.errorf("[#%d] upstream stream request failed: %v", reqID, err)
		anthropic.WriteError(w, http.StatusBadGateway, "api_error", "upstream: "+err.Error())
		return
	}
	defer resp.Body.Close()

	if p.writeUpstreamStreamError(w, resp, reqID, "upstream stream") {
		return
	}

	prepareSSEResponse(w)

	messageID := "msg_" + convert.RandomID()
	state, err := newStreamState(w, messageID, areq.Model, inputTokens, requestToolNames(areq.Tools), p.cfg.TokenReportScale())
	if err != nil {
		p.errorf("[#%d] stream init: %v", reqID, err)
		return
	}
	sanitizer := newResponseSanitizer(p.cfg)

	scanner := newStreamScanner(resp.Body)
	if ok := p.scanOpenAIStream(ctx, scanner, reqID, "", func(chunk convert.OpenAIStreamChunk) error {
		return p.handleNativeStreamChunk(state, sanitizer, chunk, reqID)
	}); !ok {
		return
	}

	finalUsage, ok := p.finishNativeStream(state, sanitizer, reqID)
	if !ok {
		return
	}
	usage = finalUsage
	result = metricsResultSuccess
	p.debugf("[#%d] stream ok stop=%s in=%d out=%d", reqID, state.finishReason, state.inputTokens, state.outputTokens)
}

// handleNativeStreamChunk translates one OpenAI native-tool stream chunk into Anthropic SSE events.
func (p *Proxy) handleNativeStreamChunk(state *streamState, sanitizer *responseSanitizer, chunk convert.OpenAIStreamChunk, reqID uint64) error {
	applyStreamUsage(state, chunk.Usage)

	if !state.messageStarted {
		if err := state.emitMessageStart(); err != nil {
			p.errorf("[#%d] emit start: %v", reqID, err)
			return err
		}
	}

	for _, ch := range chunk.Choices {
		if err := emitNativeReasoningDelta(state, sanitizer, ch); err != nil {
			return err
		}
		if err := emitNativeTextDelta(state, sanitizer, ch); err != nil {
			return err
		}

		// Tool-call deltas can arrive split across many chunks; streamState accumulates them.
		for _, tc := range ch.Delta.ToolCalls {
			state.recordToolDelta(tc)
		}

		if ch.FinishReason != nil && *ch.FinishReason != "" {
			state.finishReason = *ch.FinishReason
		}
	}
	return nil
}

// emitNativeReasoningDelta forwards reasoning arriving in a dedicated upstream field.
func emitNativeReasoningDelta(state *streamState, sanitizer *responseSanitizer, ch convert.OpenAIStreamChoice) error {
	reasoning := firstNonEmpty(ch.Delta.ReasoningContent, ch.Delta.Reasoning, ch.Delta.Thinking)
	return emitReasoning(state, sanitizer, reasoning)
}

// emitReasoning surfaces chain-of-thought as an Anthropic thinking block, or drops it when
// the client did not ask for thinking. Reasoning is never emitted as assistant text.
func emitReasoning(state *streamState, sanitizer *responseSanitizer, reasoning string) error {
	if reasoning == "" || !sanitizer.wantsThinking() {
		return nil
	}
	if err := state.openThinkingBlock(); err != nil {
		return err
	}
	return state.emitThinkingDelta(reasoning)
}

// emitNativeTextDelta sanitizes one content delta, then emits whatever is left as text.
func emitNativeTextDelta(state *streamState, sanitizer *responseSanitizer, ch convert.OpenAIStreamChoice) error {
	visible, reasoning, calls := sanitizer.processText(ch.Delta.Content)
	if err := emitReasoning(state, sanitizer, reasoning); err != nil {
		return err
	}
	for _, call := range calls {
		state.recordRecoveredToolCall(call)
	}
	if visible == "" {
		return nil
	}
	if err := state.openTextBlock(); err != nil {
		return err
	}
	return state.emitTextDelta(visible)
}

// finishNativeStream drains the sanitizer, emits the trailing events, and returns usage.
func (p *Proxy) finishNativeStream(state *streamState, sanitizer *responseSanitizer, reqID uint64) (anthropic.Usage, bool) {
	if !state.messageStarted {
		_ = state.emitMessageStart()
	}
	if err := flushSanitizer(state, sanitizer); err != nil {
		p.errorf("[#%d] flush stream: %v", reqID, err)
		return anthropic.Usage{}, false
	}
	if err := state.finish(); err != nil {
		p.errorf("[#%d] finish stream: %v", reqID, err)
		return anthropic.Usage{}, false
	}
	if len(state.malformedToolCalls) > 0 {
		p.warnf("[#%d] discarded %d malformed tool call(s): %v", reqID, len(state.malformedToolCalls), state.malformedToolCalls)
	}
	return streamUsage(state), true
}

// flushSanitizer releases text and tool calls still buffered when the upstream stream ends.
func flushSanitizer(state *streamState, sanitizer *responseSanitizer) error {
	visible, reasoning, calls := sanitizer.flush()
	if err := emitReasoning(state, sanitizer, reasoning); err != nil {
		return err
	}
	for _, call := range calls {
		state.recordRecoveredToolCall(call)
	}
	if visible == "" {
		return nil
	}
	if err := state.openTextBlock(); err != nil {
		return err
	}
	return state.emitTextDelta(visible)
}
