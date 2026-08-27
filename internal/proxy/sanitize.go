package proxy

import (
	"github.com/thomas-illiet/anthropic-proxy/internal/config"
	"github.com/thomas-illiet/anthropic-proxy/internal/convert"
)

// responseSanitizer cleans one upstream response's text channel before it reaches the
// client. It removes inline chain-of-thought and recovers tool calls that the upstream
// runtime failed to parse out of the text, both of which otherwise surface to the user
// as raw internal markup in place of a working agent turn.
type responseSanitizer struct {
	reasoning    *convert.ReasoningStripper
	tools        *convert.TextToolCallExtractor
	emitThinking bool
}

// newResponseSanitizer builds a sanitizer from proxy configuration.
func newResponseSanitizer(cfg *config.Config) *responseSanitizer {
	return &responseSanitizer{
		reasoning:    convert.NewReasoningStripper(cfg.StripReasoningEnabled()),
		tools:        convert.NewTextToolCallExtractor(cfg.RecoverTextToolCallsEnabled()),
		emitThinking: cfg.EmitThinkingEnabled(),
	}
}

// processText runs one upstream content delta through reasoning stripping and then
// text tool-call recovery, in that order: a tool call emitted inside a reasoning block
// is a thought about calling a tool, not an actual invocation.
func (s *responseSanitizer) processText(delta string) (visible string, reasoning string, calls []convert.TextToolCall) {
	if delta == "" {
		return "", "", nil
	}
	visible, reasoning = s.reasoning.Write(delta)
	visible, calls = s.tools.Write(visible)
	return visible, reasoning, calls
}

// flush releases everything still buffered once the upstream stream ends.
func (s *responseSanitizer) flush() (visible string, reasoning string, calls []convert.TextToolCall) {
	visible, reasoning = s.reasoning.Flush()
	visible, calls = s.tools.Write(visible)

	tail, tailCalls := s.tools.Flush()
	return visible + tail, reasoning, append(calls, tailCalls...)
}

// wantsThinking reports whether recovered reasoning should be surfaced to the client as
// Anthropic thinking blocks rather than discarded.
func (s *responseSanitizer) wantsThinking() bool {
	return s != nil && s.emitThinking
}
