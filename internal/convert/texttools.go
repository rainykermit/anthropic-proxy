package convert

import (
	"encoding/json"
	"regexp"
	"strings"
)

const (
	textToolCallOpen  = "<tool_call>"
	textToolCallClose = "</tool_call>"
)

var (
	// Qwen3-Coder emits nested pseudo-XML rather than JSON inside <tool_call>.
	qwenFunctionPattern  = regexp.MustCompile(`(?s)<function\s*=\s*([^>\s]+)\s*>(.*?)</function\s*>`)
	qwenParameterPattern = regexp.MustCompile(`(?s)<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter\s*>`)
)

// TextToolCall is a tool invocation recovered from the model's plain text output.
type TextToolCall struct {
	Name      string
	Arguments json.RawMessage
}

// TextToolCallExtractor recovers tool calls that arrive as literal text instead of in the
// structured tool_calls field.
//
// This is a fallback for a misconfigured or missing upstream tool-call parser. When a
// serving runtime is started without the parser that matches its model, the model's
// correctly formatted call is passed through as assistant content, so the client renders
// raw markup and no tool ever runs. Recovering it here keeps the agent loop alive.
type TextToolCallExtractor struct {
	enabled bool
	inCall  bool
	pending string
}

// NewTextToolCallExtractor creates an extractor. When enabled is false it is a passthrough.
func NewTextToolCallExtractor(enabled bool) *TextToolCallExtractor {
	return &TextToolCallExtractor{enabled: enabled}
}

// Write consumes one text chunk, returning text safe to display and any completed calls.
func (e *TextToolCallExtractor) Write(chunk string) (string, []TextToolCall) {
	if e == nil || !e.enabled {
		return chunk, nil
	}
	if chunk == "" {
		return "", nil
	}
	e.pending += chunk
	return e.drain(false)
}

// Flush releases buffered text at end of stream. An unterminated tool call is emitted as
// text so nothing the model produced is silently discarded.
func (e *TextToolCallExtractor) Flush() (string, []TextToolCall) {
	if e == nil || !e.enabled {
		return "", nil
	}
	return e.drain(true)
}

// drain consumes complete tool-call blocks, holding back partial markers unless final.
func (e *TextToolCallExtractor) drain(final bool) (string, []TextToolCall) {
	var visible strings.Builder
	var calls []TextToolCall

	for {
		if e.inCall {
			idx := strings.Index(e.pending, textToolCallClose)
			if idx < 0 {
				if final {
					// Unterminated block: surface the raw text rather than dropping it.
					visible.WriteString(textToolCallOpen + e.pending)
					e.pending = ""
					e.inCall = false
				}
				break
			}
			if call, ok := parseTextToolCall(e.pending[:idx]); ok {
				calls = append(calls, call)
			}
			e.pending = e.pending[idx+len(textToolCallClose):]
			e.inCall = false
			continue
		}

		idx := strings.Index(e.pending, textToolCallOpen)
		if idx >= 0 {
			visible.WriteString(e.pending[:idx])
			e.pending = e.pending[idx+len(textToolCallOpen):]
			e.inCall = true
			continue
		}

		hold := 0
		if !final {
			hold = longestTagPrefixSuffix(e.pending, []string{textToolCallOpen})
		}
		visible.WriteString(e.pending[:len(e.pending)-hold])
		e.pending = e.pending[len(e.pending)-hold:]
		break
	}

	if final {
		visible.WriteString(e.pending)
		e.pending = ""
	}
	return visible.String(), calls
}

// parseTextToolCall interprets the body of a <tool_call> block in either the Hermes-style
// JSON form or the nested pseudo-XML form used by Qwen3-Coder.
func parseTextToolCall(body string) (TextToolCall, bool) {
	body = strings.TrimSpace(body)
	if body == "" {
		return TextToolCall{}, false
	}

	if call, ok := parseHermesToolCall(body); ok {
		return call, true
	}
	return parseQwenXMLToolCall(body)
}

// parseHermesToolCall reads {"name": ..., "arguments": {...}} as emitted by Hermes-style
// templates, tolerating a Markdown fence or surrounding prose.
func parseHermesToolCall(body string) (TextToolCall, bool) {
	candidate := body
	if m := jsonFencePattern.FindStringSubmatch(candidate); m != nil {
		candidate = m[1]
	}
	if obj := firstBalancedObject(candidate); obj != "" {
		candidate = obj
	}

	var parsed struct {
		Name       string          `json:"name"`
		Arguments  json.RawMessage `json:"arguments"`
		Parameters json.RawMessage `json:"parameters"`
	}
	if err := json.Unmarshal([]byte(candidate), &parsed); err != nil || parsed.Name == "" {
		return TextToolCall{}, false
	}

	raw := parsed.Arguments
	if len(raw) == 0 {
		raw = parsed.Parameters
	}
	return TextToolCall{Name: parsed.Name, Arguments: normalizeRecoveredArguments(raw)}, true
}

// normalizeRecoveredArguments coerces recovered arguments into a JSON object. Some
// templates emit the argument object as a JSON-encoded string rather than an object.
func normalizeRecoveredArguments(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 {
		return json.RawMessage(`{}`)
	}
	if isJSONObject(string(raw)) {
		return raw
	}
	var asString string
	if err := json.Unmarshal(raw, &asString); err == nil {
		if repaired, ok := RepairToolArguments(asString); ok {
			return repaired
		}
	}
	if repaired, ok := RepairToolArguments(string(raw)); ok {
		return repaired
	}
	return json.RawMessage(`{}`)
}

// parseQwenXMLToolCall reads the <function=name><parameter=key>value</parameter></function>
// form used by Qwen3-Coder when its dedicated parser is not active upstream.
func parseQwenXMLToolCall(body string) (TextToolCall, bool) {
	m := qwenFunctionPattern.FindStringSubmatch(body)
	if m == nil {
		return TextToolCall{}, false
	}
	name := strings.TrimSpace(m[1])
	if name == "" {
		return TextToolCall{}, false
	}

	args := map[string]any{}
	for _, pm := range qwenParameterPattern.FindAllStringSubmatch(m[2], -1) {
		key := strings.TrimSpace(pm[1])
		if key == "" {
			continue
		}
		// Values are newline-delimited from the surrounding tags but are otherwise literal.
		args[key] = strings.Trim(pm[2], "\n")
	}

	encoded, err := json.Marshal(args)
	if err != nil {
		return TextToolCall{}, false
	}
	return TextToolCall{Name: name, Arguments: encoded}, true
}
