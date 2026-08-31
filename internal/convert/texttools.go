package convert

import (
	"encoding/json"
	"regexp"
	"strings"
)

// Markers that delimit a tool call emitted as plain text. Different runtimes and chat
// templates use different ones, and a model will fall back to a format it saw in training
// whenever the server's parser fails to capture its preferred one.
var textToolCallMarkers = []struct {
	open, close string
	// keepDelimiters retains the opening and closing markers in the body handed to the
	// parser. The Qwen3-Coder form carries the tool name inside its opening tag
	// (<function=Bash>), so discarding the delimiter would discard the name.
	keepDelimiters bool
}{
	{"<tool_call>", "</tool_call>", false},
	{"<function_call>", "</function_call>", false},
	// A bare <function=...> block with no <tool_call> wrapper. This occurs when an
	// upstream tool-call parser consumes the opening wrapper, fails to parse what
	// follows, and passes the remainder through as assistant text.
	{"<function=", "</function>", true},
}

// orphanToolMarkers are closing tags left behind when an upstream parser consumed the
// matching opener. They carry no content and must not reach the user as text.
var orphanToolMarkers = []string{"</tool_call>", "</function_call>", "<tool_call>", "<function_call>"}

var (
	// Qwen3-Coder emits nested pseudo-XML rather than JSON inside <tool_call>.
	qwenFunctionPattern  = regexp.MustCompile(`(?s)<function\s*=\s*([^>\s]+)\s*>(.*?)</function\s*>`)
	qwenParameterPattern = regexp.MustCompile(`(?s)<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter\s*>`)

	// Qwen2.5 falls back to a fully nested XML form when its tool parser does not engage:
	//   <function_call><name>read_file</name><arguments><path>/x</path></arguments></function_call>
	xmlNameElement      = regexp.MustCompile(`(?s)<name\s*>(.*?)</name\s*>`)
	xmlArgumentsElement = regexp.MustCompile(`(?s)<arguments\s*>(.*?)</arguments\s*>`)
	// Go's regexp engine has no backreferences, so the closing tag is matched loosely
	// rather than against the captured name. Argument elements are flat scalars, so a
	// non-greedy match to the next closing tag is exact in practice.
	xmlChildElement = regexp.MustCompile(`(?s)<([A-Za-z_][\w.-]*)\s*>(.*?)</[A-Za-z_][\w.-]*\s*>`)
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
	// closer is the terminator for the marker that opened the call currently being read.
	closer string
	// openText and closeText are the delimiters re-attached to the body before parsing,
	// empty unless the active marker keeps them.
	openText  string
	closeText string
	pending   string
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

	openMarkers := make([]string, 0, len(textToolCallMarkers))
	for _, m := range textToolCallMarkers {
		openMarkers = append(openMarkers, m.open)
	}

	for {
		if e.inCall {
			idx := strings.Index(e.pending, e.closer)
			if idx < 0 {
				if final {
					// Unterminated block: surface the raw text rather than dropping it.
					visible.WriteString(e.openText + e.pending)
					e.pending = ""
					e.inCall = false
				}
				break
			}
			if call, ok := parseTextToolCall(e.openText + e.pending[:idx] + e.closeText); ok {
				calls = append(calls, call)
			}
			e.pending = e.pending[idx+len(e.closer):]
			e.inCall = false
			continue
		}

		idx, marker := firstIndexOfAny(e.pending, openMarkers)
		if idx >= 0 {
			visible.WriteString(e.pending[:idx])
			e.pending = e.pending[idx+len(marker):]
			e.inCall = true
			for _, m := range textToolCallMarkers {
				if m.open == marker {
					e.closer = m.close
					e.openText, e.closeText = "", ""
					if m.keepDelimiters {
						e.openText, e.closeText = m.open, m.close
					}
				}
			}
			continue
		}

		hold := 0
		if !final {
			hold = longestTagPrefixSuffix(e.pending, openMarkers)
		}
		visible.WriteString(e.pending[:len(e.pending)-hold])
		e.pending = e.pending[len(e.pending)-hold:]
		break
	}

	if final {
		visible.WriteString(e.pending)
		e.pending = ""
	}
	return stripOrphanToolMarkers(visible.String()), calls
}

// stripOrphanToolMarkers removes tool-call delimiters left stranded in visible text when
// an upstream parser consumed only part of a call.
func stripOrphanToolMarkers(text string) string {
	if text == "" {
		return text
	}
	for _, marker := range orphanToolMarkers {
		text = strings.ReplaceAll(text, marker, "")
	}
	return text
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
	if call, ok := parseQwenXMLToolCall(body); ok {
		return call, true
	}
	return parseNestedXMLToolCall(body)
}

// parseNestedXMLToolCall reads the fully nested XML form, where each argument is its own
// element inside <arguments>.
func parseNestedXMLToolCall(body string) (TextToolCall, bool) {
	nameMatch := xmlNameElement.FindStringSubmatch(body)
	if nameMatch == nil {
		return TextToolCall{}, false
	}
	name := strings.TrimSpace(nameMatch[1])
	if name == "" {
		return TextToolCall{}, false
	}

	args := map[string]any{}
	if argsMatch := xmlArgumentsElement.FindStringSubmatch(body); argsMatch != nil {
		for _, child := range xmlChildElement.FindAllStringSubmatch(argsMatch[1], -1) {
			key := strings.TrimSpace(child[1])
			if key != "" {
				args[key] = strings.TrimSpace(child[2])
			}
		}
	}

	encoded, err := json.Marshal(args)
	if err != nil {
		return TextToolCall{}, false
	}
	return TextToolCall{Name: name, Arguments: encoded}, true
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
