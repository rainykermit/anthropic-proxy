package convert

import (
	"encoding/json"
	"regexp"
	"strings"
)

var (
	jsonFencePattern   = regexp.MustCompile("(?s)^```(?:json)?\\s*(.*?)\\s*```$")
	trailingCommaAfter = regexp.MustCompile(`,\s*([}\]])`)
	pythonLiteral      = regexp.MustCompile(`\b(True|False|None)\b`)
)

// RepairToolArguments normalizes the arguments string of an upstream tool call into a
// JSON object. Open-weight models routinely wrap arguments in Markdown fences, append
// trailing commas, or emit Python literals; treating those as unusable and silently
// substituting an empty object makes the client invoke the tool with no arguments at all,
// which is far worse than reporting the failure. ok is false only when nothing usable
// could be recovered.
func RepairToolArguments(raw string) (args json.RawMessage, ok bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return json.RawMessage(`{}`), true
	}
	if isJSONObject(trimmed) {
		return json.RawMessage(trimmed), true
	}

	for _, candidate := range toolArgumentCandidates(trimmed) {
		if isJSONObject(candidate) {
			return json.RawMessage(candidate), true
		}
	}
	return nil, false
}

// toolArgumentCandidates returns progressively more aggressive repairs of a malformed
// arguments string, cheapest and safest first.
func toolArgumentCandidates(s string) []string {
	candidates := []string{}
	add := func(v string) {
		v = strings.TrimSpace(v)
		if v != "" {
			candidates = append(candidates, v)
		}
	}

	unfenced := s
	if m := jsonFencePattern.FindStringSubmatch(s); m != nil {
		unfenced = m[1]
		add(unfenced)
	}

	// Some models prepend a short natural-language preamble before the object.
	if balanced := firstBalancedObject(unfenced); balanced != "" && balanced != unfenced {
		add(balanced)
		unfenced = balanced
	}

	add(trailingCommaAfter.ReplaceAllString(unfenced, "$1"))
	add(pythonLiteral.ReplaceAllStringFunc(unfenced, func(lit string) string {
		switch lit {
		case "True":
			return "true"
		case "False":
			return "false"
		default:
			return "null"
		}
	}))

	// Both repairs together, for output that has more than one defect.
	combined := trailingCommaAfter.ReplaceAllString(unfenced, "$1")
	combined = pythonLiteral.ReplaceAllStringFunc(combined, func(lit string) string {
		switch lit {
		case "True":
			return "true"
		case "False":
			return "false"
		default:
			return "null"
		}
	})
	add(combined)

	return candidates
}

// firstBalancedObject extracts the first brace-balanced JSON object from a string,
// ignoring braces that appear inside string literals.
func firstBalancedObject(s string) string {
	start := strings.IndexByte(s, '{')
	if start < 0 {
		return ""
	}
	depth := 0
	inString := false
	escaped := false
	for i := start; i < len(s); i++ {
		c := s[i]
		switch {
		case escaped:
			escaped = false
		case c == '\\' && inString:
			escaped = true
		case c == '"':
			inString = !inString
		case inString:
			// Braces inside string literals must not affect nesting depth.
		case c == '{':
			depth++
		case c == '}':
			depth--
			if depth == 0 {
				return s[start : i+1]
			}
		}
	}
	return ""
}

// isJSONObject reports whether s parses as a JSON object rather than any other JSON value.
func isJSONObject(s string) bool {
	if !strings.HasPrefix(strings.TrimSpace(s), "{") {
		return false
	}
	var probe map[string]any
	return json.Unmarshal([]byte(s), &probe) == nil
}
