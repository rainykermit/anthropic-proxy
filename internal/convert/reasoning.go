package convert

import "strings"

// Open and close markers used by open-weight models to delimit chain-of-thought.
// Qwen, DeepSeek-R1 and their derivatives all emit one of these inside the normal
// assistant content channel unless the serving runtime is started with a reasoning
// parser. Without stripping, the raw thoughts render as assistant text in the client.
var (
	reasoningOpenTags  = []string{"<think>", "<thinking>", "<reasoning>"}
	reasoningCloseTags = []string{"</think>", "</thinking>", "</reasoning>"}
)

// ReasoningStripper separates inline chain-of-thought from user-visible assistant text.
//
// It is written for streaming: a delimiter may be split across any number of upstream
// chunks, so a trailing fragment that could still grow into a delimiter is held back
// rather than emitted. Callers must call Flush when the upstream stream ends to release
// whatever is still buffered.
type ReasoningStripper struct {
	enabled bool
	inThink bool
	pending string
}

// NewReasoningStripper creates a stripper. When enabled is false every call is a passthrough.
func NewReasoningStripper(enabled bool) *ReasoningStripper {
	return &ReasoningStripper{enabled: enabled}
}

// Write consumes one upstream text chunk and returns the text safe to show the user
// plus any chain-of-thought recovered from it.
func (s *ReasoningStripper) Write(chunk string) (visible string, reasoning string) {
	if s == nil || !s.enabled {
		return chunk, ""
	}
	if chunk == "" {
		return "", ""
	}
	s.pending += chunk
	return s.drain(false)
}

// Flush releases buffered text at end of stream. An unterminated reasoning block is
// reported as reasoning rather than leaking to the user as assistant text.
func (s *ReasoningStripper) Flush() (visible string, reasoning string) {
	if s == nil || !s.enabled {
		return "", ""
	}
	return s.drain(true)
}

// drain repeatedly consumes complete delimiters from the pending buffer. When final is
// false it retains any suffix that could still become a delimiter once more text arrives.
func (s *ReasoningStripper) drain(final bool) (string, string) {
	var visible, reasoning strings.Builder

	for {
		if s.inThink {
			idx, tag := firstIndexOfAny(s.pending, reasoningCloseTags)
			if idx >= 0 {
				reasoning.WriteString(s.pending[:idx])
				s.pending = s.pending[idx+len(tag):]
				s.inThink = false
				continue
			}
			// Inside a reasoning block with no close tag yet: everything except a possible
			// partial close tag is reasoning.
			hold := 0
			if !final {
				hold = longestTagPrefixSuffix(s.pending, reasoningCloseTags)
			}
			reasoning.WriteString(s.pending[:len(s.pending)-hold])
			s.pending = s.pending[len(s.pending)-hold:]
			break
		}

		openIdx, openTag := firstIndexOfAny(s.pending, reasoningOpenTags)
		closeIdx, closeTag := firstIndexOfAny(s.pending, reasoningCloseTags)

		// A close tag with no preceding open tag means the chat template pre-filled the
		// opening delimiter, so the text before it is reasoning that was never marked.
		if closeIdx >= 0 && (openIdx < 0 || closeIdx < openIdx) {
			reasoning.WriteString(s.pending[:closeIdx])
			s.pending = s.pending[closeIdx+len(closeTag):]
			continue
		}

		if openIdx >= 0 {
			visible.WriteString(s.pending[:openIdx])
			s.pending = s.pending[openIdx+len(openTag):]
			s.inThink = true
			continue
		}

		hold := 0
		if !final {
			hold = longestTagPrefixSuffix(s.pending, append(reasoningOpenTags, reasoningCloseTags...))
		}
		visible.WriteString(s.pending[:len(s.pending)-hold])
		s.pending = s.pending[len(s.pending)-hold:]
		break
	}

	if final {
		s.pending = ""
	}
	return visible.String(), reasoning.String()
}

// firstIndexOfAny returns the earliest occurrence of any tag and the tag that matched.
func firstIndexOfAny(s string, tags []string) (int, string) {
	best := -1
	bestTag := ""
	for _, tag := range tags {
		if idx := strings.Index(s, tag); idx >= 0 && (best < 0 || idx < best) {
			best = idx
			bestTag = tag
		}
	}
	return best, bestTag
}

// longestTagPrefixSuffix returns the length of the longest suffix of s that is a strict
// prefix of one of the tags, i.e. the number of trailing bytes that must be held back
// because they may still grow into a complete delimiter.
func longestTagPrefixSuffix(s string, tags []string) int {
	maxHold := 0
	for _, tag := range tags {
		limit := len(tag) - 1
		if limit > len(s) {
			limit = len(s)
		}
		for n := limit; n > 0; n-- {
			if strings.HasPrefix(tag, s[len(s)-n:]) {
				if n > maxHold {
					maxHold = n
				}
				break
			}
		}
	}
	return maxHold
}

// StripReasoningText removes complete reasoning blocks from a non-streaming response body.
func StripReasoningText(text string) (visible string, reasoning string) {
	s := NewReasoningStripper(true)
	v1, r1 := s.Write(text)
	v2, r2 := s.Flush()
	return v1 + v2, r1 + r2
}
