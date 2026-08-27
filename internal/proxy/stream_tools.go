package proxy

import (
	"fmt"
	"strings"

	"github.com/thomas-illiet/anthropic-proxy/internal/anthropic"
	"github.com/thomas-illiet/anthropic-proxy/internal/convert"
)

type pendingToolCall struct {
	id        string
	name      string
	arguments strings.Builder
}

// openToolBlock opens a tool_use content block for a buffered upstream tool call.
func (s *streamState) openToolBlock(oaiIdx int, id, name string) error {
	if err := s.closeCurrentBlock(); err != nil {
		return err
	}
	s.currentBlockIndex = s.nextBlockIndex
	s.nextBlockIndex++
	s.currentBlockType = "tool_use"
	s.toolBlockByOAIIdx[oaiIdx] = s.currentBlockIndex
	id = s.uniqueToolID(id)
	return s.emit("content_block_start", map[string]any{
		"type":  "content_block_start",
		"index": s.currentBlockIndex,
		"content_block": map[string]any{
			"type":  "tool_use",
			"id":    id,
			"name":  name,
			"input": map[string]any{},
		},
	})
}

// uniqueToolID returns the upstream tool ID when possible, otherwise generates a unique replacement.
func (s *streamState) uniqueToolID(id string) string {
	if id != "" && !s.usedToolIDs[id] {
		s.usedToolIDs[id] = true
		return id
	}
	for {
		candidate := "toolu_" + convert.RandomID()
		if !s.usedToolIDs[candidate] {
			s.usedToolIDs[candidate] = true
			return candidate
		}
	}
}

// emitToolArgsDelta emits an input_json_delta event for a tool_use block.
func (s *streamState) emitToolArgsDelta(idx int, partial string) error {
	return s.emit("content_block_delta", map[string]any{
		"type":  "content_block_delta",
		"index": idx,
		"delta": map[string]any{
			"type":         "input_json_delta",
			"partial_json": partial,
		},
	})
}

// recordRecoveredToolCall queues a tool call that was recovered from the model's text
// output. Recovered calls are keyed by descending negative indices so they can never
// collide with the upstream-assigned indices of natively parsed calls.
func (s *streamState) recordRecoveredToolCall(call convert.TextToolCall) {
	s.recoveredToolSeq--
	idx := s.recoveredToolSeq
	pending := &pendingToolCall{name: call.Name}
	pending.arguments.Write(call.Arguments)
	s.toolCalls[idx] = pending
	s.toolOrder = append(s.toolOrder, idx)
}

// recordToolDelta buffers upstream tool-call deltas until they can form valid Anthropic blocks.
func (s *streamState) recordToolDelta(tc convert.OpenAIStreamToolCall) {
	pending, ok := s.toolCalls[tc.Index]
	if !ok {
		pending = &pendingToolCall{}
		s.toolCalls[tc.Index] = pending
		s.toolOrder = append(s.toolOrder, tc.Index)
	}
	if tc.ID != "" {
		pending.id = tc.ID
	}
	if tc.Function == nil {
		return
	}
	if tc.Function.Name != "" {
		if pending.name == "" {
			pending.name = tc.Function.Name
		} else if pending.name != tc.Function.Name {
			pending.name += tc.Function.Name
		}
	}
	if tc.Function.Arguments != "" {
		pending.arguments.WriteString(tc.Function.Arguments)
	}
}

// flushToolCalls emits buffered tool calls as Anthropic tool_use blocks and reports how
// many were emitted.
//
// Arguments that will not parse are repaired rather than replaced with an empty object.
// Substituting "{}" produced a syntactically valid call with every argument stripped, so
// the client would run a tool such as Bash with no command at all and report a confusing
// failure. A call that cannot be repaired is dropped and described in a text block, which
// leaves the model a chance to reissue it correctly on the next turn.
func (s *streamState) flushToolCalls() (int, error) {
	if len(s.toolOrder) == 0 {
		return 0, nil
	}
	if err := s.closeCurrentBlock(); err != nil {
		return 0, err
	}

	emitted := 0
	for _, oaiIdx := range s.toolOrder {
		pending := s.toolCalls[oaiIdx]
		if pending == nil {
			continue
		}
		name, named := s.resolveToolName(pending.name, oaiIdx)
		if !named {
			s.malformedToolCalls = append(s.malformedToolCalls, "<unnamed>")
			if err := s.emitUnnamedToolNotice(); err != nil {
				return emitted, err
			}
			continue
		}

		raw := pending.arguments.String()
		args, ok := convert.RepairToolArguments(raw)
		if !ok {
			s.malformedToolCalls = append(s.malformedToolCalls, name)
			if err := s.emitMalformedToolNotice(name, raw); err != nil {
				return emitted, err
			}
			continue
		}

		if err := s.openToolBlock(oaiIdx, pending.id, name); err != nil {
			return emitted, err
		}
		if err := s.emitToolArgsDelta(s.currentBlockIndex, string(args)); err != nil {
			return emitted, err
		}
		if err := s.closeCurrentBlock(); err != nil {
			return emitted, err
		}
		emitted++
	}
	return emitted, nil
}

// emitMalformedToolNotice tells the client, in plain text, that a tool call was unusable.
func (s *streamState) emitMalformedToolNotice(name, raw string) error {
	if err := s.openTextBlock(); err != nil {
		return err
	}
	notice := fmt.Sprintf("\n[proxy] Discarded a malformed call to tool %q: its arguments were not valid JSON (%s).\n", name, truncate(raw, 200))
	if err := s.emitTextDelta(notice); err != nil {
		return err
	}
	return s.closeCurrentBlock()
}

// resolveToolName determines which tool a call refers to when the upstream stream never
// sent a name, reporting false when it cannot be known.
//
// Guessing by position was actively unsafe. Claude Code offers well over a dozen tools, so
// picking the one that happens to sit at the same index would invoke an arbitrary tool --
// running a shell command when the model meant to read a file, for instance. The only
// unambiguous case is a request offering exactly one tool; otherwise the call is dropped.
func (s *streamState) resolveToolName(name string, oaiIdx int) (string, bool) {
	if name != "" {
		return name, true
	}
	if len(s.fallbackToolNames) == 1 {
		return s.fallbackToolNames[0], true
	}
	return "", false
}

// emitUnnamedToolNotice tells the client that a nameless tool call was discarded.
func (s *streamState) emitUnnamedToolNotice() error {
	if err := s.openTextBlock(); err != nil {
		return err
	}
	notice := "\n[proxy] Discarded a tool call that arrived without a tool name.\n"
	if err := s.emitTextDelta(notice); err != nil {
		return err
	}
	return s.closeCurrentBlock()
}

// requestToolNames extracts custom tool names from the original Anthropic request.
func requestToolNames(tools []anthropic.Tool) []string {
	names := make([]string, 0, len(tools))
	for _, t := range tools {
		if t.Type != "" && t.Type != "custom" {
			continue
		}
		if t.Name != "" {
			names = append(names, t.Name)
		}
	}
	return names
}
