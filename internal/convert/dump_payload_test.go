package convert

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/thomas-illiet/anthropic-proxy/internal/anthropic"
	"github.com/thomas-illiet/anthropic-proxy/internal/config"
)

// toolResultRequest is the conversation shape that replays a tool call and its result,
// which is the core of every agent turn after the first.
func toolResultRequest() *anthropic.Request {
	return &anthropic.Request{
		Model:     "claude-sonnet-4-6",
		MaxTokens: 512,
		System:    json.RawMessage(`"You are a helpful coding assistant."`),
		Tools: []anthropic.Tool{{
			Name:        "read_file",
			Description: "Read the contents of a file from the local filesystem.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`),
		}},
		Messages: []anthropic.Message{
			{Role: "user", Content: json.RawMessage(`"What is in the file /etc/hostname?"`)},
			{Role: "assistant", Content: json.RawMessage(`[{"type":"tool_use","id":"toolu_x","name":"read_file","input":{"path":"/etc/hostname"}}]`)},
			{Role: "user", Content: json.RawMessage(`[{"type":"tool_result","tool_use_id":"toolu_x","content":"biggus-machina"}]`)},
		},
	}
}

// TestAssistantToolCallMessageAlwaysHasContent guards the field whose absence trips chat
// templates and server request handling on the tool-result round trip.
func TestAssistantToolCallMessageAlwaysHasContent(t *testing.T) {
	cfg := &config.Config{DefaultModel: "upstream", ForceModel: true, ToolFormat: config.ToolFormatNative}
	o, err := ToOpenAI(toolResultRequest(), cfg)
	if err != nil {
		t.Fatal(err)
	}

	var assistant *OpenAIMessage
	for i := range o.Messages {
		if o.Messages[i].Role == "assistant" {
			assistant = &o.Messages[i]
		}
	}
	if assistant == nil {
		t.Fatal("no assistant message was produced")
	}
	if len(assistant.ToolCalls) != 1 {
		t.Fatalf("tool calls = %+v", assistant.ToolCalls)
	}
	if assistant.Content == nil {
		t.Fatal("assistant message carrying tool_calls has no content field at all")
	}

	// The serialized form is what the upstream actually parses, so assert on that.
	raw, _ := json.Marshal(assistant)
	if !strings.Contains(string(raw), `"content"`) {
		t.Fatalf("serialized assistant message omits content: %s", raw)
	}
}

// TestToolResultMessageIsWellFormed checks the tool message that answers the call.
func TestToolResultMessageIsWellFormed(t *testing.T) {
	cfg := &config.Config{DefaultModel: "upstream", ForceModel: true, ToolFormat: config.ToolFormatNative}
	o, err := ToOpenAI(toolResultRequest(), cfg)
	if err != nil {
		t.Fatal(err)
	}

	last := o.Messages[len(o.Messages)-1]
	if last.Role != "tool" {
		t.Fatalf("last message role = %q, want tool", last.Role)
	}
	if last.ToolCallID != "toolu_x" {
		t.Fatalf("tool_call_id = %q, want it to match the assistant call", last.ToolCallID)
	}
	if string(last.Content) != `"biggus-machina"` {
		t.Fatalf("tool content = %s", last.Content)
	}
}

// TestToolChoiceDefaultsToAutoWhenToolsPresent guards the field whose absence made an
// SGLang/Qwen2.5 backend re-emit its previous tool call rather than use the tool result.
func TestToolChoiceDefaultsToAutoWhenToolsPresent(t *testing.T) {
	cfg := &config.Config{DefaultModel: "upstream", ForceModel: true, ToolFormat: config.ToolFormatNative}
	o, err := ToOpenAI(toolResultRequest(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if string(o.ToolChoice) != `"auto"` {
		t.Fatalf("tool_choice = %s, want \"auto\" when the client omits it", o.ToolChoice)
	}
}

// An explicit client choice must still win over the default.
func TestExplicitToolChoiceIsPreserved(t *testing.T) {
	cfg := &config.Config{DefaultModel: "upstream", ForceModel: true, ToolFormat: config.ToolFormatNative}
	req := toolResultRequest()
	req.ToolChoice = &anthropic.ToolChoice{Type: "any"}
	o, err := ToOpenAI(req, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if string(o.ToolChoice) != `"required"` {
		t.Fatalf("tool_choice = %s, want the client's choice to be preserved", o.ToolChoice)
	}
}

// A request with no tools must not carry a tool_choice at all.
func TestNoToolChoiceWithoutTools(t *testing.T) {
	cfg := &config.Config{DefaultModel: "upstream", ForceModel: true, ToolFormat: config.ToolFormatNative}
	req := toolResultRequest()
	req.Tools = nil
	o, err := ToOpenAI(req, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(o.ToolChoice) != 0 {
		t.Fatalf("tool_choice = %s, want none when no tools are offered", o.ToolChoice)
	}
}
