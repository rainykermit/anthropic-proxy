package convert

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/thomas-illiet/anthropic-proxy/internal/config"
)

func TestFitContextWindowLeavesSmallRequestsAlone(t *testing.T) {
	o := &OpenAIRequest{
		Model:     "test",
		MaxTokens: 1024,
		Messages: []OpenAIMessage{
			{Role: "system", Content: json.RawMessage(`"be helpful"`)},
			{Role: "user", Content: json.RawMessage(`"hello"`)},
		},
	}
	got := FitContextWindow(o, &config.Config{ContextWindow: 32768, ContextReserve: 4096})
	if got.DroppedMessages != 0 {
		t.Fatalf("dropped %d messages from a small request", got.DroppedMessages)
	}
	if len(o.Messages) != 2 {
		t.Fatalf("messages = %+v", o.Messages)
	}
}

func TestFitContextWindowTrimsOldestTurns(t *testing.T) {
	filler := strings.Repeat("word ", 400)
	o := &OpenAIRequest{
		Model:     "test",
		MaxTokens: 512,
		Messages: []OpenAIMessage{
			{Role: "system", Content: mustJSON("system prompt")},
			{Role: "user", Content: mustJSON("turn one " + filler)},
			{Role: "assistant", ToolCalls: []OpenAIToolCall{{
				ID: "call_1", Type: "function",
				Function: OpenAIFunctionCall{Name: "lookup", Arguments: `{"q":"a"}`},
			}}},
			{Role: "tool", ToolCallID: "call_1", Content: mustJSON("result one " + filler)},
			{Role: "user", Content: mustJSON("turn two " + filler)},
			{Role: "assistant", Content: mustJSON("reply two")},
			{Role: "user", Content: mustJSON("the latest question")},
		},
	}

	got := FitContextWindow(o, &config.Config{ContextWindow: 1200, ContextReserve: 256})
	if got.DroppedMessages == 0 {
		t.Fatal("expected the oldest turns to be dropped")
	}
	if o.Messages[0].Role != "system" {
		t.Fatalf("system prompt was not preserved: %+v", o.Messages[0])
	}
	last := o.Messages[len(o.Messages)-1]
	if last.Role != "user" || string(last.Content) != mustJSONString("the latest question") {
		t.Fatalf("final user turn was not preserved: %+v", last)
	}
	if !strings.Contains(string(o.Messages[1].Content), "truncated") {
		t.Fatalf("no truncation notice was inserted: %+v", o.Messages[1])
	}

	// Every remaining tool message must still have its originating assistant call.
	open := map[string]bool{}
	for _, m := range o.Messages {
		for _, tc := range m.ToolCalls {
			open[tc.ID] = true
		}
		if m.Role == "tool" && !open[m.ToolCallID] {
			t.Fatalf("orphaned tool result %q survived trimming: %+v", m.ToolCallID, o.Messages)
		}
	}
}

func TestFitContextWindowClampsMaxTokens(t *testing.T) {
	o := &OpenAIRequest{
		Model:     "test",
		MaxTokens: 32000,
		Messages:  []OpenAIMessage{{Role: "user", Content: mustJSON("hello")}},
	}
	got := FitContextWindow(o, &config.Config{ContextWindow: 8192, ContextReserve: 1024})
	if o.MaxTokens >= 32000 || o.MaxTokens <= 0 {
		t.Fatalf("max_tokens = %d, want it clamped inside the 8192 window", o.MaxTokens)
	}
	if got.PromptTokens+o.MaxTokens > 8192 {
		t.Fatalf("prompt %d + max_tokens %d exceeds the window", got.PromptTokens, o.MaxTokens)
	}
}

func mustJSON(s string) json.RawMessage {
	b, _ := json.Marshal(s)
	return b
}

func mustJSONString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
