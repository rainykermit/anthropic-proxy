package convert

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestRepairToolArguments(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"already valid", `{"path":"/tmp/x"}`, `{"path":"/tmp/x"}`},
		{"empty means no args", "", `{}`},
		{"markdown fenced", "```json\n{\"path\":\"/tmp/x\"}\n```", `{"path":"/tmp/x"}`},
		{"trailing comma", `{"path":"/tmp/x",}`, `{"path":"/tmp/x"}`},
		{"python literals", `{"recursive":True,"limit":None}`, `{"recursive":true,"limit":null}`},
		{"prose preamble", `Sure! {"path":"/tmp/x"}`, `{"path":"/tmp/x"}`},
		{"braces inside string", `{"cmd":"echo {}"}`, `{"cmd":"echo {}"}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := RepairToolArguments(tc.in)
			if !ok {
				t.Fatalf("repair failed for %q", tc.in)
			}
			var a, b any
			if err := json.Unmarshal(got, &a); err != nil {
				t.Fatalf("result is not valid JSON: %s", got)
			}
			_ = json.Unmarshal([]byte(tc.want), &b)
			ja, _ := json.Marshal(a)
			jb, _ := json.Marshal(b)
			if string(ja) != string(jb) {
				t.Fatalf("got %s, want %s", ja, jb)
			}
		})
	}
}

func TestRepairToolArgumentsUnrecoverable(t *testing.T) {
	if _, ok := RepairToolArguments("this is not arguments at all"); ok {
		t.Fatal("expected unrecoverable input to report failure")
	}
}

func TestTextToolCallExtractorHermesJSON(t *testing.T) {
	e := NewTextToolCallExtractor(true)
	visible, calls := e.Write(`Let me look. <tool_call>{"name":"Read","arguments":{"path":"/etc/hosts"}}</tool_call>`)
	tail, more := e.Flush()
	visible += tail
	calls = append(calls, more...)

	if len(calls) != 1 {
		t.Fatalf("got %d calls, want 1", len(calls))
	}
	if calls[0].Name != "Read" {
		t.Fatalf("name = %q", calls[0].Name)
	}
	if string(calls[0].Arguments) != `{"path":"/etc/hosts"}` {
		t.Fatalf("arguments = %s", calls[0].Arguments)
	}
	if visible != "Let me look. " {
		t.Fatalf("visible = %q", visible)
	}
}

func TestTextToolCallExtractorQwenXML(t *testing.T) {
	body := "<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
	e := NewTextToolCallExtractor(true)
	_, calls := e.Write(body)
	_, more := e.Flush()
	calls = append(calls, more...)

	if len(calls) != 1 {
		t.Fatalf("got %d calls, want 1", len(calls))
	}
	if calls[0].Name != "Bash" {
		t.Fatalf("name = %q", calls[0].Name)
	}
	if string(calls[0].Arguments) != `{"command":"ls -la"}` {
		t.Fatalf("arguments = %s", calls[0].Arguments)
	}
}

func TestTextToolCallExtractorSplitAcrossChunks(t *testing.T) {
	e := NewTextToolCallExtractor(true)
	var visible string
	var calls []TextToolCall
	for _, chunk := range []string{"ok <tool", "_call>{\"name\":\"Read\",", `"arguments":{"path":"/x"}}`, "</tool_", "call> done"} {
		v, c := e.Write(chunk)
		visible += v
		calls = append(calls, c...)
	}
	v, c := e.Flush()
	visible += v
	calls = append(calls, c...)

	if len(calls) != 1 || calls[0].Name != "Read" {
		t.Fatalf("calls = %+v", calls)
	}
	if visible != "ok  done" {
		t.Fatalf("visible = %q", visible)
	}
}

func TestTextToolCallExtractorLeavesPlainTextAlone(t *testing.T) {
	e := NewTextToolCallExtractor(true)
	v1, calls := e.Write("just a normal answer with < and > characters")
	v2, _ := e.Flush()
	if len(calls) != 0 {
		t.Fatalf("unexpected calls %+v", calls)
	}
	if v1+v2 != "just a normal answer with < and > characters" {
		t.Fatalf("visible = %q", v1+v2)
	}
}

// TestTextToolCallExtractorNestedFunctionCallXML covers the fully nested form Qwen2.5
// falls back to when the server's tool parser does not engage. Observed verbatim from a
// live SGLang server running Qwen2.5-Coder with --tool-call-parser qwen25.
func TestTextToolCallExtractorNestedFunctionCallXML(t *testing.T) {
	body := "```xml\n<function_call>\n  <name>read_file</name>\n  <arguments>\n    <path>/etc/hostname</path>\n  </arguments>\n</function_call>\n```"
	e := NewTextToolCallExtractor(true)
	visible, calls := e.Write(body)
	tail, more := e.Flush()
	visible += tail
	calls = append(calls, more...)

	if len(calls) != 1 {
		t.Fatalf("got %d calls, want 1: visible=%q", len(calls), visible)
	}
	if calls[0].Name != "read_file" {
		t.Fatalf("name = %q", calls[0].Name)
	}
	if string(calls[0].Arguments) != `{"path":"/etc/hostname"}` {
		t.Fatalf("arguments = %s", calls[0].Arguments)
	}
	if strings.Contains(visible, "function_call") {
		t.Fatalf("raw markup leaked into visible text: %q", visible)
	}
}

// Both marker styles must still work once more than one is recognized.
func TestTextToolCallExtractorHandlesBothMarkerStyles(t *testing.T) {
	for _, tc := range []struct{ name, body string }{
		{"hermes", `<tool_call>{"name":"read_file","arguments":{"path":"/x"}}</tool_call>`},
		{"nested xml", "<function_call><name>read_file</name><arguments><path>/x</path></arguments></function_call>"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := NewTextToolCallExtractor(true)
			_, calls := e.Write(tc.body)
			_, more := e.Flush()
			calls = append(calls, more...)
			if len(calls) != 1 || calls[0].Name != "read_file" {
				t.Fatalf("calls = %+v", calls)
			}
			if string(calls[0].Arguments) != `{"path":"/x"}` {
				t.Fatalf("arguments = %s", calls[0].Arguments)
			}
		})
	}
}
