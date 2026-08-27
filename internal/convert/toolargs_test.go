package convert

import (
	"encoding/json"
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
