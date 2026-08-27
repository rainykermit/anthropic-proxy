package convert

import "testing"

func TestReasoningStripperWholeBlock(t *testing.T) {
	visible, reasoning := StripReasoningText("<think>plan it out</think>Here is the answer.")
	if visible != "Here is the answer." {
		t.Fatalf("visible = %q", visible)
	}
	if reasoning != "plan it out" {
		t.Fatalf("reasoning = %q", reasoning)
	}
}

func TestReasoningStripperSplitAcrossChunks(t *testing.T) {
	s := NewReasoningStripper(true)
	var visible, reasoning string
	for _, chunk := range []string{"<th", "ink>hid", "den</thi", "nk>vis", "ible"} {
		v, r := s.Write(chunk)
		visible += v
		reasoning += r
	}
	v, r := s.Flush()
	visible += v
	reasoning += r

	if visible != "visible" {
		t.Fatalf("visible = %q, want %q", visible, "visible")
	}
	if reasoning != "hidden" {
		t.Fatalf("reasoning = %q, want %q", reasoning, "hidden")
	}
}

func TestReasoningStripperUnterminatedBlockIsNotVisible(t *testing.T) {
	s := NewReasoningStripper(true)
	v1, r1 := s.Write("before<think>never closed")
	v2, r2 := s.Flush()
	if v1+v2 != "before" {
		t.Fatalf("visible = %q, want %q", v1+v2, "before")
	}
	if r1+r2 != "never closed" {
		t.Fatalf("reasoning = %q", r1+r2)
	}
}

func TestReasoningStripperPrefilledOpenTag(t *testing.T) {
	visible, reasoning := StripReasoningText("thought first</think>then the reply")
	if visible != "then the reply" {
		t.Fatalf("visible = %q", visible)
	}
	if reasoning != "thought first" {
		t.Fatalf("reasoning = %q", reasoning)
	}
}

func TestReasoningStripperDisabledIsPassthrough(t *testing.T) {
	s := NewReasoningStripper(false)
	v, r := s.Write("<think>kept</think>text")
	if v != "<think>kept</think>text" || r != "" {
		t.Fatalf("v = %q r = %q", v, r)
	}
}

func TestReasoningStripperFalseTagPrefix(t *testing.T) {
	s := NewReasoningStripper(true)
	v1, _ := s.Write("a < b and c")
	v2, _ := s.Flush()
	if v1+v2 != "a < b and c" {
		t.Fatalf("visible = %q", v1+v2)
	}
}
