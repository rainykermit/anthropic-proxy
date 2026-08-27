package convert

import (
	"encoding/json"
	"fmt"

	"github.com/thomas-illiet/anthropic-proxy/internal/config"
)

// truncationNotice replaces the turns removed to fit the upstream context window. Telling
// the model that history was dropped is important: silently shortening the transcript is
// what makes a long session look like it has forgotten what was already agreed.
const truncationNotice = "[Earlier conversation was truncated to fit the model's context window. " +
	"Ask the user to repeat anything you need that is no longer visible.]"

// FitResult describes what the context guard had to do to make a request fit.
type FitResult struct {
	PromptTokens    int
	DroppedMessages int
	MaxTokens       int
}

// FitContextWindow trims conversation history and clamps the completion budget so the
// request fits the upstream model's context window.
//
// Claude Code is stateless: it resends the whole transcript on every turn and sizes it for
// Anthropic's 200k window. Pointed at a smaller local model the request eventually exceeds
// what the runtime accepts, and the session dies with an upstream error or, worse, the
// runtime silently drops the oldest tokens and the model loses the thread. Trimming here
// keeps the request valid and makes the loss explicit to the model.
func FitContextWindow(o *OpenAIRequest, cfg *config.Config) FitResult {
	result := FitResult{MaxTokens: o.MaxTokens}
	if o == nil {
		return result
	}

	costs := messageTokenCosts(o)
	result.PromptTokens = totalCost(costs) + requestOverheadTokens(o)

	if cfg == nil || cfg.ContextWindow <= 0 {
		return result
	}

	reserve := cfg.ContextReserve
	if reserve <= 0 {
		reserve = 4096
	}
	promptBudget := cfg.ContextWindow - reserve

	if result.PromptTokens > promptBudget {
		dropped, freed := dropOldestTurns(o, costs, result.PromptTokens-promptBudget)
		result.DroppedMessages = dropped
		result.PromptTokens -= freed
	}

	// Whatever the client asked for, the reply cannot exceed what is left in the window.
	if available := cfg.ContextWindow - result.PromptTokens; available > 0 {
		if o.MaxTokens == 0 || o.MaxTokens > available {
			o.MaxTokens = available
		}
	}
	result.MaxTokens = o.MaxTokens
	return result
}

// dropOldestTurns removes whole conversation turns from the front of the message list
// until at least need tokens are freed, and reports how many messages went and how many
// tokens that freed.
//
// Messages are removed in groups that start at a user turn, because an assistant message
// carrying tool_calls and the tool messages answering it must never be separated: an
// orphaned tool result is rejected by most OpenAI-compatible runtimes.
func dropOldestTurns(o *OpenAIRequest, costs []int, need int) (int, int) {
	start := firstDroppableIndex(o)
	if start >= len(o.Messages) {
		return 0, 0
	}

	// Never drop the most recent turn: without it there is no request left to answer.
	lastBoundary := lastTurnBoundary(o, start)

	freed := 0
	cut := start
	for cut < lastBoundary && freed < need {
		next := nextTurnBoundary(o, cut+1, lastBoundary)
		for i := cut; i < next; i++ {
			freed += costs[i]
		}
		cut = next
	}
	if cut == start {
		return 0, 0
	}

	notice, _ := json.Marshal(truncationNotice)
	kept := make([]OpenAIMessage, 0, len(o.Messages)-(cut-start)+1)
	kept = append(kept, o.Messages[:start]...)
	kept = append(kept, OpenAIMessage{Role: "user", Content: notice})
	kept = append(kept, o.Messages[cut:]...)
	o.Messages = kept

	// The notice itself costs tokens, so report the net saving.
	freed -= approxTokens(truncationNotice) + perMessageOverhead
	if freed < 0 {
		freed = 0
	}
	return cut - start, freed
}

// firstDroppableIndex returns the index of the first message that may be removed, keeping
// any leading system messages in place.
func firstDroppableIndex(o *OpenAIRequest) int {
	i := 0
	for i < len(o.Messages) && o.Messages[i].Role == "system" {
		i++
	}
	return i
}

// nextTurnBoundary returns the index of the next user message at or after from, which is
// where a new conversation turn begins.
func nextTurnBoundary(o *OpenAIRequest, from, limit int) int {
	for i := from; i < limit; i++ {
		if o.Messages[i].Role == "user" {
			return i
		}
	}
	return limit
}

// lastTurnBoundary returns the index where the final user turn begins, so it is preserved.
func lastTurnBoundary(o *OpenAIRequest, start int) int {
	last := start
	for i := start; i < len(o.Messages); i++ {
		if o.Messages[i].Role == "user" {
			last = i
		}
	}
	return last
}

const perMessageOverhead = 4

// messageTokenCosts returns the token cost of each message, including per-message overhead.
func messageTokenCosts(o *OpenAIRequest) []int {
	codec := codecForModel(o.Model)
	costs := make([]int, len(o.Messages))
	for i, msg := range o.Messages {
		count := perMessageOverhead
		count += countText(codec, msg.Role)
		count += countText(codec, msg.Name)
		count += countRawContent(codec, msg.Content)
		count += countText(codec, msg.ToolCallID)
		count += countText(codec, msg.ReasoningContent)
		for _, tc := range msg.ToolCalls {
			count += perMessageOverhead
			count += countText(codec, tc.ID)
			count += countText(codec, tc.Type)
			count += countText(codec, tc.Function.Name)
			count += countText(codec, tc.Function.Arguments)
		}
		costs[i] = count
	}
	return costs
}

// requestOverheadTokens counts the non-message parts of the request, chiefly tool schemas,
// which dominate the prompt in an agent client such as Claude Code.
func requestOverheadTokens(o *OpenAIRequest) int {
	codec := codecForModel(o.Model)
	count := 0
	if len(o.Tools) > 0 {
		count += countJSON(codec, o.Tools)
	}
	if len(o.ToolChoice) > 0 {
		count += countText(codec, string(o.ToolChoice))
	}
	if len(o.Stop) > 0 {
		count += countJSON(codec, o.Stop)
	}
	if count > 0 {
		count += 3
	}
	return count
}

// totalCost sums per-message token costs.
func totalCost(costs []int) int {
	total := 0
	for _, c := range costs {
		total += c
	}
	return total
}

// approxTokens counts tokens in a fixed string using the default codec.
func approxTokens(s string) int {
	return countText(codecForModel(""), s)
}

// String renders a fit result for logging.
func (r FitResult) String() string {
	return fmt.Sprintf("prompt=%d max_tokens=%d dropped=%d", r.PromptTokens, r.MaxTokens, r.DroppedMessages)
}
