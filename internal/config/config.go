package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/spf13/viper"
	"github.com/thomas-illiet/anthropic-proxy/internal/anthropic"
	"github.com/thomas-illiet/anthropic-proxy/internal/logging"
)

type Config struct {
	ListenAddr          string
	UpstreamURL         string
	UpstreamKey         string
	DefaultModel        string
	ToolFormat          string
	ModelMap            map[string]string
	ModelAliases        map[string]string
	ModelDisplayNames   map[string]string
	ForceModel          bool
	LogLevel            string
	ExpectedClientKey   string
	RequestTimeout      time.Duration
	MaxRequestBody      int64
	ForwardCacheControl bool

	// Sampling overrides. Claude Code sends parameters tuned for Anthropic models
	// (typically temperature 1), which drives open-weight models into repetition and
	// instruction drift. Any field set here replaces what the client asked for.
	Temperature       *float64
	TopP              *float64
	TopK              *int
	MinP              *float64
	PresencePenalty   *float64
	FrequencyPenalty  *float64
	RepetitionPenalty *float64

	// Output and context budgeting.
	MaxOutputTokens int
	ContextWindow   int
	ContextReserve  int

	// ClientContextWindow is the window size the client believes the model has. Claude
	// Code sizes its transcript for Anthropic models and decides when to compact from
	// the token counts it is told. Pointed at a smaller local model it would never
	// compact in time, and the proxy would silently drop history the client still
	// believes is present. Setting this scales reported input token counts so the
	// client's own compaction triggers at the right real-world point.
	ClientContextWindow int

	// UpstreamRetries is how many times a failed upstream attempt is retried before the
	// request is failed. Local model servers are commonly supervised with automatic
	// restarts, and a retry rides over one instead of killing the user's turn.
	UpstreamRetries int

	// DropImages replaces image content with a text placeholder. Text-only models reject
	// image parts outright, which turns a pasted screenshot into a hard request failure.
	DropImages bool

	// Response repair. These two default to enabled, so they are tri-state pointers:
	// a nil value means "unset, use the safe default". A plain bool would make the Go
	// zero value silently disable sanitizing for any Config not built by Load.
	StripReasoning       *bool
	EmitThinking         bool
	RecoverTextToolCalls *bool
}

const (
	ToolFormatXML    = "xml"
	ToolFormatNative = "native"
)

const envPrefix = "ANTHROPIC_PROXY_"

const (
	envListenAddr             = envPrefix + "LISTEN_ADDR"
	envUpstreamURL            = envPrefix + "UPSTREAM_URL"
	envUpstreamAPIKey         = envPrefix + "UPSTREAM_API_KEY"
	envDefaultModel           = envPrefix + "DEFAULT_MODEL"
	envToolFormat             = envPrefix + "TOOL_FORMAT"
	envForceModel             = envPrefix + "FORCE_MODEL"
	envModelMap               = envPrefix + "MODEL_MAP"
	envDefaultOpusModel       = envPrefix + "DEFAULT_OPUS_MODEL"
	envDefaultOpusModelName   = envPrefix + "DEFAULT_OPUS_MODEL_NAME"
	envDefaultSonnetModel     = envPrefix + "DEFAULT_SONNET_MODEL"
	envDefaultSonnetModelName = envPrefix + "DEFAULT_SONNET_MODEL_NAME"
	envDefaultHaikuModel      = envPrefix + "DEFAULT_HAIKU_MODEL"
	envDefaultHaikuModelName  = envPrefix + "DEFAULT_HAIKU_MODEL_NAME"
	envClientKey              = envPrefix + "CLIENT_KEY"
	envRequestTimeoutSec      = envPrefix + "REQUEST_TIMEOUT_SEC"
	envMaxRequestBodyBytes    = envPrefix + "MAX_REQUEST_BODY_BYTES"
	envForwardCacheControl    = envPrefix + "FORWARD_CACHE_CONTROL"
	envLogLevel               = envPrefix + "LOG_LEVEL"

	envTemperature       = envPrefix + "TEMPERATURE"
	envTopP              = envPrefix + "TOP_P"
	envTopK              = envPrefix + "TOP_K"
	envMinP              = envPrefix + "MIN_P"
	envPresencePenalty   = envPrefix + "PRESENCE_PENALTY"
	envFrequencyPenalty  = envPrefix + "FREQUENCY_PENALTY"
	envRepetitionPenalty = envPrefix + "REPETITION_PENALTY"

	envMaxOutputTokens = envPrefix + "MAX_OUTPUT_TOKENS"
	envContextWindow   = envPrefix + "CONTEXT_WINDOW"
	envContextReserve  = envPrefix + "CONTEXT_RESERVE"

	envClientContextWindow  = envPrefix + "CLIENT_CONTEXT_WINDOW"
	envUpstreamRetries      = envPrefix + "UPSTREAM_RETRIES"
	envDropImages           = envPrefix + "DROP_IMAGES"
	envStripReasoning       = envPrefix + "STRIP_REASONING"
	envEmitThinking         = envPrefix + "EMIT_THINKING"
	envRecoverTextToolCalls = envPrefix + "RECOVER_TEXT_TOOL_CALLS"
)

// Load reads the current directory .env file and environment variables into a validated Config.
func Load() (*Config, error) {
	v, err := newViper()
	if err != nil {
		return nil, err
	}
	return load(v)
}

// newViper creates an isolated Viper instance for one config load.
func newViper() (*viper.Viper, error) {
	v := viper.New()
	v.SetConfigType("env")
	v.AutomaticEnv()

	setDefaults(v)

	if _, err := os.Stat(".env"); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return v, nil
		}
		return nil, err
	}
	v.SetConfigFile(".env")
	if err := v.ReadInConfig(); err != nil {
		return nil, err
	}
	return v, nil
}

// setDefaults registers every supported key and its default value.
func setDefaults(v *viper.Viper) {
	v.SetDefault(envListenAddr, ":8787")
	v.SetDefault(envUpstreamURL, "https://api.openai.com/v1/chat/completions")
	v.SetDefault(envToolFormat, ToolFormatNative)
	v.SetDefault(envForceModel, true)
	v.SetDefault(envRequestTimeoutSec, 600)
	v.SetDefault(envMaxRequestBodyBytes, int64(32<<20))
	v.SetDefault(envForwardCacheControl, false)
	v.SetDefault(envLogLevel, "")
	v.SetDefault(envStripReasoning, true)
	v.SetDefault(envEmitThinking, false)
	v.SetDefault(envRecoverTextToolCalls, true)
	v.SetDefault(envContextReserve, 4096)
	v.SetDefault(envUpstreamRetries, 2)
	v.SetDefault(envDropImages, false)
	v.SetDefault(envDefaultOpusModel, anthropic.DefaultOpusModel)
	v.SetDefault(envDefaultSonnetModel, anthropic.DefaultSonnetModel)
	v.SetDefault(envDefaultHaikuModel, anthropic.DefaultHaikuModel)
}

// getBool parses a boolean config value with a default fallback.
func getBool(v *viper.Viper, k string, d bool) bool {
	if !v.IsSet(k) {
		return d
	}
	switch strings.ToLower(strings.TrimSpace(v.GetString(k))) {
	case "1", "true", "yes", "on":
		return true
	case "0", "false", "no", "off":
		return false
	default:
		return d
	}
}

// getInt parses a positive integer config value with a default fallback.
func getInt(v *viper.Viper, k string, d int) int {
	if !v.IsSet(k) {
		return d
	}
	var n int
	if _, err := fmt.Sscanf(v.GetString(k), "%d", &n); err != nil || n <= 0 {
		return d
	}
	return n
}

// getNonNegativeInt parses an integer config value that may legitimately be zero,
// which getInt cannot express because it treats zero as unset.
func getNonNegativeInt(v *viper.Viper, k string, d int) int {
	if !v.IsSet(k) {
		return d
	}
	n, err := strconv.Atoi(strings.TrimSpace(v.GetString(k)))
	if err != nil || n < 0 {
		return d
	}
	return n
}

// getPositiveInt64 parses a positive int64 config value with a default fallback.
func getPositiveInt64(v *viper.Viper, k string, d int64) int64 {
	if !v.IsSet(k) {
		return d
	}
	var n int64
	if _, err := fmt.Sscanf(v.GetString(k), "%d", &n); err != nil || n <= 0 {
		return d
	}
	return n
}

// TokenReportScale returns the factor by which reported input token counts are
// multiplied so that a client sizing its transcript for a larger window compacts at the
// right point for the model actually serving it. It returns 1 when scaling is not
// configured or would shrink the reported count.
func (c *Config) TokenReportScale() float64 {
	if c == nil || c.ClientContextWindow <= 0 || c.ContextWindow <= 0 {
		return 1
	}
	scale := float64(c.ClientContextWindow) / float64(c.ContextWindow)
	if scale < 1 {
		return 1
	}
	return scale
}

// ScaleReportedTokens applies TokenReportScale to one input-side token count.
func (c *Config) ScaleReportedTokens(n int) int {
	if n <= 0 {
		return n
	}
	scale := c.TokenReportScale()
	if scale == 1 {
		return n
	}
	return int(float64(n) * scale)
}

// boolPtr returns a pointer to b, marking a tri-state flag as explicitly set.
func boolPtr(b bool) *bool { return &b }

// StripReasoningEnabled reports whether inline chain-of-thought is removed from model
// output. It defaults to true so that a zero-valued Config still sanitizes.
func (c *Config) StripReasoningEnabled() bool {
	if c == nil || c.StripReasoning == nil {
		return true
	}
	return *c.StripReasoning
}

// RecoverTextToolCallsEnabled reports whether tool calls left in the text channel are
// recovered. It defaults to true so that a zero-valued Config still recovers them.
func (c *Config) RecoverTextToolCallsEnabled() bool {
	if c == nil || c.RecoverTextToolCalls == nil {
		return true
	}
	return *c.RecoverTextToolCalls
}

// EmitThinkingEnabled reports whether reasoning is surfaced as Anthropic thinking blocks.
func (c *Config) EmitThinkingEnabled() bool {
	return c != nil && c.EmitThinking
}

// getFloatPtr parses an optional float config value, returning nil when unset or invalid
// so that the client-supplied value is left untouched.
func getFloatPtr(v *viper.Viper, k string) *float64 {
	if !v.IsSet(k) {
		return nil
	}
	raw := strings.TrimSpace(v.GetString(k))
	if raw == "" {
		return nil
	}
	n, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return nil
	}
	return &n
}

// getIntPtr parses an optional integer config value, returning nil when unset or invalid.
func getIntPtr(v *viper.Viper, k string) *int {
	if !v.IsSet(k) {
		return nil
	}
	raw := strings.TrimSpace(v.GetString(k))
	if raw == "" {
		return nil
	}
	n, err := strconv.Atoi(raw)
	if err != nil {
		return nil
	}
	return &n
}

// normalizeToolFormat validates the configured tool conversion mode.
func normalizeToolFormat(raw string) (string, error) {
	format := strings.ToLower(strings.TrimSpace(raw))
	if format == "" {
		return ToolFormatNative, nil
	}
	switch format {
	case ToolFormatXML, ToolFormatNative:
		return format, nil
	default:
		return "", fmt.Errorf("%s must be %q or %q", envToolFormat, ToolFormatXML, ToolFormatNative)
	}
}

// load builds and validates Config from a configured Viper instance.
func load(v *viper.Viper) (*Config, error) {
	modelAliases, modelDisplayNames := loadModelAliases(v)
	toolFormat, err := normalizeToolFormat(v.GetString(envToolFormat))
	if err != nil {
		return nil, err
	}
	logLevel, err := logging.NormalizeLevel(v.GetString(envLogLevel))
	if err != nil {
		return nil, err
	}
	cfg := &Config{
		ListenAddr:          v.GetString(envListenAddr),
		UpstreamURL:         v.GetString(envUpstreamURL),
		UpstreamKey:         v.GetString(envUpstreamAPIKey),
		DefaultModel:        v.GetString(envDefaultModel),
		ToolFormat:          toolFormat,
		ModelAliases:        modelAliases,
		ModelDisplayNames:   modelDisplayNames,
		ForceModel:          getBool(v, envForceModel, true),
		LogLevel:            logLevel,
		ExpectedClientKey:   v.GetString(envClientKey),
		RequestTimeout:      time.Duration(getInt(v, envRequestTimeoutSec, 600)) * time.Second,
		MaxRequestBody:      getPositiveInt64(v, envMaxRequestBodyBytes, 32<<20),
		ForwardCacheControl: getBool(v, envForwardCacheControl, false),

		Temperature:       getFloatPtr(v, envTemperature),
		TopP:              getFloatPtr(v, envTopP),
		TopK:              getIntPtr(v, envTopK),
		MinP:              getFloatPtr(v, envMinP),
		PresencePenalty:   getFloatPtr(v, envPresencePenalty),
		FrequencyPenalty:  getFloatPtr(v, envFrequencyPenalty),
		RepetitionPenalty: getFloatPtr(v, envRepetitionPenalty),

		MaxOutputTokens: getInt(v, envMaxOutputTokens, 0),
		ContextWindow:   getInt(v, envContextWindow, 0),
		ContextReserve:  getInt(v, envContextReserve, 4096),

		ClientContextWindow: getInt(v, envClientContextWindow, 0),
		UpstreamRetries:     getNonNegativeInt(v, envUpstreamRetries, 2),
		DropImages:          getBool(v, envDropImages, false),

		StripReasoning:       boolPtr(getBool(v, envStripReasoning, true)),
		EmitThinking:         getBool(v, envEmitThinking, false),
		RecoverTextToolCalls: boolPtr(getBool(v, envRecoverTextToolCalls, true)),
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = 10 * time.Minute
	}
	if raw := v.GetString(envModelMap); raw != "" {
		m := map[string]string{}
		if err := json.Unmarshal([]byte(raw), &m); err != nil {
			return nil, fmt.Errorf("%s parse: %w", envModelMap, err)
		}
		cfg.ModelMap = m
	} else {
		cfg.ModelMap = map[string]string{}
	}

	if cfg.ForceModel && cfg.DefaultModel == "" {
		return nil, fmt.Errorf("%s is required when %s=1", envDefaultModel, envForceModel)
	}
	if !cfg.ForceModel && cfg.DefaultModel == "" && len(cfg.ModelMap) == 0 {
		return nil, fmt.Errorf("define %s or %s", envDefaultModel, envModelMap)
	}
	return cfg, nil
}

// loadModelAliases reads Claude Code model alias settings and display names.
func loadModelAliases(v *viper.Viper) (map[string]string, map[string]string) {
	opusModel := v.GetString(envDefaultOpusModel)
	sonnetModel := v.GetString(envDefaultSonnetModel)
	haikuModel := v.GetString(envDefaultHaikuModel)

	aliases := anthropic.Aliases(opusModel, sonnetModel, haikuModel)
	displayNames := map[string]string{}
	addDisplayName(v, displayNames, opusModel, envDefaultOpusModelName)
	addDisplayName(v, displayNames, sonnetModel, envDefaultSonnetModelName)
	addDisplayName(v, displayNames, haikuModel, envDefaultHaikuModelName)
	return aliases, displayNames
}

// addDisplayName stores a configured display name for a normalized model ID.
func addDisplayName(v *viper.Viper, displayNames map[string]string, model, key string) {
	if !v.IsSet(key) {
		return
	}
	name := strings.TrimSpace(v.GetString(key))
	model = anthropic.StripContextSuffix(model)
	if name == "" || model == "" {
		return
	}
	displayNames[model] = name
}
