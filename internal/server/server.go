package server

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/thomas-illiet/anthropic-proxy/internal/buildinfo"
	"github.com/thomas-illiet/anthropic-proxy/internal/config"
	"github.com/thomas-illiet/anthropic-proxy/internal/logging"
	"github.com/thomas-illiet/anthropic-proxy/internal/proxy"
)

const shutdownTimeout = 10 * time.Second

// Run owns the HTTP server lifecycle, including timeouts and graceful shutdown.
func Run(ctx context.Context, cfg *config.Config, logger *logging.Logger) error {
	if cfg == nil {
		return fmt.Errorf("nil config")
	}
	if logger == nil {
		logger = logging.NewDiscard()
	}
	if ctx == nil {
		ctx = context.Background()
	}

	p := proxy.NewWithLogger(cfg, logger)
	srv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           p.Routes(),
		ReadHeaderTimeout: 30 * time.Second,
		ReadTimeout:       cfg.RequestTimeout,
		WriteTimeout:      cfg.RequestTimeout + 30*time.Second,
		IdleTimeout:       120 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.ListenAndServe()
	}()

	signalCtx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stop()

	select {
	case err := <-errCh:
		if err == nil || errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		logger.Error("server stopped", "error", err)
		return err
	case <-signalCtx.Done():
		logger.Info("shutdown signal received")
		stop()
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		logger.Error("graceful shutdown failed", "error", err)
		_ = srv.Close()
		return err
	}
	if err := <-errCh; err != nil && !errors.Is(err, http.ErrServerClosed) {
		logger.Error("server stopped", "error", err)
		return err
	}
	logger.Info("server stopped")
	return nil
}

// LogStartupConfig logs effective non-secret startup settings.
func LogStartupConfig(logger *logging.Logger, cfg *config.Config) {
	if logger == nil || cfg == nil {
		return
	}
	logger.Info("startup",
		"service", "anthropic-proxy",
		"version", buildinfo.Version,
		"listen", cfg.ListenAddr,
		"upstream", cfg.UpstreamURL,
		"default_model", cfg.DefaultModel,
		"tool_format", cfg.ToolFormat,
		"force_model", cfg.ForceModel,
		"models_mapped", len(cfg.ModelMap),
		"log_level", cfg.LogLevel,
	)
	// Reported separately so a restart immediately confirms which limits and sampling
	// values took effect, without needing a second call to the diagnostics endpoint.
	logger.Info("startup limits",
		"context_window", cfg.ContextWindow,
		"context_reserve", cfg.ContextReserve,
		"max_output_tokens", cfg.MaxOutputTokens,
		"client_context_window", cfg.ClientContextWindow,
		"token_report_scale", cfg.TokenReportScale(),
		"upstream_retries", cfg.UpstreamRetries,
		"drop_images", cfg.DropImages,
		"strip_reasoning", cfg.StripReasoningEnabled(),
		"emit_thinking", cfg.EmitThinkingEnabled(),
		"recover_text_tool_calls", cfg.RecoverTextToolCallsEnabled(),
	)
	if sampling := samplingOverrides(cfg); len(sampling) > 0 {
		logger.Info("startup sampling", sampling...)
	} else {
		logger.Info("startup sampling", "overrides", "none; client values are passed through")
	}
	if cfg.ContextWindow == 0 {
		logger.Warn("no context window configured; long sessions may fail upstream once the transcript outgrows the model")
	} else if cfg.ClientContextWindow == 0 {
		// Without this the client budgets against the window it assumes the model has,
		// so it never compacts, and the proxy quietly drops turns the client still
		// believes are present.
		logger.Warn("ANTHROPIC_PROXY_CLIENT_CONTEXT_WINDOW is unset; the client will not know the real window and history may be trimmed without it compacting first")
	}
	if cfg.ListenAddr != "" && cfg.ExpectedClientKey == "" && !isLoopbackListen(cfg.ListenAddr) {
		logger.Warn("listening beyond loopback without a client key; set ANTHROPIC_PROXY_CLIENT_KEY")
	}
	for k, v := range cfg.ModelMap {
		logger.Info("model mapping", "requested_model", k, "upstream_model", v)
	}
}

// samplingOverrides returns configured sampling values as alternating log key/value pairs,
// omitting anything left to the client.
func samplingOverrides(cfg *config.Config) []any {
	out := []any{}
	addFloat := func(name string, v *float64) {
		if v != nil {
			out = append(out, name, *v)
		}
	}
	addFloat("temperature", cfg.Temperature)
	addFloat("top_p", cfg.TopP)
	addFloat("min_p", cfg.MinP)
	addFloat("presence_penalty", cfg.PresencePenalty)
	addFloat("frequency_penalty", cfg.FrequencyPenalty)
	addFloat("repetition_penalty", cfg.RepetitionPenalty)
	if cfg.TopK != nil {
		out = append(out, "top_k", *cfg.TopK)
	}
	return out
}

// isLoopbackListen reports whether a listen address is reachable only from this host.
func isLoopbackListen(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	return host == "localhost" || host == "127.0.0.1" || host == "::1"
}
