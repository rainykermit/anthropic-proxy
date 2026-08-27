// Package buildinfo carries the build identity of the running binary.
//
// It lives in its own package so that both the CLI and the HTTP layer can report the same
// value without one importing the other. Exposing it at runtime matters operationally:
// the proxy is normally run as a supervised service, where rebuilding does not replace the
// running process, so "the fix is not working" and "the fix is not deployed" otherwise
// look identical from the outside.
package buildinfo

// Version is injected at build time through -ldflags. It is "dev" for plain `go build`.
var Version = "dev"
