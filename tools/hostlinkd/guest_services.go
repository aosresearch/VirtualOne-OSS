// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

// The ADB services that the guest daemon accepts, and the sockets it forwards to.
package main

import (
	"context"
	"errors"
	"io"
	"net"
	"strconv"
	"strings"
	"time"
)

const (
	guestLimit = 64          // services at a time
	maxPayload = 1024 * 1024 // of one shell-v2 packet
)

func validGuestService(service string) bool {
	if strings.ContainsRune(service, 0) {
		return false
	}
	switch {
	case service == guestProbeService || service == "root:" || service == "reboot:" || service == "sync:":
		return true
	case strings.HasPrefix(service, "shell") || strings.HasPrefix(service, "exec:"):
		_, err := parseShell(service)
		return err == nil
	case strings.HasPrefix(service, "tcp:") || strings.HasPrefix(service, "localabstract:"):
		_, _, err := socketAddress(service)
		return err == nil
	default:
		return false
	}
}

func socketAddress(service string) (string, string, error) {
	if port, ok := strings.CutPrefix(service, "tcp:"); ok {
		n, err := strconv.Atoi(port)
		if err != nil || n < 1 || n > 65535 {
			return "", "", errors.New("invalid port")
		}
		return "tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(n)), nil
	}
	if name, ok := strings.CutPrefix(service, "localabstract:"); ok {
		if name == "" || len(name) > 106 || strings.ContainsRune(name, 0) {
			return "", "", errors.New("invalid abstract socket")
		}
		return "unix", "\x00" + name, nil
	}
	return "", "", errors.New("invalid socket service")
}

func dialSocket(ctx context.Context, service string) (net.Conn, error) {
	network, address, err := socketAddress(service)
	if err != nil {
		return nil, err
	}
	dialer := net.Dialer{Timeout: 10 * time.Second}
	return dialer.DialContext(ctx, network, address)
}

func forwardSocket(c net.Conn, input io.Reader, output io.Writer) error {
	defer c.Close()
	go func() {
		_, _ = io.Copy(c, input)
		if writer, ok := c.(interface{ CloseWrite() error }); ok {
			_ = writer.CloseWrite()
		}
	}()
	_, e := io.Copy(output, c)
	return e
}
