// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"
)

type shellResult struct {
	stdout, stderr string
	status         byte
}

func decodeShellResult(data []byte) (shellResult, error) {
	var result shellResult
	for len(data) >= 5 {
		size := binary.LittleEndian.Uint32(data[1:5])
		if size > uint32(len(data)-5) {
			break
		}
		kind, body := data[0], data[5:5+size]
		data = data[5+size:]
		switch kind {
		case 1:
			result.stdout += string(body)
		case 2:
			result.stderr += string(body)
		case 3:
			if len(body) == 1 && len(data) == 0 {
				result.status = body[0]
				return result, nil
			}
			return result, fmt.Errorf("invalid shell-v2 exit frame")
		default:
			return result, fmt.Errorf("unexpected shell-v2 channel %d", kind)
		}
	}
	return result, fmt.Errorf("incomplete shell-v2 response")
}

func runGuestShellTest(t *testing.T, service string, input io.Reader) shellResult {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	var output bytes.Buffer
	if err := guestService(ctx, service, "/bin/sh", input, &output); err != nil {
		t.Fatal(err)
	}
	result, err := decodeShellResult(output.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	return result
}

func TestGuestShellTTY(t *testing.T) {
	const probe = `if test -t 0 && test -t 1 && test -t 2; then printf 'tty=%s\n' "$TERM"; else exit 9; fi; exit`
	t.Run("explicit PTY", func(t *testing.T) {
		result := runGuestShellTest(t, "shell,v2,TERM=xterm-256color,pty:"+probe, strings.NewReader(""))
		if result != (shellResult{stdout: "tty=xterm-256color\r\n"}) {
			t.Fatalf("explicit PTY: %+v", result)
		}
	})
	t.Run("interactive PTY", func(t *testing.T) {
		var input bytes.Buffer
		shellPacket(&input, 0, []byte(probe+"\n"))
		result := runGuestShellTest(t, "shell,v2:", &input)
		if result.status != 0 || result.stderr != "" || !strings.Contains(result.stdout, "tty=dumb\r\n") {
			t.Fatalf("interactive PTY: %+v", result)
		}
	})
	t.Run("implicit raw", func(t *testing.T) {
		result := runGuestShellTest(t, `shell,v2:if test -t 0 || test -t 1 || test -t 2; then exit 9; fi; printf 'stdout\n'; printf 'stderr\n' >&2; exit 37`, strings.NewReader(""))
		if result != (shellResult{stdout: "stdout\n", stderr: "stderr\n", status: 37}) {
			t.Fatalf("implicit raw: %+v", result)
		}
	})
}

func TestGuestShellStreamsBinaryStdinThroughEOF(t *testing.T) {
	block := bytes.Repeat([]byte{0, 3, 4, 13, 17, 19, 255, 10}, 8*1024)
	var input bytes.Buffer
	digest := sha256.New()
	for i := 0; i < 80; i++ {
		block[0] = byte(i)
		shellPacket(&input, 0, block)
		_, _ = digest.Write(block)
	}
	shellPacket(&input, 4, nil)
	// Keep the underlying stream open after the shell-v2 close frame. A
	// command that waits for EOF must exit before the transport closes.
	openStream, closeStream := io.Pipe()
	defer openStream.Close()
	defer closeStream.Close()
	result := runGuestShellTest(t, `shell,v2:sha256sum || exit 10; printf 'stdin closed\n' >&2; exit 42`, io.MultiReader(&input, openStream))
	want := shellResult{stdout: fmt.Sprintf("%x  -\n", digest.Sum(nil)), stderr: "stdin closed\n", status: 42}
	if result != want {
		t.Fatalf("streamed stdin: got %+v, want %+v", result, want)
	}
}

func TestGuestShellReportsExitWhenCommandClosesStdinEarly(t *testing.T) {
	var input bytes.Buffer
	// The frame exceeds the stdin pipe capacity and the command never reads it.
	shellPacket(&input, 0, make([]byte, 256*1024))
	shellPacket(&input, 0, []byte("more data"))
	shellPacket(&input, 4, nil)
	result := runGuestShellTest(t, `shell,v2,raw:exec 0<&-; sleep 0.5; printf 'rejected input\n' >&2; exit 29`, &input)
	if result != (shellResult{stderr: "rejected input\n", status: 29}) {
		t.Fatalf("early stdin close: %+v", result)
	}
}

func TestGuestLegacyShellFinishesWhenCommandClosesStdinEarly(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	input, send := io.Pipe()
	defer input.Close()
	sent := make(chan error, 1)
	go func() {
		// More than the stdin pipe can hold, even if we start before the
		// command closes fd 0. The write must finish after the broken pipe.
		_, err := io.WriteString(send, strings.Repeat("x", 330_000))
		_ = send.Close()
		sent <- err
	}()

	var output bytes.Buffer
	const service = `shell:exec 0<&-; sleep 0.3; printf 'finished\n'`
	err := guestService(ctx, service, "/bin/sh", input, &output)
	if err != nil || output.String() != "finished\n" {
		t.Fatalf("legacy shell completion: output %q, error %v", output.String(), err)
	}
	select {
	case err := <-sent:
		if err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal("legacy shell did not drain input after the command closed stdin")
	}
}

func TestGuestImplicitRawExitWithRetainedOutputPipes(t *testing.T) {
	started := time.Now()
	const service = `shell,v2:sleep 4 & printf 'started\n'; printf 'notice\n' >&2; exit 0`
	result := runGuestShellTest(t, service, strings.NewReader(""))
	if result != (shellResult{stdout: "started\n", stderr: "notice\n", status: 0}) {
		t.Fatalf("implicit raw exit with retained pipes: %+v", result)
	}
	if elapsed := time.Since(started); elapsed >= 3*time.Second {
		t.Fatalf("shell waited %s for the background process", elapsed)
	}
}
