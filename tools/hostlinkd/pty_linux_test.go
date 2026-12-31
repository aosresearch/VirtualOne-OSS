// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestShellNegotiation(t *testing.T) {
	cases := []struct {
		service       string
		v2, pty       bool
		term, command string
	}{
		{"shell:", false, true, "dumb", ""},
		{"shell:id", false, false, "dumb", "id"},
		{"shell,v2:", true, true, "dumb", ""},
		{"shell,v2:id", true, false, "dumb", "id"},
		{"shell,v2,TERM=xterm:id", true, false, "xterm", "id"},
		{"shell,v2,raw:", true, false, "dumb", ""},
		{"shell,v2,raw:id", true, false, "dumb", "id"},
		{"shell,v2,TERM=xterm-256color,pty:echo hi", true, true, "xterm-256color", "echo hi"},
		{"exec:echo x", false, false, "dumb", "echo x"},
	}
	for _, c := range cases {
		o, e := parseShell(c.service)
		if e != nil || o.v2 != c.v2 || o.pty != c.pty || o.term != c.term || o.command != c.command {
			t.Fatalf("%s => %+v %v", c.service, o, e)
		}
	}
	for _, bad := range []string{"shell,v2,raw,pty:id", "shell,TERM=a=b:id", "shell,TERM=x\nAWS_SECRET_ACCESS_KEY=y:id", "shell,garbage:id", "shell,v2,v2:id"} {
		if _, e := parseShell(bad); e == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
}
func shellPacket(b *bytes.Buffer, kind byte, data []byte) {
	b.WriteByte(kind)
	_ = binary.Write(b, binary.LittleEndian, uint32(len(data)))
	b.Write(data)
}
func TestShellV2InputAndWindowPackets(t *testing.T) {
	var in, out bytes.Buffer
	shellPacket(&in, 0, []byte("hello"))
	shellPacket(&in, 5, []byte("37x112,800x600\x00"))
	shellPacket(&in, 4, nil)
	closed := false
	var dimensions [4]uint16
	err := copyShellInput(&in, &out, true, func() error { closed = true; return nil }, func(p []byte) error { var e error; dimensions, e = parseWindowSize(p); return e })
	if err != nil || out.String() != "hello" || !closed || dimensions != [4]uint16{37, 112, 800, 600} {
		t.Fatalf("protocol=%v %q closed=%v size=%v", err, out.String(), closed, dimensions)
	}
	for _, bad := range []string{"24x80", "24x80,0x0garbage", "-1x80,0x0", "65536x80,0x0", "24x80,0x0\x00\x00"} {
		if _, e := parseWindowSize([]byte(bad)); e == nil {
			t.Fatalf("accepted invalid size %q", bad)
		}
	}
	in.Reset()
	shellPacket(&in, 4, []byte("payload"))
	if e := copyShellInput(&in, &out, true, func() error { return nil }, nil); e == nil {
		t.Fatal("accepted malformed close-stdin")
	}
}

// The test helper uses exactly the guest-side session/controlling-TTY function,
// substituting /bin/sh for Android's /system/bin/sh without entering namespaces.
func TestPTYChild(t *testing.T) {
	if os.Getenv("HOSTLINK_PTY_TEST_HELPER") != "1" {
		return
	}
	for i, arg := range os.Args {
		if arg == "--" {
			os.Exit(runPTYShell("/bin/sh", os.Args[i+1:]))
		}
	}
	os.Exit(127)
}
func startPTYTest(t *testing.T, tty *terminal, script string) (*exec.Cmd, <-chan string, <-chan error) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestPTYChild$", "--", "-c", script)
	cmd.Env = []string{"HOSTLINK_PTY_TEST_HELPER=1", "PATH=/usr/bin:/bin", "TERM=xterm-256color"}
	cmd.Stdin = tty.slave
	cmd.Stdout = tty.slave
	cmd.Stderr = tty.slave
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if e := cmd.Start(); e != nil {
		t.Fatal(e)
	}
	_ = tty.slave.Close()
	output := make(chan string, 1)
	go func() { var out bytes.Buffer; _, _ = io.Copy(&out, tty.master); output <- out.String() }()
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	t.Cleanup(func() { _ = syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM); tty.close() })
	return cmd, output, done
}
func newTestTerminal(t *testing.T) *terminal {
	t.Helper()
	tty, e := openTerminal()
	if e != nil {
		t.Fatalf("open PTY: %v", e)
	}
	t.Cleanup(tty.close)
	return tty
}
func awaitPTY(t *testing.T, output <-chan string, done <-chan error) (string, error) {
	t.Helper()
	var err error
	select {
	case err = <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("PTY helper did not exit")
	}
	select {
	case out := <-output:
		return out, err
	case <-time.After(5 * time.Second):
		t.Fatal("PTY output did not drain")
	}
	return "", nil
}
func TestPTYHasControllingTerminalAndSize(t *testing.T) {
	tty := newTestTerminal(t)
	if e := tty.resize([]byte("37x112,800x600\x00")); e != nil {
		t.Fatal(e)
	}
	_, out, done := startPTYTest(t, tty, `test -t 0 && test -t 1 && test -t 2 || exit 7; printf 'size='; stty size; printf 'term=%s\n' "$TERM"; printf 'tty='; tty`)
	text, err := awaitPTY(t, out, done)
	if err != nil || !strings.Contains(text, "size=37 112\r\n") || !strings.Contains(text, "term=xterm-256color\r\n") || !strings.Contains(text, "tty=/dev/pts/") {
		t.Fatalf("PTY output %q, error %v", text, err)
	}
}
func TestPTYInputEchoAndCanonicalEOF(t *testing.T) {
	tty := newTestTerminal(t)
	_, out, done := startPTYTest(t, tty, `IFS= read -r line; printf 'read=%s\n' "$line"; if IFS= read -r rest; then exit 8; fi; printf 'eof\n'`)
	if _, e := tty.master.Write([]byte("hello tty\n")); e != nil {
		t.Fatal(e)
	}
	if e := tty.closeInput(); e != nil {
		t.Fatal(e)
	}
	text, err := awaitPTY(t, out, done)
	if err != nil || !strings.Contains(text, "hello tty\r\n") || !strings.Contains(text, "read=hello tty\r\n") || !strings.Contains(text, "eof\r\n") {
		t.Fatalf("canonical I/O %q, %v", text, err)
	}
}
func TestPTYResizeDeliversSIGWINCH(t *testing.T) {
	tty := newTestTerminal(t)
	ready := t.TempDir() + "/ready"
	_, out, done := startPTYTest(t, tty, `trap 'stty size; exit 0' WINCH; : > `+ready+`; while :; do read -r x; done`)
	deadline := time.Now().Add(3 * time.Second)
	for {
		if _, e := os.Stat(ready); e == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("resize trap did not become ready")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if e := tty.resize([]byte("44x120,0x0")); e != nil {
		t.Fatal(e)
	}
	text, err := awaitPTY(t, out, done)
	if err != nil || !strings.Contains(text, "44 120\r\n") {
		t.Fatalf("SIGWINCH output %q, %v", text, err)
	}
}
func TestPTYCancellationKillsForeground(t *testing.T) {
	tty := newTestTerminal(t)
	pidfile := t.TempDir() + "/pid"
	cmd, out, done := startPTYTest(t, tty, `echo $$ > `+pidfile+`; exec sleep 60`)
	var child int
	deadline := time.Now().Add(3 * time.Second)
	for {
		b, e := os.ReadFile(pidfile)
		if e == nil {
			child, _ = strconv.Atoi(strings.TrimSpace(string(b)))
			if child > 1 {
				break
			}
		}
		if time.Now().After(deadline) {
			t.Fatal("child did not become ready")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if e := syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM); e != nil {
		t.Fatal(e)
	}
	_, err := awaitPTY(t, out, done)
	if err == nil {
		t.Fatal("cancelled shell returned success")
	}
	deadline = time.Now().Add(time.Second)
	for {
		e := syscall.Kill(child, 0)
		if errors.Is(e, syscall.ESRCH) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("foreground process %d survived cancellation: %v", child, e)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestPTYInterruptKeySignalsForeground(t *testing.T) {
	tty := newTestTerminal(t)
	ready := t.TempDir() + "/ready"
	_, out, done := startPTYTest(t, tty, `: > `+ready+`; exec sleep 60`)
	deadline := time.Now().Add(3 * time.Second)
	for {
		if _, e := os.Stat(ready); e == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("foreground did not become ready")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if _, e := tty.master.Write([]byte{3}); e != nil {
		t.Fatal(e)
	}
	_, err := awaitPTY(t, out, done)
	if processExitCode(err) != 130 {
		t.Fatalf("interrupt exit=%d, err=%v", processExitCode(err), err)
	}
}

func TestPTYCancellationIncludesSeparateJobGroups(t *testing.T) {
	tty := newTestTerminal(t)
	pidfile := t.TempDir() + "/job"
	cmd, out, done := startPTYTest(t, tty, `set -m; sleep 60 & echo $! > `+pidfile+`; wait`)
	var child int
	deadline := time.Now().Add(3 * time.Second)
	for {
		b, e := os.ReadFile(pidfile)
		if e == nil {
			child, _ = strconv.Atoi(strings.TrimSpace(string(b)))
			if child > 1 {
				break
			}
		}
		if time.Now().After(deadline) {
			t.Fatal("job did not become ready")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if e := syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM); e != nil {
		t.Fatal(e)
	}
	_, err := awaitPTY(t, out, done)
	if err == nil {
		t.Fatal("cancelled session returned success")
	}
	// Orphaned job may briefly remain as a zombie until the host init reaps it;
	// it must not retain executable state or the terminal.
	b, e := os.ReadFile("/proc/" + strconv.Itoa(child) + "/stat")
	if e == nil {
		tail := string(b[strings.LastIndexByte(string(b), ')')+2:])
		if !strings.HasPrefix(tail, "Z ") {
			t.Fatalf("background job survived: %s", b)
		}
	} else if !os.IsNotExist(e) {
		t.Fatal(e)
	}
}

func TestPTYDrainBoundsRetainedSlave(t *testing.T) {
	tty := newTestTerminal(t)
	exited := make(chan struct{})
	done := make(chan error, 1)
	var output bytes.Buffer
	go func() { done <- copyTerminalOutput(&output, tty.master, exited) }()
	if _, err := tty.slave.Write([]byte("final output")); err != nil {
		t.Fatal(err)
	}
	// Keep the slave open to reproduce a background process inheriting /dev/tty.
	close(exited)
	select {
	case err := <-done:
		if !errors.Is(err, os.ErrDeadlineExceeded) {
			t.Fatalf("drain error %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("retained slave prevented shell exit")
	}
	if output.String() != "final output" {
		t.Fatalf("lost buffered output: %q", output.String())
	}
}

type delayedWriter struct{ bytes.Buffer }

func (w *delayedWriter) Write(p []byte) (int, error) {
	time.Sleep(300 * time.Millisecond)
	return w.Buffer.Write(p)
}
func TestPTYDrainDoesNotTimeOutSlowPeer(t *testing.T) {
	tty := newTestTerminal(t)
	exited := make(chan struct{})
	close(exited)
	done := make(chan error, 1)
	var output delayedWriter
	payload := bytes.Repeat([]byte("x"), 20*1024)
	go func() { _, _ = tty.slave.Write(payload) }()
	go func() { done <- copyTerminalOutput(&output, tty.master, exited) }()
	select {
	case err := <-done:
		if !errors.Is(err, os.ErrDeadlineExceeded) {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("slow-peer drain hung")
	}
	if !bytes.Equal(output.Bytes(), payload) {
		t.Fatalf("slow peer lost output: got %d want %d", output.Len(), len(payload))
	}
}

// The shell under test runs in a session of its own, as a shell of the daemon does.
// Creating the session here gives Android meaningful session/process-group IDs.
func runPTYShell(path string, args []string) int {
	cmd := exec.Command(path, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = os.Environ()
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true, Setctty: true, Ctty: 0, Pdeathsig: syscall.SIGKILL}
	signals := make(chan os.Signal, 4)
	signal.Notify(signals, syscall.SIGTERM, syscall.SIGHUP, syscall.SIGINT)
	defer signal.Stop(signals)
	if e := cmd.Start(); e != nil {
		fmt.Fprintln(os.Stderr, e)
		return 127
	}
	finished := make(chan struct{})
	signalDone := make(chan struct{})
	go func() {
		defer close(signalDone)
		select {
		case <-signals:
			// Interactive shells give jobs separate process groups. Sweep only
			// this shell's session, using pidfds so numeric PID reuse cannot
			// redirect a signal to an unrelated guest process.
			killTerminalSession(cmd.Process.Pid)
		case <-finished:
		}
	}()
	err := cmd.Wait()
	close(finished)
	<-signalDone
	return processExitCode(err)
}
