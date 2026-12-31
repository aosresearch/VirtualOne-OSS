// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

type shellOptions struct {
	command, term string
	v2, pty       bool
}

func parseShell(service string) (shellOptions, error) {
	var o shellOptions
	prefix, command, ok := strings.Cut(service, ":")
	if !ok {
		return o, errors.New("invalid shell service")
	}
	o.command = command
	o.term = "dumb"
	if prefix == "exec" {
		return o, nil
	}
	parts := strings.Split(prefix, ",")
	if parts[0] != "shell" {
		return o, errors.New("invalid shell service")
	}
	o.pty = command == ""
	modeSet := false
	for _, p := range parts[1:] {
		switch {
		case p == "v2":
			if o.v2 {
				return o, errors.New("duplicate shell protocol")
			}
			o.v2 = true
		case p == "raw" || p == "pty":
			if modeSet {
				return o, errors.New("conflicting shell modes")
			}
			modeSet = true
			o.pty = p == "pty"
		case strings.HasPrefix(p, "TERM="):
			term := strings.TrimPrefix(p, "TERM=")
			if term == "" || len(term) > 128 {
				return o, errors.New("invalid terminal type")
			}
			for _, c := range term {
				if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || strings.ContainsRune("_.+-", c)) {
					return o, errors.New("invalid terminal type")
				}
			}
			o.term = term
		default:
			return o, fmt.Errorf("unsupported shell option %q", p)
		}
	}
	return o, nil
}

type terminal struct{ master, slave *os.File }

func ioctl(fd uintptr, request uintptr, arg unsafe.Pointer) error {
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, fd, request, uintptr(arg))
	if errno != 0 {
		return errno
	}
	return nil
}
func fileIoctl(file *os.File, request uintptr, arg unsafe.Pointer) error {
	connection, err := file.SyscallConn()
	if err != nil {
		return err
	}
	var result error
	if err = connection.Control(func(fd uintptr) { result = ioctl(fd, request, arg) }); err != nil {
		return err
	}
	return result
}
func openTerminal() (*terminal, error) {
	master, e := os.OpenFile("/dev/ptmx", os.O_RDWR|syscall.O_NOCTTY|syscall.O_NONBLOCK, 0)
	if e != nil {
		return nil, e
	}
	fail := func(e error) (*terminal, error) { master.Close(); return nil, e }
	var unlock int32
	if e = fileIoctl(master, syscall.TIOCSPTLCK, unsafe.Pointer(&unlock)); e != nil {
		return fail(e)
	}
	var number uint32
	if e = fileIoctl(master, syscall.TIOCGPTN, unsafe.Pointer(&number)); e != nil {
		return fail(e)
	}
	slave, e := os.OpenFile(fmt.Sprintf("/dev/pts/%d", number), os.O_RDWR|syscall.O_NOCTTY, 0)
	if e != nil {
		return fail(e)
	}
	t := &terminal{master, slave}
	if e = t.resize([]byte("24x80,0x0")); e != nil {
		t.close()
		return nil, e
	}
	// Each new PTY gets canonical input, echo, signal keys, and CRLF output;
	// no host operator terminal is inspected or modified.
	var attrs syscall.Termios
	if e = ioctl(slave.Fd(), syscall.TCGETS, unsafe.Pointer(&attrs)); e != nil {
		t.close()
		return nil, e
	}
	attrs.Iflag = syscall.ICRNL | syscall.IXON | syscall.BRKINT
	attrs.Oflag = syscall.OPOST | syscall.ONLCR
	attrs.Cflag = syscall.CS8 | syscall.CREAD | syscall.HUPCL | syscall.B38400
	attrs.Lflag = syscall.ISIG | syscall.ICANON | syscall.ECHO | syscall.ECHOE | syscall.ECHOK | syscall.IEXTEN
	attrs.Cc[syscall.VINTR] = 3
	attrs.Cc[syscall.VQUIT] = 28
	attrs.Cc[syscall.VERASE] = 127
	attrs.Cc[syscall.VKILL] = 21
	attrs.Cc[syscall.VEOF] = 4
	attrs.Cc[syscall.VSTART] = 17
	attrs.Cc[syscall.VSTOP] = 19
	attrs.Cc[syscall.VSUSP] = 26
	attrs.Cc[syscall.VMIN] = 1
	attrs.Cc[syscall.VTIME] = 0
	if e = ioctl(slave.Fd(), syscall.TCSETS, unsafe.Pointer(&attrs)); e != nil {
		t.close()
		return nil, e
	}
	return t, nil
}
func (t *terminal) close() { _ = t.master.Close(); _ = t.slave.Close() }
func parseWindowSize(data []byte) ([4]uint16, error) {
	var size [4]uint16
	if len(data) > 64 {
		return size, errors.New("window packet too large")
	}
	text := strings.TrimSuffix(string(data), "\x00")
	pairs := strings.Split(text, ",")
	if len(pairs) != 2 {
		return size, errors.New("invalid window packet")
	}
	for i, pair := range pairs {
		parts := strings.Split(pair, "x")
		if len(parts) != 2 {
			return size, errors.New("invalid window dimensions")
		}
		for j, part := range parts {
			n, e := strconv.ParseUint(part, 10, 16)
			if e != nil {
				return size, e
			}
			size[i*2+j] = uint16(n)
		}
	}
	return size, nil
}
func (t *terminal) resize(data []byte) error {
	size, e := parseWindowSize(data)
	if e != nil {
		return e
	}
	return fileIoctl(t.master, syscall.TIOCSWINSZ, unsafe.Pointer(&size))
}
func (t *terminal) closeInput() error {
	// PTYs cannot half-close. Canonical VEOF preserves the output side, including
	// a partial buffered line (first VEOF flushes it; the second reports EOF).
	var attrs syscall.Termios
	if e := fileIoctl(t.master, syscall.TCGETS, unsafe.Pointer(&attrs)); e != nil {
		return e
	}
	if attrs.Lflag&syscall.ICANON != 0 && attrs.Cc[syscall.VEOF] != 0 {
		_, e := t.master.Write([]byte{attrs.Cc[syscall.VEOF], attrs.Cc[syscall.VEOF]})
		return e
	}
	return nil
}

func killTerminalSession(session int) {
	// pidfd syscall numbers are shared by supported linux/amd64 and arm64.
	const pidfdOpen = 434
	const pidfdSendSignal = 424
	for pass := 0; pass < 2; pass++ {
		entries, err := os.ReadDir("/proc")
		if err != nil {
			return
		}
		for _, entry := range entries {
			pid, err := strconv.Atoi(entry.Name())
			if err != nil || pid <= 1 {
				continue
			}
			fd, _, errno := syscall.Syscall(pidfdOpen, uintptr(pid), 0, 0)
			if errno != 0 {
				continue
			}
			sid, _, errno := syscall.Syscall(syscall.SYS_GETSID, uintptr(pid), 0, 0)
			if errno == 0 && int(sid) == session {
				_, _, _ = syscall.Syscall6(pidfdSendSignal, fd, uintptr(syscall.SIGKILL), 0, 0, 0, 0)
			}
			_ = syscall.Close(int(fd))
		}
	}
}
func processExitCode(err error) int {
	if err == nil {
		return 0
	}
	if e, ok := err.(*exec.ExitError); ok {
		if status, ok := e.Sys().(syscall.WaitStatus); ok && status.Signaled() {
			return 128 + int(status.Signal())
		}
		return e.ExitCode()
	}
	return 1
}

func copyShellInput(r io.Reader, w io.Writer, v2 bool, closeInput func() error, resize func([]byte) error) error {
	if !v2 {
		_, err := io.Copy(w, r)
		if errors.Is(err, syscall.EPIPE) {
			// Keep acknowledging input while the command finishes its output.
			_, err = io.Copy(io.Discard, r)
		}
		return err
	}
	for {
		var h [5]byte
		if _, e := io.ReadFull(r, h[:]); e != nil {
			return e
		}
		n := binary.LittleEndian.Uint32(h[1:])
		if n > maxPayload {
			return errors.New("shell packet too large")
		}
		data := make([]byte, n)
		if _, e := io.ReadFull(r, data); e != nil {
			return e
		}
		switch h[0] {
		case 0:
			if _, e := w.Write(data); e != nil {
				if !errors.Is(e, syscall.EPIPE) {
					return e
				}
				// A command can reject stdin and still have a result to send.
				// Consume subsequent packets without writing to its closed pipe.
				w = io.Discard
			}
		case 4:
			if n != 0 {
				return errors.New("invalid close-stdin packet")
			}
			return closeInput()
		case 5:
			if resize != nil {
				if e := resize(data); e != nil {
					return e
				}
			}
		default:
			return errors.New("invalid shell packet type")
		}
	}
}

// Once the command exits, a descendant retaining the slave must not prevent
// shell-v2 EXIT forever. Bound only idle reads, never time spent delivering
// buffered output to a slow ADB peer.
func copyTerminalOutput(w io.Writer, master *os.File, exited <-chan struct{}) error {
	const drainIdle = 250 * time.Millisecond
	finished := make(chan struct{})
	defer close(finished)
	go func() {
		select {
		case <-exited:
			_ = master.SetReadDeadline(time.Now().Add(drainIdle))
		case <-finished:
		}
	}()
	buf := make([]byte, 32*1024)
	for {
		select {
		case <-exited:
			_ = master.SetReadDeadline(time.Now().Add(drainIdle))
		default:
		}
		n, err := master.Read(buf)
		if n > 0 {
			if _, e := w.Write(buf[:n]); e != nil {
				return e
			}
		}
		if err != nil {
			return err
		}
	}
}
