// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

package main

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"sync"
	"syscall"
	"time"
)

// Default Android AID_SHELL credentials for child shell commands so Samsung DEFEX
// Safeplace does not SIGKILL /system/bin/{pm,am,input,uiautomator,settings} scripts.
var guestShellUid uint32 = 0
var guestShellGid uint32 = 0
var guestShellGroups = []uint32{
	1004, // input
	1007, // log
	1011, // adb
	1015, // sdcard_rw
	1028, // sdcard_r
	2000, // shell
	3001, // net_bt_admin
	3002, // net_bt
	3003, // inet
	3006, // net_bw_stats
	3009, // readproc
	3011, // uhid
}

func guestService(ctx context.Context, service, shell string, input io.Reader, output io.Writer) error {
	if !validGuestService(service) {
		return errors.New("invalid guest worker service")
	}
	switch {
	case service == "root:":
		if os.Geteuid() != 0 {
			return errors.New("guest worker is not root")
		}
		_, err := io.WriteString(output, "adbd is already running as root\n")
		return err
	case service == "reboot:":
		return rebootGuest(ctx)
	case service == "sync:":
		// Newly created files inherit their directory's Android label. The
		// worker preserves existing inodes and has no relabel permissions.
		return serveFileSync(input, output, false)
	case service == "exec:hostlinkd-scrub-adb-keys":
		_ = os.Remove("/data/misc/adb/adb_keys")
		_ = os.Remove("/data/misc/adb/adb_temp_keys.xml")
		_, err := io.WriteString(output, "ok\n")
		return err
	case strings.HasPrefix(service, "shell") || strings.HasPrefix(service, "exec:"):
		options, err := parseShell(service)
		if err != nil {
			return err
		}
		return guestShell(ctx, shell, options, input, output)
	default:
		c, err := dialSocket(ctx, service)
		if err != nil {
			return err
		}
		return forwardSocket(c, input, output)
	}
}

type shellWriter struct {
	output io.Writer
	kind   byte
	mu     *sync.Mutex
}

func (w shellWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.kind != 0 {
		// One write for the header and its body: each write becomes its own frame on the serial link.
		packet := make([]byte, 5, 5+len(p))
		packet[0] = w.kind
		binary.LittleEndian.PutUint32(packet[1:], uint32(len(p)))
		n, err := w.output.Write(append(packet, p...))
		return max(0, n-5), err
	}
	return w.output.Write(p)
}

func guestShell(ctx context.Context, shell string, options shellOptions, input io.Reader, output io.Writer) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	args := []string{}
	if options.command != "" {
		args = append(args, "-c", options.command)
	}
	cmd := exec.CommandContext(ctx, shell, args...)
	cmd.Env = append(os.Environ(), "TERM="+options.term)
	cmd.Dir = "/"
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true, Pdeathsig: syscall.SIGKILL}
	if guestShellUid != 0 && os.Geteuid() == 0 {
		cmd.SysProcAttr.Credential = &syscall.Credential{
			Uid:    guestShellUid,
			Gid:    guestShellGid,
			Groups: guestShellGroups,
		}
	}
	cmd.WaitDelay = time.Second
	cmd.Cancel = func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) }

	var mu sync.Mutex
	stdout, stderr := shellWriter{output: output, mu: &mu}, shellWriter{output: output, mu: &mu}
	if options.v2 {
		stdout.kind, stderr.kind = 1, 2
	}
	var tty *terminal
	var stdin io.WriteCloser
	if options.pty {
		var err error
		tty, err = openTerminal()
		if err != nil {
			return err
		}
		defer tty.close()
		if guestShellUid != 0 && os.Geteuid() == 0 {
			_ = tty.slave.Chown(int(guestShellUid), int(guestShellGid))
		}
		stdin = tty.master
		cmd.Stdin, cmd.Stdout, cmd.Stderr = tty.slave, tty.slave, tty.slave
		cmd.SysProcAttr.Setctty = true
		cmd.Cancel = func() error {
			killTerminalSession(cmd.Process.Pid)
			return cmd.Process.Kill()
		}
	} else {
		var err error
		stdin, err = cmd.StdinPipe()
		if err != nil {
			return err
		}
		defer stdin.Close()
		cmd.Stdout, cmd.Stderr = stdout, stderr
	}
	if err := cmd.Start(); err != nil {
		if options.v2 {
			_, _ = fmt.Fprintln(stderr, err)
			_, _ = (shellWriter{output, 3, &mu}).Write([]byte{127})
		}
		return err
	}
	exited, drained := make(chan struct{}), make(chan struct{})
	if tty != nil {
		_ = tty.slave.Close()
		go func() {
			defer close(drained)
			_ = copyTerminalOutput(stdout, tty.master, exited)
		}()
	} else {
		close(drained)
	}
	go func() {
		closeInput := stdin.Close
		var resize func([]byte) error
		if tty != nil {
			closeInput, resize = tty.closeInput, tty.resize
		} else {
			defer stdin.Close()
		}
		if err := copyShellInput(input, stdin, options.v2, closeInput, resize); err != nil && !errors.Is(err, io.EOF) && !errors.Is(err, os.ErrClosed) {
			cancel()
		}
	}()
	err := cmd.Wait()
	close(exited)
	<-drained
	if options.v2 {
		status := processExitCode(err)
		if errors.Is(err, exec.ErrWaitDelay) {
			// The shell exited, but a descendant kept an output pipe open.
			status = cmd.ProcessState.ExitCode()
		}
		_, err = (shellWriter{output, 3, &mu}).Write([]byte{byte(status)})
	}
	return err
}
