// SPDX-License-Identifier: Apache-2.0
//go:build !hl_dm2q_guest

package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func makeTestLease(t *testing.T, dir string, guestName string) (string, guestLease) {
	t.Helper()
	var raw [leaseSize]byte
	copy(raw[0:4], leaseMagic)
	binary.BigEndian.PutUint32(raw[4:8], 3)
	binary.BigEndian.PutUint32(raw[8:12], 5555)
	binary.BigEndian.PutUint64(raw[12:20], 42)
	hostID := "mac-host"
	raw[20] = byte(len(hostID))
	raw[21] = byte(len(guestName))
	copy(raw[22:22+identitySize], hostID)
	copy(raw[22+identitySize:scopeSize], guestName)
	if _, err := rand.Read(raw[scopeSize:]); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "test.lease")
	if err := os.WriteFile(path, raw[:], 0600); err != nil {
		t.Fatal(err)
	}
	lease, err := readHostLease(path)
	if err != nil {
		t.Fatal(err)
	}
	return path, lease
}

func TestValidateDm2qHostListenRejectsEmulatorPortsAndNonLoopback(t *testing.T) {
	for _, bad := range []string{
		"127.0.0.1:5554",
		"127.0.0.1:5555",
		"127.0.0.1:5585",
		"0.0.0.0:15555",
		"127.0.0.1:80",
		"unix:relative.sock",
	} {
		if _, _, _, err := validateDm2qHostListen(bad); err == nil {
			t.Errorf("expected rejection for %q", bad)
		}
	}
	netw, addr, isUnix, err := validateDm2qHostListen("127.0.0.1:15555")
	if err != nil || netw != "tcp" || addr != "127.0.0.1:15555" || isUnix {
		t.Fatalf("unexpected valid parse: %s %s %v %v", netw, addr, isUnix, err)
	}
}

func TestDm2qHostEndToEndHLD2ADBProtocol(t *testing.T) {
	dir, err := os.MkdirTemp("/tmp", "hl-dm2q-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	if err := os.Chmod(dir, 0700); err != nil {
		t.Fatal(err)
	}

	_, lease := makeTestLease(t, dir, "dm2q")
	pipeSock := filepath.Join(dir, "hostlinkd.sock")
	ln, err := net.Listen("unix", pipeSock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	if err := os.Chmod(pipeSock, 0600); err != nil {
		t.Fatal(err)
	}

	bootID := "12345678-1234-1234-1234-123456789abc"
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Start simulated guest mux server speaking real HLD2 authenticateHost.
	var guestWG sync.WaitGroup
	guestWG.Add(1)
	go func() {
		defer guestWG.Done()
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			gmux := newDm2qMux(conn, false)
			var streamWG sync.WaitGroup
			for {
				s, err := gmux.Accept(ctx)
				if err != nil {
					break
				}
				streamWG.Add(1)
				go func(stream *dm2qMuxStream) {
					defer streamWG.Done()
					defer stream.Close()
					svc, err := authenticateHost(stream, &lease, func(string) bool { return true }, func() (guestBootState, error) {
						return guestBootState{bootID: bootID, ready: true}, nil
					})
					if err != nil {
						return
					}
					switch {
					case svc == guestProbeService:
					case strings.HasPrefix(svc, "shell,raw:getprop"):
						_, _ = io.WriteString(stream, "dm2qxxx\nSM-S916B\ndm2q\n")
					case svc == "shell,raw:echo-big":
						_, _ = io.Copy(stream, stream)
					case svc == "root:":
						_, _ = io.WriteString(stream, "adbd is already running as root\n")
					}
					_ = stream.CloseWrite()
				}(s)
			}
			_ = gmux.Close()
			streamWG.Wait()
			if ctx.Err() != nil {
				return
			}
		}
	}()
	defer ln.Close()

	client := newDm2qMuxClient(pipeSock, lease, false)
	defer client.Close()

	// 1. Wrong lease key MUST fail HLD2 authentication.
	badLease := lease
	badLease.key[0] ^= 0xff
	badClient := newDm2qMuxClient(pipeSock, badLease, false)
	if _, err := badClient.probe(ctx); err == nil {
		t.Fatalf("expected HLD2 auth failure with mismatched lease key")
	}
	badClient.Close()

	// 2. Serve ADB protocol over a socket pair using real dm2qADBTransport.
	adbLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer adbLn.Close()
	go serveDm2qADB(ctx, adbLn, client)

	c, err := net.Dial("tcp", adbLn.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	// Modern zero-checksum CNXN handshake.
	var cnxnHdr [24]byte
	binary.LittleEndian.PutUint32(cnxnHdr[0:4], dm2qTag("CNXN"))
	binary.LittleEndian.PutUint32(cnxnHdr[4:8], 0x01000001)
	binary.LittleEndian.PutUint32(cnxnHdr[8:12], 16384)
	cnxnBody := []byte("host::\x00")
	binary.LittleEndian.PutUint32(cnxnHdr[12:16], uint32(len(cnxnBody)))
	binary.LittleEndian.PutUint32(cnxnHdr[16:20], 0)
	binary.LittleEndian.PutUint32(cnxnHdr[20:24], dm2qTag("CNXN")^0xffffffff)
	if _, err := c.Write(append(cnxnHdr[:], cnxnBody...)); err != nil {
		t.Fatal(err)
	}
	reply, err := dm2qReadPacket(c)
	if err != nil || reply.command != dm2qTag("CNXN") {
		t.Fatalf("expected CNXN reply, got %+v err=%v", reply, err)
	}
	banner := string(reply.data)
	if !strings.Contains(banner, "ro.product.model=SM-S916B") || !strings.Contains(banner, "shell_v2") || !strings.Contains(banner, "cmd") {
		t.Fatalf("unexpected banner: %q", banner)
	}

	// Verify remount: is rejected.
	if err := dm2qWritePacket(c, dm2qADBPacket{dm2qTag("OPEN"), 1, 0, []byte("remount:\x00")}); err != nil {
		t.Fatal(err)
	}
	pkt, err := dm2qReadPacket(c)
	if err != nil || pkt.command != dm2qTag("OKAY") {
		t.Fatalf("expected OKAY for remount message, got %v %v", pkt.command, err)
	}
	pkt, err = dm2qReadPacket(c)
	if err != nil || !strings.Contains(string(pkt.data), "immutable") {
		t.Fatalf("expected immutable remount rejection, got %q %v", string(pkt.data), err)
	}
	_ = dm2qWritePacket(c, dm2qADBPacket{dm2qTag("OKAY"), 1, pkt.a, nil})
	for {
		pkt, err = dm2qReadPacket(c)
		if err != nil || pkt.command == dm2qTag("CLSE") {
			break
		}
	}

	// Verify large stream round-trip (48 KiB > 16 KiB AdbPipe ring).
	payload := bytes.Repeat([]byte("HLD2-MUX-BLOCK-\x00"), 3072) // 49152 bytes
	if err := dm2qWritePacket(c, dm2qADBPacket{dm2qTag("OPEN"), 2, 0, []byte("shell,raw:echo-big\x00")}); err != nil {
		t.Fatal(err)
	}
	okay, err := dm2qReadPacket(c)
	if err != nil || okay.command != dm2qTag("OKAY") {
		t.Fatalf("expected OPEN OKAY, got %v %v", okay.command, err)
	}
	remoteID := okay.a
	// ADB allows one unacknowledged WRTE per stream, so each chunk waits for the OKAY of the one before.
	rest := payload
	sendChunk := func() {
		if len(rest) == 0 {
			return
		}
		chunk := rest[:min(4096, len(rest))]
		rest = rest[len(chunk):]
		if err := dm2qWritePacket(c, dm2qADBPacket{dm2qTag("WRTE"), 2, remoteID, chunk}); err != nil {
			t.Fatal(err)
		}
	}
	sendChunk()
	var got bytes.Buffer
	for got.Len() < len(payload) {
		p, err := dm2qReadPacket(c)
		if err != nil {
			t.Fatalf("read WRTE: %v (got %d/%d)", err, got.Len(), len(payload))
		}
		switch p.command {
		case dm2qTag("WRTE"):
			got.Write(p.data)
			_ = dm2qWritePacket(c, dm2qADBPacket{dm2qTag("OKAY"), 2, remoteID, nil})
		case dm2qTag("OKAY"):
			sendChunk()
		}
	}
	if !bytes.Equal(got.Bytes(), payload) {
		t.Fatalf("echoed payload mismatch: got %d want %d", got.Len(), len(payload))
	}
	cancel()
	_ = ln.Close()
	guestWG.Wait()
}

// fakeDm2qGuest answers like the guest daemon and can drop the link the way a rewind does.
type fakeDm2qGuest struct {
	t        *testing.T
	lease    guestLease
	ln       net.Listener
	oldGuest bool // knows no SET_TIME

	mu    sync.Mutex
	seen  []string
	mux   *dm2qMux
	conns int
	clock dm2qGuestClock
	skew  int64
	stall func()          // runs in Android's alarm service, before it sets the clock
	steps []time.Duration // where that service has put the clock, each time
}

func newFakeDm2qGuest(t *testing.T, dir string, lease guestLease, oldGuest bool) (*fakeDm2qGuest, string) {
	t.Helper()
	sock := filepath.Join(dir, "pipe.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(sock, 0600); err != nil {
		t.Fatal(err)
	}
	g := &fakeDm2qGuest{t: t, lease: lease, ln: ln, oldGuest: oldGuest, skew: -int64(time.Hour)}
	g.clock.now = func() int64 { return time.Now().UnixNano() + g.skew }
	g.clock.set = func(epoch int64) error { g.skew = epoch - time.Now().UnixNano(); return nil }
	t.Cleanup(func() { _ = ln.Close(); g.drop() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			m := newDm2qMux(conn, false)
			g.mu.Lock()
			g.mux, g.conns = m, g.conns+1
			g.mu.Unlock()
			go g.serve(m)
		}
	}()
	return g, sock
}

func (g *fakeDm2qGuest) drop() {
	g.mu.Lock()
	m := g.mux
	g.mu.Unlock()
	if m != nil {
		_ = m.Close()
	}
}

func (g *fakeDm2qGuest) count(prefix string) (n int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, service := range g.seen {
		if strings.HasPrefix(service, prefix) {
			n++
		}
	}
	return n
}

func (g *fakeDm2qGuest) offset() time.Duration {
	g.clock.mu.Lock()
	defer g.clock.mu.Unlock()
	return time.Duration(g.skew)
}

func (g *fakeDm2qGuest) serve(m *dm2qMux) {
	for {
		s, err := m.Accept(context.Background())
		if err != nil {
			return
		}
		go func() {
			defer s.Close()
			timer := &dm2qAuthTimer{ReadWriter: s}
			service, err := authenticateHost(timer, &g.lease, func(service string) bool {
				return !g.oldGuest || !strings.HasPrefix(service, dm2qSetTimePrefix)
			}, func() (guestBootState, error) {
				return guestBootState{bootID: "12345678-1234-1234-1234-123456789abc", ready: true}, nil
			})
			if err != nil {
				return
			}
			g.mu.Lock()
			g.seen = append(g.seen, service)
			g.mu.Unlock()
			if epoch, generation, ok := parseDm2qSetTime(service); ok {
				reply, _ := g.clock.apply(epoch, generation, func() time.Duration { return timer.age(time.Now()) })
				_, _ = io.WriteString(s, reply.String())
			} else if service == dm2qAndroidClock {
				line, err := bufio.NewReader(s).ReadString('\n')
				if err != nil {
					return // `read` fails, so nothing is set
				}
				ms, _ := strconv.ParseInt(strings.TrimSpace(line), 10, 64)
				g.mu.Lock()
				stall := g.stall
				g.mu.Unlock()
				if stall != nil {
					stall()
				}
				g.clock.mu.Lock()
				_ = g.clock.set(ms * int64(time.Millisecond))
				g.steps = append(g.steps, time.Duration(g.skew))
				_, _ = fmt.Fprintln(s, g.clock.now())
				g.clock.mu.Unlock()
			}
			_ = s.CloseWrite()
		}()
	}
}

func dm2qTestClient(t *testing.T, oldGuest bool) (*fakeDm2qGuest, *dm2qMuxClient, context.Context, string) {
	t.Helper()
	dir, err := os.MkdirTemp("/tmp", "hl-dm2q-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	_, lease := makeTestLease(t, dir, "dm2q")
	guest, sock := newFakeDm2qGuest(t, dir, lease, oldGuest)
	client := newDm2qMuxClient(sock, lease, false)
	t.Cleanup(client.Close)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)
	return guest, client, ctx, dir
}

func eventually(t *testing.T, what string, condition func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); !condition(); time.Sleep(5 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("timed out waiting for " + what)
		}
	}
}

func TestDm2qClockFollowsEveryRewind(t *testing.T) {
	for _, oldGuest := range []bool{false, true} {
		guest, client, ctx, _ := dm2qTestClient(t, oldGuest)
		go client.maintain(ctx)
		for rewind := 1; rewind <= 3; rewind++ {
			// The shell comes after the clock, whoever is first.
			s, err := client.open(ctx, "shell,raw:first", nil)
			if err != nil {
				t.Fatalf("rewind %d: %v", rewind, err)
			}
			_ = s.Close()
			if off := guest.offset(); off < -100*time.Millisecond || off > 100*time.Millisecond {
				t.Fatalf("old=%t rewind %d: the guest is off by %v", oldGuest, rewind, off)
			}
			guest.clock.mu.Lock()
			guest.skew, guest.clock.generation = -int64(time.Hour), 0
			guest.clock.mu.Unlock()
			old, _ := client.currentMux()
			guest.drop()
			<-old.Done()
		}
		eventually(t, "the link to come back by itself", func() bool { return guest.offset() > -time.Second })
	}
}

// A busy Android sets the clock seconds after hostlinkd stopped waiting. That old time must not be the last word.
func TestDm2qLateAndroidClockIsSetAgain(t *testing.T) {
	guest, client, ctx, _ := dm2qTestClient(t, true)
	release := make(chan struct{})
	var calls atomic.Int32
	guest.mu.Lock()
	guest.stall = func() {
		if calls.Add(1) == 1 {
			<-release
		}
	}
	guest.mu.Unlock()
	// The new link sets the clock too. Whoever comes first times out, and nobody overtakes that command.
	if _, _, err := client.syncClock(ctx); err == nil {
		t.Fatal("a busy Android set the clock")
	}
	if _, _, err := client.syncClock(ctx); err == nil || !strings.Contains(err.Error(), "still busy") {
		t.Fatalf("a second request went out: %v", err)
	}
	if n := calls.Load(); n != 1 {
		t.Fatalf("%d commands at the same time", n)
	}
	released := time.Now()
	close(release)
	eventually(t, "the clock to be right again", func() bool { return guest.offset() > -100*time.Millisecond })
	if took := time.Since(released); took > dm2qClockRetryDelay/2 {
		t.Fatalf("the old time stayed for %v", took)
	}
	guest.clock.mu.Lock()
	steps := guest.steps
	guest.clock.mu.Unlock()
	if len(steps) < 2 || steps[0] > -exchangeTime+100*time.Millisecond {
		t.Fatalf("steps: %v, want an old time first", steps)
	}
	for _, step := range steps[1:] {
		if step < -100*time.Millisecond {
			t.Fatalf("steps: %v, an old time came after the right one", steps)
		}
	}
	if _, _, err := client.syncClock(ctx); err != nil {
		t.Fatalf("afterwards: %v", err)
	}
}

// The shell of a request that hostlinkd has given up on finds no time to set.
func TestDm2qAndroidClockCommand(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cmd"), []byte("#!/bin/sh\necho \"$@\" >>\""+dir+"/calls\"\n"), 0700); err != nil {
		t.Fatal(err)
	}
	run := func(input string) string {
		sh := exec.Command("/bin/sh", "-c", strings.TrimPrefix(dm2qAndroidClock, "shell,raw:"))
		sh.Env = []string{"PATH=" + dir + ":/usr/bin:/bin"}
		sh.Stdin = strings.NewReader(input)
		out, _ := sh.Output()
		return string(out)
	}
	if out := run(""); out != "" {
		t.Fatalf("without a time: %q", out)
	}
	if _, err := os.Stat(filepath.Join(dir, "calls")); err == nil {
		t.Fatal("without a time, the clock was set")
	}
	if out := run("1798062787123\n"); strings.TrimSpace(out) == "" {
		t.Fatal("no answer")
	}
	if calls, _ := os.ReadFile(filepath.Join(dir, "calls")); string(calls) != "alarm set-time 1798062787123\n" {
		t.Fatalf("ran %q", calls)
	}
}

func TestDm2qFrozenClockIsLeftAlone(t *testing.T) {
	guest, client, ctx, _ := dm2qTestClient(t, false)
	client.frozenClock = true
	if _, err := client.probe(ctx); err != nil {
		t.Fatal(err)
	}
	if guest.count(dm2qSetTimePrefix) != 0 || guest.offset() != -time.Hour {
		t.Fatal("a frozen clock was set")
	}
}

func TestDm2qRecentProbe(t *testing.T) {
	guest, client, ctx, _ := dm2qTestClient(t, false)
	for i := 0; i < 5; i++ {
		if state, err := client.recentProbe(ctx); err != nil || !state.ready {
			t.Fatal(err)
		}
	}
	if n := guest.count(guestProbeService); n != 1 {
		t.Fatalf("5 connections took %d probes", n)
	}
	m, _ := client.currentMux()
	guest.drop()
	<-m.Done()
	if _, err := client.recentProbe(ctx); err != nil {
		t.Fatal(err)
	}
	if n := guest.count(guestProbeService); n != 2 {
		t.Fatalf("the probe of the link before the rewind was used again (%d)", n)
	}
	// The guest daemon started anew on the same link.
	m, _ = client.currentMux()
	m.mu.Lock()
	m.peerSessionID ^= 1
	m.mu.Unlock()
	if _, err := client.recentProbe(ctx); err != nil || guest.count(guestProbeService) != 3 {
		t.Fatalf("probes=%d err=%v", guest.count(guestProbeService), err)
	}
}

func TestDm2qConcurrentCallersShareOneDial(t *testing.T) {
	guest, client, ctx, _ := dm2qTestClient(t, false)
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := client.ensureMux(ctx); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	guest.mu.Lock()
	defer guest.mu.Unlock()
	if guest.conns != 1 {
		t.Fatalf("%d connections: the emulator keeps only the last one", guest.conns)
	}
}

func TestDm2qDaemonStartsBeforeTheEmulator(t *testing.T) {
	dir, err := os.MkdirTemp("/tmp", "hl-dm2q-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	_, lease := makeTestLease(t, dir, "dm2q")
	client := newDm2qMuxClient(filepath.Join(dir, "pipe.sock"), lease, false)
	defer client.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	go client.maintain(ctx)
	started := time.Now()
	if _, err := client.probe(ctx); err == nil || time.Since(started) > time.Second {
		t.Fatalf("a probe without an emulator must fail at once: %v after %v", err, time.Since(started))
	}
	guest, _ := newFakeDm2qGuest(t, dir, lease, false)
	eventually(t, "the daemon to find the emulator", func() bool { return guest.offset() > -time.Second })
}

func TestDm2qSetTimeCommand(t *testing.T) {
	for _, mode := range []string{"new", "old", "frozen"} {
		_, client, ctx, dir := dm2qTestClient(t, mode == "old")
		client.frozenClock = mode == "frozen"
		probe := filepath.Join(dir, "probe.sock")
		listener, cleanup, err := listenPrivateUnix(probe)
		if err != nil {
			t.Fatal(err)
		}
		defer cleanup()
		go serveDm2qProbe(ctx, listener, client)

		plain, err := net.Dial("unix", probe)
		if err != nil {
			t.Fatal(err)
		}
		if id, _ := io.ReadAll(plain); string(id) != "12345678-1234-1234-1234-123456789abc\n" {
			t.Fatalf("a plain probe got %q", id)
		}
		_ = plain.Close()

		var out bytes.Buffer
		err = setTimeCommand([]string{"--probe-socket", probe}, &out)
		if mode == "frozen" {
			if err == nil || out.Len() != 0 {
				t.Fatalf("frozen: %q %v", out.String(), err)
			}
			continue
		}
		var offset int
		if _, scan := fmt.Sscanf(out.String(), "offset_ms=%d ", &offset); err != nil || scan != nil || offset < -100 || offset > 100 {
			t.Fatalf("%s: %q %v", mode, out.String(), err)
		}
	}

	// A daemon from before set-time closes after the boot ID.
	dir := t.TempDir()
	ln, err := net.Listen("unix", filepath.Join(dir, "p"))
	if err != nil {
		t.Skip(err) // the temporary directory's path is too long for a socket
	}
	defer ln.Close()
	go func() {
		c, err := ln.Accept()
		if err == nil {
			_, _ = io.WriteString(c, "12345678-1234-1234-1234-123456789abc\n")
			_ = c.Close()
		}
	}()
	if err := setTimeCommand([]string{"--probe-socket", filepath.Join(dir, "p")}, io.Discard); err == nil {
		t.Fatal("an older daemon must be reported")
	}
}

func TestNewLease(t *testing.T) {
	path := filepath.Join(t.TempDir(), "lease")
	if err := newLeaseCommand([]string{path}); err != nil {
		t.Fatal(err)
	}
	first, err := readHostLease(path)
	if err != nil {
		t.Fatalf("a new lease is not accepted: %v", err)
	}
	if err := newLeaseCommand([]string{path}); err == nil {
		t.Fatal("an existing lease was overwritten")
	}
	other := filepath.Join(t.TempDir(), "lease")
	if err := newLeaseCommand([]string{other}); err != nil {
		t.Fatal(err)
	}
	if second, err := readHostLease(other); err != nil || second.key == first.key {
		t.Fatalf("two leases share a key (err=%v)", err)
	}
}
