// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"io"
	"net"
	"sync"
	"testing"
	"time"
)

type noisePrefixedConn struct {
	net.Conn
	mu     sync.Mutex
	prefix []byte
}

func (c *noisePrefixedConn) Read(p []byte) (int, error) {
	c.mu.Lock()
	if len(c.prefix) > 0 {
		n := copy(p, c.prefix)
		c.prefix = c.prefix[n:]
		c.mu.Unlock()
		return n, nil
	}
	c.mu.Unlock()
	return c.Conn.Read(p)
}

func TestDm2qMuxConcurrentStreamsAndLargePayloads(t *testing.T) {
	a, b := net.Pipe()
	// Prepend noisy pre-boot UART bytes including a false "VM\x01" header to prove CRC32 resync.
	noise := []byte("boot garbage\r\nVM\x01\x02\x00\x00\x00\x01\x00\x00\x00\x04bad!")
	guestConn := &noisePrefixedConn{Conn: b, prefix: noise}

	host := newDm2qMux(a, true)
	defer host.Close()
	guest := newDm2qMux(guestConn, false)
	defer guest.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := host.WaitReady(ctx); err != nil {
		t.Fatalf("host WaitReady: %v", err)
	}
	if err := guest.WaitReady(ctx); err != nil {
		t.Fatalf("guest WaitReady: %v", err)
	}
	if err := host.Ping(ctx); err != nil {
		t.Fatalf("host Ping: %v", err)
	}

	var acceptWG sync.WaitGroup
	acceptWG.Add(1)
	go func() {
		defer acceptWG.Done()
		for {
			s, err := guest.Accept(ctx)
			if err != nil {
				return
			}
			go func(stream *dm2qMuxStream) {
				defer stream.Close()
				_, _ = io.Copy(stream, stream)
				_ = stream.CloseWrite()
			}(s)
		}
	}()

	const streams = 8
	const payloadSize = 64 * 1024 // well above AdbPipe::RING_BYTES (16 KiB) and stream window (8 KiB)
	var wg sync.WaitGroup
	errs := make(chan error, streams)
	for i := 0; i < streams; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			payload := make([]byte, payloadSize)
			if _, err := rand.Read(payload); err != nil {
				errs <- err
				return
			}
			// Inject explicit 0x00 runs to guarantee 8-bit cleanliness.
			for j := 0; j < 256; j++ {
				payload[j] = 0
			}
			s, err := host.OpenStream(ctx)
			if err != nil {
				errs <- err
				return
			}
			defer s.Close()

			writeDone := make(chan error, 1)
			go func() {
				_, werr := s.Write(payload)
				if werr == nil {
					werr = s.CloseWrite()
				}
				writeDone <- werr
			}()
			got, err := io.ReadAll(s)
			if err != nil {
				errs <- err
				return
			}
			if werr := <-writeDone; werr != nil {
				errs <- werr
				return
			}
			if !bytes.Equal(got, payload) {
				t.Errorf("stream %d echo mismatch: got %d bytes want %d bytes", idx, len(got), len(payload))
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent stream error: %v", err)
	}
	if guest.stats.resyncBytes.Load() < uint64(len(noise)) {
		t.Fatalf("expected resync over %d noise bytes, got %d", len(noise), guest.stats.resyncBytes.Load())
	}
	cancel()
	acceptWG.Wait()
}

func TestDm2qMuxCorruptedFrameResyncAndStreamIsolation(t *testing.T) {
	a, b := net.Pipe()
	host := newDm2qMux(a, true)
	defer host.Close()
	guest := newDm2qMux(b, false)
	defer guest.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := host.WaitReady(ctx); err != nil {
		t.Fatalf("WaitReady: %v", err)
	}

	// Inject a corrupted DATA frame directly on the wire.
	bad := host.encodeFrame(dm2qFrameData, 999, []byte("corrupted"))
	bad[len(bad)-1] ^= 0xff
	host.writeMu.Lock()
	_, err := a.Write(bad)
	host.writeMu.Unlock()
	if err != nil {
		t.Fatalf("inject bad frame: %v", err)
	}

	// Verify mux stays healthy and Ping still succeeds.
	if err := host.Ping(ctx); err != nil {
		t.Fatalf("Ping after corrupted frame: %v", err)
	}
	if guest.stats.crcErrors.Load() == 0 {
		t.Fatalf("expected crcErrors > 0 after corrupted frame")
	}

	// Verify deadline fires promptly on blocked Read.
	s, err := host.OpenStream(ctx)
	if err != nil {
		t.Fatalf("OpenStream: %v", err)
	}
	defer s.Close()
	_ = s.SetReadDeadline(time.Now().Add(40 * time.Millisecond))
	var one [1]byte
	if _, err := s.Read(one[:]); err == nil {
		t.Fatalf("expected read timeout")
	}
	// Verify unknown-stream frame is harmlessly dropped.
	var win [4]byte
	binary.BigEndian.PutUint32(win[:], 1024)
	_ = host.sendFrame(dm2qFrameWindow, 99999, win[:])
	_ = host.sendFrame(dm2qFrameData, 99999, []byte("late"))
	if err := host.Ping(ctx); err != nil {
		t.Fatalf("Ping after late unknown-stream frames: %v", err)
	}
}

func TestDm2qMuxSessionResetClosesOldStreams(t *testing.T) {
	a, b := net.Pipe()
	host := newDm2qMux(a, true)
	defer host.Close()
	guest := newDm2qMux(b, false)
	defer guest.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := host.WaitReady(ctx); err != nil {
		t.Fatalf("WaitReady: %v", err)
	}

	s, err := host.OpenStream(ctx)
	if err != nil {
		t.Fatalf("OpenStream: %v", err)
	}
	defer s.Close()

	// Simulate guest reboot sending a HELLO with a new sessionID.
	var body [dm2qMuxHelloSize]byte
	binary.BigEndian.PutUint32(body[0:4], 0)
	binary.BigEndian.PutUint32(body[4:8], dm2qMuxMaxPayload)
	binary.BigEndian.PutUint32(body[8:12], dm2qMuxStreamWindow)
	binary.BigEndian.PutUint32(body[12:16], dm2qMuxLinkWindow)
	binary.BigEndian.PutUint64(body[16:24], guest.sessionID^0xfeedface)
	if err := guest.sendFrame(dm2qFrameHello, 0, body[:]); err != nil {
		t.Fatalf("send new HELLO: %v", err)
	}

	buf := make([]byte, 8)
	if _, err := s.Read(buf); err != io.EOF {
		t.Fatalf("expected old stream EOF after guest session change, got %v", err)
	}
}

type chunkedConn struct {
	net.Conn
	maxRead int
}

func (c *chunkedConn) Read(p []byte) (int, error) {
	if c.maxRead > 0 && len(p) > c.maxRead {
		p = p[:c.maxRead]
	}
	return c.Conn.Read(p)
}

func TestDm2qMuxRapidSequentialAndReconnectChunkedPipe(t *testing.T) {
	guestSide, hostSide := net.Pipe()
	// Simulate 4-byte UART reads on the guest side and verify 0x00 preservation + rapid reopen.
	guest := newDm2qMux(&chunkedConn{Conn: guestSide, maxRead: 4}, false)
	defer guest.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	var acceptWG sync.WaitGroup
	acceptWG.Add(1)
	go func() {
		defer acceptWG.Done()
		for {
			s, err := guest.Accept(ctx)
			if err != nil {
				return
			}
			go func(stream *dm2qMuxStream) {
				defer stream.Close()
				_, _ = io.Copy(stream, stream)
				_ = stream.CloseWrite()
			}(s)
		}
	}()

	host1 := newDm2qMux(&chunkedConn{Conn: hostSide, maxRead: 7}, true)
	if err := host1.WaitReady(ctx); err != nil {
		t.Fatalf("host1 WaitReady: %v", err)
	}
	// Rapid sequential small probes + 256 KiB binary transfer with runs of 0x00.
	for i := 0; i < 12; i++ {
		s, err := host1.OpenStream(ctx)
		if err != nil {
			t.Fatalf("seq probe %d OpenStream: %v", i, err)
		}
		req := []byte{0x00, 0x00, byte(i), 0x00, 0x56, 0x4d, 0x00}
		if _, err := s.Write(req); err != nil {
			t.Fatalf("seq probe %d Write: %v", i, err)
		}
		_ = s.CloseWrite()
		got, err := io.ReadAll(s)
		_ = s.Close()
		if err != nil || !bytes.Equal(got, req) {
			t.Fatalf("seq probe %d mismatch: got=%x err=%v", i, got, err)
		}
	}
	big := make([]byte, 256*1024)
	if _, err := rand.Read(big); err != nil {
		t.Fatalf("rand.Read: %v", err)
	}
	for i := 0; i < 4096; i += 2 {
		big[i] = 0
	}
	s, err := host1.OpenStream(ctx)
	if err != nil {
		t.Fatalf("big OpenStream: %v", err)
	}
	wd := make(chan error, 1)
	go func() {
		_, werr := s.Write(big)
		if werr == nil {
			werr = s.CloseWrite()
		}
		wd <- werr
	}()
	got, err := io.ReadAll(s)
	_ = s.Close()
	if err != nil || !bytes.Equal(got, big) {
		t.Fatalf("big echo mismatch: got=%d want=%d err=%v", len(got), len(big), err)
	}
	if werr := <-wd; werr != nil {
		t.Fatalf("big write err: %v", werr)
	}
	cancel()
	acceptWG.Wait()
	_ = host1.Close()
}

func TestDm2qHelloDelay(t *testing.T) {
	want := []time.Duration{10, 20, 40, 80, 300, 300}
	for attempt, ms := range want {
		if got := dm2qHelloDelay(attempt); got != ms*time.Millisecond {
			t.Errorf("attempt %d: %v", attempt, got)
		}
	}
	if dm2qHelloDelay(dm2qMuxHelloSlowAfter) != dm2qMuxHelloSlowInterval {
		t.Error("a silent guest is still asked at the fast rate")
	}
}

// The first HELLO gets lost, as it does while the emulator restores a guest. Nobody calls WaitReady.
func TestDm2qMuxRepeatsHelloWithoutWaitReady(t *testing.T) {
	a, b := net.Pipe()
	host := newDm2qMux(a, true)
	defer host.Close()
	lost := make([]byte, dm2qMuxHeaderSize+dm2qMuxHelloSize+dm2qMuxTrailerSize)
	if _, err := io.ReadFull(b, lost); err != nil {
		t.Fatal(err)
	}
	guest := newDm2qMux(b, false)
	defer guest.Close()
	select {
	case <-host.readyCh:
	case <-time.After(time.Second):
		t.Fatal("the host did not repeat its HELLO")
	}
}

// A snapshot can stop a guest in the middle of a frame. Its reader then takes the new host's HELLOs for the rest
// of that frame, about a hundred of them, unless the host fills the frame up.
func TestDm2qMuxRewindInsideAFrame(t *testing.T) {
	a, b := net.Pipe()
	frame := (&dm2qMux{cfg: defaultDm2qMuxConfig(true)}).encodeFrame(dm2qFrameData, 5, make([]byte, dm2qMuxMaxPayload))
	guest := newDm2qMux(&rewoundConn{noisePrefixedConn{Conn: b, prefix: frame[:20]}, sync.Once{}}, false)
	defer guest.Close()
	host := newDm2qMux(a, true)
	defer host.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if err := host.WaitReady(ctx); err != nil {
		t.Fatalf("the guest is stuck inside the old frame: %v", err)
	}
}

// rewoundConn loses the guest's first HELLO: a restored guest sent that one to an earlier host.
type rewoundConn struct {
	noisePrefixedConn
	first sync.Once
}

func (c *rewoundConn) Write(p []byte) (int, error) {
	n, lost := 0, false
	c.first.Do(func() { n, lost = len(p), true })
	if lost {
		return n, nil
	}
	return c.Conn.Write(p)
}

// Short exchanges stay below a quarter of the window and need no credit frames; long ones must not run dry.
func TestDm2qMuxCreditFrames(t *testing.T) {
	a, b := net.Pipe()
	host, guest := newDm2qMux(a, true), newDm2qMux(b, false)
	defer host.Close()
	defer guest.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := host.WaitReady(ctx); err != nil {
		t.Fatal(err)
	}
	go func() {
		for {
			s, err := guest.Accept(ctx)
			if err != nil {
				return
			}
			go func() { _, _ = io.Copy(s, s); _ = s.CloseWrite() }()
		}
	}()
	s, err := host.OpenStream(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	time.Sleep(50 * time.Millisecond) // HELLO answers
	before := host.stats.framesReceived.Load()
	echo := make([]byte, 100)
	for i := 0; i < 5; i++ {
		if _, err := s.Write(echo); err != nil {
			t.Fatal(err)
		}
		if _, err := io.ReadFull(s, echo); err != nil {
			t.Fatal(err)
		}
	}
	if got := host.stats.framesReceived.Load() - before; got != 5 {
		t.Errorf("5 short echoes took %d frames from the guest", got)
	}
	big := make([]byte, 40*dm2qMuxLinkWindow)
	go func() { _, _ = s.Write(big); _ = s.CloseWrite() }()
	if got, err := io.ReadAll(s); err != nil || len(got) != len(big) {
		t.Fatalf("got %d of %d: %v", len(got), len(big), err)
	}
}
