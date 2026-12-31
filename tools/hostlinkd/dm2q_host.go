// SPDX-License-Identifier: Apache-2.0
//go:build !hl_dm2q_guest

// hostlinkd-dm2q is the native macOS/host ADB transport daemon for dm2q-emu.
// It listens on a private loopback TCP port strictly outside 5554..5585 (zero
// emulator-* registration) or a private 0700 Unix socket, speaks the standard
// ADB wire protocol, and multiplexes HLD2 HMAC-SHA256 authenticated streams over
// dm2q-emu's private 0700 AdbPipe port 1 AF_UNIX socket (/dev/ttyHS2).
package main

import (
	"bytes"
	"cmp"
	"context"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	dm2qMaxADBPayload   = 1024 * 1024
	dm2qDefaultHostAddr = "127.0.0.1:15555"
	dm2qPingInterval    = 10 * time.Second
	dm2qPingTimeout     = 5 * time.Second
	dm2qDialRetryDelay  = 250 * time.Millisecond

	// How long a boot probe answers for new ADB connections on the same link and guest session.
	dm2qProbeFresh = 30 * time.Second
	// How long the first command on a new link waits for the guest's clock.
	dm2qClockGate       = time.Second
	dm2qClockRetryDelay = 2 * time.Second
	dm2qClockRetryMax   = 15 * time.Second
	dm2qClockEnv        = "HOSTLINKD_DM2Q_CLOCK"
	dm2qSetTimeRequest  = "SET_TIME\n"

	// adb looks for emulators on these ports by itself.
	adbEmulatorScanPortMin = 5554
	adbEmulatorScanPortMax = 5585
)

var errDm2qNoSetTime = errors.New("the guest daemon does not know SET_TIME")

func dm2qTag(s string) uint32 { return binary.LittleEndian.Uint32([]byte(s)) }

type dm2qADBPacket struct {
	command, a, b uint32
	data          []byte
}

func dm2qReadPacket(r io.Reader) (dm2qADBPacket, error) {
	var p dm2qADBPacket
	var h [24]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return p, err
	}
	p.command = binary.LittleEndian.Uint32(h[0:4])
	p.a = binary.LittleEndian.Uint32(h[4:8])
	p.b = binary.LittleEndian.Uint32(h[8:12])
	n := binary.LittleEndian.Uint32(h[12:16])
	if n > dm2qMaxADBPayload || binary.LittleEndian.Uint32(h[20:24]) != p.command^0xffffffff {
		return p, errors.New("invalid ADB header")
	}
	p.data = make([]byte, n)
	if n > 0 {
		if _, err := io.ReadFull(r, p.data); err != nil {
			return p, err
		}
	}
	var sum uint32
	for _, v := range p.data {
		sum += uint32(v)
	}
	modernHandshake := p.command == dm2qTag("CNXN") && p.a >= 0x01000001 && binary.LittleEndian.Uint32(h[16:20]) == 0
	if sum != binary.LittleEndian.Uint32(h[16:20]) && !modernHandshake {
		return p, errors.New("invalid ADB checksum")
	}
	return p, nil
}

func dm2qWritePacket(w io.Writer, p dm2qADBPacket) error {
	var h [24]byte
	binary.LittleEndian.PutUint32(h[0:4], p.command)
	binary.LittleEndian.PutUint32(h[4:8], p.a)
	binary.LittleEndian.PutUint32(h[8:12], p.b)
	binary.LittleEndian.PutUint32(h[12:16], uint32(len(p.data)))
	var sum uint32
	for _, v := range p.data {
		sum += uint32(v)
	}
	binary.LittleEndian.PutUint32(h[16:20], sum)
	binary.LittleEndian.PutUint32(h[20:24], p.command^0xffffffff)
	_, err := io.Copy(w, io.MultiReader(bytes.NewReader(h[:]), bytes.NewReader(p.data)))
	return err
}

// dm2qMuxClient maintains a single reconnecting multiplexed HLD2 link over
// dm2q-emu's AdbPipe port 1 AF_UNIX socket.
type dm2qMuxClient struct {
	lease      *guestLease
	pipeSocket string
	trace      bool

	// dialing holds a token during a dial. The emulator serves one connection per port and drops the older one,
	// so two dials at once would cut each other off.
	dialing chan struct{}
	// frozenClock leaves the guest's clock where its snapshot had it.
	frozenClock bool

	mu       sync.Mutex
	mux      *dm2qMux
	link     *dm2qLink
	closed   bool
	cachedID [3]string
	hasID    bool
	pingStop context.CancelFunc

	clockMu     sync.Mutex  // serializes clock syncs
	oldGuest    atomic.Bool // set the clock through Android, because the guest daemon cannot
	lastClockID uint64
	// androidClock closes when a `cmd alarm set-time` that we stopped waiting for is over. Guarded by clockMu.
	androidClock <-chan struct{}
	clockLate    chan struct{} // tells keepClock that such a command has just ended
}

// dm2qLink is what is known about the guest on one mux. A rewind or a lost emulator ends the mux and all of this with it.
type dm2qLink struct {
	mux       *dm2qMux
	clockDone chan struct{} // closed after the first attempt to set the guest's clock, whatever came of it

	// Guarded by dm2qMuxClient.mu.
	boot        guestBootState
	bootSession uint64
	bootSeen    time.Time
}

func newDm2qMuxClient(pipeSocket string, lease guestLease, trace bool) *dm2qMuxClient {
	return &dm2qMuxClient{
		lease:      &lease,
		pipeSocket: pipeSocket,
		trace:      trace,
		dialing:    make(chan struct{}, 1),
		clockLate:  make(chan struct{}, 1),
	}
}

// maintain keeps the link up, so that after a rewind it is back, with the right time, before anybody asks for it.
// The daemon may start before the emulator: until the pipe socket is there and private, this tries again.
func (c *dm2qMuxClient) maintain(ctx context.Context) {
	delay, reported := 10*time.Millisecond, ""
	for ctx.Err() == nil {
		m, err := c.ensureMux(ctx)
		if err == nil {
			delay, reported = 10*time.Millisecond, ""
			log.Printf("HOSTLINKD_DM2Q_LINK_UP session=%016x", m.peerSession())
			select {
			case <-m.Done():
				log.Print("HOSTLINKD_DM2Q_LINK_DOWN")
				continue
			case <-ctx.Done():
				return
			}
		}
		if text := err.Error(); text != reported && ctx.Err() == nil {
			log.Printf("HOSTLINKD_DM2Q_LINK_WAIT err=%v", err)
			reported = text
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(delay):
		}
		delay = min(2*delay, dm2qDialRetryDelay)
	}
}

func verifyPrivateUnixSocket(path string) error {
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if info.Mode()&os.ModeSocket == 0 {
		return errors.New("pipe socket path is not a Unix domain socket")
	}
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		if st.Uid != uint32(os.Geteuid()) {
			return errors.New("pipe socket must be owned by current user")
		}
		if st.Mode&0077 != 0 {
			return errors.New("pipe socket must not be group/world accessible")
		}
	}
	return nil
}

func (c *dm2qMuxClient) Close() {
	c.mu.Lock()
	c.closed = true
	m := c.mux
	c.mux = nil
	cancel := c.pingStop
	c.pingStop = nil
	c.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	if m != nil {
		_ = m.Close()
	}
}

func (c *dm2qMuxClient) currentMux() (*dm2qMux, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, errDm2qMuxClosed
	}
	if c.mux != nil && !c.mux.isClosed() {
		return c.mux, nil
	}
	return nil, nil
}

func (c *dm2qMuxClient) ensureMux(ctx context.Context) (*dm2qMux, error) {
	m, err := c.currentMux()
	if m == nil && err == nil {
		m, err = c.dial(ctx)
	}
	if err != nil {
		return nil, err
	}
	if err := m.WaitReady(ctx); err != nil {
		return nil, fmt.Errorf("mux handshake: %w", err)
	}
	return m, nil
}

func (c *dm2qMuxClient) dial(ctx context.Context) (*dm2qMux, error) {
	select {
	case c.dialing <- struct{}{}:
		defer func() { <-c.dialing }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	if m, err := c.currentMux(); m != nil || err != nil {
		return m, err
	}
	if err := verifyPrivateUnixSocket(c.pipeSocket); err != nil {
		return nil, fmt.Errorf("pipe socket %s: %w", c.pipeSocket, err)
	}
	dialer := net.Dialer{Timeout: exchangeTime}
	conn, err := dialer.DialContext(ctx, "unix", c.pipeSocket)
	if err != nil {
		return nil, fmt.Errorf("dial pipe %s: %w", c.pipeSocket, err)
	}
	// Every connection is a new mux session: the guest resets its streams and credit when it sees the new ID.
	m := newDm2qMux(conn, true)
	link := &dm2qLink{mux: m, clockDone: make(chan struct{})}

	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		_ = m.Close()
		return nil, errDm2qMuxClosed
	}
	if c.pingStop != nil {
		c.pingStop()
	}
	pctx, pcancel := context.WithCancel(context.Background())
	c.mux, c.link = m, link
	c.pingStop = pcancel
	c.mu.Unlock()

	go c.keepalive(pctx, m)
	go c.keepClock(pctx, link)
	return m, nil
}

// keepClock sets the guest's clock once the link is up, and again if the guest daemon starts anew on it.
func (c *dm2qMuxClient) keepClock(ctx context.Context, link *dm2qLink) {
	opened := false
	open := func() {
		if !opened {
			opened = true
			close(link.clockDone)
		}
	}
	defer open()
	if c.frozenClock || link.mux.WaitReady(ctx) != nil {
		return
	}
	delay := dm2qClockRetryDelay
	for ctx.Err() == nil && !link.mux.isClosed() {
		session := link.mux.peerSession()
		offset, reply, err := c.syncClock(ctx)
		open()
		if err == nil {
			log.Printf("HOSTLINKD_DM2Q_CLOCK_SET offset_ms=%.1f applied=%t", float64(offset)/1e6, reply.applied)
			delay = dm2qClockRetryDelay
		} else {
			// Expected while Android is still starting on a guest without SET_TIME.
			if c.trace {
				log.Printf("HOSTLINKD_DM2Q_CLOCK_FAIL err=%v", err)
			}
			delay = min(delay*3/2, dm2qClockRetryMax)
		}
		for wait := true; wait; {
			select {
			case <-ctx.Done():
				return
			case <-link.mux.Done():
				return
			case <-c.clockLate:
				wait = false // the clock may just have gone back
			case <-time.After(delay):
				wait = err == nil && link.mux.peerSession() == session
			}
		}
	}
}

// syncClock sets the guest's clock to the host's and returns how far ahead the guest is afterwards.
// That figure includes the reply's way back, so the true offset is a little closer to 0.
func (c *dm2qMuxClient) syncClock(ctx context.Context) (time.Duration, dm2qSetTimeReply, error) {
	c.clockMu.Lock()
	defer c.clockMu.Unlock()
	if !c.oldGuest.Load() {
		c.lastClockID = max(c.lastClockID+1, uint64(time.Now().UnixNano()))
		offset, reply, err := c.setClock(ctx, c.lastClockID)
		if err == nil {
			return offset, reply, nil
		}
		if !errors.Is(err, errDm2qNoSetTime) {
			return 0, reply, err
		}
		if c.trace {
			log.Printf("HOSTLINKD_DM2Q_CLOCK_FALLBACK reason=%q", err)
		}
	}
	offset, reply, err := c.setClockThroughAndroid(ctx)
	// Remember it only when it works. Before Android is up this says nothing about the guest daemon.
	c.oldGuest.Store(err == nil)
	return offset, reply, err
}

func (c *dm2qMuxClient) setClock(ctx context.Context, generation uint64) (time.Duration, dm2qSetTimeReply, error) {
	var none dm2qSetTimeReply
	m, err := c.ensureMux(ctx)
	if err != nil {
		return 0, none, err
	}
	// open() builds the service when the stream is open, so the time in it is current.
	s, err := c.openService(ctx, func() string { return formatDm2qSetTime(time.Now().UnixNano(), generation) }, nil)
	if err != nil {
		if errors.Is(err, io.EOF) && !m.isClosed() {
			err = fmt.Errorf("%w (%w)", errDm2qNoSetTime, err) // an older one hangs up on a service it does not know
		}
		return 0, none, err
	}
	defer s.Close()
	_ = s.SetReadDeadline(time.Now().Add(exchangeTime))
	line, err := io.ReadAll(io.LimitReader(s, 256))
	received := time.Now()
	if err != nil {
		return 0, none, err
	}
	reply, err := parseDm2qSetTimeReply(string(line))
	if err != nil {
		return 0, none, fmt.Errorf("%w: %w", errDm2qNoSetTime, err)
	}
	if reply.generation != generation {
		return 0, none, errors.New("SET_TIME reply has the wrong generation")
	}
	return time.Duration(reply.epochNs - received.UnixNano()), reply, nil
}

// dm2qAndroidClock gets the time as a line of input, not as an argument. If hostlinkd gives up before this shell runs,
// it reads the end of the stream and leaves the clock alone.
const dm2qAndroidClock = `shell,raw:read -r t && { cmd alarm set-time "$t" >/dev/null 2>&1; date +%s%N; }`

// setClockThroughAndroid serves guests whose daemon or policy is older than SET_TIME: root may ask the alarm service.
// A busy Android can take longer than exchangeTime, and nothing can take the request back. So no newer one goes out
// before it is over, or the older time could land last. Then keepClock sets the clock again. The caller holds clockMu.
func (c *dm2qMuxClient) setClockThroughAndroid(ctx context.Context) (time.Duration, dm2qSetTimeReply, error) {
	reply := dm2qSetTimeReply{applied: true}
	if c.androidClock != nil {
		select {
		case <-c.androidClock:
			c.androidClock = nil
		default:
			return 0, reply, errors.New("the guest is still busy with an earlier request to set its clock")
		}
	}
	s, err := c.openService(ctx, func() string { return dm2qAndroidClock }, nil)
	if err != nil {
		return 0, reply, err
	}
	_ = s.SetDeadline(time.Now().Add(exchangeTime))
	var line []byte
	if _, err = fmt.Fprintln(s, time.Now().UnixMilli()); err == nil {
		line, err = io.ReadAll(io.LimitReader(s, 256))
	}
	received := time.Now()
	if err != nil {
		c.androidClock = c.watchAndroidClock(s)
		return 0, reply, err
	}
	_ = s.Close()
	if reply.epochNs, err = strconv.ParseInt(strings.TrimSpace(string(line)), 10, 64); err != nil {
		return 0, reply, fmt.Errorf("guest clock: %w", err)
	}
	offset := time.Duration(reply.epochNs - received.UnixNano())
	if offset > time.Second || offset < -time.Second {
		return offset, reply, fmt.Errorf("the guest's clock is still off by %v", offset)
	}
	return offset, reply, nil
}

// watchAndroidClock waits for the end of a set-time that took too long, and then wakes keepClock. The stream stays open
// until then: only the shell can tell when the alarm service is done. The channel closes then, or with the link.
func (c *dm2qMuxClient) watchAndroidClock(s *dm2qMuxStream) <-chan struct{} {
	over, started := make(chan struct{}), time.Now()
	_ = s.SetDeadline(time.Time{})
	go func() {
		_, err := io.Copy(io.Discard, s)
		_ = s.Close()
		close(over)
		if err != nil || s.mux.isClosed() {
			return // the next link sets the clock
		}
		log.Printf("HOSTLINKD_DM2Q_CLOCK_LATE after_ms=%d", (exchangeTime + time.Since(started)).Milliseconds())
		select {
		case c.clockLate <- struct{}{}:
		default:
		}
	}()
	return over
}

// awaitClock keeps commands back until the first clock sync on this link is over, but not for long.
func (c *dm2qMuxClient) awaitClock(ctx context.Context, m *dm2qMux) {
	c.mu.Lock()
	link := c.link
	c.mu.Unlock()
	if link == nil || link.mux != m {
		return
	}
	timer := time.NewTimer(dm2qClockGate)
	defer timer.Stop()
	select {
	case <-link.clockDone:
	case <-m.Done():
	case <-ctx.Done():
	case <-timer.C:
	}
}

func (c *dm2qMuxClient) keepalive(ctx context.Context, m *dm2qMux) {
	ticker := time.NewTicker(dm2qPingInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-m.Done():
			return
		case <-ticker.C:
			if !m.IsReady() {
				continue
			}
			pctx, cancel := context.WithTimeout(ctx, dm2qPingTimeout)
			err := m.Ping(pctx)
			cancel()
			if err != nil && !errors.Is(err, context.Canceled) {
				if c.trace {
					log.Printf("HOSTLINKD_DM2Q_PING_TIMEOUT err=%v", err)
				}
				_ = m.Close()
				return
			}
		}
	}
}

func (c *dm2qMuxClient) open(ctx context.Context, service string, boot *guestBootState) (*dm2qMuxStream, error) {
	ready, cancel := context.WithTimeout(ctx, exchangeTime)
	m, err := c.ensureMux(ready)
	cancel()
	if err != nil {
		if c.trace {
			log.Printf("HOSTLINKD_DM2Q_OPEN_FAIL service=%q stage=ensureMux err=%v", service, err)
		}
		return nil, err
	}
	c.awaitClock(ctx, m)
	return c.openService(ctx, func() string { return service }, boot)
}

// openService authenticates one stream. `describe` names the service when the stream is open.
func (c *dm2qMuxClient) openService(ctx context.Context, describe func() string, boot *guestBootState) (*dm2qMuxStream, error) {
	service := describe()
	if c.trace {
		kind := "service"
		if service == guestProbeService {
			kind = "probe"
		}
		log.Printf("HOSTLINKD_DM2Q_OPEN kind=%s service=%q", kind, service)
	}
	ctx, cancel := context.WithTimeout(ctx, exchangeTime)
	defer cancel()

	m, err := c.ensureMux(ctx)
	if err != nil {
		if c.trace {
			log.Printf("HOSTLINKD_DM2Q_OPEN_FAIL service=%q stage=ensureMux err=%v", service, err)
		}
		return nil, err
	}
	s, err := m.OpenStream(ctx)
	if err != nil {
		if c.trace {
			log.Printf("HOSTLINKD_DM2Q_OPEN_FAIL service=%q stage=openStream err=%v", service, err)
		}
		return nil, fmt.Errorf("open mux stream: %w", err)
	}
	stop := context.AfterFunc(ctx, func() { _ = s.Close() })
	deadline, _ := ctx.Deadline()
	err = s.SetDeadline(deadline)
	if err == nil {
		service = describe()
		if authErr := authenticateGuest(s, c.lease, service, boot); authErr != nil {
			err = fmt.Errorf("authenticate: %w", authErr)
		}
	}
	if err == nil {
		err = s.SetDeadline(time.Time{})
	}
	if !stop() && err == nil {
		err = ctx.Err()
	}
	if err != nil {
		_ = s.Close()
		if c.trace {
			log.Printf("HOSTLINKD_DM2Q_OPEN_FAIL service=%q err=%v", service, err)
		}
		return nil, err
	}
	if c.trace {
		log.Printf("HOSTLINKD_DM2Q_OPEN_OK service=%q", service)
	}
	return s, nil
}

func (c *dm2qMuxClient) probe(ctx context.Context) (guestBootState, error) {
	var state guestBootState
	s, err := c.open(ctx, guestProbeService, &state)
	if err != nil {
		return guestBootState{}, err
	}
	_ = s.CloseWrite()
	_ = s.Close()
	c.mu.Lock()
	if link := c.link; state.ready && link != nil && link.mux == s.mux {
		link.boot, link.bootSession, link.bootSeen = state, s.mux.peerSession(), time.Now()
	}
	c.mu.Unlock()
	return state, nil
}

// recentProbe answers from the last probe while the link and the guest daemon's session are the same. It only tells
// an ADB client that a guest is there: each command still authenticates on its own stream.
func (c *dm2qMuxClient) recentProbe(ctx context.Context) (guestBootState, error) {
	c.mu.Lock()
	link := c.link
	if link != nil && link.mux == c.mux && link.boot.ready && !link.mux.isClosed() &&
		link.bootSession == link.mux.peerSession() && time.Since(link.bootSeen) < dm2qProbeFresh {
		state := link.boot
		c.mu.Unlock()
		return state, nil
	}
	c.mu.Unlock()
	return c.probe(ctx)
}

func (c *dm2qMuxClient) productIdentity(ctx context.Context) [3]string {
	c.mu.Lock()
	if c.hasID {
		id := c.cachedID
		c.mu.Unlock()
		return id
	}
	c.mu.Unlock()

	values := [3]string{"dm2q", "SM-S916B", "dm2q"}
	s, err := c.open(ctx, "shell,raw:getprop ro.product.name; getprop ro.product.model; getprop ro.product.device", nil)
	if err != nil {
		return values
	}
	defer s.Close()
	_ = s.SetReadDeadline(time.Now().Add(2 * time.Second))
	data, err := io.ReadAll(io.LimitReader(s, 4096))
	if err != nil && len(data) == 0 {
		return values
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) == 3 {
		for i, line := range lines {
			line = strings.TrimSpace(strings.TrimSuffix(line, "\r"))
			if line != "" && !strings.ContainsAny(line, ";=\x00\r\n") {
				values[i] = line
			}
		}
		c.mu.Lock()
		c.cachedID = values
		c.hasID = true
		c.mu.Unlock()
	}
	return values
}

// ADB protocol transport speaking over dm2qMuxClient.
type dm2qADBTransport struct {
	conn      net.Conn
	mu        sync.Mutex
	streamsMu sync.Mutex
	streams   map[uint32]*dm2qADBStream
	next      uint32
	client    *dm2qMuxClient
	payload   int
	workers   sync.WaitGroup
}

type dm2qADBStream struct {
	t          *dm2qADBTransport
	id, remote uint32
	input      chan []byte
	ack        chan struct{}
	done       chan struct{}
	once       sync.Once
	opened     bool
}

func (t *dm2qADBTransport) send(cmd string, a, b uint32, data []byte) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	return dm2qWritePacket(t.conn, dm2qADBPacket{dm2qTag(cmd), a, b, data})
}

func (s *dm2qADBStream) open() error {
	s.t.mu.Lock()
	defer s.t.mu.Unlock()
	select {
	case <-s.done:
		return io.ErrClosedPipe
	default:
		s.opened = true
		return dm2qWritePacket(s.t.conn, dm2qADBPacket{dm2qTag("OKAY"), s.id, s.remote, nil})
	}
}

func (s *dm2qADBStream) close() {
	s.once.Do(func() {
		s.t.mu.Lock()
		defer s.t.mu.Unlock()
		close(s.done)
		s.t.streamsMu.Lock()
		delete(s.t.streams, s.id)
		s.t.streamsMu.Unlock()
		var local uint32
		if s.opened {
			local = s.id
		}
		_ = dm2qWritePacket(s.t.conn, dm2qADBPacket{dm2qTag("CLSE"), local, s.remote, nil})
	})
}

func (t *dm2qADBTransport) newStream(remote uint32) *dm2qADBStream {
	t.streamsMu.Lock()
	defer t.streamsMu.Unlock()
	if len(t.streams) >= 256 || t.next == ^uint32(0) {
		return nil
	}
	t.next++
	s := &dm2qADBStream{
		t:      t,
		id:     t.next,
		remote: remote,
		input:  make(chan []byte, 8),
		ack:    make(chan struct{}, 1),
		done:   make(chan struct{}),
	}
	t.streams[s.id] = s
	return s
}

func (t *dm2qADBTransport) findStream(id uint32) (*dm2qADBStream, bool) {
	t.streamsMu.Lock()
	defer t.streamsMu.Unlock()
	return t.streams[id], id != 0 && id <= t.next
}

func (s *dm2qADBStream) write(data []byte) error {
	for len(data) > 0 {
		n := len(data)
		if n > s.t.payload {
			n = s.t.payload
		}
		if err := s.t.send("WRTE", s.id, s.remote, data[:n]); err != nil {
			return err
		}
		select {
		case <-s.ack:
		case <-s.done:
			return io.ErrClosedPipe
		}
		data = data[n:]
	}
	return nil
}

type dm2qADBStreamWriter struct {
	s  *dm2qADBStream
	mu *sync.Mutex
}

func (w dm2qADBStreamWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return len(p), w.s.write(p)
}

func (s *dm2qADBStream) reader() io.ReadCloser {
	r, w := io.Pipe()
	go func() {
		defer w.Close()
		for {
			select {
			case p := <-s.input:
				if _, err := w.Write(p); err != nil {
					return
				}
				if s.t.send("OKAY", s.id, s.remote, nil) != nil {
					return
				}
			case <-s.done:
				return
			}
		}
	}()
	return r
}

func (t *dm2qADBTransport) banner(ctx context.Context) []byte {
	id := t.client.productIdentity(ctx)
	features := "shell_v2,stat_v2,ls_v2,fixed_push_mkdir,cmd"
	return []byte(fmt.Sprintf("device::ro.product.name=%s;ro.product.model=%s;ro.product.device=%s;features=%s;\x00",
		id[0], id[1], id[2], features))
}

func (s *dm2qADBStream) serveService(service string) {
	if service == guestProbeService {
		return
	}
	if strings.HasPrefix(service, "remount:") {
		if s.open() == nil {
			_ = s.write([]byte("remount rejected: immutable system partitions\n"))
		}
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		select {
		case <-s.done:
			cancel()
		case <-ctx.Done():
		}
	}()
	peer, err := s.t.client.open(ctx, service, nil)
	if err != nil {
		return
	}
	defer peer.Close()
	if s.open() != nil {
		return
	}
	stop := context.AfterFunc(ctx, func() { _ = peer.Close() })
	defer stop()

	input := s.reader()
	defer input.Close()
	go func() {
		_, err := io.Copy(dm2qDeadlineWriter{peer}, input)
		if err == nil {
			_ = peer.CloseWrite()
		} else {
			_ = peer.Close()
		}
	}()
	_, _ = io.Copy(dm2qADBStreamWriter{s: s, mu: &sync.Mutex{}}, peer)
}

type dm2qDeadlineWriter struct{ *dm2qMuxStream }

func (w dm2qDeadlineWriter) Write(p []byte) (int, error) {
	if err := w.SetWriteDeadline(time.Now().Add(30 * time.Second)); err != nil {
		return 0, err
	}
	return w.dm2qMuxStream.Write(p)
}

func (t *dm2qADBTransport) serve() {
	defer func() {
		_ = t.conn.Close()
		t.streamsMu.Lock()
		remaining := t.streams
		t.streams = nil
		t.streamsMu.Unlock()
		for _, s := range remaining {
			s.close()
		}
		t.workers.Wait()
	}()
	connected := false
	for {
		p, err := dm2qReadPacket(t.conn)
		if err != nil {
			return
		}
		switch p.command {
		case dm2qTag("CNXN"):
			if connected || p.b < 4096 {
				return
			}
			state, err := t.client.recentProbe(context.Background())
			if err != nil || !state.ready {
				return
			}
			connected = true
			t.payload = int(p.b)
			if t.payload > dm2qMaxADBPayload {
				t.payload = dm2qMaxADBPayload
			}
			if err := t.send("CNXN", 0x01000000, uint32(t.payload), t.banner(context.Background())); err != nil {
				return
			}
		case dm2qTag("OPEN"):
			if !connected || p.a == 0 {
				return
			}
			s := t.newStream(p.a)
			if s == nil {
				if t.send("CLSE", 0, p.a, nil) != nil {
					return
				}
				continue
			}
			service := strings.TrimSuffix(string(p.data), "\x00")
			t.workers.Add(1)
			go func() {
				defer t.workers.Done()
				defer s.close()
				s.serveService(service)
			}()
		case dm2qTag("WRTE"), dm2qTag("OKAY"):
			s, known := t.findStream(p.b)
			if !known || (s != nil && s.remote != p.a) {
				return
			}
			if s == nil {
				continue
			}
			if p.command == dm2qTag("WRTE") {
				select {
				case s.input <- p.data:
				case <-s.done:
				default:
					return
				}
			} else {
				select {
				case s.ack <- struct{}{}:
				default:
					return
				}
			}
		case dm2qTag("CLSE"):
			if s, _ := t.findStream(p.b); s != nil && s.remote == p.a {
				s.close()
			}
		default:
			return
		}
	}
}

func validateDm2qHostListen(addr string) (network, target string, isUnix bool, err error) {
	if strings.HasPrefix(addr, "unix:") {
		p := strings.TrimPrefix(addr, "unix:")
		if !filepath.IsAbs(p) || filepath.Clean(p) != p || len(p) > 103 {
			return "", "", false, errors.New("unix listen path must be canonical absolute path <= 103 bytes")
		}
		return "unix", p, true, nil
	}
	host, portStr, err := net.SplitHostPort(addr)
	if err != nil {
		return "", "", false, fmt.Errorf("invalid --listen address %q: %w", addr, err)
	}
	if host != "127.0.0.1" {
		return "", "", false, errors.New("--listen TCP host must be 127.0.0.1")
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || port < 1024 || port > 65535 {
		return "", "", false, errors.New("--listen TCP port must be in 1024..65535")
	}
	if isDm2qEmulatorScanPort(port) {
		return "", "", false, fmt.Errorf("--listen port %d is inside ADB emulator auto-scan range (%d..%d)",
			port, adbEmulatorScanPortMin, adbEmulatorScanPortMax)
	}
	return "tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)), false, nil
}

func isDm2qEmulatorScanPort(port int) bool {
	return port >= adbEmulatorScanPortMin && port <= adbEmulatorScanPortMax
}

func listenPrivateUnix(path string) (*net.UnixListener, func(), error) {
	if !filepath.IsAbs(path) || filepath.Clean(path) != path || len(path) > 103 {
		return nil, nil, errors.New("Unix listener requires a canonical absolute path <= 103 bytes")
	}
	dir := filepath.Dir(path)
	dirInfo, err := os.Lstat(dir)
	if err != nil {
		return nil, nil, err
	}
	if !dirInfo.IsDir() {
		return nil, nil, errors.New("Unix listener parent is not a directory")
	}
	if st, ok := dirInfo.Sys().(*syscall.Stat_t); ok {
		if st.Uid != uint32(os.Geteuid()) || st.Mode&0777 != 0700 {
			return nil, nil, errors.New("Unix listener directory must be owned by current user with mode 0700")
		}
	}
	if existing, err := os.Lstat(path); err == nil {
		if existing.Mode()&os.ModeSocket == 0 {
			return nil, nil, errors.New("refusing to overwrite non-socket file")
		}
		_ = os.Remove(path)
	}
	l, err := net.ListenUnix("unix", &net.UnixAddr{Net: "unix", Name: path})
	if err != nil {
		return nil, nil, err
	}
	l.SetUnlinkOnClose(false)
	if err := os.Chmod(path, 0600); err != nil {
		_ = l.Close()
		_ = os.Remove(path)
		return nil, nil, err
	}
	cleanup := func() {
		_ = l.Close()
		_ = os.Remove(path)
	}
	return l, cleanup, nil
}

func serveDm2qADB(ctx context.Context, listener net.Listener, client *dm2qMuxClient) {
	stop := context.AfterFunc(ctx, func() { _ = listener.Close() })
	defer stop()
	var clients sync.WaitGroup
	defer clients.Wait()
	for {
		c, err := listener.Accept()
		if err != nil {
			if errors.Is(err, net.ErrClosed) || ctx.Err() != nil {
				return
			}
			log.Print(err)
			continue
		}
		t := &dm2qADBTransport{
			conn:    c,
			streams: map[uint32]*dm2qADBStream{},
			client:  client,
			payload: 4096,
		}
		clients.Add(1)
		go func() {
			defer clients.Done()
			stopClient := context.AfterFunc(ctx, func() { _ = c.Close() })
			defer stopClient()
			t.serve()
		}()
	}
}

func serveDm2qProbe(ctx context.Context, listener net.Listener, client *dm2qMuxClient) {
	stop := context.AfterFunc(ctx, func() { _ = listener.Close() })
	defer stop()
	for ctx.Err() == nil {
		c, err := listener.Accept()
		if err != nil {
			return
		}
		state, err := client.probe(ctx)
		if err == nil && state.ready && c.SetWriteDeadline(time.Now().Add(time.Second)) == nil {
			_, err = io.WriteString(c, state.bootID+"\n")
			if err == nil && wantsSetTime(c) {
				answerSetTime(ctx, c, client)
			}
		}
		_ = c.Close()
	}
}

// wantsSetTime tells `set-time` from a plain probe, which sends nothing and closes when it has the boot ID.
func wantsSetTime(c net.Conn) bool {
	_ = c.SetReadDeadline(time.Now().Add(100 * time.Millisecond))
	request := make([]byte, len(dm2qSetTimeRequest))
	_, err := io.ReadFull(c, request)
	return err == nil && string(request) == dm2qSetTimeRequest
}

func answerSetTime(ctx context.Context, c net.Conn, client *dm2qMuxClient) {
	if client.frozenClock {
		_, _ = fmt.Fprintf(c, "error=the clock is frozen by %s\n", dm2qClockEnv)
		return
	}
	ctx, cancel := context.WithTimeout(ctx, exchangeTime)
	defer cancel()
	offset, reply, err := client.syncClock(ctx)
	_ = c.SetWriteDeadline(time.Now().Add(time.Second))
	if err != nil {
		_, _ = fmt.Fprintf(c, "error=%v\n", err)
		return
	}
	applied := 0
	if reply.applied {
		applied = 1
	}
	_, _ = fmt.Fprintf(c, "offset_ms=%d applied=%d guest_epoch_ns=%d\n", offset.Milliseconds(), applied, reply.epochNs)
}

// setTimeCommand is `hostlinkd-dm2q set-time`: it asks the running daemon over its probe socket.
func setTimeCommand(args []string, output io.Writer) error {
	flags := flag.NewFlagSet("set-time", flag.ContinueOnError)
	probe := flags.String("probe-socket", "", "the running daemon's --probe-listen socket")
	timeout := flags.Duration("timeout", 5*time.Second, "how long to wait for the guest")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *probe == "" || flags.NArg() != 0 {
		return errors.New("usage: hostlinkd-dm2q set-time --probe-socket PATH [--timeout 5s]")
	}
	c, err := net.DialTimeout("unix", *probe, *timeout)
	if err != nil {
		return err
	}
	defer c.Close()
	if err := c.SetDeadline(time.Now().Add(*timeout)); err != nil {
		return err
	}
	if _, err := io.WriteString(c, dm2qSetTimeRequest); err != nil {
		return err
	}
	answer, err := io.ReadAll(io.LimitReader(c, 1024))
	lines := strings.Split(strings.TrimSpace(string(answer)), "\n")
	switch {
	case len(lines) == 2 && strings.HasPrefix(lines[1], "offset_ms="):
		_, err = fmt.Fprintln(output, lines[1])
		return err
	case len(lines) == 2:
		return errors.New(strings.TrimPrefix(lines[1], "error="))
	case err != nil:
		return err
	case lines[0] == "":
		return errors.New("the guest is not ready")
	default:
		return errors.New("the running hostlinkd does not support set-time")
	}
}

// newLeaseCommand is `hostlinkd-dm2q new-lease PATH`: it writes a random key for one guest. Both daemons need the same file.
func newLeaseCommand(args []string) error {
	if len(args) != 1 {
		return errors.New("usage: hostlinkd-dm2q new-lease PATH")
	}
	var raw [leaseSize]byte
	copy(raw[:], leaseMagic)
	// The serial link has no address. The record's address fields still need values in range.
	binary.BigEndian.PutUint32(raw[4:], 3)
	binary.BigEndian.PutUint32(raw[8:], 5555)
	binary.BigEndian.PutUint64(raw[12:], uint64(time.Now().UnixNano()))
	const host, guest = "host", "dm2q"
	raw[20], raw[21] = byte(len(host)), byte(len(guest))
	copy(raw[22:], host)
	copy(raw[22+identitySize:], guest)
	if _, err := rand.Read(raw[scopeSize:]); err != nil {
		return err
	}
	f, err := os.OpenFile(args[0], os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_, err = f.Write(raw[:])
	return errors.Join(err, f.Close())
}

func main() {
	if len(os.Args) > 1 && os.Args[1] == "new-lease" {
		if err := newLeaseCommand(os.Args[2:]); err != nil {
			fmt.Fprintln(os.Stderr, "new-lease:", err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "set-time" {
		if err := setTimeCommand(os.Args[2:], os.Stdout); err != nil {
			fmt.Fprintln(os.Stderr, "set-time:", err)
			os.Exit(1)
		}
		return
	}
	listen := flag.String("listen", dm2qDefaultHostAddr, "private loopback TCP (127.0.0.1:<port>, outside 5554..5585) or unix:<path>")
	pipeSocket := flag.String("pipe-socket", "", "dm2q-emu private 0700 AdbPipe port 1 AF_UNIX socket")
	leaseFile := flag.String("lease-file", "", "private 0600 HLDK lease file (182 bytes)")
	leaseFD := flag.Int("lease-fd", 0, "inherited pipe or socket descriptor with the HLDK lease")
	probeListen := flag.String("probe-listen", "", "optional private Unix socket returning authenticated guest boot ID")
	clock := flag.String("clock", cmp.Or(os.Getenv(dm2qClockEnv), "live"), "live: give the guest the host's time on each new link; frozen: leave its clock alone")
	trace := flag.Bool("trace", false, "log stream open and authentication outcomes")
	flag.Parse()
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)

	if flag.NArg() != 0 {
		log.Fatal("unexpected argument")
	}
	if *pipeSocket == "" {
		log.Fatal("--pipe-socket is required")
	}
	hasFile, hasFD := *leaseFile != "", *leaseFD != 0
	if hasFile == hasFD {
		log.Fatal("specify exactly one of --lease-file or --lease-fd")
	}
	network, target, isUnix, err := validateDm2qHostListen(*listen)
	if err != nil {
		log.Fatal(err)
	}

	var lease guestLease
	if hasFD {
		lease, err = readHostLeaseFD(*leaseFD)
	} else {
		lease, err = readHostLease(*leaseFile)
	}
	if err != nil {
		log.Fatal(err)
	}
	if *clock != "live" && *clock != "frozen" {
		log.Fatal("--clock must be live or frozen")
	}
	client := newDm2qMuxClient(*pipeSocket, lease, *trace)
	client.frozenClock = *clock == "frozen"
	clear(lease.key[:])
	defer client.Close()
	defer clear(client.lease.key[:])

	var listener net.Listener
	cleanup := func() {}
	if isUnix {
		ul, ulCleanup, err := listenPrivateUnix(target)
		if err != nil {
			log.Fatal(err)
		}
		listener, cleanup = ul, ulCleanup
	} else {
		l, err := net.Listen(network, target)
		if err != nil {
			log.Fatal(err)
		}
		listener = l
		cleanup = func() { _ = l.Close() }
	}
	defer cleanup()

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if *probeListen != "" {
		pl, closeProbe, err := listenPrivateUnix(*probeListen)
		if err != nil {
			log.Fatal(err)
		}
		defer closeProbe()
		done := make(chan struct{})
		go func() {
			defer close(done)
			serveDm2qProbe(ctx, pl, client)
		}()
		defer func() { stop(); <-done }()
	}

	// Last, so that every listener was bound while the directory was still private.
	go client.maintain(ctx)

	log.Printf("HOSTLINKD_DM2Q_HOST_LISTENING listen=%s pipe=%s probe=%q", *listen, *pipeSocket, *probeListen)
	serveDm2qADB(ctx, listener, client)
}
