// SPDX-License-Identifier: Apache-2.0
// Multiplexed length-prefixed, CRC32-protected, flow-controlled framing over a
// single raw serial byte stream (/dev/ttyHS2 <-> dm2q-emu AdbPipe port 1).
package main

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"sync"
	"sync/atomic"
	"time"
)

const (
	dm2qMuxMagic0 = 'V'
	dm2qMuxMagic1 = 'M'
	dm2qMuxVer    = 1

	dm2qFrameOpen    byte = 1
	dm2qFrameData    byte = 2
	dm2qFrameEOF     byte = 3
	dm2qFrameClose   byte = 4
	dm2qFrameWindow  byte = 5
	dm2qFramePing    byte = 6
	dm2qFramePong    byte = 7
	dm2qFrameHello   byte = 8
	dm2qFrameLinkAck byte = 9

	dm2qMuxHeaderSize  = 12
	dm2qMuxTrailerSize = 4
	dm2qMuxMaxPayload  = 4096
	dm2qMuxChunkSize   = 2048

	// Per-stream end-to-end flow-control window (bytes).
	dm2qMuxStreamWindow = 8192
	// Link-level unacked byte cap strictly below AdbPipe::RING_BYTES (16384) so
	// the guest UART ring cannot overflow even across multiple active streams.
	dm2qMuxLinkWindow = 12288

	dm2qMuxMaxStreams = 64
	dm2qMuxHelloSize  = 24
	dm2qMuxClosedRing = 128

	dm2qMuxHelloRetryInterval = 300 * time.Millisecond
	// A guest that never answers is still booting. Ask less often, so its port does not fill up with HELLOs.
	dm2qMuxHelloSlowAfter    = 100
	dm2qMuxHelloSlowInterval = time.Second
	// Unanswered HELLOs before the host sends padding, see handshakeLoop.
	dm2qMuxPadAfter = 6
)

// dm2qHelloDelay is the wait after the HELLO with this number, counted from 0.
func dm2qHelloDelay(attempt int) time.Duration {
	switch {
	case attempt < 4:
		return 10 * time.Millisecond << attempt
	case attempt < dm2qMuxHelloSlowAfter:
		return dm2qMuxHelloRetryInterval
	default:
		return dm2qMuxHelloSlowInterval
	}
}

var (
	errDm2qMuxClosed    = errors.New("dm2q mux closed")
	errDm2qMuxTimeout   = dm2qTimeoutError{}
	errDm2qMuxTooMany   = errors.New("dm2q mux stream limit reached")
	errDm2qMuxBadFrame  = errors.New("dm2q mux invalid frame")
	errDm2qMuxNoSession = errors.New("dm2q mux handshake incomplete")
)

type dm2qTimeoutError struct{}

func (dm2qTimeoutError) Error() string   { return "i/o timeout" }
func (dm2qTimeoutError) Timeout() bool   { return true }
func (dm2qTimeoutError) Temporary() bool { return true }
func (dm2qTimeoutError) Unwrap() error   { return errors.New("deadline exceeded") }

type dm2qMuxStats struct {
	crcErrors       atomic.Uint64
	resyncBytes     atomic.Uint64
	framesSent      atomic.Uint64
	framesReceived  atomic.Uint64
	bytesSent       atomic.Uint64
	bytesReceived   atomic.Uint64
	unknownStreamRx atomic.Uint64
}

type dm2qMuxConfig struct {
	isHost       bool
	maxPayload   uint32
	chunkSize    uint32
	streamWindow uint32
	linkWindow   uint32
	maxStreams   int
}

func defaultDm2qMuxConfig(isHost bool) dm2qMuxConfig {
	return dm2qMuxConfig{
		isHost:       isHost,
		maxPayload:   dm2qMuxMaxPayload,
		chunkSize:    dm2qMuxChunkSize,
		streamWindow: dm2qMuxStreamWindow,
		linkWindow:   dm2qMuxLinkWindow,
		maxStreams:   dm2qMuxMaxStreams,
	}
}

type dm2qCtrlFrame struct {
	frameType byte
	streamID  uint32
	payload   []byte
}

type dm2qMux struct {
	rw  io.ReadWriteCloser
	cfg dm2qMuxConfig

	sessionID uint64
	stats     dm2qMuxStats

	writeMu sync.Mutex // leaf lock serializing wire writes

	mu             sync.Mutex // leaf lock guarding stream maps & handshake state
	streams        map[uint32]*dm2qMuxStream
	recentlyClosed map[uint32]struct{}
	closedOrder    []uint32
	nextID         uint32
	peerReady      bool
	peerSessionID  uint64
	hasPeerSession bool
	peerChunkSize  uint32
	peerStreamWin  uint32
	peerLinkWin    uint32
	pings          map[uint64]chan struct{}
	closed         bool
	closeErr       error
	handshaking    bool

	// Consumed bytes to collect before a WINDOW or LINK_ACK frame. A quarter of the peer's window, so the peer
	// always has the rest to send with, and a short exchange needs no such frame at all.
	streamAckAt atomic.Uint32
	linkAckAt   atomic.Uint32

	creditMu   sync.Mutex // leaf lock guarding linkCredit & stream sendCredit
	creditCond *sync.Cond
	linkCredit int64

	pendingLinkAck atomic.Uint64 // coalesced link-level credits sent asynchronously by ctrlLoop
	ackWakeCh      chan struct{}
	helloAckCh     chan struct{}
	ctrlCh         chan dm2qCtrlFrame

	readyCh  chan struct{}
	readyOnc sync.Once
	acceptCh chan *dm2qMuxStream
	doneCh   chan struct{}
	closeOnc sync.Once
	wg       sync.WaitGroup
}

func newDm2qMux(rw io.ReadWriteCloser, isHost bool) *dm2qMux {
	return newDm2qMuxWithConfig(rw, defaultDm2qMuxConfig(isHost))
}

func newDm2qMuxWithConfig(rw io.ReadWriteCloser, cfg dm2qMuxConfig) *dm2qMux {
	if cfg.maxPayload == 0 || cfg.maxPayload > dm2qMuxMaxPayload {
		cfg.maxPayload = dm2qMuxMaxPayload
	}
	if cfg.chunkSize == 0 || cfg.chunkSize > cfg.maxPayload {
		cfg.chunkSize = dm2qMuxChunkSize
		if cfg.chunkSize > cfg.maxPayload {
			cfg.chunkSize = cfg.maxPayload
		}
	}
	if cfg.streamWindow == 0 {
		cfg.streamWindow = dm2qMuxStreamWindow
	}
	if cfg.linkWindow == 0 {
		cfg.linkWindow = dm2qMuxLinkWindow
	}
	if cfg.maxStreams <= 0 {
		cfg.maxStreams = dm2qMuxMaxStreams
	}
	var sidBytes [8]byte
	if _, err := rand.Read(sidBytes[:]); err != nil {
		binary.BigEndian.PutUint64(sidBytes[:], uint64(time.Now().UnixNano()))
	}
	sid := binary.BigEndian.Uint64(sidBytes[:])
	if sid == 0 {
		sid = 1
	}

	var firstID uint32 = 1
	if !cfg.isHost {
		firstID = 2
	}
	m := &dm2qMux{
		rw:             rw,
		cfg:            cfg,
		sessionID:      sid,
		streams:        make(map[uint32]*dm2qMuxStream),
		recentlyClosed: make(map[uint32]struct{}),
		closedOrder:    make([]uint32, 0, dm2qMuxClosedRing),
		nextID:         firstID,
		peerChunkSize:  cfg.chunkSize,
		peerStreamWin:  cfg.streamWindow,
		peerLinkWin:    cfg.linkWindow,
		pings:          make(map[uint64]chan struct{}),
		linkCredit:     int64(cfg.linkWindow),
		readyCh:        make(chan struct{}),
		acceptCh:       make(chan *dm2qMuxStream, cfg.maxStreams),
		doneCh:         make(chan struct{}),
		ackWakeCh:      make(chan struct{}, 1),
		helloAckCh:     make(chan struct{}, 1),
		ctrlCh:         make(chan dm2qCtrlFrame, 128),
	}
	m.creditCond = sync.NewCond(&m.creditMu)
	m.setAckThresholds(cfg.streamWindow, cfg.linkWindow)
	m.wg.Add(2)
	go m.ctrlLoop()
	go m.readLoop()
	if cfg.isHost {
		m.startHandshake()
	} else {
		// The guest may run long before a host connects. One HELLO tells a connected host about the new session.
		m.enqueueCtrl(dm2qCtrlFrame{frameType: dm2qFrameHello, payload: m.helloPayload(0)})
	}
	return m
}

func (m *dm2qMux) setAckThresholds(streamWindow, linkWindow uint32) {
	m.streamAckAt.Store(max(1, streamWindow/4))
	m.linkAckAt.Store(max(1, linkWindow/4))
}

func (m *dm2qMux) startHandshake() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.handshaking {
		return
	}
	m.handshaking = true
	m.wg.Add(1)
	go m.handshakeLoop()
}

// handshakeLoop sends HELLO at once and repeats it until the peer answers.
func (m *dm2qMux) handshakeLoop() {
	defer m.wg.Done()
	timer := time.NewTimer(time.Hour)
	defer timer.Stop()
	for attempt := 0; ; attempt++ {
		if m.IsReady() {
			return
		}
		if m.cfg.isHost && attempt == dm2qMuxPadAfter {
			// A snapshot can hold a guest that has read only the first part of a frame. It waits for the rest, and
			// takes our HELLOs for it, 40 bytes at a time. Fill up the largest frame, so it finds the bad checksum now.
			if err := m.writeWire(make([]byte, dm2qMuxHeaderSize+dm2qMuxMaxPayload+dm2qMuxTrailerSize)); err != nil {
				m.closeWithError(err)
				return
			}
		}
		if err := m.sendHello(0); err != nil {
			m.closeWithError(err)
			return
		}
		timer.Reset(dm2qHelloDelay(attempt))
		select {
		case <-m.readyCh:
			return
		case <-m.doneCh:
			return
		case <-timer.C:
		}
	}
}

// peerSession is the session ID of the peer's last HELLO, or 0 before the first one.
func (m *dm2qMux) peerSession() uint64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.peerSessionID
}

func (m *dm2qMux) helloPayload(flags uint32) []byte {
	var body [dm2qMuxHelloSize]byte
	binary.BigEndian.PutUint32(body[0:4], flags)
	binary.BigEndian.PutUint32(body[4:8], m.cfg.maxPayload)
	binary.BigEndian.PutUint32(body[8:12], m.cfg.streamWindow)
	binary.BigEndian.PutUint32(body[12:16], m.cfg.linkWindow)
	binary.BigEndian.PutUint64(body[16:24], m.sessionID)
	return body[:]
}

func (m *dm2qMux) enqueueCtrl(f dm2qCtrlFrame) {
	select {
	case m.ctrlCh <- f:
	case <-m.doneCh:
	default:
	}
}

func (m *dm2qMux) enqueueHelloAck() {
	select {
	case m.helloAckCh <- struct{}{}:
	default:
	}
}

func (m *dm2qMux) ctrlLoop() {
	defer m.wg.Done()
	for {
		// Prioritize link-credit acks so the peer's sender never stalls.
		if m.pendingLinkAck.Load() >= uint64(m.linkAckAt.Load()) {
			for delta := m.pendingLinkAck.Swap(0); delta > 0; {
				chunk := delta
				if chunk > 0xffffffff {
					chunk = 0xffffffff
				}
				delta -= chunk
				var ack [4]byte
				binary.BigEndian.PutUint32(ack[:], uint32(chunk))
				if err := m.sendFrame(dm2qFrameLinkAck, 0, ack[:]); err != nil {
					m.closeWithError(err)
					return
				}
			}
		}
		select {
		case <-m.doneCh:
			return
		case <-m.ackWakeCh:
		case <-m.helloAckCh:
			if err := m.sendHello(1); err != nil {
				m.closeWithError(err)
				return
			}
		case f := <-m.ctrlCh:
			if err := m.sendFrame(f.frameType, f.streamID, f.payload); err != nil {
				m.closeWithError(err)
				return
			}
		}
	}
}

func (m *dm2qMux) encodeFrame(frameType byte, streamID uint32, payload []byte) []byte {
	total := dm2qMuxHeaderSize + len(payload) + dm2qMuxTrailerSize
	buf := make([]byte, total)
	buf[0] = dm2qMuxMagic0
	buf[1] = dm2qMuxMagic1
	buf[2] = dm2qMuxVer
	buf[3] = frameType
	binary.BigEndian.PutUint32(buf[4:8], streamID)
	binary.BigEndian.PutUint32(buf[8:12], uint32(len(payload)))
	if len(payload) > 0 {
		copy(buf[dm2qMuxHeaderSize:], payload)
	}
	crc := crc32.ChecksumIEEE(buf[:dm2qMuxHeaderSize+len(payload)])
	binary.BigEndian.PutUint32(buf[dm2qMuxHeaderSize+len(payload):], crc)
	return buf
}

func (m *dm2qMux) sendFrame(frameType byte, streamID uint32, payload []byte) error {
	if len(payload) > int(m.cfg.maxPayload) {
		return errDm2qMuxBadFrame
	}
	if err := m.writeWire(m.encodeFrame(frameType, streamID, payload)); err != nil {
		return err
	}
	m.stats.framesSent.Add(1)
	if frameType == dm2qFrameData {
		m.stats.bytesSent.Add(uint64(len(payload)))
	}
	return nil
}

func (m *dm2qMux) writeWire(frame []byte) error {
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	if m.isClosed() {
		return errDm2qMuxClosed
	}
	offset := 0
	for offset < len(frame) {
		n, err := m.rw.Write(frame[offset:])
		if n > 0 {
			offset += n
		}
		if err != nil {
			return err
		}
		if n == 0 {
			return io.ErrShortWrite
		}
	}
	return nil
}

func (m *dm2qMux) sendHello(flags uint32) error {
	return m.sendFrame(dm2qFrameHello, 0, m.helloPayload(flags))
}

func (m *dm2qMux) isClosed() bool {
	select {
	case <-m.doneCh:
		return true
	default:
		return false
	}
}

func (m *dm2qMux) Done() <-chan struct{} {
	return m.doneCh
}

func (m *dm2qMux) WaitReady(ctx context.Context) error {
	select {
	case <-m.readyCh:
		return nil
	case <-m.doneCh:
		return errDm2qMuxClosed
	case <-ctx.Done():
		return ctx.Err()
	default:
	}
	m.startHandshake()
	select {
	case <-m.readyCh:
		return nil
	case <-m.doneCh:
		return errDm2qMuxClosed
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (m *dm2qMux) IsReady() bool {
	select {
	case <-m.readyCh:
		return true
	default:
		return false
	}
}

func (m *dm2qMux) Ping(ctx context.Context) error {
	var tokenBytes [8]byte
	if _, err := rand.Read(tokenBytes[:]); err != nil {
		return err
	}
	token := binary.BigEndian.Uint64(tokenBytes[:])
	ch := make(chan struct{})
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return errDm2qMuxClosed
	}
	m.pings[token] = ch
	m.mu.Unlock()
	defer func() {
		m.mu.Lock()
		delete(m.pings, token)
		m.mu.Unlock()
	}()
	if err := m.sendFrame(dm2qFramePing, 0, tokenBytes[:]); err != nil {
		return err
	}
	select {
	case <-ch:
		return nil
	case <-m.doneCh:
		return errDm2qMuxClosed
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (m *dm2qMux) OpenStream(ctx context.Context) (*dm2qMuxStream, error) {
	if !m.IsReady() {
		if err := m.WaitReady(ctx); err != nil {
			return nil, err
		}
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil, errDm2qMuxClosed
	}
	if len(m.streams) >= m.cfg.maxStreams {
		m.mu.Unlock()
		return nil, errDm2qMuxTooMany
	}
	id := m.nextID
	m.nextID += 2
	if id == 0 {
		id = m.nextID
		m.nextID += 2
	}
	sendWin := int64(m.peerStreamWin)
	s := newDm2qMuxStream(m, id, sendWin)
	m.streams[id] = s
	m.mu.Unlock()

	if err := m.sendFrame(dm2qFrameOpen, id, nil); err != nil {
		m.forgetStream(id, s)
		s.abortLocal()
		return nil, err
	}
	return s, nil
}

func (m *dm2qMux) Accept(ctx context.Context) (*dm2qMuxStream, error) {
	select {
	case s := <-m.acceptCh:
		if s == nil {
			return nil, errDm2qMuxClosed
		}
		return s, nil
	case <-m.doneCh:
		return nil, errDm2qMuxClosed
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (m *dm2qMux) Close() error {
	m.closeWithError(errDm2qMuxClosed)
	m.wg.Wait()
	return nil
}

func (m *dm2qMux) closeWithError(err error) {
	m.closeOnc.Do(func() {
		m.mu.Lock()
		m.closed = true
		m.closeErr = err
		toClose := make([]*dm2qMuxStream, 0, len(m.streams))
		for _, s := range m.streams {
			toClose = append(toClose, s)
		}
		m.streams = make(map[uint32]*dm2qMuxStream)
		for tok, ch := range m.pings {
			close(ch)
			delete(m.pings, tok)
		}
		m.mu.Unlock()

		close(m.doneCh)
		m.creditMu.Lock()
		m.creditCond.Broadcast()
		m.creditMu.Unlock()

		for _, s := range toClose {
			s.abortLocal()
		}
		_ = m.rw.Close()
	})
}

func (m *dm2qMux) forgetStream(id uint32, expected *dm2qMuxStream) {
	m.mu.Lock()
	if cur, ok := m.streams[id]; ok && cur == expected {
		delete(m.streams, id)
		if _, exists := m.recentlyClosed[id]; !exists {
			if len(m.closedOrder) >= dm2qMuxClosedRing {
				evict := m.closedOrder[0]
				m.closedOrder = m.closedOrder[1:]
				delete(m.recentlyClosed, evict)
			}
			m.recentlyClosed[id] = struct{}{}
			m.closedOrder = append(m.closedOrder, id)
		}
	}
	m.mu.Unlock()
}

func (m *dm2qMux) getStream(id uint32) (*dm2qMuxStream, bool) {
	m.mu.Lock()
	s, ok := m.streams[id]
	m.mu.Unlock()
	return s, ok
}

func (m *dm2qMux) effectiveChunkSize() int {
	m.mu.Lock()
	c := int(m.peerChunkSize)
	m.mu.Unlock()
	if c <= 0 || c > int(m.cfg.chunkSize) {
		c = int(m.cfg.chunkSize)
	}
	return c
}

// validDm2qFrame checks what a header can say. A false header found while resynchronizing otherwise
// makes the reader wait for up to 4 KiB that nobody sends.
func validDm2qFrame(t byte, length uint32) bool {
	switch t {
	case dm2qFrameData:
		return length <= dm2qMuxMaxPayload
	case dm2qFrameOpen, dm2qFrameEOF:
		return length == 0
	case dm2qFrameClose:
		return length <= 1
	case dm2qFrameWindow, dm2qFrameLinkAck:
		return length == 4
	case dm2qFramePing, dm2qFramePong:
		return length == 8
	case dm2qFrameHello:
		return length == dm2qMuxHelloSize
	}
	return false
}

func (m *dm2qMux) readLoop() {
	defer m.wg.Done()
	// Buffer size must comfortably hold a maximal frame (12 + 4096 + 4 = 4112 bytes).
	br := bufio.NewReaderSize(m.rw, 16384)
	for {
		b0, err := br.Peek(1)
		if err != nil {
			m.closeWithError(err)
			return
		}
		if b0[0] != dm2qMuxMagic0 {
			_, _ = br.Discard(1)
			m.stats.resyncBytes.Add(1)
			continue
		}
		hdr, err := br.Peek(dm2qMuxHeaderSize)
		if err != nil {
			m.closeWithError(err)
			return
		}
		length := binary.BigEndian.Uint32(hdr[8:12])
		if hdr[1] != dm2qMuxMagic1 || hdr[2] != dm2qMuxVer || !validDm2qFrame(hdr[3], length) {
			_, _ = br.Discard(1)
			m.stats.resyncBytes.Add(1)
			continue
		}
		frameSize := dm2qMuxHeaderSize + int(length) + dm2qMuxTrailerSize
		frame, err := br.Peek(frameSize)
		if err != nil {
			m.closeWithError(err)
			return
		}
		wantCRC := binary.BigEndian.Uint32(frame[frameSize-dm2qMuxTrailerSize:])
		gotCRC := crc32.ChecksumIEEE(frame[:frameSize-dm2qMuxTrailerSize])
		if gotCRC != wantCRC {
			_, _ = br.Discard(1)
			m.stats.crcErrors.Add(1)
			m.stats.resyncBytes.Add(1)
			continue
		}

		frameType := frame[3]
		streamID := binary.BigEndian.Uint32(frame[4:8])
		var payload []byte
		if length > 0 {
			payload = make([]byte, length)
			copy(payload, frame[dm2qMuxHeaderSize:dm2qMuxHeaderSize+int(length)])
		}
		if _, err := br.Discard(frameSize); err != nil {
			m.closeWithError(err)
			return
		}

		m.stats.framesReceived.Add(1)
		m.handleFrame(frameType, streamID, payload, br.Buffered() == 0)
	}
}

func (m *dm2qMux) handleFrame(frameType byte, streamID uint32, payload []byte, bufferDrained bool) {
	switch frameType {
	case dm2qFrameHello:
		if len(payload) != dm2qMuxHelloSize {
			return
		}
		flags := binary.BigEndian.Uint32(payload[0:4])
		maxPay := binary.BigEndian.Uint32(payload[4:8])
		streamWin := binary.BigEndian.Uint32(payload[8:12])
		linkWin := binary.BigEndian.Uint32(payload[12:16])
		peerSID := binary.BigEndian.Uint64(payload[16:24])
		if maxPay == 0 || streamWin == 0 || linkWin == 0 || peerSID == 0 {
			return
		}

		var resetStreams []*dm2qMuxStream
		sessionChanged := false
		m.mu.Lock()
		if m.hasPeerSession && m.peerSessionID != peerSID {
			sessionChanged = true
			resetStreams = make([]*dm2qMuxStream, 0, len(m.streams))
			for _, s := range m.streams {
				resetStreams = append(resetStreams, s)
			}
			m.streams = make(map[uint32]*dm2qMuxStream)
			m.recentlyClosed = make(map[uint32]struct{})
			m.closedOrder = m.closedOrder[:0]
		}
		m.hasPeerSession = true
		m.peerSessionID = peerSID
		chunk := m.cfg.chunkSize
		if maxPay < chunk {
			chunk = maxPay
		}
		if streamWin > m.cfg.streamWindow {
			streamWin = m.cfg.streamWindow
		}
		if linkWin > m.cfg.linkWindow {
			linkWin = m.cfg.linkWindow
		}
		m.peerChunkSize = chunk
		m.peerStreamWin = streamWin
		m.peerLinkWin = linkWin
		m.peerReady = true
		m.setAckThresholds(streamWin, linkWin)
		m.mu.Unlock()

		if sessionChanged {
			m.pendingLinkAck.Store(0)
			m.creditMu.Lock()
			m.linkCredit = int64(linkWin)
			m.creditCond.Broadcast()
			m.creditMu.Unlock()
			for _, s := range resetStreams {
				s.abortLocal()
			}
		} else {
			m.creditMu.Lock()
			if m.linkCredit > int64(linkWin) {
				m.linkCredit = int64(linkWin)
			}
			m.creditCond.Broadcast()
			m.creditMu.Unlock()
		}

		m.readyOnc.Do(func() { close(m.readyCh) })
		if flags&1 == 0 {
			m.enqueueHelloAck()
		}

	case dm2qFramePing:
		if len(payload) == 8 {
			cp := make([]byte, 8)
			copy(cp, payload)
			m.enqueueCtrl(dm2qCtrlFrame{frameType: dm2qFramePong, payload: cp})
		}

	case dm2qFramePong:
		if len(payload) != 8 {
			return
		}
		tok := binary.BigEndian.Uint64(payload)
		m.mu.Lock()
		ch, ok := m.pings[tok]
		if ok {
			delete(m.pings, tok)
			close(ch)
		}
		m.mu.Unlock()

	case dm2qFrameLinkAck:
		if len(payload) != 4 {
			return
		}
		delta := int64(binary.BigEndian.Uint32(payload))
		if delta == 0 {
			return
		}
		maxWin := int64(m.cfg.linkWindow)
		m.creditMu.Lock()
		m.linkCredit += delta
		if m.linkCredit > maxWin {
			m.linkCredit = maxWin
		}
		m.creditCond.Broadcast()
		m.creditMu.Unlock()

	case dm2qFrameOpen:
		if streamID == 0 {
			return
		}
		m.mu.Lock()
		if m.closed {
			m.mu.Unlock()
			return
		}
		if _, exists := m.streams[streamID]; exists || len(m.streams) >= m.cfg.maxStreams {
			m.mu.Unlock()
			m.enqueueCtrl(dm2qCtrlFrame{frameType: dm2qFrameClose, streamID: streamID, payload: []byte{1}})
			return
		}
		s := newDm2qMuxStream(m, streamID, int64(m.peerStreamWin))
		m.streams[streamID] = s
		m.mu.Unlock()

		select {
		case m.acceptCh <- s:
		default:
			m.forgetStream(streamID, s)
			s.abortLocal()
			m.enqueueCtrl(dm2qCtrlFrame{frameType: dm2qFrameClose, streamID: streamID, payload: []byte{2}})
		}

	case dm2qFrameData:
		if len(payload) > 0 {
			m.stats.bytesReceived.Add(uint64(len(payload)))
			if m.pendingLinkAck.Add(uint64(len(payload))) >= uint64(m.linkAckAt.Load()) {
				select {
				case m.ackWakeCh <- struct{}{}:
				default:
				}
			}
		}
		if streamID == 0 {
			return
		}
		s, ok := m.getStream(streamID)
		if !ok {
			m.stats.unknownStreamRx.Add(1)
			return
		}
		if !s.pushRx(payload) {
			// Peer violated stream window: tear down this stream only.
			m.forgetStream(streamID, s)
			s.abortLocal()
			m.enqueueCtrl(dm2qCtrlFrame{frameType: dm2qFrameClose, streamID: streamID, payload: []byte{3}})
		}

	case dm2qFrameEOF:
		if streamID == 0 {
			return
		}
		if s, ok := m.getStream(streamID); ok {
			s.markRemoteEOF()
		}

	case dm2qFrameClose:
		if streamID == 0 {
			return
		}
		if s, ok := m.getStream(streamID); ok {
			m.forgetStream(streamID, s)
			s.markRemoteClose()
		}

	case dm2qFrameWindow:
		if streamID == 0 || len(payload) != 4 {
			return
		}
		delta := int64(binary.BigEndian.Uint32(payload))
		if delta == 0 {
			return
		}
		if s, ok := m.getStream(streamID); ok {
			m.creditMu.Lock()
			s.sendCredit += delta
			m.creditCond.Broadcast()
			m.creditMu.Unlock()
		}
	}
}

type dm2qMuxStream struct {
	mux *dm2qMux
	id  uint32

	// Guarded by mux.creditMu (never nested with s.mu or mux.writeMu).
	sendCredit int64

	mu            sync.Mutex // leaf lock
	rxCond        *sync.Cond
	rxBuf         []byte
	pendingWin    uint32
	remoteEOF     bool
	remoteClosed  bool
	writeClosed   bool
	closed        bool
	readDeadline  time.Time
	writeDeadline time.Time
	readTimer     *time.Timer
	writeTimer    *time.Timer
}

func newDm2qMuxStream(m *dm2qMux, id uint32, sendWin int64) *dm2qMuxStream {
	s := &dm2qMuxStream{
		mux:        m,
		id:         id,
		sendCredit: sendWin,
	}
	s.rxCond = sync.NewCond(&s.mu)
	return s
}

func (s *dm2qMuxStream) pushRx(data []byte) bool {
	if len(data) == 0 {
		return true
	}
	maxWin := int(s.mux.cfg.streamWindow)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.remoteEOF {
		return true
	}
	if len(s.rxBuf)+len(data) > maxWin {
		return false
	}
	s.rxBuf = append(s.rxBuf, data...)
	s.rxCond.Broadcast()
	return true
}

func (s *dm2qMuxStream) markRemoteEOF() {
	s.mu.Lock()
	s.remoteEOF = true
	s.rxCond.Broadcast()
	s.mu.Unlock()
}

func (s *dm2qMuxStream) markRemoteClose() {
	s.mu.Lock()
	s.remoteEOF = true
	s.remoteClosed = true
	s.closed = true
	s.rxCond.Broadcast()
	s.stopTimersLocked()
	s.mu.Unlock()

	s.mux.creditMu.Lock()
	s.mux.creditCond.Broadcast()
	s.mux.creditMu.Unlock()
}

func (s *dm2qMuxStream) abortLocal() {
	s.mu.Lock()
	s.closed = true
	s.rxCond.Broadcast()
	s.stopTimersLocked()
	s.mu.Unlock()

	s.mux.creditMu.Lock()
	s.mux.creditCond.Broadcast()
	s.mux.creditMu.Unlock()
}

func (s *dm2qMuxStream) stopTimersLocked() {
	if s.readTimer != nil {
		s.readTimer.Stop()
		s.readTimer = nil
	}
	if s.writeTimer != nil {
		s.writeTimer.Stop()
		s.writeTimer = nil
	}
}

func (s *dm2qMuxStream) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	var sendWinDelta uint32
	s.mu.Lock()
	for len(s.rxBuf) == 0 && !s.remoteEOF && !s.closed {
		if !s.readDeadline.IsZero() && !time.Now().Before(s.readDeadline) {
			s.mu.Unlock()
			return 0, errDm2qMuxTimeout
		}
		s.rxCond.Wait()
	}
	if len(s.rxBuf) == 0 {
		s.mu.Unlock()
		return 0, io.EOF
	}
	n := copy(p, s.rxBuf)
	if n == len(s.rxBuf) {
		s.rxBuf = s.rxBuf[:0]
	} else {
		remaining := len(s.rxBuf) - n
		copy(s.rxBuf, s.rxBuf[n:])
		s.rxBuf = s.rxBuf[:remaining]
	}
	s.pendingWin += uint32(n)
	if s.pendingWin >= s.mux.streamAckAt.Load() && !s.remoteEOF && !s.closed {
		sendWinDelta = s.pendingWin
		s.pendingWin = 0
	}
	s.mu.Unlock()

	if sendWinDelta > 0 {
		var body [4]byte
		binary.BigEndian.PutUint32(body[:], sendWinDelta)
		_ = s.mux.sendFrame(dm2qFrameWindow, s.id, body[:])
	}
	return n, nil
}

func (s *dm2qMuxStream) isWriteClosed() bool {
	s.mu.Lock()
	wc := s.writeClosed || s.closed
	s.mu.Unlock()
	return wc
}

func (s *dm2qMuxStream) isWriteTimedOut() bool {
	s.mu.Lock()
	dl := s.writeDeadline
	s.mu.Unlock()
	return !dl.IsZero() && !time.Now().Before(dl)
}

func (s *dm2qMuxStream) Write(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	written := 0
	chunkCap := s.mux.effectiveChunkSize()
	for written < len(p) {
		if s.isWriteClosed() || s.mux.isClosed() {
			return written, io.ErrClosedPipe
		}
		if s.isWriteTimedOut() {
			return written, errDm2qMuxTimeout
		}

		s.mux.creditMu.Lock()
		for s.sendCredit <= 0 || s.mux.linkCredit <= 0 {
			if s.isWriteClosed() || s.mux.isClosed() {
				s.mux.creditMu.Unlock()
				return written, io.ErrClosedPipe
			}
			if s.isWriteTimedOut() {
				s.mux.creditMu.Unlock()
				return written, errDm2qMuxTimeout
			}
			s.mux.creditCond.Wait()
		}
		if s.isWriteClosed() || s.mux.isClosed() {
			s.mux.creditMu.Unlock()
			return written, io.ErrClosedPipe
		}
		n := len(p) - written
		if n > chunkCap {
			n = chunkCap
		}
		if int64(n) > s.sendCredit {
			n = int(s.sendCredit)
		}
		if int64(n) > s.mux.linkCredit {
			n = int(s.mux.linkCredit)
		}
		s.sendCredit -= int64(n)
		s.mux.linkCredit -= int64(n)
		s.mux.creditMu.Unlock()

		if err := s.mux.sendFrame(dm2qFrameData, s.id, p[written:written+n]); err != nil {
			s.mux.creditMu.Lock()
			s.sendCredit += int64(n)
			s.mux.linkCredit += int64(n)
			s.mux.creditCond.Broadcast()
			s.mux.creditMu.Unlock()
			return written, err
		}
		written += n
	}
	return written, nil
}

func (s *dm2qMuxStream) CloseWrite() error {
	s.mu.Lock()
	if s.closed || s.writeClosed {
		s.mu.Unlock()
		return nil
	}
	s.writeClosed = true
	s.mu.Unlock()

	s.mux.creditMu.Lock()
	s.mux.creditCond.Broadcast()
	s.mux.creditMu.Unlock()

	return s.mux.sendFrame(dm2qFrameEOF, s.id, nil)
}

func (s *dm2qMuxStream) Close() error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil
	}
	sendClose := !s.remoteClosed
	s.closed = true
	s.writeClosed = true
	s.rxCond.Broadcast()
	s.stopTimersLocked()
	s.mu.Unlock()

	s.mux.forgetStream(s.id, s)
	s.mux.creditMu.Lock()
	s.mux.creditCond.Broadcast()
	s.mux.creditMu.Unlock()

	if sendClose {
		_ = s.mux.sendFrame(dm2qFrameClose, s.id, nil)
	}
	return nil
}

func (s *dm2qMuxStream) SetDeadline(t time.Time) error {
	if err := s.SetReadDeadline(t); err != nil {
		return err
	}
	return s.SetWriteDeadline(t)
}

func (s *dm2qMuxStream) SetReadDeadline(t time.Time) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.readDeadline = t
	if s.readTimer != nil {
		s.readTimer.Stop()
		s.readTimer = nil
	}
	if !t.IsZero() {
		d := time.Until(t)
		if d <= 0 {
			s.rxCond.Broadcast()
		} else {
			s.readTimer = time.AfterFunc(d, func() {
				s.mu.Lock()
				s.rxCond.Broadcast()
				s.mu.Unlock()
			})
		}
	}
	return nil
}

func (s *dm2qMuxStream) SetWriteDeadline(t time.Time) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.writeDeadline = t
	if s.writeTimer != nil {
		s.writeTimer.Stop()
		s.writeTimer = nil
	}
	if !t.IsZero() {
		d := time.Until(t)
		if d <= 0 {
			go func() {
				s.mux.creditMu.Lock()
				s.mux.creditCond.Broadcast()
				s.mux.creditMu.Unlock()
			}()
		} else {
			s.writeTimer = time.AfterFunc(d, func() {
				s.mux.creditMu.Lock()
				s.mux.creditCond.Broadcast()
				s.mux.creditMu.Unlock()
			})
		}
	}
	return nil
}

func dm2qMuxErrorString(err error) string {
	if err == nil {
		return ""
	}
	return fmt.Sprintf("dm2q mux: %v", err)
}
