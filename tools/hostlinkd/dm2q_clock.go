// SPDX-License-Identifier: Apache-2.0
// Wall-clock control operation shared by the dm2q host and guest daemons.
//
// A restored guest continues from the wall clock of its snapshot: Linux never saw a suspend, so it does not
// read the RTC again. The host sends its time as an authenticated service on every new link:
//
//	settime:<epoch_ns>:<generation>
//
// and the guest answers with one line, "SET_TIME applied=<0|1> epoch_ns=<n> generation=<n>" or "SET_TIME error=...".
package main

import (
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	dm2qSetTimePrefix = "settime:"
	// A clock this close is left alone: a step makes Android broadcast a time change.
	dm2qClockTolerance = 20 * time.Millisecond
	// 2020-01-01 and 2100-01-01. Anything else is a broken host clock.
	dm2qMinEpochNs = 1577836800 * int64(time.Second)
	dm2qMaxEpochNs = 4102444800 * int64(time.Second)
)

func formatDm2qSetTime(epochNs int64, generation uint64) string {
	return fmt.Sprintf("%s%d:%d", dm2qSetTimePrefix, epochNs, generation)
}

func parseDm2qSetTime(service string) (epochNs int64, generation uint64, ok bool) {
	body, found := strings.CutPrefix(service, dm2qSetTimePrefix)
	if !found {
		return 0, 0, false
	}
	epoch, gen, found := strings.Cut(body, ":")
	if !found {
		return 0, 0, false
	}
	epochNs, err := strconv.ParseInt(epoch, 10, 64)
	if err != nil || epochNs < dm2qMinEpochNs || epochNs > dm2qMaxEpochNs {
		return 0, 0, false
	}
	generation, err = strconv.ParseUint(gen, 10, 64)
	if err != nil || generation == 0 || formatDm2qSetTime(epochNs, generation) != service {
		return 0, 0, false
	}
	return epochNs, generation, true
}

type dm2qSetTimeReply struct {
	applied    bool
	epochNs    int64
	generation uint64
}

func (r dm2qSetTimeReply) String() string {
	applied := 0
	if r.applied {
		applied = 1
	}
	return fmt.Sprintf("SET_TIME applied=%d epoch_ns=%d generation=%d\n", applied, r.epochNs, r.generation)
}

func parseDm2qSetTimeReply(line string) (dm2qSetTimeReply, error) {
	var r dm2qSetTimeReply
	line = strings.TrimSpace(line)
	if reason, failed := strings.CutPrefix(line, "SET_TIME error="); failed {
		return r, fmt.Errorf("guest refused SET_TIME: %s", reason)
	}
	var applied int
	if n, err := fmt.Sscanf(line, "SET_TIME applied=%d epoch_ns=%d generation=%d", &applied, &r.epochNs, &r.generation); err != nil || n != 3 {
		return r, errors.New("invalid SET_TIME reply")
	}
	r.applied = applied == 1
	return r, nil
}

// dm2qAuthTimer notes when the guest's side of the HLD2 exchange read and wrote. The host stamps its time just
// before it sends its hello, and the guest's challenge and the host's request make one round trip.
type dm2qAuthTimer struct {
	io.ReadWriter
	lastRead                     time.Time
	hello, challenged, requested time.Time
}

func (t *dm2qAuthTimer) Read(p []byte) (int, error) {
	n, err := t.ReadWriter.Read(p)
	t.lastRead = time.Now()
	return n, err
}

func (t *dm2qAuthTimer) Write(p []byte) (int, error) {
	switch {
	case t.hello.IsZero():
		t.hello = t.lastRead
	case t.requested.IsZero():
		t.requested = t.lastRead // the receipt goes out after the request was read
	}
	n, err := t.ReadWriter.Write(p)
	if t.challenged.IsZero() {
		t.challenged = time.Now()
	}
	return n, err
}

// age is how old the host's stamp is at `now`: half a round trip to get here, and the time since.
func (t *dm2qAuthTimer) age(now time.Time) time.Duration {
	if t.hello.IsZero() || t.requested.IsZero() {
		return 0
	}
	return max(0, t.requested.Sub(t.challenged))/2 + now.Sub(t.hello)
}

// dm2qGuestClock applies each generation once. A rewind also rewinds `generation`, so the next one is new again.
type dm2qGuestClock struct {
	mu         sync.Mutex
	generation uint64
	now        func() int64
	set        func(epochNs int64) error
}

// apply sets the clock to the host's stamp plus its age, which it reads at the last moment.
func (c *dm2qGuestClock) apply(epochNs int64, generation uint64, age func() time.Duration) (dm2qSetTimeReply, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	reply := dm2qSetTimeReply{generation: generation}
	if generation != c.generation {
		target := epochNs + int64(age())
		if off := target - c.now(); off > int64(dm2qClockTolerance) || off < -int64(dm2qClockTolerance) {
			if err := c.set(epochNs + int64(age())); err != nil {
				return reply, err
			}
			reply.applied = true
		}
		c.generation = generation
	}
	reply.epochNs = c.now()
	return reply, nil
}
