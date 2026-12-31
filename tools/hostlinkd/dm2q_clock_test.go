// SPDX-License-Identifier: Apache-2.0
package main

import (
	"errors"
	"io"
	"testing"
	"time"
)

func TestDm2qSetTimeService(t *testing.T) {
	const epoch = int64(1798062787123456789)
	service := formatDm2qSetTime(epoch, 7)
	if gotEpoch, generation, ok := parseDm2qSetTime(service); !ok || gotEpoch != epoch || generation != 7 {
		t.Fatalf("%q: %d %d %t", service, gotEpoch, generation, ok)
	}
	for _, bad := range []string{"settime:", "settime:1:1", "settime:1798062787123456789", "settime:1798062787123456789:0",
		"settime:+1798062787123456789:1", "settime:1798062787123456789:1:2", "settime:9223372036854775807:1", "shell:id"} {
		if _, _, ok := parseDm2qSetTime(bad); ok {
			t.Errorf("accepted %q", bad)
		}
	}
	reply := dm2qSetTimeReply{applied: true, epochNs: epoch, generation: 7}
	if got, err := parseDm2qSetTimeReply(reply.String()); err != nil || got != reply {
		t.Fatalf("reply: %+v %v", got, err)
	}
	for _, bad := range []string{"", "SET_TIME error=operation not permitted\n", "SET_TIME applied=1\n"} {
		if _, err := parseDm2qSetTimeReply(bad); err == nil {
			t.Errorf("accepted reply %q", bad)
		}
	}
}

func TestDm2qGuestClockAppliesAGenerationOnce(t *testing.T) {
	now, sets := int64(1000*time.Second), 0
	clock := dm2qGuestClock{now: func() int64 { return now }, set: func(epoch int64) error { now = epoch; sets++; return nil }}
	age := func() time.Duration { return 30 * time.Millisecond }
	target := int64(5000 * time.Second)

	reply, err := clock.apply(target, 1, age)
	if err != nil || !reply.applied || reply.epochNs != target+int64(30*time.Millisecond) {
		t.Fatalf("first: %+v %v", reply, err)
	}
	if reply, _ = clock.apply(target+int64(time.Hour), 1, age); reply.applied || sets != 1 || reply.epochNs != now {
		t.Fatalf("a repeated generation moved the clock: %+v sets=%d", reply, sets)
	}
	// Close enough: no step, no broadcast.
	if reply, _ = clock.apply(now-int64(25*time.Millisecond), 2, age); reply.applied || sets != 1 {
		t.Fatalf("stepped for 5 ms: %+v", reply)
	}
	// A refused generation is not used up.
	set := clock.set
	clock.set = func(int64) error { return errors.New("operation not permitted") }
	if _, err = clock.apply(target*2, 3, age); err == nil {
		t.Fatal("expected the error of the setter")
	}
	clock.set = set
	if reply, err = clock.apply(target*2, 3, age); err != nil || !reply.applied {
		t.Fatalf("retry: %+v %v", reply, err)
	}
}

type slowPeer struct{ reads, writes int }

func (p *slowPeer) Read(b []byte) (int, error) {
	p.reads++
	if p.reads == 2 {
		time.Sleep(40 * time.Millisecond) // the challenge goes out, the request comes back
	}
	return len(b), nil
}
func (p *slowPeer) Write(b []byte) (int, error) { p.writes++; return len(b), nil }

func TestDm2qAuthTimerAddsHalfARoundTrip(t *testing.T) {
	timer := &dm2qAuthTimer{ReadWriter: &slowPeer{}}
	if timer.age(time.Now()) != 0 {
		t.Fatal("an unused timer has an age")
	}
	buf := make([]byte, 4)
	_, _ = io.ReadFull(timer, buf) // hello
	_, _ = timer.Write(buf)        // challenge
	_, _ = io.ReadFull(timer, buf) // request
	_, _ = timer.Write(buf)        // receipt
	// 40 ms since the hello, and 20 ms for its own way here.
	if age := timer.age(time.Now()); age < 58*time.Millisecond || age > 200*time.Millisecond {
		t.Fatalf("age %v", age)
	}
}
