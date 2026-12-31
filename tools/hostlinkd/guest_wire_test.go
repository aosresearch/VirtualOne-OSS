// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"io"
	"net"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

func sampleLease(t *testing.T) ([]byte, guestLease) {
	t.Helper()
	raw := make([]byte, leaseSize)
	copy(raw, leaseMagic)
	binary.BigEndian.PutUint32(raw[4:], 7)
	binary.BigEndian.PutUint32(raw[8:], 4052)
	binary.BigEndian.PutUint64(raw[12:], 1)
	raw[20], raw[21] = 8, 7
	copy(raw[22:], "device_1")
	copy(raw[22+identitySize:], "lease_1")
	if _, err := rand.Read(raw[scopeSize:]); err != nil {
		t.Fatal(err)
	}
	lease, err := readGuestLease(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	return raw, lease
}

func TestGuestLeaseFileAdmission(t *testing.T) {
	raw, lease := sampleLease(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "lease")
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	if actual, err := readHostLease(path); err != nil || actual != lease {
		t.Fatalf("private lease: %v", err)
	}
	link := filepath.Join(dir, "link")
	if err := os.Symlink(path, link); err != nil {
		t.Fatal(err)
	}
	if _, err := readHostLease(link); err == nil {
		t.Fatal("accepted symbolic link")
	}
	if err := os.Chmod(path, 0640); err != nil {
		t.Fatal(err)
	}
	if _, err := readHostLease(path); err == nil {
		t.Fatal("accepted shared lease")
	}
}

func TestGuestLeaseDescriptorAdmission(t *testing.T) {
	raw, lease := sampleLease(t)
	reader, writer, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	defer writer.Close()
	fd, err := syscall.Dup(int(reader.Fd()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := writer.Write(raw); err != nil {
		t.Fatal(err)
	}
	if actual, err := readHostLeaseFD(fd); err != nil || actual != lease {
		t.Fatalf("inherited lease: %v", err)
	}
	path := filepath.Join(t.TempDir(), "lease")
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	if _, err := readHostLeaseFD(int(file.Fd())); err == nil {
		t.Fatal("accepted a regular file as an inherited lease descriptor")
	}
}

func wirePair(t *testing.T) (net.Conn, net.Conn) {
	t.Helper()
	a, b := net.Pipe()
	for _, c := range []net.Conn{a, b} {
		if err := c.SetDeadline(time.Now().Add(time.Second)); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = c.Close() })
	}
	return a, b
}

func TestGuestCommandMutualAuthentication(t *testing.T) {
	_, lease := sampleLease(t)
	for _, change := range []string{"", "key", "identity", "generation", "unsupported"} {
		t.Run(change, func(t *testing.T) {
			hostLease := lease
			switch change {
			case "key":
				hostLease.key[0] ^= 1
			case "identity":
				hostLease.scope[22] = 'X'
			case "generation":
				hostLease.scope[19]++
			}
			host, guest := wirePair(t)
			service := "shell,v2,raw:id"
			served := make(chan string, 1)
			go func() {
				defer guest.Close()
				req, _ := authenticateHost(guest, &lease, func(s string) bool { return change != "unsupported" && s == service }, nil)
				served <- req
			}()
			err := authenticateGuest(host, &hostLease, service, nil)
			_ = host.Close()
			got := <-served
			if change == "" {
				if err != nil || got != service {
					t.Fatalf("valid exchange: service %q, error %v", got, err)
				}
			} else if err == nil || got != "" {
				t.Fatalf("accepted invalid exchange: service %q, error %v", got, err)
			}
		})
	}
}

func TestGuestCommandRejectsReplayAndReflection(t *testing.T) {
	_, lease := sampleLease(t)
	for _, attack := range []string{"replay", "reflection", "modified command"} {
		t.Run(attack, func(t *testing.T) {
			host, guest := wirePair(t)
			served := make(chan error, 1)
			go func() {
				defer guest.Close()
				_, err := authenticateHost(guest, &lease, func(string) bool {
					t.Error("unverified service reached admission")
					return true
				}, nil)
				served <- err
			}()
			hello := make([]byte, len(commandMagic)+sha256.Size)
			copy(hello, commandMagic)
			hostNonce := hello[len(commandMagic):]
			if _, err := host.Write(hello); err != nil {
				t.Fatal(err)
			}
			var challenge [2 * sha256.Size]byte
			if _, err := io.ReadFull(host, challenge[:]); err != nil {
				t.Fatal(err)
			}
			request := append(binary.BigEndian.AppendUint16(nil, 3), []byte("one")...)
			guestNonce := challenge[:sha256.Size]
			var proof []byte
			switch attack {
			case "replay":
				previous := append([]byte(nil), guestNonce...)
				previous[0] ^= 1
				proof = lease.proof(2, hostNonce, previous, request)
			case "reflection":
				proof = challenge[sha256.Size:]
			case "modified command":
				proof = lease.proof(2, hostNonce, guestNonce, request)
				copy(request[2:], "two")
			}
			if _, err := host.Write(append(request, proof...)); err != nil {
				t.Fatal(err)
			}
			if err := <-served; !errors.Is(err, errGuestAuthentication) {
				t.Fatalf("expected auth failure, got %v", err)
			}
		})
	}
}

// The ordinary authentication receipt is accepted; altering the following
// boot report invalidates the proof even on an authenticated command stream.
func TestGuestBootReportIntegrity(t *testing.T) {
	_, lease := sampleLease(t)
	host, guest := wirePair(t)
	state := guestBootState{bootID: "aa0aec57-57a1-4fb6-88ad-267913f00a21", ready: true}
	served := make(chan error, 1)
	go func() {
		defer guest.Close()
		writer := corruptBootReport{guest}
		_, err := authenticateHost(writer, &lease, func(string) bool { return true }, func() (guestBootState, error) { return state, nil })
		served <- err
	}()
	var observed guestBootState
	if err := authenticateGuest(host, &lease, guestProbeService, &observed); !errors.Is(err, errGuestAuthentication) {
		t.Fatalf("expected boot report authentication failure, got %+v, %v", observed, err)
	}
	if err := <-served; err != nil {
		t.Fatalf("send authenticated probe response: %v", err)
	}
}

type corruptBootReport struct{ io.ReadWriter }

func (w corruptBootReport) Write(p []byte) (int, error) {
	if len(p) == bootReportSize+sha256.Size {
		p[0] ^= 1
	}
	return w.ReadWriter.Write(p)
}
