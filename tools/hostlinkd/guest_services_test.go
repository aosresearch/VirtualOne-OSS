// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

func syncRequest(b *bytes.Buffer, id, path string) {
	_ = syncHeader(b, id, uint32(len(path)))
	b.WriteString(path)
}

func TestSyncRoundTripAndMetadata(t *testing.T) {
	path := filepath.Join(t.TempDir(), "nested", "payload")
	var input, output bytes.Buffer
	syncRequest(&input, "SEND", path+",33188")
	_ = syncHeader(&input, "DATA", 11)
	input.WriteString("hello world")
	_ = syncHeader(&input, "DONE", 123456789)
	syncRequest(&input, "STA2", path)
	syncRequest(&input, "LIS2", filepath.Dir(path))
	syncRequest(&input, "RECV", path)
	_ = syncHeader(&input, "QUIT", 0)
	if e := serveFileSync(&input, &output, false); e != nil {
		t.Fatal(e)
	}
	b := output.Bytes()
	if string(b[:4]) != "OKAY" {
		t.Fatalf("SEND: %q", b)
	}
	b = b[8:]
	if string(b[:4]) != "STA2" || binary.LittleEndian.Uint64(b[40:]) != 11 || binary.LittleEndian.Uint64(b[56:]) != 123456789 {
		t.Fatalf("stat metadata: %v", b[:72])
	}
	b = b[72:]
	if string(b[:4]) != "DNT2" {
		t.Fatal("missing v2 directory entry")
	}
	size := int(binary.LittleEndian.Uint32(b[72:]))
	if string(b[76:76+size]) != "payload" {
		t.Fatal("bad filename")
	}
	b = b[76+size:]
	if string(b[:4]) != "DONE" {
		t.Fatal("missing list terminator")
	}
	b = b[76:]
	if string(b[:4]) != "DATA" || string(b[8:19]) != "hello world" {
		t.Fatalf("pull mismatch: %q", b)
	}
	data, e := os.ReadFile(path)
	if e != nil || string(data) != "hello world" {
		t.Fatal(e)
	}
}

func TestSyncRejectsInvalidInput(t *testing.T) {
	for _, path := range []string{"relative", "/with\x00nul"} {
		var in, out bytes.Buffer
		syncRequest(&in, "STAT", path)
		if e := serveFileSync(&in, &out, false); e != nil {
			t.Fatal(e)
		}
		if !bytes.HasPrefix(out.Bytes(), []byte("FAIL")) {
			t.Fatalf("accepted %q", path)
		}
	}
	var in, out bytes.Buffer
	_ = syncHeader(&in, "STAT", 4097)
	_ = serveFileSync(&in, &out, false)
	if !bytes.HasPrefix(out.Bytes(), []byte("FAIL")) {
		t.Fatal("unbounded path")
	}
}

func TestSyncSendHonorsModeUnderRestrictiveUmask(t *testing.T) {
	// Tests are deliberately serial: umask is process-wide. Production code
	// changes the open file's mode, never the daemon's umask.
	previous := syscall.Umask(0077)
	defer syscall.Umask(previous)
	for _, existing := range []bool{false, true} {
		t.Run(fmt.Sprintf("existing=%v", existing), func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "payload")
			if existing {
				if err := os.WriteFile(path, []byte("old"), 0600); err != nil {
					t.Fatal(err)
				}
			}
			var input, output bytes.Buffer
			syncRequest(&input, "SEND", path+",33261") // regular file, mode 0755
			_ = syncHeader(&input, "DATA", 3)
			input.WriteString("new")
			_ = syncHeader(&input, "DONE", 123456789)
			_ = syncHeader(&input, "QUIT", 0)
			if err := serveFileSync(&input, &output, false); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(output.Bytes(), []byte{'O', 'K', 'A', 'Y', 0, 0, 0, 0}) {
				t.Fatalf("SEND failed: %q", output.Bytes())
			}
			info, err := os.Stat(path)
			if err != nil {
				t.Fatal(err)
			}
			if info.Mode().Perm() != 0755 {
				t.Fatalf("mode=%04o, expected0755", info.Mode().Perm())
			}
			data, err := os.ReadFile(path)
			if err != nil || string(data) != "new" {
				t.Fatalf("payload=%q, error=%v", data, err)
			}
		})
	}
}

func TestForwardSocketHalfClosesTCPAndUnix(t *testing.T) {
	for _, network := range []string{"tcp", "unix"} {
		t.Run(network, func(t *testing.T) {
			address := "127.0.0.1:0"
			if network == "unix" {
				address = "\x00" + filepath.Join(t.TempDir(), "forward")
			}
			listener, err := net.Listen(network, address)
			if err != nil {
				t.Fatal(err)
			}
			defer listener.Close()
			client, err := net.Dial(network, listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			defer client.Close()
			if err := client.SetDeadline(time.Now().Add(3 * time.Second)); err != nil {
				t.Fatal(err)
			}
			server, err := listener.Accept()
			if err != nil {
				t.Fatal(err)
			}
			if err := server.SetDeadline(time.Now().Add(3 * time.Second)); err != nil {
				t.Fatal(err)
			}
			peerDone := make(chan error, 1)
			go func() {
				defer server.Close()
				request, err := io.ReadAll(server) // response requires write-half EOF
				if err == nil {
					_, err = server.Write(bytes.ToUpper(request))
				}
				peerDone <- err
			}()
			var output bytes.Buffer
			if err := forwardSocket(client, bytes.NewBufferString("after eof"), &output); err != nil {
				t.Fatal(err)
			}
			if err := <-peerDone; err != nil {
				t.Fatal(err)
			}
			if output.String() != "AFTER EOF" {
				t.Fatalf("response=%q", output.String())
			}
		})
	}
}
