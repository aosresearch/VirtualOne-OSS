// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

// hostlinkd-dm2q-guest runs inside the guest without adbd. It reads a private
// HLDK lease (0600 file or inherited fd), unlinks the lease file immediately,
// waits until it runs as root under enforcing SELinux, opens /dev/ttyHS2 in raw
// termios mode, and hands multiplexed HLD2-authenticated streams directly to
// guestService().
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	dm2qDefaultSerialDevice = "/dev/ttyHS2"
	dm2qAndroidPath         = "/product/bin:/apex/com.android.runtime/bin:/apex/com.android.art/bin:/system_ext/bin:/system/bin:/system/xbin:/odm/bin:/vendor/bin:/vendor/xbin"
)

// pollSerialConn wraps a raw Linux UART file descriptor with poll-based reads
// so Close() cleanly interrupts readLoop within 100 ms.
type pollSerialConn struct {
	fd     int
	doneCh chan struct{}
	once   sync.Once
	wmu    sync.Mutex
}

// TIOCPMGET of msm_geni_serial.c. The vote ends with the open file.
const msmTiocPMGet = 0x54ED

func openRawSerial(path string) (*pollSerialConn, error) {
	fd, err := unix.Open(path, unix.O_RDWR|unix.O_NOCTTY|unix.O_CLOEXEC|unix.O_NONBLOCK, 0)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	// Qualcomm's msm_geni_serial (5.10) powers an idle port down unless a process votes for its clock, and then nothing arrives.
	// Every other driver refuses this request, which is fine.
	_ = ioctl(uintptr(fd), msmTiocPMGet, nil)
	var attrs syscall.Termios
	if err := ioctl(uintptr(fd), syscall.TCGETS, unsafe.Pointer(&attrs)); err != nil {
		_ = unix.Close(fd)
		return nil, fmt.Errorf("tcgets %s: %w", path, err)
	}
	attrs.Iflag = 0
	attrs.Oflag = 0
	attrs.Lflag = 0
	attrs.Cflag &^= syscall.CSIZE | syscall.PARENB | syscall.CSTOPB | unix.CRTSCTS
	attrs.Cflag |= syscall.CS8 | syscall.CREAD | syscall.CLOCAL | syscall.B115200
	attrs.Ispeed = syscall.B115200
	attrs.Ospeed = syscall.B115200
	attrs.Cc[syscall.VMIN] = 1
	attrs.Cc[syscall.VTIME] = 0
	// TCSETSF flushes any stale pre-boot bytes in the line discipline queue.
	if err := ioctl(uintptr(fd), unix.TCSETSF, unsafe.Pointer(&attrs)); err != nil {
		_ = unix.Close(fd)
		return nil, fmt.Errorf("tcsetsf %s: %w", path, err)
	}
	return &pollSerialConn{
		fd:     fd,
		doneCh: make(chan struct{}),
	}, nil
}

func (c *pollSerialConn) isClosed() bool {
	select {
	case <-c.doneCh:
		return true
	default:
		return false
	}
}

func (c *pollSerialConn) Read(p []byte) (int, error) {
	for {
		if c.isClosed() {
			return 0, io.EOF
		}
		n, err := unix.Read(c.fd, p)
		if n > 0 {
			return n, nil
		}
		if err != nil && !errors.Is(err, unix.EAGAIN) && !errors.Is(err, unix.EWOULDBLOCK) && !errors.Is(err, unix.EINTR) {
			return 0, err
		}
		fds := []unix.PollFd{{Fd: int32(c.fd), Events: unix.POLLIN}}
		_, pollErr := unix.Poll(fds, 100)
		if pollErr != nil && !errors.Is(pollErr, unix.EINTR) {
			return 0, pollErr
		}
		if fds[0].Revents&(unix.POLLERR|unix.POLLNVAL) != 0 {
			return 0, io.EOF
		}
	}
}

func (c *pollSerialConn) Write(p []byte) (int, error) {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	total := 0
	for total < len(p) {
		if c.isClosed() {
			return total, io.ErrClosedPipe
		}
		n, err := unix.Write(c.fd, p[total:])
		if n > 0 {
			total += n
			continue
		}
		if err != nil && !errors.Is(err, unix.EAGAIN) && !errors.Is(err, unix.EWOULDBLOCK) && !errors.Is(err, unix.EINTR) {
			return total, err
		}
		fds := []unix.PollFd{{Fd: int32(c.fd), Events: unix.POLLOUT}}
		_, pollErr := unix.Poll(fds, 100)
		if pollErr != nil && !errors.Is(pollErr, unix.EINTR) {
			return total, pollErr
		}
		if fds[0].Revents&(unix.POLLERR|unix.POLLNVAL) != 0 {
			return total, io.ErrClosedPipe
		}
	}
	return total, nil
}

func (c *pollSerialConn) Close() error {
	var err error
	c.once.Do(func() {
		close(c.doneCh)
		err = unix.Close(c.fd)
	})
	return err
}

func ensureAndroidEnvPath() {
	cur := os.Getenv("PATH")
	if cur == "" {
		_ = os.Setenv("PATH", dm2qAndroidPath)
		return
	}
	if cur != dm2qAndroidPath && !strings.HasPrefix(cur, dm2qAndroidPath+":") {
		_ = os.Setenv("PATH", dm2qAndroidPath+":"+cur)
	}
}

// detachFromLauncherCgroup moves hostlinkd-dm2q-guest out of adbd's cgroup v2
// (/sys/fs/cgroup/uid_*/pid_<adbd>) and session so `setprop ctl.stop adbd` does
// not terminate the guest daemon via init's KillProcessGroup().
func detachFromLauncherCgroup() {
	_, _ = unix.Setsid()
	pid := fmt.Sprintf("%d\n", os.Getpid())
	if err := os.WriteFile("/sys/fs/cgroup/cgroup.procs", []byte(pid), 0644); err != nil {
		log.Printf("HOSTLINKD_DM2Q_CGROUP_MOVE_WARN err=%v", err)
		return
	}
	cg, err := os.ReadFile("/proc/self/cgroup")
	if err == nil {
		for _, ln := range strings.Split(strings.TrimSpace(string(cg)), "\n") {
			if strings.HasPrefix(ln, "0::") {
				log.Printf("HOSTLINKD_DM2Q_CGROUP_DETACHED pid=%d cgroup=%s", os.Getpid(), ln)
				return
			}
		}
	}
	log.Printf("HOSTLINKD_DM2Q_CGROUP_DETACHED pid=%d", os.Getpid())
}

func waitForElevation(ctx context.Context, timeout time.Duration) error {
	if os.Geteuid() == 0 {
		return nil
	}
	log.Printf("HOSTLINKD_DM2Q_WAITING_ELEVATE pid=%d euid=%d", os.Getpid(), os.Geteuid())
	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()
	for {
		if os.Geteuid() == 0 {
			return nil
		}
		if time.Now().After(deadline) {
			return errors.New("timed out waiting for root")
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

var dm2qClock = dm2qGuestClock{
	now: func() int64 { return time.Now().UnixNano() },
	set: func(epochNs int64) error {
		ts := unix.NsecToTimespec(epochNs)
		if _, _, errno := unix.Syscall(unix.SYS_CLOCK_SETTIME, unix.CLOCK_REALTIME, uintptr(unsafe.Pointer(&ts)), 0); errno != 0 {
			return errno
		}
		return nil
	},
}

func validDm2qGuestService(service string) bool {
	_, _, setTime := parseDm2qSetTime(service)
	return setTime || validGuestService(service)
}

func serveSetTime(output io.Writer, epochNs int64, generation uint64, timer *dm2qAuthTimer) {
	reply, err := dm2qClock.apply(epochNs, generation, func() time.Duration { return timer.age(time.Now()) })
	if err != nil {
		log.Printf("HOSTLINKD_DM2Q_SET_TIME_FAIL generation=%d err=%v", generation, err)
		_, _ = fmt.Fprintf(output, "SET_TIME error=%v\n", err)
		return
	}
	log.Printf("HOSTLINKD_DM2Q_SET_TIME generation=%d applied=%t", generation, reply.applied)
	_, _ = io.WriteString(output, reply.String())
}

func serveDm2qMuxGuest(ctx context.Context, lease *guestLease, mux *dm2qMux, shellPath string) error {
	var workers sync.WaitGroup
	defer workers.Wait()
	available := make(chan struct{}, guestLimit)

	for {
		stream, err := mux.Accept(ctx)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		select {
		case available <- struct{}{}:
			workers.Add(1)
			go func(s *dm2qMuxStream) {
				defer workers.Done()
				defer func() { <-available }()
				defer s.Close()

				stop := context.AfterFunc(ctx, func() { _ = s.Close() })
				defer stop()

				exchange, finish := context.WithTimeout(ctx, exchangeTime)
				deadline, _ := exchange.Deadline()
				if err := s.SetDeadline(deadline); err != nil {
					log.Printf("HOSTLINKD_DM2Q_DEADLINE_FAIL stream=%d err=%v", s.id, err)
					finish()
					return
				}
				timer := &dm2qAuthTimer{ReadWriter: s}
				service, err := authenticateHost(timer, lease, validDm2qGuestService, func() (guestBootState, error) {
					return observeGuestBoot(exchange)
				})
				finish()
				if err != nil {
					log.Printf("HOSTLINKD_DM2Q_AUTH_FAIL stream=%d err=%v", s.id, err)
					return
				}
				if err := s.SetDeadline(time.Time{}); err != nil {
					log.Printf("HOSTLINKD_DM2Q_CLEAR_DEADLINE_FAIL stream=%d err=%v", s.id, err)
					return
				}
				if service == guestProbeService {
					_ = s.CloseWrite()
					return
				}
				if epochNs, generation, ok := parseDm2qSetTime(service); ok {
					serveSetTime(s, epochNs, generation, timer)
					_ = s.CloseWrite()
					return
				}
				// Execute directly in-process (zero self re-exec from /data/local/tmp).
				// Children invoke stock /system/bin/sh, /system/bin/setprop, etc.
				streamCtx, cancelStream := context.WithCancel(ctx)
				defer cancelStream()
				_ = guestService(streamCtx, service, shellPath, s, s)
				_ = s.CloseWrite()
			}(stream)
		default:
			_ = stream.Close()
		}
	}
}

func runStageAdbKey(ctx context.Context, srcPath string, waitElevate time.Duration) error {
	if err := waitForElevation(ctx, waitElevate); err != nil {
		return fmt.Errorf("guest elevation: %w", err)
	}
	if err := checkGuestPolicy(); err != nil {
		return fmt.Errorf("guest policy check: %w", err)
	}
	ensureAndroidEnvPath()

	data, err := os.ReadFile(srcPath)
	_ = os.Remove(srcPath)
	if err != nil {
		return fmt.Errorf("read staged adb key %s: %w", srcPath, err)
	}
	if len(data) == 0 {
		return errors.New("staged adb key is empty")
	}

	const adbDir = "/data/misc/adb"
	const adbKeys = "/data/misc/adb/adb_keys"
	if err := os.MkdirAll(adbDir, 0770); err != nil {
		return fmt.Errorf("mkdir %s: %w", adbDir, err)
	}
	_ = os.Chown(adbDir, 1000, 2000)
	_ = unix.Setxattr(adbDir, "security.selinux", []byte("u:object_r:adb_data_file:s0\x00"), 0)

	if err := os.WriteFile(adbKeys, data, 0640); err != nil {
		return fmt.Errorf("write %s: %w", adbKeys, err)
	}
	if err := os.Chown(adbKeys, 1000, 2000); err != nil {
		return fmt.Errorf("chown %s: %w", adbKeys, err)
	}
	if err := os.Chmod(adbKeys, 0640); err != nil {
		return fmt.Errorf("chmod %s: %w", adbKeys, err)
	}
	if err := unix.Setxattr(adbKeys, "security.selinux", []byte("u:object_r:adb_keys_file:s0\x00"), 0); err != nil {
		return fmt.Errorf("setxattr %s: %w", adbKeys, err)
	}

	if out, err := exec.Command("/system/bin/setprop", "persist.sys.usb.config", "mtp,conn_gadget,adb").CombinedOutput(); err != nil {
		log.Printf("HOSTLINKD_DM2Q_STAGE_SETPROP_WARN err=%v out=%s", err, strings.TrimSpace(string(out)))
	}
	unix.Sync()
	log.Printf("HOSTLINKD_DM2Q_STAGE_OK path=%s bytes=%d", adbKeys, len(data))
	return nil
}

func main() {
	device := flag.String("device", dm2qDefaultSerialDevice, "GENI serial stream device path (default /dev/ttyHS2)")
	leaseFile := flag.String("lease-file", "", "private 0600 HLDK lease file (182 bytes)")
	leaseFD := flag.Int("lease-fd", 0, "inherited pipe or socket descriptor with the HLDK lease")
	unlinkLease := flag.Bool("unlink-lease", true, "unlink --lease-file immediately after reading it")
	stageAdbKey := flag.String("stage-adb-key", "", "one-shot bootstrap helper: install temporary /data/misc/adb/adb_keys after elevation and exit")
	waitElevate := flag.Duration("wait-elevate", 30*time.Second, "max wait to become root, when something else in the guest elevates this process")
	shellUid := flag.Uint("shell-uid", 2000, "UID/GID for child shell commands (default 2000 AID_SHELL so Samsung DEFEX allows /system/bin scripts; 0 keeps root)")
	shellPath := flag.String("shell", guestShellPath, "guest shell path (default /system/bin/sh)")
	flag.Parse()

	if flag.NArg() != 0 {
		log.Fatal("unexpected argument")
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if *stageAdbKey != "" {
		if err := runStageAdbKey(ctx, *stageAdbKey, *waitElevate); err != nil {
			log.Fatalf("stage adb key: %v", err)
		}
		return
	}

	hasFile, hasFD := *leaseFile != "", *leaseFD != 0
	if hasFile == hasFD {
		log.Fatal("specify exactly one of --lease-file or --lease-fd")
	}

	// Disable ptrace dumps before reading the ephemeral lease key.
	if err := unix.Prctl(unix.PR_SET_DUMPABLE, 0, 0, 0, 0); err != nil {
		log.Fatalf("prctl PR_SET_DUMPABLE=0: %v", err)
	}

	var lease guestLease
	var err error
	if hasFD {
		lease, err = readHostLeaseFD(*leaseFD)
	} else {
		lease, err = readHostLease(*leaseFile)
		if *unlinkLease {
			_ = os.Remove(*leaseFile)
		}
	}
	if err != nil {
		log.Fatalf("guest command lease: %v", err)
	}
	defer clear(lease.key[:])

	// Started without root, wait for whatever elevates this process.
	if err := waitForElevation(ctx, *waitElevate); err != nil {
		log.Fatalf("guest elevation: %v", err)
	}

	if err := checkGuestPolicy(); err != nil {
		log.Fatalf("guest policy check: %v", err)
	}
	ensureAndroidEnvPath()
	detachFromLauncherCgroup()
	guestShellUid = uint32(*shellUid)
	guestShellGid = uint32(*shellUid)

	serial, err := openRawSerial(*device)
	if err != nil {
		log.Fatalf("open serial: %v", err)
	}
	mux := newDm2qMux(serial, false)
	defer mux.Close()

	log.Printf("HOSTLINKD_DM2Q_LISTENING device=%s pid=%d euid=%d cid=%d port=%d",
		*device, os.Getpid(), os.Geteuid(), lease.cid, lease.port)

	if err := serveDm2qMuxGuest(ctx, &lease, mux, *shellPath); err != nil {
		log.Fatalf("serve mux: %v", err)
	}
}
