// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bytes"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"regexp"
	"syscall"
	"time"
)

const (
	leaseMagic   = "HLDK"
	commandMagic = "HLD2"
	identitySize = 64
	scopeSize    = 22 + 2*identitySize
	leaseSize    = scopeSize + sha256.Size
	serviceLimit = 16 * 1024
	exchangeTime = 3 * time.Second
)

var leaseIdentity = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)
var errGuestAuthentication = errors.New("guest command authentication failed")

type guestLease struct {
	scope     [scopeSize]byte
	key       [sha256.Size]byte
	cid, port uint32
}

func readGuestLease(r io.Reader) (guestLease, error) {
	var raw [leaseSize]byte
	defer clear(raw[:])
	if _, err := io.ReadFull(r, raw[:]); err != nil {
		return guestLease{}, err
	}
	cid := binary.BigEndian.Uint32(raw[4:8])
	port := binary.BigEndian.Uint32(raw[8:12])
	generation := binary.BigEndian.Uint64(raw[12:20])
	if string(raw[:4]) != leaseMagic || cid < 3 || cid == ^uint32(0) || port < 1024 || port == ^uint32(0) || generation == 0 ||
		!validLeaseIdentity(raw[22:22+identitySize], int(raw[20])) || !validLeaseIdentity(raw[22+identitySize:scopeSize], int(raw[21])) ||
		bytes.Equal(raw[scopeSize:], make([]byte, sha256.Size)) {
		return guestLease{}, errors.New("invalid guest command lease record")
	}
	return guestLease{scope: [scopeSize]byte(raw[:scopeSize]), key: [sha256.Size]byte(raw[scopeSize:]), cid: cid, port: port}, nil
}

func validLeaseIdentity(field []byte, length int) bool {
	return length > 0 && length <= len(field) && leaseIdentity.Match(field[:length]) &&
		bytes.Equal(field[length:], make([]byte, len(field)-length))
}

func readHostLease(path string) (guestLease, error) {
	fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_CLOEXEC|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return guestLease{}, err
	}
	f := os.NewFile(uintptr(fd), path)
	defer f.Close()
	var st syscall.Stat_t
	if err := syscall.Fstat(fd, &st); err != nil {
		return guestLease{}, err
	}
	if st.Mode&syscall.S_IFMT != syscall.S_IFREG || st.Mode&07777&^0600 != 0 || st.Uid != uint32(os.Geteuid()) || st.Nlink != 1 || st.Size != leaseSize {
		return guestLease{}, errors.New("guest command lease file must be private and owned by the bridge account")
	}
	return readGuestLease(f)
}

func readHostLeaseFD(fd int) (guestLease, error) {
	var st syscall.Stat_t
	if fd < 3 || syscall.Fstat(fd, &st) != nil || (st.Mode&syscall.S_IFMT != syscall.S_IFIFO && st.Mode&syscall.S_IFMT != syscall.S_IFSOCK) {
		return guestLease{}, errors.New("guest command lease descriptor must be an inherited pipe or socket")
	}
	syscall.CloseOnExec(fd)
	if err := syscall.SetNonblock(fd, true); err != nil {
		return guestLease{}, err
	}
	f := os.NewFile(uintptr(fd), "guest lease descriptor")
	defer f.Close()
	if err := f.SetReadDeadline(time.Now().Add(exchangeTime)); err != nil {
		return guestLease{}, err
	}
	return readGuestLease(f)
}

// Each proof binds its direction and stage to the entire lease and both freshly
// generated nonces. The host proof and receipt bind the command, and the
// probe proof also binds the guest boot report.
func (lease *guestLease) proof(stage byte, hostNonce, guestNonce, request []byte) []byte {
	mac := hmac.New(sha256.New, lease.key[:])
	mac.Write([]byte(commandMagic))
	mac.Write(lease.scope[:])
	mac.Write([]byte{stage})
	mac.Write(hostNonce)
	mac.Write(guestNonce)
	mac.Write(request)
	return mac.Sum(nil)
}

func authenticateGuest(conn io.ReadWriter, lease *guestLease, service string, boot *guestBootState) error {
	if len(service) == 0 || len(service) > serviceLimit {
		return errors.New("invalid guest command length")
	}
	var hello [len(commandMagic) + sha256.Size]byte
	copy(hello[:], commandMagic)
	hostNonce := hello[len(commandMagic):]
	if _, err := rand.Read(hostNonce); err != nil {
		return err
	}
	if _, err := conn.Write(hello[:]); err != nil {
		return err
	}
	var challenge [2 * sha256.Size]byte
	if _, err := io.ReadFull(conn, challenge[:]); err != nil {
		return err
	}
	guestNonce := challenge[:sha256.Size]
	if !hmac.Equal(challenge[sha256.Size:], lease.proof(1, hostNonce, guestNonce, nil)) {
		return errGuestAuthentication
	}
	request := binary.BigEndian.AppendUint16(nil, uint16(len(service)))
	request = append(request, service...)
	if _, err := conn.Write(append(request, lease.proof(2, hostNonce, guestNonce, request)...)); err != nil {
		return err
	}
	var receipt [sha256.Size]byte
	if _, err := io.ReadFull(conn, receipt[:]); err != nil {
		return err
	}
	if !hmac.Equal(receipt[:], lease.proof(3, hostNonce, guestNonce, request)) {
		return errGuestAuthentication
	}
	if boot != nil {
		var frame [bootReportSize + sha256.Size]byte
		if _, err := io.ReadFull(conn, frame[:]); err != nil {
			return err
		}
		report := frame[:bootReportSize]
		if !hmac.Equal(frame[bootReportSize:], lease.proof(4, hostNonce, guestNonce, append(request, report...))) {
			return errGuestAuthentication
		}
		bootID := string(report[1:])
		if report[0] > 1 || !bootIDPattern.MatchString(bootID) {
			return errors.New("invalid guest boot report")
		}
		*boot = guestBootState{bootID: bootID, ready: report[0] == 1}
	}
	return nil
}

func authenticateHost(conn io.ReadWriter, lease *guestLease, allow func(string) bool, observe func() (guestBootState, error)) (string, error) {
	var hello [len(commandMagic) + sha256.Size]byte
	if _, err := io.ReadFull(conn, hello[:]); err != nil {
		return "", err
	}
	if string(hello[:len(commandMagic)]) != commandMagic {
		return "", errGuestAuthentication
	}
	hostNonce := hello[len(commandMagic):]
	var challenge [2 * sha256.Size]byte
	guestNonce := challenge[:sha256.Size]
	if _, err := rand.Read(guestNonce); err != nil {
		return "", err
	}
	copy(challenge[sha256.Size:], lease.proof(1, hostNonce, guestNonce, nil))
	if _, err := conn.Write(challenge[:]); err != nil {
		return "", err
	}
	var length [2]byte
	if _, err := io.ReadFull(conn, length[:]); err != nil {
		return "", err
	}
	n := int(binary.BigEndian.Uint16(length[:]))
	if n == 0 || n > serviceLimit {
		return "", errors.New("invalid guest command length")
	}
	frame := make([]byte, len(length)+n+sha256.Size)
	copy(frame, length[:])
	if _, err := io.ReadFull(conn, frame[len(length):]); err != nil {
		return "", err
	}
	request := frame[:len(length)+n]
	if !hmac.Equal(frame[len(request):], lease.proof(2, hostNonce, guestNonce, request)) {
		return "", errGuestAuthentication
	}
	service := string(request[len(length):])
	if !allow(service) {
		return "", errors.New("unsupported guest command")
	}
	if _, err := conn.Write(lease.proof(3, hostNonce, guestNonce, request)); err != nil {
		return "", err
	}
	if service == guestProbeService {
		state, err := observe()
		if err != nil {
			return "", err
		}
		report, err := state.report()
		if err != nil {
			return "", err
		}
		proof := lease.proof(4, hostNonce, guestNonce, append(request, report[:]...))
		if _, err := conn.Write(append(report[:], proof...)); err != nil {
			return "", err
		}
	}
	return service, nil
}
