// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const syncChunk = 64 * 1024

func syncHeader(w io.Writer, id string, n uint32) error {
	b := make([]byte, 8)
	copy(b, id)
	binary.LittleEndian.PutUint32(b[4:], n)
	_, e := w.Write(b)
	return e
}
func syncFail(w io.Writer, e error) error {
	msg := e.Error()
	if len(msg) > 1024 {
		msg = msg[:1024]
	}
	if err := syncHeader(w, "FAIL", uint32(len(msg))); err != nil {
		return err
	}
	_, err := io.WriteString(w, msg)
	return err
}
func statV2(id string, info os.FileInfo, err error) []byte {
	b := make([]byte, 72)
	copy(b, id)
	if err != nil {
		errno := uint32(syscall.EIO)
		var se syscall.Errno
		if errors.As(err, &se) {
			errno = uint32(se)
		}
		binary.LittleEndian.PutUint32(b[4:], errno)
		return b
	}
	s := info.Sys().(*syscall.Stat_t)
	binary.LittleEndian.PutUint64(b[8:], uint64(s.Dev))
	binary.LittleEndian.PutUint64(b[16:], s.Ino)
	binary.LittleEndian.PutUint32(b[24:], s.Mode)
	binary.LittleEndian.PutUint32(b[28:], uint32(s.Nlink))
	binary.LittleEndian.PutUint32(b[32:], s.Uid)
	binary.LittleEndian.PutUint32(b[36:], s.Gid)
	binary.LittleEndian.PutUint64(b[40:], uint64(s.Size))
	binary.LittleEndian.PutUint64(b[48:], uint64(s.Atim.Sec))
	binary.LittleEndian.PutUint64(b[56:], uint64(s.Mtim.Sec))
	binary.LittleEndian.PutUint64(b[64:], uint64(s.Ctim.Sec))
	return b
}
func syncPath(name string) (string, error) {
	if !filepath.IsAbs(name) || strings.ContainsRune(name, 0) || len(name) > 4096 {
		return "", errors.New("invalid absolute guest path")
	}
	return filepath.Clean(name), nil
}

func serveFileSync(r io.Reader, w io.Writer, restoreLabel bool) error {
	for {
		h := make([]byte, 8)
		if _, e := io.ReadFull(r, h); e != nil {
			return e
		}
		id := string(h[:4])
		n := binary.LittleEndian.Uint32(h[4:])
		if id == "QUIT" {
			return nil
		}
		if n > 4096 {
			return syncFail(w, errors.New("path too long"))
		}
		p := make([]byte, n)
		if _, e := io.ReadFull(r, p); e != nil {
			return e
		}
		name := string(p)
		if id == "SEND" {
			if e := syncSend(r, w, name, restoreLabel); e != nil {
				return e
			}
			continue
		}
		path, e := syncPath(name)
		if e != nil {
			return syncFail(w, e)
		}
		switch id {
		case "STAT":
			info, err := os.Stat(path)
			b := make([]byte, 16)
			copy(b, "STAT")
			if err == nil {
				s := info.Sys().(*syscall.Stat_t)
				binary.LittleEndian.PutUint32(b[4:], s.Mode)
				binary.LittleEndian.PutUint32(b[8:], uint32(info.Size()))
				binary.LittleEndian.PutUint32(b[12:], uint32(info.ModTime().Unix()))
			}
			if _, e = w.Write(b); e != nil {
				return e
			}
		case "STA2", "LST2":
			var info os.FileInfo
			var err error
			if id == "LST2" {
				info, err = os.Lstat(path)
			} else {
				info, err = os.Stat(path)
			}
			if _, e = w.Write(statV2(id, info, err)); e != nil {
				return e
			}
		case "LIST", "LIS2":
			entries, err := os.ReadDir(path)
			if err != nil {
				return syncFail(w, err)
			}
			for _, entry := range entries {
				info, err := os.Lstat(filepath.Join(path, entry.Name()))
				if err != nil {
					continue
				}
				var b []byte
				if id == "LIS2" {
					b = append(statV2("DNT2", info, nil), make([]byte, 4)...)
					binary.LittleEndian.PutUint32(b[72:], uint32(len(entry.Name())))
				} else {
					b = make([]byte, 20)
					copy(b, "DENT")
					s := info.Sys().(*syscall.Stat_t)
					binary.LittleEndian.PutUint32(b[4:], s.Mode)
					binary.LittleEndian.PutUint32(b[8:], uint32(info.Size()))
					binary.LittleEndian.PutUint32(b[12:], uint32(info.ModTime().Unix()))
					binary.LittleEndian.PutUint32(b[16:], uint32(len(entry.Name())))
				}
				if _, e = w.Write(append(b, []byte(entry.Name())...)); e != nil {
					return e
				}
			}
			size := 20
			if id == "LIS2" {
				size = 76
			}
			b := make([]byte, size)
			copy(b, "DONE")
			if _, e = w.Write(b); e != nil {
				return e
			}
		case "RECV":
			f, err := os.Open(path)
			if err != nil {
				return syncFail(w, err)
			}
			buf := make([]byte, syncChunk)
			for {
				n, err := f.Read(buf)
				if n > 0 {
					if e = syncHeader(w, "DATA", uint32(n)); e == nil {
						_, e = w.Write(buf[:n])
					}
					if e != nil {
						f.Close()
						return e
					}
				}
				if err != nil {
					f.Close()
					if err != io.EOF {
						return syncFail(w, err)
					}
					break
				}
			}
			if e = syncHeader(w, "DONE", 0); e != nil {
				return e
			}
		default:
			return syncFail(w, fmt.Errorf("unsupported sync command %q", id))
		}
	}
}
func syncSend(r io.Reader, w io.Writer, name string, restoreLabel bool) error {
	at := strings.LastIndexByte(name, ',')
	if at < 0 {
		return syncFail(w, errors.New("SEND requires mode"))
	}
	mode, e := strconv.ParseUint(name[at+1:], 10, 32)
	if e != nil {
		return syncFail(w, e)
	}
	path, e := syncPath(name[:at])
	if e != nil {
		return syncFail(w, e)
	}
	if mode&syscall.S_IFMT != 0 && mode&syscall.S_IFMT != syscall.S_IFREG {
		return syncFail(w, errors.New("SEND supports regular files only"))
	}
	if e = os.MkdirAll(filepath.Dir(path), 0755); e != nil {
		return syncFail(w, e)
	}
	_, oldErr := os.Stat(path)
	f, e := os.OpenFile(path, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, os.FileMode(mode&0777))
	if e != nil {
		return syncFail(w, e)
	}
	defer f.Close()
	// Truncating an existing inode preserves Android ownership and SELinux xattrs.
	// New files inherit the Android directory owner; restorecon applies file_contexts.
	if os.IsNotExist(oldErr) {
		if p, err := os.Stat(filepath.Dir(path)); err == nil {
			st := p.Sys().(*syscall.Stat_t)
			if err = f.Chown(int(st.Uid), int(st.Gid)); err != nil {
				return syncFail(w, err)
			}
		}
	}
	// SEND supplies the final permission bits. OpenFile applies the host umask
	// only on creation and never changes existing files, so set the mode on the
	// already-open inode after ownership handling without changing global umask.
	if e = f.Chmod(os.FileMode(mode & 0777)); e != nil {
		return syncFail(w, e)
	}
	for {
		h := make([]byte, 8)
		if _, e = io.ReadFull(r, h); e != nil {
			return e
		}
		n := binary.LittleEndian.Uint32(h[4:])
		switch string(h[:4]) {
		case "DATA":
			if n > syncChunk {
				return syncFail(w, errors.New("SEND chunk too large"))
			}
			if _, e = io.CopyN(f, r, int64(n)); e != nil {
				return syncFail(w, e)
			}
		case "DONE":
			if e = f.Sync(); e != nil {
				return syncFail(w, e)
			}
			if e = f.Close(); e != nil {
				return syncFail(w, e)
			}
			stamp := time.Unix(int64(n), 0)
			if e = os.Chtimes(path, stamp, stamp); e != nil {
				return syncFail(w, e)
			}
			if restoreLabel {
				if _, e = os.Stat("/system/bin/restorecon"); e == nil {
					if e = exec.Command("/system/bin/restorecon", path).Run(); e != nil {
						return syncFail(w, e)
					}
				}
			}
			return syncHeader(w, "OKAY", 0)
		default:
			return syncFail(w, errors.New("invalid SEND command"))
		}
	}
}
