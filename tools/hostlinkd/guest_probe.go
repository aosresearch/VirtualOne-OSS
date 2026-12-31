// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"strings"
	"time"
)

const guestBootIDPath = "/proc/sys/kernel/random/boot_id"

type boundedOutput struct{ bytes.Buffer }

func (b *boundedOutput) Write(p []byte) (int, error) {
	if b.Len()+len(p) > 4096 {
		return 0, errors.New("property output too large")
	}
	return b.Buffer.Write(p)
}

func observeAndroidBoot(ctx context.Context) (guestBootState, error) {
	ctx, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	return observeBoot(exec.CommandContext(ctx, "/system/bin/getprop", "sys.boot_completed"))
}

func observeBoot(property *exec.Cmd) (guestBootState, error) {
	var stdout boundedOutput
	property.Stdout = &stdout
	property.WaitDelay = 25 * time.Millisecond
	if err := property.Run(); err != nil {
		return guestBootState{}, err
	}
	value := strings.TrimSpace(stdout.String())
	if value != "" && value != "0" && value != "1" {
		return guestBootState{}, errors.New("invalid Android boot status")
	}
	return readBootState(value == "1")
}

func readBootState(ready bool) (guestBootState, error) {
	boot, err := os.Open(guestBootIDPath)
	if err != nil {
		return guestBootState{}, err
	}
	defer boot.Close()
	data, err := io.ReadAll(io.LimitReader(boot, bootIDSize+2))
	if err != nil {
		return guestBootState{}, err
	}
	return guestBootState{bootID: strings.TrimSuffix(string(data), "\n"), ready: ready}, nil
}
