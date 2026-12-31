// SPDX-License-Identifier: Apache-2.0
//go:build hl_dm2q_guest

package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"time"
)

const guestShellPath = "/system/bin/sh"

func checkGuestPolicy() error {
	if enforced, err := os.ReadFile("/sys/fs/selinux/enforce"); err != nil || string(enforced) != "1" {
		return errors.New("guest command service requires enforcing SELinux")
	}
	return nil
}

func observeGuestBoot(ctx context.Context) (guestBootState, error) {
	return observeAndroidBoot(ctx)
}

func rebootGuest(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	// Match the powerctl value of Android's /system/bin/reboot with no
	// arguments. Acknowledge after the property write, before transport loss.
	cmd := exec.CommandContext(ctx, "/system/bin/setprop", "sys.powerctl", "reboot,shell")
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("Android reboot request: %w", err)
	}
	log.Print("HOSTLINKD_GUEST_REBOOT_REQUESTED")
	return nil
}
