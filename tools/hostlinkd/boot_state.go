// SPDX-License-Identifier: Apache-2.0
package main

import (
	"errors"
	"regexp"
)

const (
	guestProbeService = "probe:"
	bootIDSize        = 36
	bootReportSize    = 1 + bootIDSize
)

var bootIDPattern = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

type guestBootState struct {
	bootID string
	ready  bool
}

func (state guestBootState) report() ([bootReportSize]byte, error) {
	var report [bootReportSize]byte
	if !bootIDPattern.MatchString(state.bootID) {
		return report, errors.New("invalid guest boot ID")
	}
	if state.ready {
		report[0] = 1
	}
	copy(report[1:], state.bootID)
	return report, nil
}
