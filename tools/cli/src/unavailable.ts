// What the self-hosted edition has, and what it does not have. Nothing here is simulated:
// an unavailable feature always answers with FEATURE_UNAVAILABLE_SELF_HOSTED.
import { Dm2qError } from './errors.js';

export type UnavailableKind = 'analysis' | 'cloud';
export interface UnavailableFeature { name: string; kind: UnavailableKind; summary: string }

const REASON: Record<UnavailableKind, string> = {
  analysis: 'Analytical tracing and instrumentation tools (kernel, syscall, TLS and network tracing, or code instrumentation) are not included in the open-source self-hosted dm2q edition.',
  cloud: 'Cloud-managed features (accounts, billing, cloud phones and storage, and message delivery) are not included in the open-source self-hosted dm2q edition.',
};

export const UNAVAILABLE_COMMANDS: readonly UnavailableFeature[] = [
  { name: 'login', kind: 'cloud', summary: 'Account sign-in. The self-hosted edition needs no account' },
  { name: 'logout', kind: 'cloud', summary: 'Account sign-out' },
  { name: 'whoami', kind: 'cloud', summary: 'Account details' },
  { name: 'billing', kind: 'cloud', summary: 'Plans and payment' },
  { name: 'usage', kind: 'cloud', summary: 'Metered usage' },
  { name: 'trace', kind: 'analysis', summary: 'Kernel, syscall and TLS tracing' },
  { name: 'frida', kind: 'analysis', summary: 'Dynamic code instrumentation' },
  { name: 'pcap', kind: 'analysis', summary: 'Network packet capture' },
  { name: 'wan-trace', kind: 'analysis', summary: 'Internet traffic tracing' },
];

/** The names that the cloud edition of this server uses, so that an agent that knows them gets a clear answer. */
export const UNAVAILABLE_TOOLS: readonly UnavailableFeature[] = [
  { name: 'acquire_phone', kind: 'cloud', summary: 'Lease a cloud phone. Here the phone runs on this computer: use list_phones' },
  { name: 'wait_phone_ready', kind: 'cloud', summary: 'Wait for a leased cloud phone' },
  { name: 'release_phone', kind: 'cloud', summary: 'End the lease of a cloud phone' },
  { name: 'open_display', kind: 'cloud', summary: 'Private link to the screen of a cloud phone. Here the viewer URL is in list_phones' },
  { name: 'upload_file', kind: 'cloud', summary: 'Upload to cloud storage. Here install_apk and push_file take paths on this computer' },
  { name: 'list_uploads', kind: 'cloud', summary: 'List files in cloud storage' },
  { name: 'delete_file', kind: 'cloud', summary: 'Delete a file from cloud storage. To delete a file on the phone use rm_file' },
  { name: 'trace_start', kind: 'analysis', summary: 'Start a trace' },
  { name: 'trace_status', kind: 'analysis', summary: 'State of a trace' },
  { name: 'trace_events', kind: 'analysis', summary: 'Read the events of a trace' },
  { name: 'api_report', kind: 'analysis', summary: 'HTTP exchanges in a trace' },
  { name: 'trace_stop', kind: 'analysis', summary: 'End a trace' },
  { name: 'sms_inject', kind: 'cloud', summary: 'Deliver a text message to the phone' },
];

export function unavailable(feature: UnavailableFeature): Dm2qError {
  return new Dm2qError('FEATURE_UNAVAILABLE_SELF_HOSTED', `\`${feature.name}\` is unavailable. ${REASON[feature.kind]}`, {
    feature: feature.name, category: feature.kind, edition: 'self-hosted',
  });
}

export const AVAILABLE: readonly { area: string; needs: string; features: string[] }[] = [
  { area: 'Screen and input', needs: 'control socket', features: ['screenshot', 'tap', 'swipe', 'long press', 'power and volume keys'] },
  { area: 'Sensors', needs: 'control socket', features: ['tilt', 'accel', 'gyro', 'mag', 'pressure', 'light', 'proximity'] },
  { area: 'Snapshots', needs: 'control socket', features: ['save', 'restore', 'list'] },
  { area: 'Statistics', needs: 'control socket', features: ['display latency statistics'] },
  { area: 'Text and navigation', needs: 'adb', features: ['text input', 'home, back, recents and other Android keys'] },
  { area: 'Apps, files and shell', needs: 'adb', features: ['shell', 'install (single and split APKs)', 'push', 'pull', 'ls', 'rm', 'logcat', 'UI tree'] },
  { area: 'Local instance', needs: 'emulator checkout or docker compose', features: ['start', 'stop', 'phones', 'open', 'boards', 'doctor'] },
  { area: 'Coding agents', needs: 'nothing', features: ['MCP server on stdio', 'connect for Claude Code, Codex, Cursor and Antigravity'] },
];

export function capabilities() {
  const describe = (feature: UnavailableFeature) => ({ name: feature.name, category: feature.kind, summary: feature.summary });
  return {
    edition: 'self-hosted',
    available: AVAILABLE,
    unavailable: {
      code: 'FEATURE_UNAVAILABLE_SELF_HOSTED',
      reasons: REASON,
      commands: UNAVAILABLE_COMMANDS.map(describe),
      tools: UNAVAILABLE_TOOLS.map(describe),
    },
  };
}
