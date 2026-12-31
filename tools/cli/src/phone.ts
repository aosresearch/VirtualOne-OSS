// What the control socket does: screen, touch, side keys, sensors, statistics and snapshots.
import { randomBytes } from 'node:crypto';
import { mkdirSync, openSync, closeSync, readSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { join, posix } from 'node:path';
import { sendControl, type Endpoint } from './control.js';
import { controlEndpoint, type Context } from './context.js';
import { Dm2qError, usage } from './errors.js';
import { sleep } from './process.js';

export const PANEL = { width: 1080, height: 2340 } as const;
const SCREENSHOT_WAIT_MS = 10_000;
const SNAPSHOT_WAIT_MS = 300_000;
const MAX_HOLD_MS = 20_000;
const PNG_HEAD = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const PNG_TAIL = Buffer.from([0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82]);
/** The emulator writes the snapshot header last, so these first bytes mean that every file is complete. */
const SNAPSHOT_MAGIC = Buffer.from('DM2QSNAP', 'latin1');

/** Sends one command to the phone this context selects. */
export async function control(ctx: Context, line: string, timeoutMs?: number): Promise<string[]> {
  return sendControl(await controlEndpoint(ctx), line, timeoutMs);
}

function integer(value: number, name: string, min: number, max: number): number {
  if (!Number.isInteger(value) || value < min || value > max) throw usage(`${name} is a whole number from ${min} to ${max}.`);
  return value;
}
const point = (x: number, y: number) => `${integer(x, 'x', 0, PANEL.width - 1)} ${integer(y, 'y', 0, PANEL.height - 1)}`;

/** The emulator answers after the gesture ends, so the limit grows with it. */
const gestureTimeout = (ms = 0) => ms + 15_000;

export async function tap(ctx: Context, x: number, y: number, holdMs?: number): Promise<void> {
  const at = point(x, y);
  if (holdMs === undefined) await control(ctx, `tap ${at}`);
  else await control(ctx, `hold ${at} ${integer(holdMs, 'The hold time', 1, MAX_HOLD_MS)}`, gestureTimeout(holdMs));
}

export async function swipe(ctx: Context, x1: number, y1: number, x2: number, y2: number, durationMs = 300): Promise<void> {
  integer(durationMs, 'The duration', 1, MAX_HOLD_MS);
  await control(ctx, `swipe ${point(x1, y1)} ${point(x2, y2)} ${durationMs}`, gestureTimeout(durationMs));
}

export type SideKey = 'power' | 'volup' | 'voldown';
export async function pressSideKey(ctx: Context, key: SideKey, holdMs?: number): Promise<void> {
  if (holdMs !== undefined) integer(holdMs, 'The hold time', 1, MAX_HOLD_MS);
  await control(ctx, holdMs === undefined ? key : `${key} ${holdMs}`, gestureTimeout(holdMs));
}

export const SENSORS = {
  accel: { count: 3, min: -200, max: 200, unit: 'm/s²' },
  gyro: { count: 3, min: -40, max: 40, unit: 'rad/s' },
  mag: { count: 3, min: -2000, max: 2000, unit: 'µT' },
  pressure: { count: 1, min: 0, max: 1200, unit: 'hPa' },
  light: { count: 1, min: 0, max: 100_000, unit: 'lux' },
} as const;
export const SENSOR_NAMES = [...Object.keys(SENSORS), 'proximity'];

export async function setSensor(ctx: Context, sensor: string, values: (string | number)[]): Promise<string> {
  let line: string;
  if (sensor === 'proximity') {
    if (values.length !== 1 || (values[0] !== 'near' && values[0] !== 'far')) throw usage('proximity is near or far.');
    line = `proximity ${values[0]}`;
  } else {
    if (!Object.hasOwn(SENSORS, sensor)) throw usage(`Unknown sensor. Choose from: ${SENSOR_NAMES.join(', ')}.`);
    const { count, min, max, unit } = SENSORS[sensor as keyof typeof SENSORS];
    const numbers = values.map(value => typeof value === 'string' && !value.trim() ? NaN : Number(value));
    if (numbers.length !== count || numbers.some(n => !(n >= min && n <= max))) {
      throw usage(`${sensor} takes ${count === 3 ? 'X Y Z' : 'one value'} from ${min} to ${max} ${unit}.`);
    }
    // Plain decimals, without an exponent.
    line = `${sensor} ${numbers.map(n => String(Number(n.toFixed(6)))).join(' ')}`;
  }
  await control(ctx, line);
  return line;
}

const GRAVITY = 9.81;
/** Gravity as the accelerometer of a phone at rest measures it. Pitch raises the top edge, roll the left edge. */
export async function tilt(ctx: Context, pitch: number, roll: number): Promise<[number, number, number]> {
  if (![pitch, roll].every(angle => angle >= -180 && angle <= 180)) throw usage('pitch and roll are from -180 to 180 degrees.');
  const p = pitch * Math.PI / 180, r = roll * Math.PI / 180;
  // Adding 0 turns -0 into 0.
  const round = (value: number) => Number(value.toFixed(6)) + 0;
  const accel: [number, number, number] = [round(-GRAVITY * Math.sin(r) * Math.cos(p)), round(GRAVITY * Math.sin(p)), round(GRAVITY * Math.cos(r) * Math.cos(p))];
  await setSensor(ctx, 'accel', accel);
  return accel;
}

/** The report is `key=value` words. Numbers become numbers. */
export async function stats(ctx: Context): Promise<{ raw: string; values: Record<string, string | number> }> {
  const raw = (await control(ctx, 'stats')).join('\n');
  const values: Record<string, string | number> = {};
  for (const [, key, value] of raw.matchAll(/([^\s=]+)=(\S*)/g)) values[key!] = value !== '' && Number.isFinite(Number(value)) ? Number(value) : value!;
  return { raw, values };
}

// ------------------------------------------------------------------ files that the emulator writes

/** The emulator writes to its own file system. Returns the same directory under both names. */
function exchangeDir(ctx: Context, endpoint: Endpoint, name: string): { host: string; guest: string } {
  if (ctx.sharedDir) {
    const host = join(ctx.sharedDir.host, name);
    mkdirSync(host, { recursive: true });
    return { host, guest: posix.join(ctx.sharedDir.guest, name) };
  }
  if (endpoint.kind === 'tcp') {
    throw new Dm2qError('SHARED_DIR_REQUIRED',
      'Over TCP the emulator writes screenshots and snapshots to its own file system. Mount a directory into the container and name both sides: --shared-dir HOST_DIR:CONTAINER_DIR (or DM2Q_SHARED_DIR).');
  }
  const host = join(ctx.stateDir, name);
  mkdirSync(host, { recursive: true, mode: 0o700 });
  return { host, guest: host };
}

const isPng = (data: Buffer) => data.length > 45 && data.subarray(0, 8).equals(PNG_HEAD) && data.subarray(-12).equals(PNG_TAIL);

export interface Screenshot { png: Buffer; width: number; height: number }
export function asScreenshot(png: Buffer): Screenshot {
  if (!isPng(png)) throw new Dm2qError('FAILED', 'The picture is not a complete PNG.');
  return { png, width: png.readUInt32BE(16), height: png.readUInt32BE(20) };
}
export async function screenshot(ctx: Context): Promise<Screenshot> {
  const endpoint = await controlEndpoint(ctx);
  const dir = exchangeDir(ctx, endpoint, 'screenshots');
  const name = `shot-${process.pid}-${randomBytes(6).toString('hex')}.png`;
  const file = join(dir.host, name);
  try {
    await sendControl(endpoint, `screenshot ${posix.join(dir.guest, name)}`);
    // `ok` means that it was requested. The file follows.
    for (const deadline = Date.now() + SCREENSHOT_WAIT_MS; ;) {
      let png: Buffer | undefined;
      try { png = readFileSync(file); } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw new Dm2qError('FAILED', `Cannot read the screenshot ${file}: ${(error as Error).message}`);
      }
      if (png && isPng(png)) return asScreenshot(png);
      if (Date.now() > deadline) break;
      await sleep(50);
    }
  } finally { rmSync(file, { force: true }); }
  throw new Dm2qError('TIMEOUT', `The emulator accepted the screenshot, but no picture appeared in ${dir.host}.${
    ctx.sharedDir ? ' Check that --shared-dir names the same directory on both sides.' : ''}`);
}

// ------------------------------------------------------------------ snapshots

export interface SnapshotInfo { name: string; path: string; createdAt: string; complete: boolean; bytes: number }

function snapshotName(name: string): string {
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(name)) throw usage('A snapshot name has up to 64 letters, digits, - and _.');
  return name;
}

function snapshotComplete(file: string): boolean {
  let descriptor: number;
  try { descriptor = openSync(file, 'r'); } catch { return false; }
  try {
    const head = Buffer.alloc(SNAPSHOT_MAGIC.length);
    return readSync(descriptor, head, 0, head.length, 0) === head.length && head.equals(SNAPSHOT_MAGIC);
  } finally { closeSync(descriptor); }
}

function describeSnapshot(dir: string, file: string): SnapshotInfo {
  const path = join(dir, file);
  // NAME.snap, NAME.snap.ram, NAME.snap.disk and the sidecar files of the disk.
  const bytes = readdirSync(dir).filter(other => other === file || other.startsWith(file + '.'))
    .reduce((sum, other) => sum + (statSync(join(dir, other), { throwIfNoEntry: false })?.size ?? 0), 0);
  return { name: file.slice(0, -5), path, createdAt: statSync(path).mtime.toISOString(), complete: snapshotComplete(path), bytes };
}

export async function saveSnapshot(ctx: Context, requested?: string, timeoutMs = SNAPSHOT_WAIT_MS): Promise<SnapshotInfo> {
  const name = snapshotName(requested ?? new Date().toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '-'));
  const endpoint = await controlEndpoint(ctx);
  const dir = exchangeDir(ctx, endpoint, 'snapshots');
  const file = `${name}.snap`;
  const path = join(dir.host, file);
  if (readdirSync(dir.host).some(other => other === file || other.startsWith(file + '.'))) {
    throw new Dm2qError('CONFLICT', `There already is a snapshot ${name}. Choose another name.`);
  }
  await sendControl(endpoint, `snapshot ${posix.join(dir.guest, file)}`, 60_000);
  let seen = false;
  for (const deadline = Date.now() + timeoutMs; Date.now() < deadline; await sleep(100)) {
    if (snapshotComplete(path)) return describeSnapshot(dir.host, file);
    const exists = statSync(path, { throwIfNoEntry: false }) !== undefined;
    // The emulator deletes its files when saving fails.
    if (seen && !exists) throw new Dm2qError('EMULATOR_REFUSED', `The emulator could not save the snapshot ${name}. Its log has the reason.`);
    seen ||= exists;
  }
  throw new Dm2qError('TIMEOUT', `The snapshot ${name} was not complete after ${timeoutMs / 1000} s. The emulator's log has the reason.`);
}

/** Puts the running phone back to the snapshot, with its disk. */
export async function restoreSnapshot(ctx: Context, requested: string): Promise<{ name: string; elapsedMs: number | null }> {
  const name = snapshotName(requested);
  const endpoint = await controlEndpoint(ctx);
  const dir = exchangeDir(ctx, endpoint, 'snapshots');
  if (!snapshotComplete(join(dir.host, `${name}.snap`))) throw new Dm2qError('FAILED', `There is no complete snapshot ${name}. See \`virtual snapshot list\`.`);
  const reply = await sendControl(endpoint, `rewind ${posix.join(dir.guest, `${name}.snap`)}`, 120_000);
  const elapsed = /elapsed_ms=(\d+)/.exec(reply.join('\n'));
  return { name, elapsedMs: elapsed ? Number(elapsed[1]) : null };
}

/** Works without a running emulator. */
export function listSnapshots(ctx: Context): SnapshotInfo[] {
  const dir = join(ctx.sharedDir?.host ?? ctx.stateDir, 'snapshots');
  let files: string[];
  try { files = readdirSync(dir); } catch { return []; }
  return files.filter(file => file.endsWith('.snap')).map(file => describeSnapshot(dir, file))
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

