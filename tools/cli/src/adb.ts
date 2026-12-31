// What adb does: shell, apps, files, log, UI tree, text and Android keys.
import { spawn } from 'node:child_process';
import { statSync } from 'node:fs';
import { connect } from 'node:net';
import { join, posix } from 'node:path';
import { findProgram, type Context } from './context.js';
import { Dm2qError, usage } from './errors.js';
import { run, type RunResult } from './process.js';

function tcpReachable(address: string, timeoutMs = 250): Promise<boolean> {
  const match = /^\[?([^\]]+?)\]?:(\d+)$/.exec(address);
  if (!match) return Promise.resolve(false);
  return new Promise(done => {
    const socket = connect(Number(match[2]), match[1]!);
    const finish = (open: boolean) => { socket.destroy(); done(open); };
    socket.setTimeout(timeoutMs, () => finish(false));
    socket.once('connect', () => finish(true));
    socket.once('error', () => finish(false));
  });
}

/** Prefer a live hostlinkd listener (127.0.0.1:15555) unless the caller explicitly named --adb-serial / DM2Q_ADB_SERIAL. */
export async function resolveAdbSerial(ctx: Context): Promise<string> {
  if (!ctx.adbSerialSet && ctx.hostlinkdSerial && await tcpReachable(ctx.hostlinkdSerial)) {
    return ctx.hostlinkdSerial;
  }
  return ctx.adbSerial;
}

export function adbPath(ctx: Context): string | undefined {
  if (ctx.env.DM2Q_ADB) return ctx.env.DM2Q_ADB;
  const sdks = [ctx.env.ANDROID_HOME, ctx.env.ANDROID_SDK_ROOT, join(ctx.home, 'Library/Android/sdk'), join(ctx.home, 'Android/Sdk')];
  return findProgram(ctx, 'adb', sdks.filter(sdk => sdk !== undefined && sdk !== '').map(sdk => join(sdk!, 'platform-tools')));
}

function requireAdb(ctx: Context): string {
  const path = adbPath(ctx);
  if (!path) throw new Dm2qError('ADB_NOT_FOUND', 'adb was not found. Install the Android platform tools, or set DM2Q_ADB to its path.');
  return path;
}

/** `state` is what adb calls it: device, offline, unauthorized. */
export async function adbState(ctx: Context): Promise<{ state: string; serial: string; message?: string }> {
  const adb = requireAdb(ctx);
  const serial = await resolveAdbSerial(ctx);
  let connectMessage = '';
  if (serial.includes(':')) {
    // Returns 0 also when it fails. get-state below decides.
    const connected = await run(adb, ['connect', serial], { timeoutMs: 15_000 });
    connectMessage = Buffer.concat([connected.stdout, connected.stderr]).toString().trim();
  }
  const result = await run(adb, ['-s', serial, 'get-state'], { timeoutMs: 15_000 });
  if (result.code === 0) return { state: result.stdout.toString().trim(), serial };
  const message = result.stderr.toString().trim() || connectMessage;
  return { state: /unauthorized/.test(message) ? 'unauthorized' : /offline/.test(message) ? 'offline' : 'not-connected', serial, message };
}

const ready = new Map<string, number>();
const READY_MS = 10_000;

async function ensureDevice(ctx: Context): Promise<{ adb: string; serial: string }> {
  const adb = requireAdb(ctx);
  const serial = await resolveAdbSerial(ctx);
  const key = `${adb}\0${serial}`;
  if ((ready.get(key) ?? 0) > Date.now()) return { adb, serial };
  const { state, message } = await adbState({ ...ctx, adbSerial: serial, adbSerialSet: true });
  if (state !== 'device') {
    throw new Dm2qError('ADB_UNREACHABLE', state === 'unauthorized'
      ? `The phone has not allowed adb from this computer. Accept "Allow USB debugging?" on its screen.`
      : `adb cannot reach the phone at ${serial}${message ? ` (${message})` : ''}. Run ./tools/setup-hostlinkd.sh once for automatic hostlinkd, or turn on USB debugging / pass --adb-serial.`,
      { adbSerial: serial, state });
  }
  ready.set(key, Date.now() + READY_MS);
  return { adb, serial };
}

async function adb(ctx: Context, args: string[], timeoutMs?: number): Promise<RunResult> {
  const { adb: bin, serial } = await ensureDevice(ctx);
  return run(bin, ['-s', serial, ...args], timeoutMs === undefined ? {} : { timeoutMs });
}

/** Like adb(), but a failure is an error. */
async function checked(ctx: Context, what: string, args: string[], timeoutMs?: number): Promise<RunResult> {
  const result = await adb(ctx, args, timeoutMs);
  if (result.code !== 0) {
    const reason = (result.stderr.toString().trim() || result.stdout.toString().trim()).slice(-2000);
    throw new Dm2qError('ADB_FAILED', `${what} failed: ${reason || `exit code ${result.code}`}`);
  }
  return result;
}

/** One word for the shell on the phone. */
export const quote = (word: string): string => `'${word.replaceAll("'", `'\\''`)}'`;

function remotePath(path: string): string {
  if (!path.startsWith('/') || path.includes('\0')) throw usage('The path on the phone must be absolute.');
  return path;
}

// ------------------------------------------------------------------ shell

export interface ShellResult { exitCode: number; stdout: string; stderr: string }
/** The command is a line for the phone's shell, as with `adb shell`. */
export async function shell(ctx: Context, command: string, timeoutMs = 60_000): Promise<ShellResult> {
  if (!command.trim()) throw usage('The command is empty.');
  const result = await adb(ctx, ['shell', command], timeoutMs);
  return { exitCode: result.code, stdout: result.stdout.toString(), stderr: result.stderr.toString() };
}

/** Hands the terminal to adb: an interactive shell, or a log that follows. */
export async function passThrough(ctx: Context, args: string[]): Promise<number> {
  const { adb: program, serial } = await ensureDevice(ctx);
  return new Promise((done, fail) => {
    const child = spawn(program, ['-s', serial, ...args], { stdio: 'inherit' });
    child.once('error', fail);
    child.once('close', code => done(code ?? 1));
  });
}

// ------------------------------------------------------------------ apps and files

const localFile = (path: string) => {
  const stat = statSync(path, { throwIfNoEntry: false });
  if (!stat) throw usage(`There is no file ${path}.`);
  return stat;
};

/** One APK, or a base APK with its splits. An installed app keeps its data. */
export async function install(ctx: Context, apks: string[]): Promise<void> {
  if (!apks.length) throw usage('Name at least one APK.');
  for (const apk of apks) {
    if (!localFile(apk).isFile() || !/\.apk$/i.test(apk)) throw usage(`${apk} is not an .apk file. Unpack bundles (.apks, .xapk) first and name all their APKs.`);
  }
  const result = await adb(ctx, [apks.length === 1 ? 'install' : 'install-multiple', '-r', ...apks.map(localArgument)], 600_000);
  const text = Buffer.concat([result.stdout, result.stderr]).toString();
  if (result.code !== 0 || /^(?:adb: )?fail/im.test(text)) {
    throw new Dm2qError('ADB_FAILED', `The installation failed: ${/Failure \[.*\]/.exec(text)?.[0] ?? (text.trim().slice(-2000) || `exit code ${result.code}`)}`);
  }
}

/** A path that adb cannot take for an option. */
const localArgument = (path: string) => path.startsWith('-') ? `./${path}` : path;

export async function push(ctx: Context, local: string, remote: string): Promise<{ bytes: number }> {
  remotePath(remote);
  const stat = localFile(local);
  await checked(ctx, 'The upload', ['push', localArgument(local), remote], 600_000);
  return { bytes: stat.isFile() ? stat.size : 0 };
}

export async function pull(ctx: Context, remote: string, local: string | undefined, force: boolean): Promise<{ path: string; bytes: number }> {
  remotePath(remote);
  const name = posix.basename(remote);
  let target = local ?? name;
  if (!target) throw usage('Name the local file.');
  if (statSync(target, { throwIfNoEntry: false })?.isDirectory()) target = join(target, name);
  if (!force && statSync(target, { throwIfNoEntry: false })) throw new Dm2qError('CONFLICT', `${target} already exists. Replace it with --force (CLI) or overwrite (MCP).`);
  await checked(ctx, 'The download', ['pull', remote, localArgument(target)], 600_000);
  return { path: target, bytes: localFile(target).size };
}

export interface FileEntry { name: string; type: 'file' | 'directory' | 'link' | 'other'; bytes: number | null; mode: string; modified: string; target?: string }
export function parseListing(text: string): FileEntry[] {
  const entries: FileEntry[] = [];
  for (const line of text.split('\n')) {
    // Device files have "major, minor" in place of the size.
    const match = /^([-dlbcps][-rwxsStT]{9})\S*\s+\d+\s+\S+\s+\S+\s+(\d+,\s*\d+|\d+)\s+(\d{4}-\d\d-\d\d \d\d:\d\d)\s(.+?)\r?$/.exec(line);
    if (!match) continue;
    const [, mode, size, modified, rest] = match as unknown as [string, string, string, string, string];
    const type = mode[0] === '-' ? 'file' : mode[0] === 'd' ? 'directory' : mode[0] === 'l' ? 'link' : 'other';
    const arrow = type === 'link' ? rest.indexOf(' -> ') : -1;
    entries.push({
      name: arrow < 0 ? rest : rest.slice(0, arrow), type, bytes: size.includes(',') ? null : Number(size), mode, modified,
      ...(arrow >= 0 && { target: rest.slice(arrow + 4) }),
    });
  }
  return entries;
}

export async function list(ctx: Context, path: string): Promise<{ entries: FileEntry[]; warning?: string }> {
  remotePath(path);
  // The slash follows a link such as /sdcard. Without it ls shows the link.
  const isDirectory = `[ -d ${quote(path)} ]`;
  const slash = quote(path.endsWith('/') ? path : `${path}/`);
  const result = await adb(ctx, ['shell', `if ${isDirectory}; then ls -lA ${slash}; else ls -ld ${quote(path)}; fi`]);
  const entries = parseListing(result.stdout.toString());
  const complaint = result.stderr.toString().trim();
  // ls also returns 1 when it could read all but one entry.
  if (result.code !== 0 && !entries.length) throw new Dm2qError('ADB_FAILED', `The listing failed: ${complaint || `exit code ${result.code}`}`);
  return { entries, ...(complaint && { warning: complaint }) };
}

export async function remove(ctx: Context, path: string, recursive = false): Promise<void> {
  if (posix.normalize(remotePath(path)).replace(/\/+$/, '') === '') throw usage('That would delete the whole file system.');
  await checked(ctx, 'The deletion', ['shell', `rm ${recursive ? '-r ' : ''}${quote(path)}`]);
}

// ------------------------------------------------------------------ log and UI

export const LOG_LEVELS = ['V', 'D', 'I', 'W', 'E', 'F'] as const;
export interface LogOptions { lines?: number; level?: string; tag?: string }
export function logcatCommand({ lines = 200, level = 'V', tag }: LogOptions, follow = false): string {
  if (!Number.isInteger(lines) || lines < 1 || lines > 10_000) throw usage('The number of lines is from 1 to 10000.');
  if (!(LOG_LEVELS as readonly string[]).includes(level)) throw usage(`The level is one of ${LOG_LEVELS.join(', ')}.`);
  if (tag !== undefined && !/^[^\s:'"*]+$/.test(tag)) throw usage('That is not a log tag.');
  const filter = tag === undefined ? quote(`*:${level}`) : `${quote(`${tag}:${level}`)} '*:S'`;
  // -T keeps reading after the last lines, -t stops.
  return `logcat -v threadtime ${follow ? '-T' : '-t'} ${lines} ${filter}`;
}
export async function logcat(ctx: Context, options: LogOptions): Promise<string> {
  return (await checked(ctx, 'logcat', ['shell', logcatCommand(options)])).stdout.toString();
}

export interface UiNode { text?: string; description?: string; id?: string; class: string; bounds: [number, number, number, number]; center: [number, number]; clickable?: true; scrollable?: true; focused?: true; checked?: true; disabled?: true }
const unescapeXml = (text: string) => text.replace(/&(?:#(\d+)|#x([0-9a-fA-F]+)|(\w+));/g, (all, decimal, hex, name: string) => {
  const code = decimal ? Number(decimal) : hex ? parseInt(hex as string, 16) : 0;
  if (code) return code <= 0x10ffff ? String.fromCodePoint(code) : all as string;
  return { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }[name] ?? all as string;
});

/** The nodes that show something or react to touch. */
export function parseUiTree(xml: string): UiNode[] {
  const nodes: UiNode[] = [];
  for (const [, attributes] of xml.matchAll(/<node\b((?:\s+[\w-]+="[^"]*")*)/g)) {
    const at: Record<string, string> = {};
    for (const [, key, value] of attributes!.matchAll(/([\w-]+)="([^"]*)"/g)) at[key!] = unescapeXml(value!);
    const box = /^\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]$/.exec(at.bounds ?? '');
    const text = at.text, description = at['content-desc'];
    if (!box || !(text || description || at.clickable === 'true' || at.scrollable === 'true')) continue;
    const [x1, y1, x2, y2] = box.slice(1).map(Number) as [number, number, number, number];
    nodes.push({
      ...(text && { text }), ...(description && { description }), ...(at['resource-id'] && { id: at['resource-id'] }),
      class: at.class ?? '', bounds: [x1, y1, x2, y2], center: [Math.floor((x1 + x2) / 2), Math.floor((y1 + y2) / 2)],
      ...(at.clickable === 'true' && { clickable: true }), ...(at.scrollable === 'true' && { scrollable: true }),
      ...(at.focused === 'true' && { focused: true }), ...(at.checked === 'true' && { checked: true }),
      ...(at.enabled === 'false' && { disabled: true }),
    });
  }
  return nodes;
}

export async function uiTree(ctx: Context): Promise<{ xml: string; nodes: UiNode[] }> {
  const file = `/data/local/tmp/dm2q-ui-${process.pid}-${Date.now()}.xml`;
  // uiautomator returns 0 when it fails, so a missing file is the sign.
  const result = await adb(ctx, ['shell', `uiautomator dump ${file} >&2; cat ${file}; code=$?; rm -f ${file}; exit $code`], 60_000);
  const xml = result.stdout.toString().trim();
  if (result.code !== 0 || !xml.includes('<hierarchy')) {
    throw new Dm2qError('ADB_FAILED', `The UI tree could not be read: ${result.stderr.toString().trim().slice(-1000) || 'no output'}`);
  }
  return { xml, nodes: parseUiTree(xml) };
}

// ------------------------------------------------------------------ text and keys

/** `input text` turns %s into a space and has no way to write that pair itself, so it is sent in two parts. */
export function textCommands(text: string): string[] {
  if (!text) throw usage('The text is empty.');
  if (text.length > 4000) throw usage('The text is longer than 4000 characters.');
  if (/[^\x20-\x7e\t\n]/.test(text)) throw usage('Android\'s `input text` can only type printable ASCII characters.');
  const commands: string[] = [];
  for (const part of text.split(/([\n\t])/)) {
    if (part === '\n') commands.push('input keyevent KEYCODE_ENTER');
    else if (part === '\t') commands.push('input keyevent KEYCODE_TAB');
    else for (const piece of part.split(/(?<=%)(?=s)/)) if (piece) commands.push(`input text ${quote(piece.replaceAll(' ', '%s'))}`);
  }
  return commands;
}
export async function typeText(ctx: Context, text: string): Promise<void> {
  await checked(ctx, 'The text input', ['shell', textCommands(text).join(' && ')]);
}

export const ANDROID_KEYS: Record<string, string> = {
  home: 'HOME', back: 'BACK', recents: 'APP_SWITCH', enter: 'ENTER', delete: 'DEL', tab: 'TAB', escape: 'ESCAPE', space: 'SPACE',
  up: 'DPAD_UP', down: 'DPAD_DOWN', left: 'DPAD_LEFT', right: 'DPAD_RIGHT', menu: 'MENU', search: 'SEARCH', wakeup: 'WAKEUP', sleep: 'SLEEP',
};
export async function pressAndroidKey(ctx: Context, key: string): Promise<void> {
  await checked(ctx, `The key ${key}`, ['shell', `input keyevent KEYCODE_${ANDROID_KEYS[key]!}`]);
}

export async function screencap(ctx: Context): Promise<Buffer> {
  return (await checked(ctx, 'screencap', ['exec-out', 'screencap', '-p'])).stdout;
}
