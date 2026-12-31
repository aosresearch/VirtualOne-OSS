// The local instance: start, stop, phones, open, boards and doctor.
import { spawn } from 'node:child_process';
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { connect } from 'node:net';
import { basename, join, resolve } from 'node:path';
import { adbPath, adbState, resolveAdbSerial } from './adb.js';
import { COMPOSE_FILES, controlEndpoint, findProgram, liveEndpoints, phoneId, type Context } from './context.js';
import { formatEndpoint, isAlive, type Endpoint } from './control.js';
import { Dm2qError, toDm2qError, usage } from './errors.js';
import { PANEL } from './phone.js';
import { run, sleep } from './process.js';

export const BOARDS = [
  { id: 'dm2q', name: 'Samsung Galaxy S23+', model: 'SM-S916B', soc: 'Qualcomm SM8550', panel: PANEL },
] as const;

// ------------------------------------------------------------------ start and stop

type Instance = { mode: 'native'; pid: number; socket: string; log: string } | { mode: 'docker'; composeFile: string };
const instanceFile = (ctx: Context) => join(ctx.stateDir, 'instance.json');
function readInstance(ctx: Context): Instance | undefined {
  try { return JSON.parse(readFileSync(instanceFile(ctx), 'utf8')) as Instance; } catch { return undefined; }
}
function writeInstance(ctx: Context, instance: Instance): void {
  mkdirSync(ctx.stateDir, { recursive: true, mode: 0o700 });
  writeFileSync(instanceFile(ctx), JSON.stringify(instance, null, 2) + '\n', { mode: 0o600 });
}

/** Process IDs are reused, so the command line has to be the emulator's too. */
async function emulatorRuns(pid: number): Promise<boolean> {
  const listed = await run('ps', ['-ww', '-o', 'command=', '-p', String(pid)]);
  return listed.code === 0 && /dm2q-emu|run-stock\.sh/.test(listed.stdout.toString());
}

function composeFileOf(ctx: Context, named?: string): string | undefined {
  const explicit = named ?? (ctx.env.DM2Q_COMPOSE_FILE || undefined);
  if (explicit !== undefined) {
    const path = resolve(explicit);
    if (!existsSync(path)) throw usage(`There is no compose file ${path}.`);
    return path;
  }
  return ctx.root && COMPOSE_FILES.map(name => join(ctx.root!, name)).find(path => existsSync(path));
}

async function compose(ctx: Context, file: string, args: string[]): Promise<void> {
  const docker = findProgram(ctx, 'docker', ['/usr/local/bin', '/opt/homebrew/bin']);
  if (!docker) throw new Dm2qError('FAILED', 'docker was not found.');
  const result = await run(docker, ['compose', '-f', file, ...args], { timeoutMs: 900_000 });
  if (result.code !== 0) throw new Dm2qError('FAILED', `docker compose ${args[0]} failed: ${result.stderr.toString().trim().slice(-2000)}`);
}

export interface StartOptions { docker?: boolean; composeFile?: string | undefined; firmware?: string | undefined; timeoutMs?: number; extra?: string[] }
export interface StartResult { mode: 'native' | 'docker'; alreadyRunning: boolean; ready: boolean; controlSocket: string | null; pid?: number; log?: string }

export async function start(ctx: Context, options: StartOptions): Promise<StartResult> {
  const { timeoutMs = 60_000, extra = [] } = options;
  const launcher = ctx.root && join(ctx.root, 'tools/macos/run-stock.sh');
  const composeFile = composeFileOf(ctx, options.composeFile);
  const native = !options.docker && options.composeFile === undefined && process.platform === 'darwin' && !!launcher && existsSync(launcher);

  if (!native) {
    if (!composeFile) {
      throw new Dm2qError('FAILED', 'Nothing to start: no emulator checkout with tools/macos/run-stock.sh (on a Mac) and no compose file was found. Run this in the checkout, set DM2Q_HOME, or name --compose-file.');
    }
    if (options.firmware !== undefined || extra.length) throw usage('--firmware and emulator options are for the native launcher. With docker, set them in the compose file.');
    await compose(ctx, composeFile, ['up', '-d']);
    writeInstance(ctx, { mode: 'docker', composeFile });
    let live: Endpoint | undefined;
    for (const deadline = Date.now() + timeoutMs; !live && Date.now() < deadline;) {
      live = (await liveEndpoints(ctx))[0];
      if (!live) await sleep(500);
    }
    return { mode: 'docker', alreadyRunning: false, ready: !!live, controlSocket: live ? formatEndpoint(live) : null };
  }

  const firmware = options.firmware === undefined ? undefined : resolve(options.firmware);
  const socket = join(ctx.root!, 'run-macos', `${firmware === undefined ? 'stock' : basename(firmware)}.sock`);
  const endpoint: Endpoint = { kind: 'unix', path: socket };
  const known = readInstance(ctx);
  if (await isAlive(endpoint)) return { mode: 'native', alreadyRunning: true, ready: true, controlSocket: socket };
  if (known?.mode === 'native' && await emulatorRuns(known.pid)) {
    throw new Dm2qError('CONFLICT', `An emulator is already running or starting (process ${known.pid}). Its log is ${known.log}. Stop it with \`virtual stop\`.`);
  }

  mkdirSync(ctx.stateDir, { recursive: true, mode: 0o700 });
  const log = join(ctx.stateDir, 'emulator.log');
  const output = openSync(log, 'w', 0o600);
  const child = spawn('sh', [launcher!, ...(firmware === undefined ? [] : ['--firmware', firmware]), ...extra], {
    cwd: ctx.root!, detached: true, stdio: ['ignore', output, output],
  });
  closeSync(output);
  let ended: string | undefined;
  child.once('error', error => { ended = error.message; });
  child.once('exit', (code, signal) => { ended = `exit ${code ?? signal}`; });
  child.unref();
  if (child.pid !== undefined) writeInstance(ctx, { mode: 'native', pid: child.pid, socket, log });

  let ready = false;
  for (const deadline = Date.now() + timeoutMs; !ready && Date.now() < deadline;) {
    await sleep(200);
    if (ended !== undefined) {
      rmSync(instanceFile(ctx), { force: true });
      throw new Dm2qError('FAILED', `The emulator did not start (${ended}): ${readFileSync(log, 'utf8').trim().split('\n').slice(-8).join('\n')}`, { log });
    }
    ready = await isAlive(endpoint);
  }
  return { mode: 'native', alreadyRunning: false, ready, controlSocket: socket, pid: child.pid!, log };
}

export async function stop(ctx: Context, options: { force?: boolean; composeFile?: string | undefined } = {}): Promise<{ stopped: boolean; mode?: 'native' | 'docker' }> {
  const composeFile = options.composeFile === undefined ? undefined : composeFileOf(ctx, options.composeFile);
  const instance: Instance | undefined = composeFile ? { mode: 'docker', composeFile } : readInstance(ctx);
  if (instance?.mode === 'docker') {
    await compose(ctx, instance.composeFile, ['stop']);
    rmSync(instanceFile(ctx), { force: true });
    return { stopped: true, mode: 'docker' };
  }
  if (instance && await emulatorRuns(instance.pid)) {
    process.kill(instance.pid, 'SIGTERM');
    for (const deadline = Date.now() + 30_000; await emulatorRuns(instance.pid); await sleep(200)) {
      if (Date.now() < deadline) continue;
      if (!options.force) throw new Dm2qError('TIMEOUT', `The emulator (process ${instance.pid}) is still running after 30 s. \`virtual stop --force\` ends it at once, and the phone can lose data.`);
      process.kill(instance.pid, 'SIGKILL');
      break;
    }
    rmSync(instanceFile(ctx), { force: true });
    return { stopped: true, mode: 'native' };
  }
  rmSync(instanceFile(ctx), { force: true });
  if ((await liveEndpoints(ctx)).length) {
    throw new Dm2qError('FAILED', 'An emulator is running, but `virtual start` did not start it. Stop it where it was started.');
  }
  return { stopped: false };
}

// ------------------------------------------------------------------ phones

export async function viewerAnswers(ctx: Context): Promise<boolean> {
  try { await (await fetch(ctx.viewerUrl, { signal: AbortSignal.timeout(2_000), redirect: 'manual' })).body?.cancel(); return true; } catch { return false; }
}
const adbSummary = async (ctx: Context): Promise<{ state: string; serial: string }> => {
  try {
    const info = await adbState(ctx);
    return { state: info.state, serial: info.serial };
  } catch (error) {
    return { state: toDm2qError(error).code === 'ADB_NOT_FOUND' ? 'adb-not-found' : 'unknown', serial: ctx.adbSerial };
  }
};

export interface Phone {
  id: string; board: string; name: string; state: 'running';
  controlSocket: string | null;
  /** null when several phones run, as the serial number does not tell whose it is. */
  adb: { serial: string; state: string } | null;
  viewer: { url: string; reachable: boolean } | null;
}
export async function phones(ctx: Context): Promise<Phone[]> {
  const [live, adb, reachable] = await Promise.all([liveEndpoints(ctx), adbSummary(ctx), viewerAnswers(ctx)]);
  const board = { board: BOARDS[0].id, name: BOARDS[0].name, state: 'running' as const };
  const single = { adb, viewer: { url: ctx.viewerUrl, reachable } };
  // A container may publish adb and not the control socket. The default serial could be any other device.
  if (!live.length && adb.state === 'device' && ctx.adbSerialSet) return [{ id: 'adb', ...board, controlSocket: null, ...single }];
  return live.map(endpoint => ({
    id: phoneId(endpoint), ...board, controlSocket: formatEndpoint(endpoint),
    ...(live.length === 1 ? single : { adb: null, viewer: null }),
  }));
}

export async function getPhone(ctx: Context, id?: string): Promise<Phone> {
  const all = await phones(ctx);
  const phone = id === undefined && all.length === 1 ? all[0] : all.find(candidate => candidate.id === id);
  if (phone) return phone;
  if (id !== undefined) throw usage(`There is no running phone ${id}. ${all.length ? `Running: ${all.map(p => p.id).join(', ')}.` : ''}`.trim());
  // Explains why there is none, or why there are too many.
  const endpoint = await controlEndpoint(ctx);
  throw new Dm2qError('EMULATOR_UNREACHABLE', `No emulator answers on the control socket ${formatEndpoint(endpoint)}.`);
}

// ------------------------------------------------------------------ open

async function emulatorPid(ctx: Context): Promise<number | undefined> {
  const known = readInstance(ctx);
  if (known?.mode === 'native' && await emulatorRuns(known.pid)) return known.pid;
  const listed = (await run('ps', ['-axo', 'pid=,comm='])).stdout.toString().split('\n').filter(line => /(?:^|[\s/])dm2q-emu$/.test(line.trim()));
  return listed.length === 1 ? Number.parseInt(listed[0]!, 10) : undefined;
}

/** The browser viewer if it answers, otherwise the emulator's own window on a Mac. */
export async function open(ctx: Context): Promise<{ opened: 'viewer' | 'window'; url?: string; pid?: number }> {
  if (await viewerAnswers(ctx)) {
    const opener = findProgram(ctx, process.platform === 'darwin' ? 'open' : 'xdg-open', ['/usr/bin']);
    if (!opener) throw new Dm2qError('FAILED', `No program to open a browser was found. The viewer is at ${ctx.viewerUrl}`, { url: ctx.viewerUrl });
    const result = await run(opener, [ctx.viewerUrl]);
    if (result.code !== 0) throw new Dm2qError('FAILED', `The browser did not open. The viewer is at ${ctx.viewerUrl}`, { url: ctx.viewerUrl });
    return { opened: 'viewer', url: ctx.viewerUrl };
  }
  const pid = process.platform === 'darwin' ? await emulatorPid(ctx) : undefined;
  if (pid !== undefined) {
    const script = `ObjC.import('AppKit'); const app = $.NSRunningApplication.runningApplicationWithProcessIdentifier(${pid}); app.isNil() ? false : app.activateWithOptions(2)`;
    const result = await run('/usr/bin/osascript', ['-l', 'JavaScript', '-e', script]);
    if (result.code === 0 && result.stdout.toString().trim() === 'true') return { opened: 'window', pid };
  }
  throw new Dm2qError('EMULATOR_UNREACHABLE', `The viewer does not answer at ${ctx.viewerUrl}, and there is no emulator window. Set DM2Q_VIEWER_URL if the viewer is elsewhere.`);
}

// ------------------------------------------------------------------ doctor

export interface Check { name: string; status: 'ok' | 'warn' | 'fail'; detail: string; fix?: string }

function portOpen(serial: string): Promise<boolean> {
  const match = /^\[?([^\]]+?)\]?:(\d+)$/.exec(serial);
  if (!match) return Promise.resolve(false);
  return new Promise(done => {
    const socket = connect(Number(match[2]), match[1]!);
    const finish = (open: boolean) => { socket.destroy(); done(open); };
    socket.setTimeout(2_000, () => finish(false));
    socket.once('connect', () => finish(true));
    socket.once('error', () => finish(false));
  });
}

export async function doctor(ctx: Context): Promise<Check[]> {
  const builds = ['build-macos', 'build-linux', 'build'].map(dir => join(ctx.root ?? '', dir, 'dm2q-emu'));
  const emulator = ctx.env.DM2Q_EMULATOR || (ctx.root && builds.find(path => existsSync(path))) || findProgram(ctx, 'dm2q-emu');
  const composeFile = composeFileOf(ctx);
  const adb = adbPath(ctx);
  const localHostlinkd = ctx.root && join(ctx.root, 'tools', 'hostlinkd', 'bin', 'hostlinkd-dm2q');
  const hostlinkd = (localHostlinkd && existsSync(localHostlinkd) ? localHostlinkd : undefined)
    || findProgram(ctx, 'hostlinkd-dm2q') || findProgram(ctx, 'hostlinkd');

  const checkSocket = async (): Promise<Check> => {
    const name = 'control socket';
    try {
      const endpoint = await controlEndpoint(ctx);
      if (await isAlive(endpoint)) return { name, status: 'ok', detail: formatEndpoint(endpoint) };
      return { name, status: 'fail', detail: `No emulator answers on ${formatEndpoint(endpoint)}`, fix: 'Start it with `virtual start`, or correct --control-socket.' };
    } catch (error) { return { name, status: 'fail', detail: toDm2qError(error).message }; }
  };
  const activeSerial = await resolveAdbSerial(ctx);
  const checkDevice = async (): Promise<Check> => {
    const name = 'adb device';
    if (!adb) return { name, status: 'fail', detail: 'Not checked, as adb is missing' };
    try {
      const { state, serial, message } = await adbState(ctx);
      if (state === 'device') return { name, status: 'ok', detail: serial };
      return { name, status: 'fail', detail: `${serial} is ${state}${message ? `: ${message}` : ''}`,
        fix: state === 'unauthorized' ? 'Accept "Allow USB debugging?" on the phone.' : 'Run ./tools/setup-hostlinkd.sh once for automatic stealth hostlinkd, or turn on USB debugging.' };
    } catch (error) { return { name, status: 'fail', detail: toDm2qError(error).message }; }
  };
  const [socket, device, listener, viewer] = await Promise.all([checkSocket(), checkDevice(), portOpen(activeSerial), viewerAnswers(ctx)]);

  return [
    emulator && existsSync(emulator) ? { name: 'dm2q-emu', status: 'ok', detail: emulator }
      : composeFile ? { name: 'dm2q-emu', status: 'ok', detail: `From the compose file ${composeFile}` }
      : { name: 'dm2q-emu', status: 'warn', detail: 'No emulator build and no compose file were found', fix: 'Build it in the checkout, or set DM2Q_HOME. It is not needed for an emulator that already runs.' },
    adb ? { name: 'adb', status: 'ok', detail: adb }
      : { name: 'adb', status: 'fail', detail: 'adb was not found', fix: 'Install the Android platform tools, or set DM2Q_ADB.' },
    hostlinkd ? { name: 'hostlinkd', status: 'ok', detail: `${hostlinkd}; ${listener ? 'an' : 'no'} adb listener answers at ${activeSerial}` }
      : listener ? { name: 'hostlinkd', status: 'ok', detail: `Not installed here and not needed: an adb listener answers at ${activeSerial}` }
      : { name: 'hostlinkd', status: 'warn', detail: `Not installed, and no adb listener answers at ${activeSerial}`, fix: 'Run ./tools/setup-hostlinkd.sh for automatic stealth hostlinkd, or turn on USB debugging.' },
    socket,
    device,
    viewer ? { name: 'viewer', status: 'ok', detail: ctx.viewerUrl }
      : { name: 'viewer', status: 'warn', detail: `Nothing answers at ${ctx.viewerUrl}`, fix: 'The native Mac build shows its own window instead. Set DM2Q_VIEWER_URL if the viewer is elsewhere.' },
  ];
}
