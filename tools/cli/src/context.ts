// Where the emulator, its files and adb are. Order: option, environment variable, discovery.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isAlive, parseEndpoint, type Endpoint } from './control.js';
import { Dm2qError, usage } from './errors.js';

export const VERSION: string = (JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')) as { version: string }).version;
export const DEFAULT_ADB_SERIAL = '127.0.0.1:5555';
export const DEFAULT_HOSTLINKD_SERIAL = '127.0.0.1:15555';
export const DEFAULT_VIEWER_URL = 'http://127.0.0.1:8080';
export const COMPOSE_FILES = ['compose.yaml', 'compose.yml', 'docker-compose.yaml', 'docker-compose.yml'];

/** A directory that this computer and the emulator both see, under two names when it is a container volume. */
export interface SharedDir { host: string; guest: string }

export interface Context {
  env: NodeJS.ProcessEnv;
  home: string;
  /** Checkout of the emulator, if one was found. */
  root: string | undefined;
  stateDir: string;
  /** Named by option or environment. Otherwise the socket is discovered. */
  controlSocket: string | undefined;
  adbSerial: string;
  adbSerialSet: boolean;
  /** Auto-detected hostlinkd listener tried when adbSerial was not explicitly set. */
  hostlinkdSerial: string | undefined;
  sharedDir: SharedDir | undefined;
  viewerUrl: string;
}

export interface GlobalOptions {
  'control-socket'?: string | undefined;
  'adb-serial'?: string | undefined;
  'shared-dir'?: string | undefined;
}

const isCheckout = (dir: string) => existsSync(join(dir, 'tools/macos/run-stock.sh')) || existsSync(join(dir, 'tools/dm2q-ctl.py'));

function findRoot(env: NodeJS.ProcessEnv, cwd: string): string | undefined {
  if (env.DM2Q_HOME) return resolve(cwd, env.DM2Q_HOME);
  // dist/ is tools/cli/dist in a checkout.
  for (const start of [cwd, dirname(fileURLToPath(import.meta.url))]) {
    for (let dir = start; ; dir = dirname(dir)) {
      if (isCheckout(dir)) return dir;
      if (dirname(dir) === dir) break;
    }
  }
  return undefined;
}

export function parseSharedDir(text: string, cwd: string): SharedDir {
  const split = text.indexOf(':/');
  const host = resolve(cwd, split < 0 ? text : text.slice(0, split));
  const guest = split < 0 ? host : text.slice(split + 1).replace(/(?<=.)\/+$/, '');
  if (!statSync(host, { throwIfNoEntry: false })?.isDirectory()) throw usage(`The shared directory ${host} does not exist.`);
  return { host, guest };
}

export function createContext(options: GlobalOptions = {}, env: NodeJS.ProcessEnv = process.env, cwd = process.cwd()): Context {
  const home = env.HOME || homedir();
  const serial = options['adb-serial'] ?? (env.DM2Q_ADB_SERIAL || undefined);
  if (serial !== undefined && !/^[\w.:[\]-]+$/.test(serial)) throw usage('That is not an adb serial number.');
  const shared = options['shared-dir'] ?? (env.DM2Q_SHARED_DIR || undefined);
  const viewerUrl = env.DM2Q_VIEWER_URL || DEFAULT_VIEWER_URL;
  if (!URL.canParse(viewerUrl) || !/^https?:$/.test(new URL(viewerUrl).protocol)) throw usage('DM2Q_VIEWER_URL is not an http URL.');
  const hostlinkdRaw = env.DM2Q_HOSTLINKD_ADDR;
  const hostlinkdSerial = hostlinkdRaw === '' ? undefined : (hostlinkdRaw || DEFAULT_HOSTLINKD_SERIAL);
  return {
    env, home,
    root: findRoot(env, cwd),
    stateDir: resolve(cwd, env.DM2Q_STATE_DIR || join(home, '.dm2q')),
    controlSocket: options['control-socket'] ?? (env.DM2Q_CONTROL_SOCKET || undefined),
    adbSerial: serial ?? DEFAULT_ADB_SERIAL,
    adbSerialSet: serial !== undefined,
    hostlinkdSerial,
    sharedDir: shared === undefined ? undefined : parseSharedDir(shared, cwd),
    viewerUrl,
  };
}

/** Sockets in the places where the launchers put them. They may be dead. */
export function socketCandidates(ctx: Context): string[] {
  const found: string[] = [];
  if (ctx.root) {
    for (const dir of ['run-macos', 'run-linux', 'run']) {
      let names: string[] = [];
      try { names = readdirSync(join(ctx.root, dir)); } catch { /* not launched from here */ }
      for (const name of names.sort()) if (name.endsWith('.sock')) found.push(join(ctx.root, dir, name));
    }
  }
  const own = join(ctx.stateDir, 'ctl.sock');
  if (existsSync(own)) found.push(own);
  return found;
}

export async function liveEndpoints(ctx: Context): Promise<Endpoint[]> {
  const all = ctx.controlSocket !== undefined
    ? [parseEndpoint(ctx.controlSocket)]
    : socketCandidates(ctx).map((path): Endpoint => ({ kind: 'unix', path }));
  const alive = await Promise.all(all.map(isAlive));
  return all.filter((_, index) => alive[index]);
}

/** The control socket to use. One that was named is returned without a check: using it gives the better error. */
export async function controlEndpoint(ctx: Context): Promise<Endpoint> {
  if (ctx.controlSocket !== undefined) return parseEndpoint(ctx.controlSocket);
  const live = await liveEndpoints(ctx);
  if (live.length > 1) {
    throw new Dm2qError('AMBIGUOUS_PHONE', 'Several emulators are running. Choose one with --control-socket.', {
      controlSockets: live.map(endpoint => (endpoint as { path: string }).path),
    });
  }
  if (!live[0]) {
    throw new Dm2qError('EMULATOR_UNREACHABLE',
      'No running emulator was found. Start one with `virtual start`, or name its control socket with --control-socket PATH or HOST:PORT.');
  }
  return live[0];
}

export const phoneId = (endpoint: Endpoint): string =>
  endpoint.kind === 'tcp' ? `${endpoint.host}-${endpoint.port}` : basename(endpoint.path, '.sock');

export function findProgram(ctx: Context, name: string, extraDirs: string[] = []): string | undefined {
  for (const dir of [...(ctx.env.PATH ?? '').split(':').filter(isAbsolute), ...extraDirs]) {
    const path = join(dir, name);
    const stat = statSync(path, { throwIfNoEntry: false });
    if (stat?.isFile() && (stat.mode & 0o111) !== 0) return path;
  }
  return undefined;
}
