import { spawn, type ChildProcess } from 'node:child_process';
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { createServer, type AddressInfo, type Server, type Socket } from 'node:net';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { deflateSync, crc32 } from 'node:zlib';

export const MAIN = fileURLToPath(new URL('../dist/main.js', import.meta.url));
const FAKE_ADB = fileURLToPath(new URL('./fake-adb.mjs', import.meta.url));

/** A real PNG of one color. */
export function makePng(width: number, height: number): Buffer {
  const chunk = (type: string, body: Buffer) => {
    const head = Buffer.alloc(4), tail = Buffer.alloc(4), typed = Buffer.concat([Buffer.from(type, 'latin1'), body]);
    head.writeUInt32BE(body.length);
    tail.writeUInt32BE(crc32(typed));
    return Buffer.concat([head, typed, tail]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 2, 0, 0, 0], 8);
  const pixels = deflateSync(Buffer.alloc((width * 3 + 1) * height));
  return Buffer.concat([Buffer.from('89504e470d0a1a0a', 'hex'), chunk('IHDR', header), chunk('IDAT', pixels), chunk('IEND', Buffer.alloc(0))]);
}
export const PNG = makePng(1080, 2340);

export interface Sandbox { dir: string; env: NodeJS.ProcessEnv; adbCalls(): string[][]; cleanup(): void }
/** A home directory of its own, so that no test sees or changes the real one. Short, as socket paths have a limit. */
export function sandbox(): Sandbox {
  const dir = mkdtempSync('/tmp/dm2q-');
  for (const name of ['home', 'phone', 'root/tools/macos', 'root/run-macos']) mkdirSync(join(dir, name), { recursive: true });
  const log = join(dir, 'adb.log');
  writeFileSync(log, '');
  // The PATH below has no node, so the shim names it.
  const adb = join(dir, 'fake-adb');
  writeFileSync(adb, `#!/bin/sh\nexec '${process.execPath}' '${FAKE_ADB}' "$@"\n`);
  chmodSync(adb, 0o755);
  return {
    dir,
    env: {
      PATH: '/usr/bin:/bin', HOME: join(dir, 'home'), DM2Q_HOME: join(dir, 'root'), DM2Q_ADB: adb,
      DM2Q_VIEWER_URL: 'http://127.0.0.1:9', DM2Q_HOSTLINKD_ADDR: '', FAKE_ADB_LOG: log, FAKE_ADB_FILES: join(dir, 'phone'),
    },
    adbCalls: () => readFileSync(log, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line) as string[]),
    cleanup: () => rmSync(dir, { recursive: true, force: true }),
  };
}

export interface MockEmulator { address: string; lines: string[]; close(): Promise<void> }
/**
 * Speaks the protocol of --control-socket. Like the emulator it says `ok` to a screenshot and a snapshot before the
 * files are there, renames the picture into place, and writes the header of a snapshot last.
 */
export async function mockEmulator(listen: { path: string } | { tcp: true }, options: { guestDir?: string; hostDir?: string; failSnapshots?: boolean } = {}): Promise<MockEmulator> {
  const lines: string[] = [];
  const sockets = new Set<Socket>();
  const onHost = (path: string) => options.guestDir && options.hostDir ? path.replace(options.guestDir, options.hostDir) : path;
  const saved = new Set<string>();
  const execute = (line: string): string => {
    const [verb, ...rest] = line.split(' ');
    const path = onHost(rest.join(' '));
    switch (verb) {
      case 'ping': return 'ok\n';
      case 'stats': return 'touch_n=3 touch_ms=4.25 state=idle\nok\n';
      case 'screenshot':
        setTimeout(() => { writeFileSync(`${path}.partial`, PNG); renameSync(`${path}.partial`, path); }, 60);
        return 'ok\n';
      case 'snapshot':
        writeFileSync(path, Buffer.alloc(64));
        if (options.failSnapshots) { setTimeout(() => rmSync(path), 300); return 'ok\n'; }
        setTimeout(() => {
          writeFileSync(`${path}.ram`, Buffer.alloc(1000));
          writeFileSync(`${path}.disk`, Buffer.alloc(2000));
          const head = Buffer.alloc(64);
          head.writeBigUInt64LE(0x50414E5351324D44n); // FILE_MAGIC of the emulator
          writeFileSync(path, head);
          saved.add(path);
        }, 250);
        return 'ok\n';
      case 'rewind': return saved.has(path) ? 'elapsed_ms=42\nok\n' : 'error: rewind failed\n';
      case 'proximity': return /^(near|far)$/.test(rest[0] ?? '') ? 'ok\n' : 'error: unknown command\n';
      case 'power': case 'volup': case 'voldown': return 'ok\n';
      case 'pressure': case 'light': return rest.length === 1 ? 'ok\n' : 'error: unknown command\n';
      case 'tap': return rest.length === 2 ? 'ok\n' : 'error: unknown command\n';
      case 'hold': case 'accel': case 'gyro': case 'mag': return rest.length === 3 ? 'ok\n' : 'error: unknown command\n';
      case 'swipe': return rest.length === 5 ? 'ok\n' : 'error: unknown command\n';
      default: return 'error: unknown command\n';
    }
  };
  const server: Server = createServer(socket => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket)).on('error', () => {});
    let pending = '';
    socket.on('data', chunk => {
      pending += chunk.toString();
      for (let end = pending.indexOf('\n'); end >= 0; end = pending.indexOf('\n')) {
        const line = pending.slice(0, end);
        pending = pending.slice(end + 1);
        lines.push(line);
        // In two parts, as a stream may deliver them.
        const reply = execute(line);
        socket.write(reply.slice(0, 1));
        setTimeout(() => { if (!socket.destroyed) socket.write(reply.slice(1)); }, 5);
      }
    });
  });
  await new Promise<void>(done => { if ('path' in listen) server.listen(listen.path, done); else server.listen(0, '127.0.0.1', done); });
  return {
    address: 'path' in listen ? listen.path : `127.0.0.1:${(server.address() as AddressInfo).port}`,
    lines,
    close: () => new Promise(done => { for (const socket of sockets) socket.destroy(); server.close(() => done()); }),
  };
}

export interface CliResult { code: number; stdout: string; stderr: string; json: any }
export function cli(env: NodeJS.ProcessEnv, ...args: string[]): Promise<CliResult> {
  return new Promise((done, fail) => {
    const child = spawn(process.execPath, [MAIN, ...args], { env, cwd: env.HOME!, stdio: ['ignore', 'pipe', 'pipe'] });
    const out: Buffer[] = [], err: Buffer[] = [];
    child.stdout.on('data', chunk => out.push(chunk as Buffer));
    child.stderr.on('data', chunk => err.push(chunk as Buffer));
    child.once('error', fail);
    child.once('close', code => {
      const stdout = Buffer.concat(out).toString(), stderr = Buffer.concat(err).toString();
      let json: unknown;
      if (args.slice(0, args.includes('--') ? args.indexOf('--') : undefined).includes('--json')) {
        try { json = JSON.parse(stdout); } catch { return fail(new Error(`Not one JSON object: ${stdout}\n${stderr}`)); }
      }
      done({ code: code ?? -1, stdout, stderr, json });
    });
  });
}

/** Runs independent checks a few at a time. */
export async function each<T>(items: readonly T[], check: (item: T) => Promise<void>): Promise<void> {
  const queue = [...items];
  await Promise.all(Array.from({ length: 4 }, async () => { for (let item = queue.shift(); item !== undefined; item = queue.shift()) await check(item); }));
}

/** A client of a live `virtual mcp` process. */
export class McpClient {
  readonly child: ChildProcess;
  readonly #answers = new Map<number, (message: any) => void>();
  readonly unexpected: string[] = [];
  #next = 1;
  constructor(env: NodeJS.ProcessEnv, args: string[] = []) {
    this.child = spawn(process.execPath, [MAIN, 'mcp', ...args], { env, cwd: env.HOME!, stdio: ['pipe', 'pipe', 'inherit'] });
    createInterface({ input: this.child.stdout! }).on('line', line => {
      let message: any;
      try { message = JSON.parse(line); } catch { this.unexpected.push(line); return; }
      const answer = this.#answers.get(message.id);
      if (answer && message.jsonrpc === '2.0') { this.#answers.delete(message.id); answer(message); } else this.unexpected.push(line);
    });
  }
  raw(line: string): void { this.child.stdin!.write(line + '\n'); }
  notify(method: string, params: object = {}): void { this.raw(JSON.stringify({ jsonrpc: '2.0', method, params })); }
  request(method: string, params: object = {}): Promise<any> {
    const id = this.#next++;
    return new Promise((done, fail) => {
      const timer = setTimeout(() => fail(new Error(`No answer to ${method}`)), 20_000);
      this.#answers.set(id, message => { clearTimeout(timer); done(message); });
      this.raw(JSON.stringify({ jsonrpc: '2.0', id, method, params }));
    });
  }
  async call(name: string, args: object = {}): Promise<any> {
    const { result, error } = await this.request('tools/call', { name, arguments: args });
    if (error) throw new Error(JSON.stringify(error));
    return result;
  }
  close(): Promise<number | null> {
    return new Promise(done => { this.child.once('close', done); this.child.stdin!.end(); });
  }
}
