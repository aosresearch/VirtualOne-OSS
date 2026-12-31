// Client for the emulator's --control-socket: one command per line. The answer is any number of output
// lines, then `ok` (sometimes followed by details) or `error: REASON`.
import { connect, type Socket } from 'node:net';
import { resolve } from 'node:path';
import { StringDecoder } from 'node:string_decoder';
import { Dm2qError, usage } from './errors.js';

export type Endpoint =
  | { kind: 'unix'; path: string }
  | { kind: 'tcp'; host: string; port: number };

/** Accepts a socket path, unix:PATH, HOST:PORT, [IPV6]:PORT or tcp://HOST:PORT. */
export function parseEndpoint(text: string): Endpoint {
  if (text.startsWith('unix:')) return { kind: 'unix', path: resolve(text.slice(5).replace(/^\/\/(?=\/)/, '')) };
  const tcp = /^(?:tcp:\/\/)?(?:\[([0-9a-fA-F:.]+)\]|([^/:[\]]+)):(\d{1,5})$/.exec(text);
  if (tcp) {
    const port = Number(tcp[3]);
    if (port < 1 || port > 65535) throw usage(`The control socket port ${port} is out of range.`);
    return { kind: 'tcp', host: (tcp[1] ?? tcp[2])!, port };
  }
  if (!text || text.startsWith('tcp:')) throw usage('The control socket is a socket path or HOST:PORT.');
  return { kind: 'unix', path: resolve(text) };
}

export function formatEndpoint(endpoint: Endpoint): string {
  if (endpoint.kind === 'unix') return endpoint.path;
  return `${endpoint.host.includes(':') ? `[${endpoint.host}]` : endpoint.host}:${endpoint.port}`;
}

const CONNECT_TIMEOUT_MS = 3_000;
const MAX_REPLY_BYTES = 16 * 1024 * 1024;

/** Sends one command on its own connection and returns the output lines before `ok`. */
export function sendControl(endpoint: Endpoint, line: string, timeoutMs = 30_000): Promise<string[]> {
  // A line break would smuggle in a second command.
  if (/[\r\n\0]/.test(line)) return Promise.reject(usage('A control command cannot contain line breaks.'));
  const where = formatEndpoint(endpoint);
  const verb = line.split(' ', 1)[0]!;

  return new Promise((done, fail) => {
    let socket: Socket;
    let connected = false;
    let pending = '';
    let received = 0;
    const output: string[] = [];
    const decoder = new StringDecoder('utf8');

    const finish = (error?: Dm2qError) => {
      clearTimeout(timer);
      socket.destroy();
      if (error) fail(error);
      else done(output);
    };
    const expired = () => finish(connected
      ? new Dm2qError('TIMEOUT', `The emulator did not answer \`${verb}\` within ${timeoutMs / 1000} s.`)
      : new Dm2qError('EMULATOR_UNREACHABLE', `No answer from the control socket ${where}.`));
    let timer = setTimeout(expired, Math.min(CONNECT_TIMEOUT_MS, timeoutMs));

    socket = endpoint.kind === 'unix' ? connect(endpoint.path) : connect(endpoint.port, endpoint.host);
    socket.once('connect', () => {
      connected = true;
      clearTimeout(timer);
      timer = setTimeout(expired, timeoutMs);
      socket.write(line + '\n');
    });
    socket.on('data', chunk => {
      received += chunk.length;
      if (received > MAX_REPLY_BYTES) return finish(new Dm2qError('FAILED', `The answer to \`${verb}\` is too long.`));
      pending += decoder.write(chunk);
      for (let end = pending.indexOf('\n'); end >= 0; end = pending.indexOf('\n')) {
        const reply = pending.slice(0, end).replace(/\r$/, '');
        pending = pending.slice(end + 1);
        if (reply === 'ok' || reply.startsWith('ok ')) return finish();
        if (reply.startsWith('error: ')) {
          return finish(new Dm2qError('EMULATOR_REFUSED', `The emulator refused \`${verb}\`: ${reply.slice(7)}`));
        }
        output.push(reply);
      }
    });
    socket.once('error', (error: NodeJS.ErrnoException) => finish(new Dm2qError('EMULATOR_UNREACHABLE', connected
      ? `The connection to the control socket ${where} broke (${error.code}).`
      : `No emulator is listening on the control socket ${where} (${error.code}).`)));
    socket.once('close', () => finish(new Dm2qError('EMULATOR_UNREACHABLE',
      `The control socket ${where} closed before it answered \`${verb}\`.`)));
  });
}

export async function isAlive(endpoint: Endpoint): Promise<boolean> {
  try { await sendControl(endpoint, 'ping', 2_000); return true; } catch { return false; }
}
