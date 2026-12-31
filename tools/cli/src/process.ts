import { spawn } from 'node:child_process';
import { Dm2qError } from './errors.js';

export interface RunResult { code: number; stdout: Buffer; stderr: Buffer }
export interface RunOptions { timeoutMs?: number; maxBytes?: number; cwd?: string; env?: NodeJS.ProcessEnv }

/** Runs a program without a shell and collects its output. */
export function run(program: string, args: string[], options: RunOptions = {}): Promise<RunResult> {
  const { timeoutMs = 60_000, maxBytes = 64 * 1024 * 1024 } = options;
  return new Promise((done, fail) => {
    const child = spawn(program, args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      ...(options.cwd !== undefined && { cwd: options.cwd }),
      ...(options.env && { env: options.env }),
    });
    const chunks: { stdout: Buffer[]; stderr: Buffer[] } = { stdout: [], stderr: [] };
    let size = 0;
    let problem: Dm2qError | undefined;
    const abort = (error: Dm2qError) => {
      problem ??= error;
      child.kill('SIGKILL');
      // A grandchild may hold the pipes open; `close` would wait for it.
      child.stdout.destroy();
      child.stderr.destroy();
    };
    const timer = setTimeout(() => abort(new Dm2qError('TIMEOUT', `The command did not finish within ${timeoutMs / 1000} s.`)), timeoutMs);
    for (const name of ['stdout', 'stderr'] as const) {
      child[name].on('data', (chunk: Buffer) => {
        size += chunk.length;
        if (size > maxBytes) abort(new Dm2qError('FAILED', `The command printed more than ${maxBytes} bytes.`));
        else chunks[name].push(chunk);
      });
    }
    child.once('error', error => { clearTimeout(timer); fail(problem ?? new Dm2qError('FAILED', `Cannot run ${program}: ${error.message}`)); });
    child.once('close', code => {
      clearTimeout(timer);
      if (problem) fail(problem);
      else done({ code: code ?? 1, stdout: Buffer.concat(chunks.stdout), stderr: Buffer.concat(chunks.stderr) });
    });
  });
}

export const sleep = (ms: number): Promise<void> => new Promise(done => { setTimeout(done, ms); });
