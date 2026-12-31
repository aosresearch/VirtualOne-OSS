// MCP server on stdio: JSON-RPC 2.0, one message per line. stdout carries nothing else.
import { createInterface } from 'node:readline';
import type { Readable, Writable } from 'node:stream';
import { VERSION, type Context } from './context.js';
import { toDm2qError, usage } from './errors.js';
import { SERVER_NAME } from './connect.js';
import { problemWith, TOOLS, type ToolResult } from './tools.js';

const PROTOCOLS = ['2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05'];
const INSTRUCTIONS = 'Controls a self-hosted Android phone (Samsung Galaxy S23+) that runs on this computer. Start with list_phones. '
  + 'Look with ui_tree or screenshot, then act with tap, swipe, type and key. Save with snapshot before a risky step, and go back with rewind. list_capabilities shows what this edition does not have.';

type Id = string | number;
interface Message { jsonrpc?: unknown; id?: unknown; method?: unknown; params?: unknown }
type Response = { jsonrpc: '2.0'; id: Id | null } & ({ result: unknown } | { error: { code: number; message: string } });

export class McpServer {
  readonly #ctx: Context;
  readonly #output: Writable;
  /** Calls run one after another, as a tap has to follow the swipe before it. */
  #queue: Promise<unknown> = Promise.resolve();
  readonly #cancelled = new Set<Id>();
  readonly #waiting = new Set<Id>();

  constructor(ctx: Context, output: Writable) { this.#ctx = ctx; this.#output = output; }

  /** Ends when the input ends and every call is answered. */
  async run(input: Readable): Promise<void> {
    this.#output.on('error', () => process.exit(0)); // The client is gone.
    const open = new Set<Promise<void>>();
    for await (const line of createInterface({ input, crlfDelay: Infinity })) {
      if (!line.trim()) continue;
      const work: Promise<void> = this.#line(line).finally(() => open.delete(work));
      open.add(work);
    }
    await Promise.all(open);
  }

  async #line(line: string): Promise<void> {
    let message: unknown;
    try { message = JSON.parse(line); } catch { return this.#send(failure(null, -32700, 'Parse error')); }
    if (!Array.isArray(message)) {
      const response = await this.#handle(message as Message);
      if (response) this.#send(response);
      return;
    }
    // Protocol 2025-03-26 has batches.
    if (!message.length) return this.#send(failure(null, -32600, 'Invalid request'));
    const responses = (await Promise.all(message.map(item => this.#handle(item as Message)))).filter(response => response !== undefined);
    if (responses.length) this.#send(responses);
  }

  #send(response: Response | Response[]): void { this.#output.write(JSON.stringify(response) + '\n'); }

  async #handle(message: Message): Promise<Response | undefined> {
    if (typeof message !== 'object' || message === null || message.jsonrpc !== '2.0') return failure(null, -32600, 'Invalid request');
    const { id, method } = message;
    const params = (typeof message.params === 'object' && message.params !== null ? message.params : {}) as Record<string, unknown>;
    if (id === undefined) {
      if (method === 'notifications/cancelled' && this.#waiting.has(params.requestId as Id)) this.#cancelled.add(params.requestId as Id);
      return undefined;
    }
    if (typeof id !== 'string' && typeof id !== 'number') return failure(null, -32600, 'Invalid request');
    if (typeof method !== 'string') return 'result' in message || 'error' in message ? undefined : failure(id, -32600, 'Invalid request');
    switch (method) {
      case 'initialize': return success(id, {
        protocolVersion: PROTOCOLS.includes(params.protocolVersion as string) ? params.protocolVersion : PROTOCOLS[0],
        capabilities: { tools: {} },
        serverInfo: { name: SERVER_NAME, title: 'VirtualOne self-hosted phone', version: VERSION },
        instructions: INSTRUCTIONS,
      });
      case 'ping': return success(id, {});
      case 'tools/list': return success(id, { tools: TOOLS.map(({ run: _, ...tool }) => tool) });
      case 'tools/call': return this.#enqueue(id, params);
      default: return failure(id, -32601, `Method not found: ${method}`);
    }
  }

  async #enqueue(id: Id, params: Record<string, unknown>): Promise<Response | undefined> {
    const tool = TOOLS.find(candidate => candidate.name === params.name);
    if (!tool) return failure(id, -32602, `Unknown tool: ${String(params.name)}`);
    this.#waiting.add(id);
    const turn = this.#queue.then(async () => {
      if (this.#cancelled.has(id)) return undefined;
      const result = await this.#call(tool, params.arguments ?? {});
      return this.#cancelled.has(id) ? undefined : success(id, result);
    }).finally(() => { this.#waiting.delete(id); this.#cancelled.delete(id); });
    this.#queue = turn;
    return turn;
  }

  /** Never rejects: a failed tool is a result with isError. */
  async #call(tool: (typeof TOOLS)[number], args: unknown): Promise<ToolResult> {
    try {
      const problem = problemWith(tool.inputSchema, args);
      if (problem) throw usage(`${problem}.`);
      return await tool.run(this.#ctx, args as Record<string, unknown>);
    } catch (error) {
      const value = { error: toDm2qError(error).toJSON() };
      return { isError: true, content: [{ type: 'text', text: JSON.stringify(value) }], structuredContent: value };
    }
  }
}

const success = (id: Id, result: unknown): Response => ({ jsonrpc: '2.0', id, result });
const failure = (id: Id | null, code: number, message: string): Response => ({ jsonrpc: '2.0', id, error: { code, message } });
