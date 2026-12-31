// `virtual connect`: adds the stdio MCP server to the settings of coding agents and installs SKILL.md for them, and takes both out again.
// Every change is computed before the first file is written. A file that does not parse is left alone.
import { copyFileSync, existsSync, mkdirSync, readFileSync, realpathSync, renameSync, rmdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { fileURLToPath } from 'node:url';
import { adbPath } from './adb.js';
import { findProgram, type Context } from './context.js';
import { formatEndpoint, parseEndpoint } from './control.js';
import { Dm2qError, usage } from './errors.js';

export const SERVER_NAME = 'virtual';
/** What earlier versions called the entry. `connect` renames it. */
const OLD_NAME = 'dm2q';
export const CLIENTS = ['claude-code', 'codex', 'cursor', 'antigravity'] as const;
export type Client = (typeof CLIENTS)[number];
const LABEL: Record<Client, string> = { 'claude-code': 'Claude Code', codex: 'Codex', cursor: 'Cursor', antigravity: 'Antigravity' };
const PROGRAM: Record<Client, string> = { 'claude-code': 'claude', codex: 'codex', cursor: 'cursor', antigravity: 'agy' };
/** Longer than saving a snapshot may take. */
const TOOL_TIMEOUT_SEC = 420;

export function parseClient(name: string): Client {
  if (name === 'claude') return 'claude-code';
  if (!(CLIENTS as readonly string[]).includes(name)) throw usage(`Unknown coding agent. Choose from: ${CLIENTS.join(', ')}.`);
  return name as Client;
}

export function configPath(ctx: Context, client: Client): string {
  switch (client) {
    case 'claude-code': return join(ctx.env.CLAUDE_CONFIG_DIR || ctx.home, '.claude.json');
    case 'codex': return join(ctx.env.CODEX_HOME || join(ctx.home, '.codex'), 'config.toml');
    case 'cursor': return join(ctx.home, '.cursor/mcp.json');
    case 'antigravity': return join(ctx.home, '.gemini/config/mcp_config.json');
  }
}
/** Claude Code has a directory of its own. The others share one. */
export function skillPath(ctx: Context, client: Client): string {
  const dir = client === 'claude-code' ? ctx.env.CLAUDE_CONFIG_DIR || join(ctx.home, '.claude') : join(ctx.home, '.agents');
  return join(dir, 'skills', SERVER_NAME, 'SKILL.md');
}
function detected(ctx: Context): Client[] {
  return CLIENTS.filter(client => {
    const path = configPath(ctx, client);
    return existsSync(path) || (dirname(path) !== ctx.home && existsSync(dirname(path))) || !!findProgram(ctx, PROGRAM[client]);
  });
}

const MAIN = fileURLToPath(new URL('./main.js', import.meta.url));
const SKILL = fileURLToPath(new URL('../SKILL.md', import.meta.url));

export interface Entry { command: string; args: string[]; env: Record<string, string> }
/** Absolute paths, as desktop apps read neither the shell's PATH nor its variables. */
export function serverEntry(ctx: Context): Entry {
  const adb = adbPath(ctx);
  const env: Record<string, string> = {
    ...(ctx.root && { DM2Q_HOME: ctx.root }),
    ...(ctx.controlSocket !== undefined && { DM2Q_CONTROL_SOCKET: formatEndpoint(parseEndpoint(ctx.controlSocket)) }),
    ...(ctx.adbSerialSet && { DM2Q_ADB_SERIAL: ctx.adbSerial }),
    ...(ctx.sharedDir && { DM2Q_SHARED_DIR: `${ctx.sharedDir.host}:${ctx.sharedDir.guest}` }),
    ...(ctx.env.DM2Q_STATE_DIR && { DM2Q_STATE_DIR: ctx.stateDir }),
    ...(adb && { DM2Q_ADB: adb }),
  };
  return { command: process.execPath, args: [MAIN, 'mcp'], env };
}

/** Many programs have a dist/main.js, and another one may also call its server "virtual". So the path has to be this package's. */
const isOurs = (command: unknown, args: unknown): boolean => {
  if (typeof command !== 'string' || !Array.isArray(args) || args.at(-1) !== 'mcp') return false;
  return [command, ...args.slice(0, -1)].some(word => typeof word === 'string'
    && (word === MAIN || ['virtual', 'dm2q'].includes(basename(word)) || /(?:^|\/)(?:tools\/cli|virtual-cli|dm2q-cli)\/dist\/main\.js$/.test(word)));
};

class Refused extends Dm2qError {
  constructor(path: string, reason: string) { super('CONFLICT', `${path} ${reason} Nothing was changed. \`virtual connect --print\` shows what to add by hand.`); }
}
const foreign = (path: string) => new Refused(path, `already has an MCP server "${SERVER_NAME}" that runs another program. Replace it with --force.`);

// ------------------------------------------------------------------ JSON

const jsonEntry = (client: Client, entry: Entry) => ({ ...(client === 'claude-code' && { type: 'stdio' }), ...entry });

function editJson(client: Client, path: string, text: string, entry: Entry | undefined, force: boolean): string {
  const bom = text.startsWith('\uFEFF') ? '\uFEFF' : '';
  const body = text.slice(bom.length);
  let settings: Record<string, unknown>;
  try { settings = body.trim() ? JSON.parse(body) as Record<string, unknown> : {}; } catch { throw new Refused(path, 'is not plain JSON.'); }
  const isObject = (value: unknown) => typeof value === 'object' && value !== null && !Array.isArray(value);
  if (!isObject(settings) || (settings.mcpServers !== undefined && !isObject(settings.mcpServers))) throw new Refused(path, 'does not have the expected structure.');
  const servers = { ...settings.mcpServers as Record<string, unknown> | undefined };
  const named = (name: string) => Object.hasOwn(servers, name) ? servers[name] as Record<string, unknown> | null : undefined;
  const current = named(SERVER_NAME), earlier = named(OLD_NAME);
  if (current !== undefined && !force && !isOurs(current?.command, current?.args)) throw foreign(path);
  const renamed = isOurs(earlier?.command, earlier?.args);
  if (renamed) delete servers[OLD_NAME];
  const old = current ?? (renamed ? earlier : undefined);
  if (entry) {
    // Settings that were added to our entry, such as a time limit, stay.
    const merged = { ...(isOurs(old?.command, old?.args) ? old : {}), ...jsonEntry(client, entry) };
    if (!renamed && isDeepStrictEqual(merged, old)) return text;
    servers[SERVER_NAME] = merged;
  } else {
    if (old === undefined) return text;
    delete servers[SERVER_NAME];
  }
  const indent = /^([ \t]+)\S/m.exec(body)?.[1] ?? (body.trim() && !body.trim().includes('\n') ? 0 : 2);
  return bom + JSON.stringify({ ...settings, mcpServers: servers }, null, indent) + (body.endsWith('\n') || !body ? '\n' : '');
}

// ------------------------------------------------------------------ TOML

function tomlBlock(entry: Entry): string {
  const text = JSON.stringify; // A JSON string is also a TOML basic string.
  const env = Object.entries(entry.env);
  return [
    `[mcp_servers.${SERVER_NAME}]`, `command = ${text(entry.command)}`, `args = [${entry.args.map(arg => text(arg)).join(', ')}]`,
    `tool_timeout_sec = ${TOOL_TIMEOUT_SEC}`,
    ...(env.length ? ['', `[mcp_servers.${SERVER_NAME}.env]`, ...env.map(([key, value]) => `${key} = ${text(value)}`)] : []),
  ].join('\n') + '\n';
}

/** `a."b".c` as its parts, or undefined if it is not a key. */
function tomlKey(text: string): string[] | undefined {
  const part = String.raw`(?:[A-Za-z0-9_-]+|"[^"\\]*"|'[^']*')`;
  if (!new RegExp(String.raw`^\s*${part}(?:\s*\.\s*${part})*\s*$`).test(text)) return undefined;
  return [...text.matchAll(new RegExp(part, 'g'))].map(([word]) => word.replace(/^["']|["']$/g, ''));
}

/** The tables of one server, as ranges of lines. */
function findTables(path: string, lines: string[], name: string): { from: number; to: number }[] {
  const ranges: { from: number; to: number }[] = [];
  let table: string[] = [];
  let ours: { from: number; to: number } | undefined;
  let quoteMark: string | undefined;
  const close = (end: number) => {
    if (!ours) return;
    // Comments above the next table belong to that one.
    while (end > ours.from + 1 && /^\s*(?:#.*)?$/.test(lines[end - 1]!)) end--;
    ranges.push({ from: ours.from, to: end });
    ours = undefined;
  };
  for (const [index, line] of lines.entries()) {
    if (quoteMark === undefined) {
      const header = /^\s*\[([^[\]]+)\]\s*(?:#.*)?$/.exec(line) ?? /^\s*\[\[([^[\]]+)\]\]\s*(?:#.*)?$/.exec(line);
      const key = header && tomlKey(header[1]!);
      if (key) {
        close(index);
        table = key;
        if (key[0] === 'mcp_servers' && key[1] === name) ours = { from: index, to: index };
      } else {
        const assigned = tomlKey(line.split('=', 1)[0]!);
        const full = assigned && line.includes('=') ? [...table, ...assigned] : [];
        if (!ours && full[0] === 'mcp_servers' && (full.length === 1 || full[1] === name)) throw new Refused(path, 'defines its MCP servers in a form that this program does not edit.');
      }
    }
    for (const [mark] of line.matchAll(/"""|'''/g)) quoteMark = quoteMark === undefined ? mark : quoteMark === mark ? undefined : quoteMark;
  }
  close(lines.length);
  // The table and its .env table are one block, with the empty line between them.
  return ranges.reduce<typeof ranges>((merged, range) => {
    const last = merged.at(-1);
    if (last && lines.slice(last.to, range.from).every(line => !line.trim())) last.to = range.to;
    else merged.push(range);
    return merged;
  }, []);
}

type Range = { from: number; to: number };
function runsOurs(lines: string[], ranges: Range[]): boolean {
  const own = ranges.map(({ from, to }) => lines.slice(from + 1, to).join('\n')).join('\n');
  const command = /^\s*command\s*=\s*["'](.*)["']/m.exec(own)?.[1];
  const args = [.../^\s*args\s*=\s*\[([^\]]*)\]/m.exec(own)?.[1]?.matchAll(/"([^"]*)"|'([^']*)'/g) ?? []].map(match => match[1] ?? match[2]);
  return isOurs(command, args);
}
/** The tables under the earlier name, if they are ours. */
function earlierTables(path: string, lines: string[]): Range[] {
  let ranges: Range[];
  // A form that this program does not edit is not one that it wrote.
  try { ranges = findTables(path, lines, OLD_NAME); } catch { return []; }
  return runsOurs(lines, ranges) ? ranges : [];
}

function editToml(path: string, text: string, entry: Entry | undefined, force: boolean): string {
  const lines = text.replaceAll('\r\n', '\n').split('\n');
  const current = findTables(path, lines, SERVER_NAME);
  if (current.length && !force && !runsOurs(lines, current)) throw foreign(path);
  // The block goes where the first of these tables is.
  const ranges = [...current, ...earlierTables(path, lines)];
  if (!ranges.length && !entry) return text;
  const block = entry && tomlBlock(entry);
  const kept = lines.flatMap((line, index) => {
    const range = ranges.find(({ from, to }) => index >= from && index < to);
    return !range ? [line] : block && index === ranges[0]!.from ? block.trimEnd().split('\n') : [];
  });
  let result = kept.join('\n').replace(/\n{3,}$/, '\n');
  if (block && !ranges.length) result = `${result.trimEnd()}${result.trim() ? '\n\n' : ''}${block}`;
  return text.includes('\r\n') ? result.replaceAll('\n', '\r\n') : result;
}

// ------------------------------------------------------------------ files

function writeAtomic(path: string, text: string): string | undefined {
  mkdirSync(dirname(path), { recursive: true });
  // Settings are often a link into a dotfiles directory. The link stays.
  const target = existsSync(path) ? realpathSync(path) : path;
  const mode = existsSync(target) ? statSync(target).mode & 0o777 : 0o600;
  const backup = existsSync(target) ? `${target}.dm2q-backup` : undefined;
  if (backup) copyFileSync(target, backup);
  const temporary = `${target}.dm2q-${process.pid}.tmp`;
  try {
    writeFileSync(temporary, text, { mode, flag: 'wx' });
    renameSync(temporary, target);
  } catch (error) { rmSync(temporary, { force: true }); throw error; }
  return backup;
}

// ------------------------------------------------------------------ skill

/** In every version of SKILL.md. Tells ours from another skill with the same name. */
const SKILL_MARK = '<!-- virtualone-self-hosted-skill -->';

export interface SkillResult { path: string; labels: string[]; change: 'add' | 'update' | 'remove' | 'none' | 'kept-foreign' | 'kept-in-use'; written: boolean; backup?: string }
interface SkillPlan { path: string; labels: string[]; change: SkillResult['change']; foreign: boolean }

function planSkill(path: string, labels: string[], text: string, inUse: boolean, options: ConnectOptions): SkillPlan {
  const before = existsSync(path) ? readFileSync(path, 'utf8') : undefined;
  const foreign = before !== undefined && !before.includes(SKILL_MARK);
  const change = ((): SkillResult['change'] => {
    // A link to the file of this package is up to date, and not ours to delete.
    if (before !== undefined && realpathSync(path) === realpathSync(SKILL)) return 'none';
    if (options.remove && before === undefined) return 'none';
    if (foreign && !options.force) return 'kept-foreign';
    if (options.remove) return inUse ? 'kept-in-use' : 'remove';
    return before === undefined ? 'add' : before === text ? 'none' : 'update';
  })();
  return { path, labels, change, foreign };
}

function applySkill({ path, labels, change, foreign }: SkillPlan, text: string): SkillResult {
  if (change === 'remove') {
    const backup = foreign ? `${path}.dm2q-backup` : undefined;
    if (backup) copyFileSync(path, backup);
    rmSync(path);
    try { rmdirSync(dirname(path)); } catch { /* It has other files. */ }
    return { path, labels, change, written: true, ...(backup !== undefined && { backup }) };
  }
  const backup = writeAtomic(path, text);
  return { path, labels, change, written: true, ...(backup !== undefined && { backup }) };
}

// ------------------------------------------------------------------ connect

export interface ConnectOptions { dryRun?: boolean; remove?: boolean; force?: boolean }
export interface ConnectResult { client: Client; label: string; path: string; change: 'add' | 'update' | 'remove' | 'none'; written: boolean; backup?: string }

/** Whether the settings of an agent have our server. Never throws. */
function isConnected(ctx: Context, client: Client): boolean {
  try {
    const path = configPath(ctx, client), text = readFileSync(path, 'utf8');
    if (client === 'codex') {
      const lines = text.split(/\r?\n/);
      return runsOurs(lines, findTables(path, lines, SERVER_NAME)) || earlierTables(path, lines).length > 0;
    }
    const servers = (JSON.parse(text.replace(/^\uFEFF/, '')) as { mcpServers?: Record<string, { command?: unknown; args?: unknown } | null> }).mcpServers ?? {};
    return [SERVER_NAME, OLD_NAME].some(name => Object.hasOwn(servers, name) && isOurs(servers[name]?.command, servers[name]?.args));
  } catch { return false; }
}

export function connect(ctx: Context, names: string[], options: ConnectOptions): { results: ConnectResult[]; skills: SkillResult[] } {
  const clients = names.length ? [...new Set(names.map(parseClient))] : detected(ctx);
  if (!clients.length) throw usage(`No coding agent was found. Name one: ${CLIENTS.join(', ')}.`);
  const entry = options.remove ? undefined : serverEntry(ctx);
  const plans = clients.map(client => {
    const path = configPath(ctx, client);
    const before = existsSync(path) ? readFileSync(path, 'utf8') : '';
    const after = client === 'codex' ? editToml(path, before, entry, !!options.force) : editJson(client, path, before, entry, !!options.force);
    const had = isConnected(ctx, client) || (client === 'codex' ? findTables(path, before.split(/\r?\n/), SERVER_NAME).length > 0
      : before.trim() !== '' && Object.hasOwn((JSON.parse(before.replace(/^\uFEFF/, '')) as { mcpServers?: object }).mcpServers ?? {}, SERVER_NAME));
    const change: ConnectResult['change'] = after === before ? 'none' : options.remove ? 'remove' : had ? 'update' : 'add';
    return { client, path, after, change };
  });
  const skill = readFileSync(SKILL, 'utf8');
  const skillPlans = [...new Set(clients.map(client => skillPath(ctx, client)))].map(path => {
    const users = CLIENTS.filter(client => skillPath(ctx, client) === path);
    const inUse = users.some(client => !clients.includes(client) && isConnected(ctx, client));
    return planSkill(path, users.filter(client => clients.includes(client)).map(client => LABEL[client]), skill, inUse, options);
  });

  const results = plans.map(({ client, path, after, change }) => {
    const written = change !== 'none' && !options.dryRun;
    const backup = written ? writeAtomic(path, after) : undefined;
    return { client, label: LABEL[client], path, change, written, ...(backup !== undefined && { backup }) };
  });
  const skills = skillPlans.map(plan => options.dryRun || !['add', 'update', 'remove'].includes(plan.change)
    ? { path: plan.path, labels: plan.labels, change: plan.change, written: false } : applySkill(plan, skill));
  return { results, skills };
}

/** For `connect --print`: the file to copy, and where to. */
export function printableSkills(ctx: Context, names: string[]): { source: string; path: string }[] {
  const clients = names.length ? names.map(parseClient) : [...CLIENTS];
  return [...new Set(clients.map(client => skillPath(ctx, client)))].map(path => ({ source: SKILL, path }));
}

export function printable(ctx: Context, names: string[]): { client: Client; label: string; path: string; format: 'json' | 'toml'; text: string }[] {
  const entry = serverEntry(ctx);
  return (names.length ? [...new Set(names.map(parseClient))] : [...CLIENTS]).map(client => ({
    client, label: LABEL[client], path: configPath(ctx, client), format: client === 'codex' ? 'toml' as const : 'json' as const,
    text: client === 'codex' ? tomlBlock(entry) : JSON.stringify({ mcpServers: { [SERVER_NAME]: jsonEntry(client, entry) } }, null, 2) + '\n',
  }));
}
