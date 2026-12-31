#!/usr/bin/env node
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { capture, KEY_NAMES, pressKey } from './actions.js';
import { install, list, logcat, logcatCommand, passThrough, pull, push, remove, shell, typeText, uiTree } from './adb.js';
import { connect, printable, printableSkills, type SkillResult } from './connect.js';
import { createContext, VERSION, type Context } from './context.js';
import { Dm2qError, EXIT, toDm2qError, usage } from './errors.js';
import { BOARDS, doctor, open, phones, start, stop } from './instance.js';
import { McpServer } from './mcp.js';
import { listSnapshots, restoreSnapshot, saveSnapshot, SENSOR_NAMES, setSensor, stats, swipe, tap } from './phone.js';
import { AVAILABLE, capabilities, unavailable, UNAVAILABLE_COMMANDS, UNAVAILABLE_TOOLS } from './unavailable.js';

const HELP = `virtual ${VERSION}: a self-hosted Android phone, for people and coding agents

This computer
  virtual start [--firmware <dir>] [--docker] [--compose-file <file>] [--timeout <sec>] [-- <emulator options>]
  virtual stop [--force] [--compose-file <file>]
  virtual phones                               also: virtual status
  virtual open [--print]
  virtual boards
  virtual doctor
  virtual features                             what this edition has, and what it does not have

Screen and input
  virtual screenshot [file.png | -]
  virtual tap <x> <y> [--hold <ms>]
  virtual swipe <x1> <y1> <x2> <y2> [--duration <ms>]
  virtual key <name> [--hold <ms>]
  virtual power [--hold <ms>]
  virtual volume <up|down> [--hold <ms>]
  virtual home
  virtual back
  virtual text <text>
  virtual sensor <accel|gyro|mag> <x> <y> <z>
  virtual sensor <pressure|light> <value>
  virtual sensor proximity <near|far>
  virtual stats

Snapshots
  virtual snapshot save [name]
  virtual snapshot restore <name>
  virtual snapshot list

Apps, files and shell (with adb)
  virtual shell [--timeout <sec>] [-- <command>]
  virtual install <app.apk> [split.apk ...]
  virtual push <local> <remote>
  virtual pull <remote> [local] [--force]
  virtual ls <path>
  virtual rm <path> [--recursive]
  virtual logcat [--lines <n>] [--level <V|D|I|W|E|F>] [--tag <tag>] [--follow]
  virtual ui-tree [--xml]

Coding agents
  virtual connect [claude-code|codex|cursor|antigravity ...] [--dry-run | --print] [--remove] [--force]
  virtual mcp                                  MCP server on stdio, started by the agent

Every command takes:
  --json                                    one JSON object on stdout
  --control-socket <path | host:port>       default: the running emulator (DM2Q_CONTROL_SOCKET)
  --adb-serial <serial>                     default: 127.0.0.1:5555 (DM2Q_ADB_SERIAL)
  --shared-dir <dir>[:<container dir>]      where a containerized emulator puts pictures and snapshots (DM2Q_SHARED_DIR)

Exit codes: 0 ok, 1 failure, 2 usage, 3 emulator or adb unreachable, 4 unavailable in this edition.
\`virtual shell\` returns the code of its command.
`;

type Flags = Record<string, string | boolean | undefined>;
/** What a command prints: an object for --json, and text for people. */
interface Output { json: Record<string, unknown>; text: string; code?: number }
interface Command {
  args: [min: number, max: number];
  flags?: Record<string, 'boolean' | 'string'>;
  /** Takes everything after `--` as it is. */
  rest?: true;
  run(ctx: Context, args: string[], flags: Flags, rest: string[]): Promise<Output | number>;
}

function numberFlag(flags: Flags, name: string, min: number, max: number): number | undefined {
  const text = flags[name];
  if (text === undefined) return undefined;
  const value = typeof text === 'string' && text.trim() ? Number(text) : NaN;
  if (!Number.isInteger(value) || value < min || value > max) throw usage(`--${name} is a whole number from ${min} to ${max}.`);
  return value;
}
const hold = (flags: Flags) => numberFlag(flags, 'hold', 1, 20_000);
const coordinate = (text: string): number => /^\d{1,5}$/.test(text) ? Number(text) : NaN;
const text = (flag: Flags[string]) => typeof flag === 'string' ? flag : undefined;
const done = (message: string, json: Record<string, unknown> = {}): Output => ({ json: { ok: true, ...json }, text: message });
const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 's'}`;
function table(rows: string[][]): string {
  const widths = rows[0]!.map((_, column) => Math.max(...rows.map(row => row[column]!.length)));
  return rows.map(row => row.map((cell, column) => column === row.length - 1 ? cell : cell.padEnd(widths[column]!)).join('  ').trimEnd()).join('\n');
}
const size = (bytes: number) => bytes < 1024 ? `${bytes} B` : bytes < 1024 ** 2 ? `${(bytes / 1024).toFixed(1)} KiB` : bytes < 1024 ** 3 ? `${(bytes / 1024 ** 2).toFixed(1)} MiB` : `${(bytes / 1024 ** 3).toFixed(1)} GiB`;

const listPhones: Command = { args: [0, 0], run: async ctx => {
  const running = await phones(ctx);
  return { json: { phones: running }, text: running.length
    ? table([['ID', 'PHONE', 'CONTROL SOCKET', 'ADB', 'VIEWER'], ...running.map(phone => [phone.id, phone.name, phone.controlSocket ?? '-',
      phone.adb ? `${phone.adb.serial} (${phone.adb.state})` : '-', phone.viewer?.reachable ? phone.viewer.url : '-'])])
    : 'No phone is running. Start one with `virtual start`.' };
} };
const keyCommand = (key: string, holdable: boolean): Command => ({
  args: [0, 0], ...(holdable && { flags: { hold: 'string' as const } }),
  run: async (ctx, _, flags) => { await pressKey(ctx, key, hold(flags)); return done(`Pressed ${key}.`, { key }); },
});

const COMMANDS: Record<string, Command> = {
  start: { args: [0, 0], rest: true, flags: { firmware: 'string', docker: 'boolean', 'compose-file': 'string', timeout: 'string' }, run: async (ctx, _, flags, rest) => {
    const seconds = numberFlag(flags, 'timeout', 1, 3600);
    const result = await start(ctx, { docker: !!flags.docker, composeFile: text(flags['compose-file']), firmware: text(flags.firmware), extra: rest, ...(seconds !== undefined && { timeoutMs: seconds * 1000 }) });
    return { json: { ...result }, code: result.ready ? EXIT.ok : EXIT.failure, text: [
      result.alreadyRunning ? 'The emulator is already running.' : result.ready ? 'The emulator is running. Android may still be starting.'
        : result.mode === 'docker' && ctx.controlSocket === undefined ? 'The container was started, but no control socket was found. Name it with --control-socket.'
        : 'The emulator was started, but its control socket does not answer yet.',
      ...(result.controlSocket ? [`Control socket: ${result.controlSocket}`] : []), ...(result.log ? [`Log: ${result.log}`] : []),
    ].join('\n') };
  } },
  stop: { args: [0, 0], flags: { force: 'boolean', 'compose-file': 'string' }, run: async (ctx, _, flags) => {
    const result = await stop(ctx, { force: !!flags.force, composeFile: text(flags['compose-file']) });
    return { json: result, text: result.stopped ? 'The emulator was stopped.' : 'No emulator is running.' };
  } },
  phones: listPhones,
  status: listPhones,
  open: { args: [0, 0], flags: { print: 'boolean' }, run: async (ctx, _, flags) => {
    if (flags.print) return { json: { url: ctx.viewerUrl }, text: ctx.viewerUrl };
    const result = await open(ctx);
    return { json: result, text: result.opened === 'viewer' ? `Opened ${result.url}` : 'Brought the emulator window to the front.' };
  } },
  boards: { args: [0, 0], run: async () => ({ json: { boards: BOARDS },
    text: table([['BOARD', 'PHONE', 'MODEL', 'CHIP', 'SCREEN'], ...BOARDS.map(b => [b.id, b.name, b.model, b.soc, `${b.panel.width}x${b.panel.height}`])]) }) },
  doctor: { args: [0, 0], run: async ctx => {
    const checks = await doctor(ctx);
    const failed = checks.filter(check => check.status === 'fail').length;
    return { json: { ok: !failed, checks }, code: failed ? EXIT.failure : EXIT.ok,
      text: [...checks.map(check => `${check.status.toUpperCase().padEnd(4)}  ${check.name}: ${check.detail}${check.fix ? `\n      ${check.fix}` : ''}`),
        '', failed ? `${plural(failed, 'check')} failed.` : 'Everything needed works.'].join('\n') };
  } },
  features: { args: [0, 0], run: async () => ({ json: capabilities(), text: [
    'Available', ...AVAILABLE.map(({ area, needs, features }) => `  ${area} (needs ${needs}): ${features.join(', ')}`),
    '', 'Unavailable in the self-hosted edition (FEATURE_UNAVAILABLE_SELF_HOSTED)',
    ...UNAVAILABLE_COMMANDS.map(f => `  virtual ${f.name}: ${f.summary}`), ...UNAVAILABLE_TOOLS.map(f => `  MCP tool ${f.name}: ${f.summary}`),
  ].join('\n') }) },

  screenshot: { args: [0, 1], run: async (ctx, [file]) => {
    const { png, width, height, source } = await capture(ctx);
    if (file === '-') { process.stdout.write(png); return EXIT.ok; }
    const path = resolve(file ?? `dm2q-${new Date().toISOString().slice(0, 23).replace(/[-:.]/g, '').replace('T', '-')}.png`);
    writeFileSync(path, png);
    return done(`Saved ${path} (${width}x${height}${source === 'adb' ? ', taken with adb' : ''}).`, { path, width, height, bytes: png.length, source });
  } },
  tap: { args: [2, 2], flags: { hold: 'string' }, run: async (ctx, [x, y], flags) => {
    await tap(ctx, coordinate(x!), coordinate(y!), hold(flags));
    return done(`Tapped ${x} ${y}.`);
  } },
  swipe: { args: [4, 4], flags: { duration: 'string' }, run: async (ctx, args, flags) => {
    const [x1, y1, x2, y2] = args.map(coordinate) as [number, number, number, number];
    await swipe(ctx, x1, y1, x2, y2, numberFlag(flags, 'duration', 1, 20_000));
    return done(`Swiped from ${x1} ${y1} to ${x2} ${y2}.`);
  } },
  key: { args: [1, 1], flags: { hold: 'string' }, run: async (ctx, [name], flags) => {
    await pressKey(ctx, name!, hold(flags));
    return done(`Pressed ${name}.`, { key: name });
  } },
  power: keyCommand('power', true),
  home: keyCommand('home', false),
  back: keyCommand('back', false),
  volume: { args: [1, 1], flags: { hold: 'string' }, run: async (ctx, [direction], flags) => {
    if (direction !== 'up' && direction !== 'down') throw usage('The volume goes up or down.');
    await pressKey(ctx, `volume_${direction}`, hold(flags));
    return done(`Pressed volume ${direction}.`, { key: `volume_${direction}` });
  } },
  text: { args: [0, 999], rest: true, run: async (ctx, args, _, rest) => { await typeText(ctx, [...args, ...rest].join(' ')); return done('Typed the text.'); } },
  sensor: { args: [2, 4], run: async (ctx, [name, ...values]) => { const applied = await setSensor(ctx, name!, values); return done(`Set ${applied}.`, { applied }); } },
  stats: { args: [0, 0], run: async ctx => { const { raw, values } = await stats(ctx); return { json: { stats: values, raw }, text: raw || 'No statistics yet.' }; } },

  snapshot: { args: [1, 2], run: async (ctx, [action, name]) => {
    if (action === 'save') {
      const snapshot = await saveSnapshot(ctx, name);
      return done(`Saved the snapshot ${snapshot.name} (${size(snapshot.bytes)}) in ${snapshot.path}`, { snapshot });
    }
    if (action === 'restore' && name !== undefined) {
      const restored = await restoreSnapshot(ctx, name);
      return done(`The phone is back at the snapshot ${name}.`, { restored });
    }
    if (action === 'list' && name === undefined) {
      const snapshots = listSnapshots(ctx);
      return { json: { snapshots }, text: snapshots.length
        ? table([['NAME', 'CREATED', 'SIZE'], ...snapshots.map(s => [s.name, s.createdAt, `${size(s.bytes)}${s.complete ? '' : ' (incomplete)'}`])]) : 'There are no snapshots.' };
    }
    throw usage('Use: virtual snapshot save [name] | restore <name> | list');
  } },

  shell: { args: [0, 999], rest: true, flags: { timeout: 'string' }, run: async (ctx, args, flags, rest) => {
    const command = [...args, ...rest].join(' ');
    const seconds = numberFlag(flags, 'timeout', 1, 86_400);
    if (!command) {
      if (flags.json) throw usage('With --json, name a command: virtual shell --json -- <command>');
      return passThrough(ctx, ['shell']);
    }
    const result = await shell(ctx, command, seconds === undefined ? undefined : seconds * 1000);
    if (flags.json) return { json: { ...result }, text: '', code: result.exitCode };
    process.stdout.write(result.stdout);
    process.stderr.write(result.stderr);
    return result.exitCode;
  } },
  install: { args: [1, 100], run: async (ctx, apks) => { await install(ctx, apks); return done(`Installed ${apks.join(', ')}.`, { installed: apks }); } },
  push: { args: [2, 2], run: async (ctx, [from, to]) => { const result = await push(ctx, from!, to!); return done(`Copied ${from} to ${to}.`, { ...result, remotePath: to }); } },
  pull: { args: [1, 2], flags: { force: 'boolean' }, run: async (ctx, [from, to], flags) => {
    const result = await pull(ctx, from!, to, !!flags.force);
    return done(`Copied ${from} to ${result.path}.`, { ...result });
  } },
  ls: { args: [1, 1], run: async (ctx, [path]) => {
    const { entries, warning } = await list(ctx, path!);
    return { json: { path, entries, ...(warning && { warning }) }, text: [
      ...entries.map(e => `${e.mode}  ${(e.bytes === null ? '-' : String(e.bytes)).padStart(12)}  ${e.modified}  ${e.name}${e.target ? ` -> ${e.target}` : ''}`), ...(warning ? [warning] : [])].join('\n') };
  } },
  rm: { args: [1, 1], flags: { recursive: 'boolean' }, run: async (ctx, [path], flags) => { await remove(ctx, path!, !!flags.recursive); return done(`Deleted ${path}.`, { removed: path }); } },
  logcat: { args: [0, 0], flags: { lines: 'string', level: 'string', tag: 'string', follow: 'boolean' }, run: async (ctx, _, flags) => {
    const lines = numberFlag(flags, 'lines', 1, 10_000);
    const options = { ...(lines !== undefined && { lines }), ...(typeof flags.level === 'string' && { level: flags.level }), ...(typeof flags.tag === 'string' && { tag: flags.tag }) };
    if (flags.follow) {
      if (flags.json) throw usage('Use either --follow or --json.');
      return passThrough(ctx, ['shell', logcatCommand(options, true)]);
    }
    const log = await logcat(ctx, options);
    return { json: { log }, text: log.trimEnd() };
  } },
  'ui-tree': { args: [0, 0], flags: { xml: 'boolean' }, run: async (ctx, _, flags) => {
    const { xml, nodes } = await uiTree(ctx);
    if (flags.xml) return { json: { xml }, text: xml };
    return { json: { nodes }, text: nodes.map(n => `${n.center.join(' ').padEnd(10)} ${n.class.split('.').at(-1)}${n.text ? ` "${n.text}"` : ''}${n.description ? ` (${n.description})` : ''}${n.id ? ` ${n.id}` : ''}`).join('\n') };
  } },

  connect: { args: [0, 4], flags: { 'dry-run': 'boolean', print: 'boolean', remove: 'boolean', force: 'boolean' }, run: async (ctx, names, flags) => {
    if (flags.print) {
      if (flags.remove || flags['dry-run']) throw usage('--print goes with neither --remove nor --dry-run.');
      const configs = printable(ctx, names);
      const skills = printableSkills(ctx, names);
      return { json: { configs, skills }, text: [...configs.map(c => `# ${c.label}: ${c.path}\n${c.text}`),
        ...skills.map(s => `# Skill: copy ${s.source}\n#     to ${s.path}`)].join('\n').trimEnd() };
    }
    const { results, skills } = connect(ctx, names, { dryRun: !!flags['dry-run'], remove: !!flags.remove, force: !!flags.force });
    const words = { add: ['Would add virtual to', 'Added virtual to'], update: ['Would update virtual in', 'Updated virtual in'], remove: ['Would remove virtual from', 'Removed virtual from'] };
    const skillText = ({ path, labels, change, written }: SkillResult): string => {
      const what = {
        add: written ? `Installed ${path}` : `Would install ${path}`, update: written ? `Updated ${path}` : `Would update ${path}`,
        remove: written ? `Removed ${path}` : `Would remove ${path}`, none: `nothing to change in ${path}`,
        'kept-foreign': `Kept ${path}, as it is another skill with the same name. --force ${flags.remove ? 'removes' : 'replaces'} it`,
        'kept-in-use': `Kept ${path}, as another connected agent uses it`,
      };
      return `Skill for ${labels.join(', ')}: ${what[change]}`;
    };
    return { json: { dryRun: !!flags['dry-run'], results, skills }, text: [
      ...results.map(r => r.change === 'none' ? `${r.label}: nothing to change in ${r.path}` : `${r.label}: ${words[r.change][r.written ? 1 : 0]} ${r.path}`),
      ...skills.map(skillText),
      ...([...results, ...skills].some(r => r.written) ? ['Start a new session of the agent to use the change.'] : [])].join('\n') };
  } },
  mcp: { args: [0, 0], run: async ctx => { await new McpServer(ctx, process.stdout).run(process.stdin); return EXIT.ok; } },
};

const helpFor = (name: string): string => {
  const lines = HELP.split('\n').filter(line => new RegExp(`^  virtual ${name}(?: |$)`).test(line)).map(line => line.trim().replace(/ {3,}.*$/, ''));
  const more = name === 'key' ? `\nKeys: ${KEY_NAMES.join(', ')}` : name === 'sensor' ? `\nSensors: ${SENSOR_NAMES.join(', ')}` : '';
  return `Usage: ${(lines.length ? lines : [`virtual ${name}`]).join('\n       ')}${more}\n`;
};

function write(stream: NodeJS.WriteStream, line: string): void { stream.write(line.endsWith('\n') ? line : line + '\n'); }

async function dispatch(argv: string[]): Promise<Output | number> {
  const split = argv.indexOf('--');
  const own = split < 0 ? argv : argv.slice(0, split);
  const rest = split < 0 ? [] : argv.slice(split + 1);
  const GLOBAL = { json: { type: 'boolean' }, help: { type: 'boolean', short: 'h' }, version: { type: 'boolean', short: 'v' },
    'control-socket': { type: 'string' }, 'adb-serial': { type: 'string' }, 'shared-dir': { type: 'string' } } as const;

  // The command is the first word that is not a global option or its value.
  const first = parseArgs({ args: own, options: GLOBAL, strict: false, allowPositionals: true, tokens: true }).tokens.find(token => token.kind === 'positional');
  const help = { json: { help: HELP }, text: HELP };
  if (!first) {
    if (own.includes('--version') || own.includes('-v')) return { json: { version: VERSION }, text: VERSION };
    if (own.every(word => ['--json', '--help', '-h'].includes(word))) return help;
    throw usage('Name a command. See `virtual --help`.');
  }
  const words = own.toSpliced(first.index, 1);
  const name = first.value;
  // Before any check of the arguments: whatever was asked, the answer is the same.
  const missing = UNAVAILABLE_COMMANDS.find(feature => feature.name === name);
  if (missing) throw unavailable(missing);
  if (name === 'help') {
    const topic = words.find(word => !word.startsWith('-'));
    if (topic === undefined) return help;
    if (!Object.hasOwn(COMMANDS, topic)) throw usage(`Unknown command: ${topic}. See \`virtual --help\`.`);
    return { json: { help: helpFor(topic) }, text: helpFor(topic) };
  }
  if (!Object.hasOwn(COMMANDS, name)) throw usage(`Unknown command: ${name}. See \`virtual --help\`.`);
  const command = COMMANDS[name]!;

  let values: Flags;
  let positionals: string[];
  try {
    // -9.81 is a number here and not an option.
    const guarded = words.map(word => /^-\.?\d/.test(word) ? `\0${word}` : word);
    const parsed = parseArgs({ args: command.rest || split < 0 ? guarded : [...guarded, '--', ...rest], allowPositionals: true, strict: true,
      options: { ...GLOBAL, ...Object.fromEntries(Object.entries(command.flags ?? {}).map(([flag, type]) => [flag, { type }])) } });
    values = Object.fromEntries(Object.entries(parsed.values).map(([key, value]) => [key, typeof value === 'string' ? value.replace(/^\0/, '') : value as boolean]));
    positionals = parsed.positionals.map(word => word.replace(/^\0/, ''));
  } catch (error) { throw usage(`${(error as Error).message.split('. ')[0]}. See \`virtual ${name} --help\`.`); }
  if (values.help) return { json: { help: helpFor(name) }, text: helpFor(name) };
  if (positionals.length < command.args[0] || positionals.length > command.args[1]) throw usage(helpFor(name).trimEnd());
  return command.run(createContext(values as Record<string, string | undefined>), positionals, values, rest);
}

export async function main(argv: string[]): Promise<number> {
  const split = argv.indexOf('--');
  const json = (split < 0 ? argv : argv.slice(0, split)).includes('--json');
  try {
    const output = await dispatch(argv);
    if (typeof output === 'number') return output;
    if (json) write(process.stdout, JSON.stringify(output.json));
    else if (output.text) write(process.stdout, output.text);
    return output.code ?? EXIT.ok;
  } catch (error) {
    const known: Dm2qError = toDm2qError(error);
    if (json) write(process.stdout, JSON.stringify({ error: { ...known.toJSON(), exitCode: known.exitCode } }));
    else write(process.stderr, `virtual: ${known.message}${known.code === 'FEATURE_UNAVAILABLE_SELF_HOSTED' ? ` [${known.code}]\nSee \`virtual features\`.` : ''}`);
    return known.exitCode;
  }
}

process.stdout.on('error', (error: NodeJS.ErrnoException) => { if (error.code === 'EPIPE') process.exit(0); throw error; });
// exitCode and not exit(): output to a pipe may still be on its way.
process.exitCode = await main(process.argv.slice(2));
