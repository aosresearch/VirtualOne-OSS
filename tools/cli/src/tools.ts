// The MCP tools. The CLI and the MCP server share the functions behind them.
import { isAbsolute } from 'node:path';
import { capture, KEY_NAMES, pressKey } from './actions.js';
import { install, list, LOG_LEVELS, logcat, pull, push, remove, shell, typeText, uiTree } from './adb.js';
import type { Context } from './context.js';
import { usage } from './errors.js';
import { BOARDS, getPhone, phones } from './instance.js';
import { listSnapshots, PANEL, restoreSnapshot, saveSnapshot, SENSOR_NAMES, setSensor, swipe, tap, tilt } from './phone.js';
import { capabilities, unavailable, UNAVAILABLE_TOOLS } from './unavailable.js';

export interface Schema {
  type: 'object' | 'string' | 'integer' | 'number' | 'boolean' | 'array';
  description?: string;
  properties?: Record<string, Schema>;
  required?: string[];
  additionalProperties?: boolean;
  items?: Schema | { type: ('string' | 'number')[] };
  enum?: readonly string[];
  minimum?: number; maximum?: number; minItems?: number; maxItems?: number; minLength?: number; maxLength?: number;
}
type Args = Record<string, unknown>;
export type Content = { type: 'text'; text: string } | { type: 'image'; data: string; mimeType: string };
export interface ToolResult { content: Content[]; structuredContent?: Record<string, unknown>; isError?: true }
export interface Tool {
  name: string;
  description: string;
  inputSchema: Schema;
  annotations: { readOnlyHint: boolean; destructiveHint: boolean; openWorldHint: false };
  run(ctx: Context, args: Args): Promise<ToolResult>;
}

/** Checks the part of JSON Schema that the tools use. Returns the first problem. */
export function problemWith(schema: Schema, value: unknown, name = 'arguments'): string | undefined {
  switch (schema.type) {
    case 'object': {
      if (typeof value !== 'object' || value === null || Array.isArray(value)) return `${name} must be an object`;
      const properties = schema.properties ?? {};
      for (const key of schema.required ?? []) if ((value as Args)[key] === undefined) return `${key} is required`;
      for (const [key, item] of Object.entries(value)) {
        if (!Object.hasOwn(properties, key)) {
          if (schema.additionalProperties === false) return `${key} is not a known argument`;
          continue;
        }
        const problem = item === undefined ? undefined : problemWith(properties[key]!, item, key);
        if (problem) return problem;
      }
      return undefined;
    }
    case 'array': {
      if (!Array.isArray(value)) return `${name} must be a list`;
      if (value.length < (schema.minItems ?? 0) || value.length > (schema.maxItems ?? Infinity)) return `${name} has a wrong number of items`;
      const items = schema.items;
      if (!items) return undefined;
      if (Array.isArray(items.type)) {
        const types: string[] = items.type;
        return value.every(item => types.includes(typeof item)) ? undefined : `${name} has an item of a wrong type`;
      }
      return value.map((item, index) => problemWith(items as Schema, item, `${name}[${index}]`)).find(Boolean);
    }
    case 'string':
      if (typeof value !== 'string') return `${name} must be a string`;
      if (schema.enum && !schema.enum.includes(value)) return `${name} must be one of ${schema.enum.join(', ')}`;
      return value.length < (schema.minLength ?? 0) || value.length > (schema.maxLength ?? Infinity) ? `${name} has a wrong length` : undefined;
    case 'boolean': return typeof value === 'boolean' ? undefined : `${name} must be true or false`;
    default:
      if (typeof value !== 'number' || !Number.isFinite(value) || (schema.type === 'integer' && !Number.isInteger(value))) return `${name} must be ${schema.type === 'integer' ? 'a whole number' : 'a number'}`;
      return value < (schema.minimum ?? -Infinity) || value > (schema.maximum ?? Infinity) ? `${name} must be from ${schema.minimum} to ${schema.maximum}` : undefined;
  }
}

const object = (properties: Record<string, Schema> = {}, optional: string[] = []): Schema =>
  ({ type: 'object', properties, required: Object.keys(properties).filter(key => !optional.includes(key)), additionalProperties: false });
const X: Schema = { type: 'integer', minimum: 0, maximum: PANEL.width - 1, description: 'Panel pixels from the left' };
const Y: Schema = { type: 'integer', minimum: 0, maximum: PANEL.height - 1, description: 'Panel pixels from the top' };
const HOLD: Schema = { type: 'integer', minimum: 1, maximum: 20_000, description: 'How long to press, in milliseconds' };
const DEGREES: Schema = { type: 'number', minimum: -180, maximum: 180 };
const REMOTE: Schema = { type: 'string', minLength: 1, description: 'Absolute path on the phone' };
const LOCAL: Schema = { type: 'string', minLength: 1, description: 'Absolute path on this computer' };
const SNAPSHOT: Schema = { type: 'string', minLength: 1, maxLength: 64, description: 'Letters, digits, - and _' };

const READ = { readOnlyHint: true, destructiveHint: false, openWorldHint: false } as const;
const CHANGE = { readOnlyHint: false, destructiveHint: false, openWorldHint: false } as const;
const DESTROY = { readOnlyHint: false, destructiveHint: true, openWorldHint: false } as const;

const data = (value: Record<string, unknown>): ToolResult => ({ content: [{ type: 'text', text: JSON.stringify(value) }], structuredContent: value });
const MAX_TEXT = 200_000;
/** Keeps the end, where the newest lines and the errors are. */
const clip = (text: string) => text.length <= MAX_TEXT ? { text, truncated: false } : { text: text.slice(-MAX_TEXT), truncated: true };
const local = (path: unknown): string => {
  if (!isAbsolute(path as string)) throw usage('The path on this computer must be absolute.');
  return path as string;
};

const LOCAL_TOOLS: Tool[] = [
  { name: 'list_capabilities', description: 'Show what this self-hosted edition can do, and which features are unavailable in it.',
    inputSchema: object(), annotations: READ, run: async () => data(capabilities()) },
  { name: 'list_phones', description: 'List the phones that run on this computer, with their control socket, adb and viewer state.',
    inputSchema: object(), annotations: READ, run: async ctx => data({ phones: await phones(ctx) }) },
  { name: 'get_phone', description: 'Show one running phone. Without an ID it is the only one.',
    inputSchema: object({ id: { type: 'string', description: 'ID from list_phones' } }, ['id']), annotations: READ,
    run: async (ctx, { id }) => data({ phone: await getPhone(ctx, id as string | undefined) }) },
  { name: 'list_boards', description: 'List the phone models of the self-hosted edition.',
    inputSchema: object(), annotations: READ, run: async () => data({ boards: BOARDS }) },

  { name: 'screenshot', description: `Take a picture of the screen, as a PNG. Native panel pixels (${PANEL.width}x${PANEL.height}), so its coordinates go to tap and swipe as they are.`,
    inputSchema: object(), annotations: READ, run: async ctx => {
      const { png, width, height, source } = await capture(ctx);
      return { content: [{ type: 'image', data: png.toString('base64'), mimeType: 'image/png' }, { type: 'text', text: JSON.stringify({ width, height, source }) }] };
    } },
  { name: 'tap', description: 'Tap the screen, or press longer with holdMs.',
    inputSchema: object({ x: X, y: Y, holdMs: HOLD }, ['holdMs']), annotations: CHANGE,
    run: async (ctx, a) => { await tap(ctx, a.x as number, a.y as number, a.holdMs as number | undefined); return data({ ok: true }); } },
  { name: 'swipe', description: 'Swipe from one point to another.',
    inputSchema: object({ x1: X, y1: Y, x2: X, y2: Y, durationMs: { ...HOLD, description: 'Default 300' } }, ['durationMs']), annotations: CHANGE,
    run: async (ctx, a) => { await swipe(ctx, a.x1 as number, a.y1 as number, a.x2 as number, a.y2 as number, a.durationMs as number | undefined); return data({ ok: true }); } },
  { name: 'key', description: 'Press a key. power and the volume keys use the control socket, the others need adb.',
    inputSchema: object({ key: { type: 'string', enum: KEY_NAMES }, holdMs: { ...HOLD, description: 'Only for power and the volume keys' } }, ['holdMs']), annotations: CHANGE,
    run: async (ctx, a) => { await pressKey(ctx, a.key as string, a.holdMs as number | undefined); return data({ ok: true }); } },
  { name: 'press_power', description: 'Press the power button: wakes the screen or turns it off. Hold it for the power menu.',
    inputSchema: object({ holdMs: HOLD }, ['holdMs']), annotations: CHANGE,
    run: async (ctx, a) => { await pressKey(ctx, 'power', a.holdMs as number | undefined); return data({ ok: true }); } },
  { name: 'type', description: 'Type ASCII text into the focused field. A line break presses Enter. Needs adb.',
    inputSchema: object({ text: { type: 'string', minLength: 1, maxLength: 4000 } }), annotations: CHANGE,
    run: async (ctx, a) => { await typeText(ctx, a.text as string); return data({ ok: true }); } },
  { name: 'tilt', description: 'Tilt the phone, in degrees. Sets the accelerometer (m/s²): 0/0 is flat on a table with z = +9.81. A positive roll makes x negative, a positive pitch makes y positive.',
    inputSchema: object({ pitch: { ...DEGREES, description: 'Degrees, -180 to 180' }, roll: { ...DEGREES, description: 'Degrees, -180 to 180' } }), annotations: CHANGE,
    run: async (ctx, a) => data({ ok: true, accel: await tilt(ctx, a.pitch as number, a.roll as number) }) },
  { name: 'set_sensor', description: 'Set what a sensor measures: accel (m/s²), gyro (rad/s) and mag (µT) take [X, Y, Z]; pressure (hPa) and light (lux) take one value; proximity takes ["near"] or ["far"].',
    inputSchema: object({ sensor: { type: 'string', enum: SENSOR_NAMES }, values: { type: 'array', minItems: 1, maxItems: 3, items: { type: ['number', 'string'] } } }), annotations: CHANGE,
    run: async (ctx, a) => data({ ok: true, applied: await setSensor(ctx, a.sensor as string, a.values as (string | number)[]) }) },

  { name: 'snapshot', description: 'Save the running phone with its memory and disk. Returns when the snapshot is complete.',
    inputSchema: object({ name: SNAPSHOT }, ['name']), annotations: CHANGE,
    run: async (ctx, a) => data({ snapshot: await saveSnapshot(ctx, a.name as string | undefined) }) },
  { name: 'rewind', description: 'Put the running phone back to a snapshot. Everything since then is lost.',
    inputSchema: object({ name: SNAPSHOT }), annotations: DESTROY,
    run: async (ctx, a) => data({ restored: await restoreSnapshot(ctx, a.name as string) }) },
  { name: 'list_snapshots', description: 'List the saved snapshots, newest first.',
    inputSchema: object(), annotations: READ, run: async ctx => data({ snapshots: listSnapshots(ctx) }) },

  { name: 'safe_shell', description: 'Run a command line in the shell of the phone. Needs adb.',
    inputSchema: object({ command: { type: 'string', minLength: 1 }, timeoutSeconds: { type: 'integer', minimum: 1, maximum: 300, description: 'Default 60' } }, ['timeoutSeconds']), annotations: DESTROY,
    run: async (ctx, a) => {
      const result = await shell(ctx, a.command as string, (a.timeoutSeconds as number | undefined ?? 60) * 1000);
      const out = clip(result.stdout), err = clip(result.stderr);
      return data({ exitCode: result.exitCode, stdout: out.text, stderr: err.text, ...((out.truncated || err.truncated) && { truncated: true }) });
    } },
  { name: 'install_apk', description: 'Install an app from this computer: one APK, or a base APK with its splits. Needs adb.',
    inputSchema: object({ paths: { type: 'array', minItems: 1, maxItems: 100, items: LOCAL, description: 'Absolute paths of the APK files of one app' } }), annotations: CHANGE,
    run: async (ctx, a) => { const paths = (a.paths as string[]).map(local); await install(ctx, paths); return data({ installed: paths }); } },
  { name: 'push_file', description: 'Copy a file from this computer to the phone. Replaces a file with that name. Needs adb.',
    inputSchema: object({ localPath: LOCAL, remotePath: REMOTE }), annotations: DESTROY,
    run: async (ctx, a) => data({ ...await push(ctx, local(a.localPath), a.remotePath as string), remotePath: a.remotePath }) },
  { name: 'pull_file', description: 'Copy a file from the phone to this computer. Needs adb.',
    inputSchema: object({ remotePath: REMOTE, localPath: LOCAL, overwrite: { type: 'boolean', description: 'Replace a local file that exists' } }, ['overwrite']), annotations: DESTROY,
    run: async (ctx, a) => data({ ...await pull(ctx, a.remotePath as string, local(a.localPath), a.overwrite === true) }) },
  { name: 'list_files', description: 'List a directory on the phone. Needs adb.',
    inputSchema: object({ path: REMOTE }), annotations: READ, run: async (ctx, a) => data({ ...await list(ctx, a.path as string) }) },
  { name: 'rm_file', description: 'Delete one file on the phone. Needs adb.',
    inputSchema: object({ path: REMOTE }), annotations: DESTROY,
    run: async (ctx, a) => { await remove(ctx, a.path as string); return data({ removed: a.path }); } },
  { name: 'get_logcat', description: 'Read the last lines of the Android log. Needs adb.',
    inputSchema: object({ lines: { type: 'integer', minimum: 1, maximum: 10_000, description: 'Default 200' }, level: { type: 'string', enum: LOG_LEVELS, description: 'Lowest level' }, tag: { type: 'string', minLength: 1 } }, ['lines', 'level', 'tag']), annotations: READ,
    run: async (ctx, a) => { const { text, truncated } = clip(await logcat(ctx, a)); return data({ log: text, ...(truncated && { truncated }) }); } },
  { name: 'ui_tree', description: 'Read the UI elements on the screen, with text, IDs and the center to tap. Needs adb.',
    inputSchema: object({ format: { type: 'string', enum: ['nodes', 'xml'], description: 'nodes (default): elements with text or a reaction to touch. xml: the whole uiautomator dump' } }, ['format']), annotations: READ,
    run: async (ctx, a) => { const { xml, nodes } = await uiTree(ctx); return data(a.format === 'xml' ? { xml } : { nodes }); } },
];

/** Listed, so that an agent learns at once that they are missing here. They accept any arguments. */
const MISSING_TOOLS: Tool[] = UNAVAILABLE_TOOLS.map(feature => ({
  name: feature.name,
  description: `Unavailable in the self-hosted edition, always returns FEATURE_UNAVAILABLE_SELF_HOSTED: ${feature.summary}.`,
  inputSchema: { type: 'object' },
  annotations: READ,
  run: async () => { throw unavailable(feature); },
}));

export const TOOLS: readonly Tool[] = [...LOCAL_TOOLS, ...MISSING_TOOLS];
