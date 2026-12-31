import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { inflateSync } from 'node:zlib';
import { McpClient, mockEmulator, PNG, sandbox, type MockEmulator, type Sandbox } from './harness.ts';

const LOCAL = ['list_capabilities', 'list_phones', 'get_phone', 'list_boards', 'screenshot', 'tap', 'swipe', 'key', 'press_power', 'type', 'tilt', 'set_sensor',
  'snapshot', 'rewind', 'list_snapshots', 'safe_shell', 'install_apk', 'push_file', 'pull_file', 'list_files', 'rm_file', 'get_logcat', 'ui_tree'];
const MISSING = ['acquire_phone', 'wait_phone_ready', 'release_phone', 'open_display', 'upload_file', 'list_uploads', 'delete_file',
  'trace_start', 'trace_status', 'trace_events', 'api_report', 'trace_stop', 'sms_inject'];

export function suite(transport: 'unix' | 'tcp'): void {
  describe(`virtual mcp, control socket over ${transport}`, () => {
    let box: Sandbox, emulator: MockEmulator, client: McpClient;
    before(async () => {
      box = sandbox();
      const shared = join(box.dir, 'shared');
      mkdirSync(shared);
      emulator = transport === 'unix'
        ? await mockEmulator({ path: join(box.dir, 'ctl.sock') })
        : await mockEmulator({ tcp: true }, { guestDir: '/exchange', hostDir: shared });
      client = new McpClient({ ...box.env, DM2Q_CONTROL_SOCKET: emulator.address, ...(transport === 'tcp' && { DM2Q_SHARED_DIR: `${shared}:/exchange` }) });
    });
    after(async () => { client.child.kill(); await emulator.close(); box.cleanup(); });
    const value = (result: any) => { assert.ok(!result.isError, JSON.stringify(result)); assert.deepEqual(JSON.parse(result.content[0].text), result.structuredContent); return result.structuredContent; };
    const errorOf = (result: any) => { assert.equal(result.isError, true); return JSON.parse(result.content[0].text).error; };

    test('initialize and tools/list', async () => {
      const { result } = await client.request('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'test', version: '1' } });
      assert.equal(result.protocolVersion, '2025-06-18');
      assert.deepEqual([result.serverInfo.name, result.serverInfo.title], ['virtual', 'VirtualOne self-hosted phone']);
      client.notify('notifications/initialized');
      assert.equal((await client.request('initialize', { protocolVersion: '1999-01-01' })).result.protocolVersion, '2025-11-25');
      assert.deepEqual((await client.request('ping')).result, {});
      const { tools } = (await client.request('tools/list')).result;
      assert.deepEqual(tools.map((tool: { name: string }) => tool.name), [...LOCAL, ...MISSING]);
      for (const tool of tools) {
        assert.equal(tool.inputSchema.type, 'object');
        assert.equal(/Unavailable/.test(tool.description), MISSING.includes(tool.name), tool.name);
      }
    });

    test('screenshot returns the PNG', async () => {
      const result = await client.call('screenshot');
      assert.ok(!result.isError);
      const [image, note] = result.content;
      assert.deepEqual([image.type, image.mimeType], ['image', 'image/png']);
      const png = Buffer.from(image.data, 'base64');
      assert.ok(png.equals(PNG));
      // Decodes to the pixels of the whole panel.
      const length = png.readUInt32BE(33);
      assert.equal(png.toString('latin1', 37, 41), 'IDAT');
      assert.equal(inflateSync(png.subarray(41, 41 + length)).length, (1080 * 3 + 1) * 2340);
      assert.deepEqual(JSON.parse(note.text), { width: 1080, height: 2340, source: 'control-socket' });
    });

    test('touch, buttons and sensors, in the order of the calls', async () => {
      const from = emulator.lines.length;
      const results = await Promise.all([
        client.call('tap', { x: 540, y: 1200 }), client.call('tap', { x: 1, y: 2, holdMs: 500 }), client.call('swipe', { x1: 540, y1: 2000, x2: 540, y2: 600, durationMs: 250 }),
        client.call('press_power'), client.call('key', { key: 'volume_up', holdMs: 900 }),
        client.call('set_sensor', { sensor: 'accel', values: [0, 9.81, 0] }), client.call('set_sensor', { sensor: 'proximity', values: ['far'] }),
      ]);
      results.forEach(value);
      assert.deepEqual(emulator.lines.slice(from), ['tap 540 1200', 'hold 1 2 500', 'swipe 540 2000 540 600 250', 'power', 'volup 900', 'accel 0 9.81 0', 'proximity far']);
    });

    test('tilt turns degrees into gravity', async () => {
      const from = emulator.lines.length;
      const accel = async (pitch: number, roll: number) => value(await client.call('tilt', { pitch, roll }));
      assert.deepEqual(await accel(0, 0), { ok: true, accel: [0, 0, 9.81] });
      assert.deepEqual((await accel(0, 90)).accel, [-9.81, 0, 0]);
      assert.deepEqual((await accel(90, 0)).accel, [0, 9.81, 0]);
      assert.deepEqual((await accel(0, -30)).accel, [4.905, 0, 8.495709]);
      assert.deepEqual((await accel(180, 0)).accel, [0, 0, -9.81]);
      const both = (await accel(30, 45)).accel as number[];
      assert.ok(both[0]! < 0 && both[1]! > 0 && Math.abs(Math.hypot(...both) - 9.81) < 1e-5);
      assert.deepEqual(emulator.lines.slice(from, from + 3), ['accel 0 0 9.81', 'accel -9.81 0 0', 'accel 0 9.81 0']);
    });

    test('snapshots', async () => {
      assert.equal(value(await client.call('snapshot', { name: 'one' })).snapshot.complete, true);
      assert.deepEqual(value(await client.call('list_snapshots')).snapshots.map((s: { name: string }) => s.name), ['one']);
      assert.deepEqual(value(await client.call('rewind', { name: 'one' })).restored, { name: 'one', elapsedMs: 42 });
      assert.equal(errorOf(await client.call('rewind', { name: 'two' })).code, 'FAILED');
    });

    test('adb tools', async () => {
      const last = () => box.adbCalls().at(-1)!.slice(2);
      assert.deepEqual(value(await client.call('safe_shell', { command: 'echo hi' })), { exitCode: 0, stdout: 'hi\n', stderr: '' });
      assert.equal(value(await client.call('safe_shell', { command: 'exit 7' })).exitCode, 7);
      const apk = join(box.dir, 'base.apk'), split = join(box.dir, 'split.apk');
      writeFileSync(apk, 'apk');
      writeFileSync(split, 'apk');
      value(await client.call('install_apk', { paths: [apk] }));
      assert.deepEqual(last(), ['install', '-r', apk]);
      value(await client.call('install_apk', { paths: [apk, split] }));
      assert.deepEqual(last(), ['install-multiple', '-r', apk, split]);
      value(await client.call('push_file', { localPath: apk, remotePath: '/sdcard/x' }));
      const target = join(box.dir, 'pulled');
      value(await client.call('pull_file', { remotePath: '/sdcard/x', localPath: target }));
      assert.equal(readFileSync(target, 'utf8'), 'from the phone');
      assert.equal(errorOf(await client.call('pull_file', { remotePath: '/sdcard/x', localPath: target })).code, 'CONFLICT');
      assert.equal(errorOf(await client.call('pull_file', { remotePath: '/sdcard/x', localPath: 'relative' })).code, 'USAGE');
      assert.equal(value(await client.call('list_files', { path: '/sdcard' })).entries.length, 4);
      value(await client.call('rm_file', { path: '/sdcard/x' }));
      assert.deepEqual(last(), ['shell', "rm '/sdcard/x'"]);
      assert.match(value(await client.call('get_logcat', { lines: 10 })).log, /started/);
      assert.deepEqual(value(await client.call('ui_tree')).nodes[0].center, [200, 230]);
      assert.match(value(await client.call('ui_tree', { format: 'xml' })).xml, /<hierarchy/);
      value(await client.call('type', { text: 'hello there' }));
      assert.deepEqual(last(), ['shell', "input text 'hello%sthere'"]);
      value(await client.call('key', { key: 'home' }));
    });

    test('phones, boards and capabilities', async () => {
      const { phones } = value(await client.call('list_phones'));
      assert.equal(phones[0].controlSocket, emulator.address);
      assert.deepEqual(value(await client.call('get_phone')).phone, phones[0]);
      assert.equal(errorOf(await client.call('get_phone', { id: 'nobody' })).code, 'USAGE');
      assert.equal(value(await client.call('list_boards')).boards[0].name, 'Samsung Galaxy S23+');
      const capabilities = value(await client.call('list_capabilities'));
      assert.deepEqual(capabilities.unavailable.tools.map((t: { name: string }) => t.name), MISSING);
    });

    test('unavailable tools', async () => {
      const from = emulator.lines.length, calls = box.adbCalls().length;
      for (const name of MISSING) {
        const error = errorOf(await client.call(name, { anything: true }));
        assert.equal(error.code, 'FEATURE_UNAVAILABLE_SELF_HOSTED');
        assert.equal(error.feature, name);
        assert.match(error.message, /not included in the open-source self-hosted dm2q edition/);
      }
      assert.equal(emulator.lines.length, from);
      assert.equal(box.adbCalls().length, calls);
    });

    test('bad calls', async () => {
      for (const [name, args] of [['tap', { x: 1 }], ['tap', { x: 1.5, y: 1 }], ['tap', { x: 5000, y: 1 }], ['tap', { x: 1, y: 1, z: 1 }], ['tap', []], ['tilt', { pitch: 0 }], ['tilt', { pitch: 181, roll: 0 }], ['key', { key: 'bogus' }],
        ['set_sensor', { sensor: 'accel', values: [1] }], ['set_sensor', { sensor: 'light', values: [true] }], ['install_apk', { paths: [] }], ['snapshot', { name: 'a\nping' }]] as const) {
        assert.equal(errorOf(await client.call(name, args)).code, 'USAGE', `${name} ${JSON.stringify(args)}`);
      }
      assert.equal((await client.request('tools/call', { name: 'nope' })).error.code, -32602);
      assert.equal((await client.request('nope')).error.code, -32601);
    });

    test('broken input does not end the server, and the end of input does', async () => {
      const seen = client.unexpected.length;
      client.raw('not json');
      client.raw('[]');
      client.raw('');
      client.raw('{"jsonrpc":"2.0","method":"notifications/whatever"}');
      client.raw('[{"jsonrpc":"2.0","id":"a","method":"ping"},{"jsonrpc":"2.0","method":"x"}]');
      assert.deepEqual((await client.request('ping')).result, {});
      assert.deepEqual(client.unexpected.slice(seen).map(line => JSON.parse(line)).map(m => Array.isArray(m) ? [m.length, m[0].id] : m.error.code), [-32700, -32600, [1, 'a']]);
      const answer = client.call('screenshot'); // still answered after the input has ended
      const ended = client.close();
      assert.ok(!(await answer).isError);
      assert.equal(await ended, 0);
    });
  });
}
