import assert from 'node:assert/strict';
import type { AddressInfo } from 'node:net';
import { createServer as createHttpServer } from 'node:http';
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { cli, each, sandbox, type Sandbox } from './harness.ts';

const CLOUD = ['login', 'logout', 'whoami', 'billing', 'usage'];
const ANALYSIS = ['trace', 'frida', 'pcap', 'wan-trace'];

describe('without an emulator', () => {
  let box: Sandbox;
  before(() => { box = sandbox(); });
  after(() => box.cleanup());
  const virtual = (...args: string[]) => cli(box.env, ...args);

  test('help and version', async () => {
    const version = (JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')) as { version: string }).version;
    assert.equal((await virtual('--version')).stdout, version + '\n');
    assert.deepEqual((await virtual('--version', '--json')).json, { version });
    assert.match((await virtual()).stdout, /virtual screenshot/);
    assert.match((await virtual('swipe', '--help')).stdout, /^Usage: virtual swipe <x1>/);
    assert.match((await virtual('help', 'key')).stdout, /volume_up/);
  });

  test('usage errors return 2, also as JSON', async () => {
    await each([['nonsense'], ['tap', '1'], ['tap', '1', 'x'], ['tap', '1080', '5'], ['tap', '5', '5', '--bogus'], ['swipe', '1', '2', '3'],
      ['tap', '1', '1', '--hold', '0'], ['sensor', 'accel', '1', '2'], ['sensor', 'light', '-5'], ['sensor', 'accel', '1', '', '2'], ['sensor', 'smell', '1'], ['sensor', 'proximity', 'nearby'],
      ['key', 'toString'], ['snapshot', 'save', '../x'], ['snapshot', 'fly'], ['--control-socket', 'tcp://nope', 'stats'], ['help', 'nonsense'], ['--control-socket'],
      ['--adb-serial', '-x', 'ls', '/'], ['logcat', '--tag', "a';b"], ['ls', 'relative'], ['rm', '//', '--recursive'], ['rm', '/data/..', '--recursive'], ['text', 'héllo'], ['mcp', 'extra']], async args => {
      const result = await virtual(...args, '--json');
      assert.equal(result.code, 2, args.join(' ') + result.stdout);
      assert.equal(result.json.error.code, 'USAGE', args.join(' '));
      assert.equal(result.json.error.exitCode, 2);
    });
    const plain = await virtual('nonsense');
    assert.equal(plain.stdout, '');
    assert.match(plain.stderr, /Unknown command: nonsense/);
  });

  test('unavailable commands say so, with any arguments', async () => {
    await each([...CLOUD, ...ANALYSIS], async name => {
      const result = await virtual(name, 'phone', '--some-flag', '--json');
      assert.equal(result.code, 4, name);
      const { error } = result.json;
      assert.equal(error.code, 'FEATURE_UNAVAILABLE_SELF_HOSTED');
      assert.equal(error.feature, name);
      assert.equal(error.category, CLOUD.includes(name) ? 'cloud' : 'analysis');
      assert.match(error.message, /not included in the open-source self-hosted dm2q edition/);
    });
    const plain = await virtual('login');
    assert.equal(plain.code, 4);
    assert.equal(plain.stdout, '');
    assert.match(plain.stderr, /FEATURE_UNAVAILABLE_SELF_HOSTED/);
  });

  test('features and boards', async () => {
    const { json } = await virtual('features', '--json');
    assert.equal(json.edition, 'self-hosted');
    assert.deepEqual(json.unavailable.commands.map((c: { name: string }) => c.name), [...CLOUD, ...ANALYSIS]);
    assert.match((await virtual('features')).stdout, /Unavailable in the self-hosted edition/);
    assert.deepEqual((await virtual('boards', '--json')).json.boards.map((b: { id: string }) => b.id), ['dm2q']);
  });

  test('nothing is running', async () => {
    const tap = await virtual('tap', '1', '1', '--json');
    assert.equal(tap.code, 3);
    assert.equal(tap.json.error.code, 'EMULATOR_UNREACHABLE');
    assert.equal((await virtual('--control-socket', '127.0.0.1:1', 'power', '--json')).json.error.code, 'EMULATOR_UNREACHABLE');
    // adb answers at the default address, but that alone does not make it this emulator.
    assert.deepEqual((await virtual('phones', '--json')).json, { phones: [] });
    assert.deepEqual((await virtual('status', '--json')).json, { phones: [] });
    assert.equal((await virtual('phones', '--adb-serial', '127.0.0.1:6000', '--json')).json.phones[0].id, 'adb');
    assert.deepEqual((await virtual('stop', '--json')).json, { stopped: false });
    assert.equal((await virtual('open', '--print')).stdout, 'http://127.0.0.1:9\n');
    assert.deepEqual((await virtual('snapshot', 'list', '--json')).json, { snapshots: [] });
  });

  test('doctor names what is missing', async () => {
    const { code, json } = await cli({ ...box.env, DM2Q_ADB: '', PATH: '/usr/bin:/bin' }, 'doctor', '--json');
    assert.equal(code, 1);
    assert.equal(json.ok, false);
    const status = Object.fromEntries(json.checks.map((c: { name: string; status: string }) => [c.name, c.status]));
    assert.deepEqual(Object.keys(status), ['dm2q-emu', 'adb', 'hostlinkd', 'control socket', 'adb device', 'viewer']);
    assert.equal(status.adb, 'fail');
    assert.equal(status['control socket'], 'fail');
    assert.equal(status.viewer, 'warn');
  });

  test('adb problems have their own codes', async () => {
    assert.equal((await cli({ ...box.env, DM2Q_ADB: '' }, 'ls', '/', '--json')).json.error.code, 'ADB_NOT_FOUND');
    const refused = await cli({ ...box.env, FAKE_ADB_STATE: 'refused' }, 'shell', '--json', '--', 'id');
    assert.equal(refused.code, 3);
    assert.equal(refused.json.error.code, 'ADB_UNREACHABLE');
    assert.match((await cli({ ...box.env, FAKE_ADB_STATE: 'unauthorized' }, 'ls', '/', '--json')).json.error.message, /Allow USB debugging/);
  });

  test('open uses the viewer when it answers', async () => {
    const server = createHttpServer((_, response) => response.end('viewer'));
    await new Promise<void>(done => { server.listen(0, '127.0.0.1', done); });
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    const bin = join(box.dir, 'bin');
    mkdirSync(bin);
    for (const name of ['open', 'xdg-open']) { writeFileSync(join(bin, name), `#!/bin/sh\necho "$1" > ${box.dir}/opened\n`); chmodSync(join(bin, name), 0o755); }
    const result = await cli({ ...box.env, DM2Q_VIEWER_URL: url, PATH: `${bin}:/usr/bin:/bin` }, 'open', '--json');
    server.close();
    assert.deepEqual(result.json, { opened: 'viewer', url });
    assert.equal(readFileSync(join(box.dir, 'opened'), 'utf8'), url + '\n');
  });
});
