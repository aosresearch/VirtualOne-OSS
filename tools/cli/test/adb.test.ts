import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { createServer, type AddressInfo } from 'node:net';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { cli, sandbox, type Sandbox } from './harness.ts';

describe('adb', () => {
  let box: Sandbox;
  before(() => { box = sandbox(); });
  after(() => box.cleanup());
  const dm2q = (...args: string[]) => cli(box.env, ...args);
  const last = () => box.adbCalls().at(-1)!;

  test('shell passes the output and the exit code on', async () => {
    const plain = await dm2q('shell', '--', 'exit', '7');
    assert.deepEqual([plain.code, plain.stdout, plain.stderr], [7, 'some output\n', 'some error\n']);
    const json = await dm2q('shell', '--json', '--', 'exit 7');
    assert.deepEqual([json.code, json.json], [7, { exitCode: 7, stdout: 'some output\n', stderr: 'some error\n' }]);
    // After -- even our own options belong to the phone.
    assert.equal((await dm2q('shell', '--', 'echo', '--json')).stdout, '--json\n');
    assert.deepEqual(last(), ['-s', '127.0.0.1:5555', 'shell', 'echo --json']);
    const slow = await dm2q('shell', '--timeout', '1', '--json', '--', 'sleep 60');
    assert.equal(slow.json.error.code, 'TIMEOUT');
  });

  test('install: one APK, splits, and a refusal', async () => {
    const apk = (name: string) => { const path = join(box.dir, name); writeFileSync(path, 'apk'); return path; };
    const base = apk('base.apk'), split = apk('split.apk'), broken = apk('broken.apk'), bundle = apk('app.xapk');
    assert.equal((await dm2q('install', base)).code, 0);
    assert.deepEqual(last().slice(2), ['install', '-r', base]);
    assert.equal((await dm2q('install', base, split)).code, 0);
    assert.deepEqual(last().slice(2), ['install-multiple', '-r', base, split]);
    assert.match((await dm2q('install', broken, '--json')).json.error.message, /INSTALL_FAILED_INVALID_APK/);
    assert.equal((await dm2q('install', bundle)).code, 2);
    assert.equal((await dm2q('install', '/none.apk')).code, 2);
  });

  test('push, pull, ls and rm', async () => {
    const local = join(box.dir, 'local.txt');
    writeFileSync(local, 'hello');
    assert.equal((await dm2q('push', local, '/sdcard/x', '--json')).json.bytes, 5);
    assert.equal(readFileSync(join(box.dir, 'phone/pushed'), 'utf8'), 'hello');
    const target = join(box.dir, 'pulled.txt');
    assert.equal((await dm2q('pull', '/sdcard/x', target)).code, 0);
    assert.equal(readFileSync(target, 'utf8'), 'from the phone');
    assert.equal((await dm2q('pull', '/sdcard/x', target, '--json')).json.error.code, 'CONFLICT');
    assert.equal((await dm2q('pull', '/sdcard/x', target, '--force')).code, 0);
    assert.equal((await dm2q('pull', '/sdcard/missing', '--json')).json.error.code, 'ADB_FAILED');

    const { entries } = (await dm2q('ls', "/sdcard/it's", '--json')).json;
    assert.deepEqual(entries.map((e: any) => [e.name, e.type, e.bytes]), [['Download', 'directory', 4096], ['two words.txt', 'file', 12], ['link', 'link', 11], ['null', 'other', null]]);
    assert.equal(entries[2].target, '/data/x');
    assert.match(last()[3]!, /'\/sdcard\/it'\\''s\/'/);

    assert.equal((await dm2q('rm', '/sdcard/$(x) y')).code, 0);
    assert.equal(last()[3], "rm '/sdcard/$(x) y'");
    assert.equal((await dm2q('rm', '/missing', '--json')).json.error.code, 'ADB_FAILED');
  });

  test('logcat, UI tree, text and Android keys', async () => {
    assert.match((await dm2q('logcat', '--lines', '5', '--level', 'E', '--tag', 'ActivityManager', '--json')).json.log, /ActivityManager: started/);
    assert.equal(last()[3], "logcat -v threadtime -t 5 'ActivityManager:E' '*:S'");
    const { nodes } = (await dm2q('ui-tree', '--json')).json;
    assert.deepEqual(nodes, [{ text: 'Wi-Fi & "more" >', id: 'com.android.settings:id/title', class: 'android.widget.TextView', bounds: [100, 200, 300, 260], center: [200, 230], clickable: true }]);
    assert.match((await dm2q('ui-tree', '--xml')).stdout, /<hierarchy/);
    assert.equal((await dm2q('text', "it's 100%safe\nnow")).code, 0);
    assert.equal(last()[3], "input text 'it'\\''s%s100%' && input text 'safe' && input keyevent KEYCODE_ENTER && input text 'now'");
    assert.equal((await dm2q('home')).code, 0);
    assert.equal(last()[3], 'input keyevent KEYCODE_HOME');
    assert.equal((await dm2q('back')).code, 0);
    assert.equal(last()[3], 'input keyevent KEYCODE_BACK');
  });

  test('auto-selects a live hostlinkd listener unless --adb-serial is explicit', async () => {
    const server = createServer(sock => sock.end());
    await new Promise<void>(done => server.listen(0, '127.0.0.1', done));
    const addr = `127.0.0.1:${(server.address() as AddressInfo).port}`;
    try {
      const auto = await cli({ ...box.env, DM2Q_HOSTLINKD_ADDR: addr }, 'shell', '--', 'echo', 'hi');
      assert.equal(auto.code, 0);
      assert.deepEqual(last(), ['-s', addr, 'shell', 'echo hi']);
      const explicit = await cli({ ...box.env, DM2Q_HOSTLINKD_ADDR: addr }, '--adb-serial', '127.0.0.1:5555', 'shell', '--', 'echo', 'hi');
      assert.equal(explicit.code, 0);
      assert.deepEqual(last(), ['-s', '127.0.0.1:5555', 'shell', 'echo hi']);
    } finally {
      await new Promise<void>(done => server.close(() => done()));
    }
  });
});
