import assert from 'node:assert/strict';
import { mkdirSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { cli, mockEmulator, PNG, sandbox, type MockEmulator, type Sandbox } from './harness.ts';

export function suite(transport: 'unix' | 'tcp'): void {
  describe(`control socket over ${transport}`, () => {
    let box: Sandbox, emulator: MockEmulator, globals: string[], shared: string;
    before(async () => {
      box = sandbox();
      shared = join(box.dir, 'shared');
      mkdirSync(shared);
      emulator = transport === 'unix'
        ? await mockEmulator({ path: join(box.dir, 'ctl.sock') })
        : await mockEmulator({ tcp: true }, { guestDir: '/exchange', hostDir: shared });
      globals = ['--control-socket', emulator.address, ...(transport === 'tcp' ? ['--shared-dir', `${shared}:/exchange`] : [])];
    });
    after(async () => { await emulator.close(); box.cleanup(); });
    const dm2q = (...args: string[]) => cli(box.env, ...globals, ...args);
    const sent = async (...args: string[]) => {
      const from = emulator.lines.length;
      const result = await dm2q(...args, '--json');
      assert.equal(result.code, 0, result.stdout + result.stderr);
      return emulator.lines.slice(from);
    };

    test('touch, buttons and sensors send the right lines', async () => {
      assert.deepEqual(await sent('tap', '540', '1200'), ['tap 540 1200']);
      assert.deepEqual(await sent('tap', '540', '1200', '--hold', '700'), ['hold 540 1200 700']);
      assert.deepEqual(await sent('swipe', '540', '2000', '540', '600'), ['swipe 540 2000 540 600 300']);
      assert.deepEqual(await sent('swipe', '1', '2', '3', '4', '--duration', '50'), ['swipe 1 2 3 4 50']);
      assert.deepEqual(await sent('power'), ['power']);
      assert.deepEqual(await sent('power', '--hold', '1500'), ['power 1500']);
      assert.deepEqual(await sent('volume', 'up'), ['volup']);
      assert.deepEqual(await sent('key', 'volume_down'), ['voldown']);
      assert.deepEqual(await sent('sensor', 'accel', '0', '-9.81', '1e-7'), ['accel 0 -9.81 0']);
      assert.deepEqual(await sent('sensor', 'gyro', '-.5', '0', '1'), ['gyro -0.5 0 1']);
      assert.deepEqual(await sent('sensor', 'mag', '20', '-5', '40'), ['mag 20 -5 40']);
      assert.deepEqual(await sent('sensor', 'pressure', '1013.25'), ['pressure 1013.25']);
      assert.deepEqual(await sent('sensor', 'light', '300'), ['light 300']);
      assert.deepEqual(await sent('sensor', 'proximity', 'near'), ['proximity near']);
    });

    test('stats', async () => {
      assert.deepEqual((await dm2q('stats', '--json')).json, { stats: { touch_n: 3, touch_ms: 4.25, state: 'idle' }, raw: 'touch_n=3 touch_ms=4.25 state=idle' });
    });

    test('screenshot', async () => {
      const file = join(box.dir, 'a picture.png');
      const { json } = await dm2q('screenshot', file, '--json');
      assert.deepEqual([json.path, json.width, json.height, json.source], [file, 1080, 2340, 'control-socket']);
      assert.ok(readFileSync(file).equals(PNG));
      const line = emulator.lines.at(-1)!;
      assert.match(line, transport === 'tcp' ? /^screenshot \/exchange\/screenshots\/shot-/ : /^screenshot \/tmp\/dm2q-/);
      assert.deepEqual(readdirSync(join(transport === 'tcp' ? shared : join(box.dir, 'home/.dm2q'), 'screenshots')), []);
    });

    test('snapshots: complete when save returns', async () => {
      const saved = await dm2q('snapshot', 'save', 'clean-boot', '--json');
      assert.equal(saved.code, 0, saved.stdout);
      assert.equal(saved.json.snapshot.complete, true);
      assert.equal(saved.json.snapshot.bytes, 64 + 1000 + 2000);
      assert.equal((await dm2q('snapshot', 'save', 'clean-boot', '--json')).json.error.code, 'CONFLICT');
      assert.deepEqual((await dm2q('snapshot', 'list', '--json')).json.snapshots.map((s: { name: string }) => s.name), ['clean-boot']);
      assert.deepEqual((await dm2q('snapshot', 'restore', 'clean-boot', '--json')).json.restored, { name: 'clean-boot', elapsedMs: 42 });
      assert.match(emulator.lines.at(-1)!, /^rewind \/.*\/snapshots\/clean-boot\.snap$/);
      assert.equal((await dm2q('snapshot', 'restore', 'other', '--json')).code, 1);
    });

    test('phones and doctor', async () => {
      const { json } = await dm2q('phones', '--json');
      assert.equal(json.phones.length, 1);
      assert.deepEqual([json.phones[0].board, json.phones[0].controlSocket, json.phones[0].adb.state], ['dm2q', emulator.address, 'device']);
      const checked = await dm2q('doctor', '--json');
      assert.equal(checked.code, 0, checked.stdout);
      assert.equal(checked.json.ok, true);
    });
  });
}
