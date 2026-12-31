import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { cli, makePng, mockEmulator, sandbox } from './harness.ts';

test('over TCP without a shared directory, adb takes the picture and snapshots explain what is missing', async () => {
  const box = sandbox();
  const emulator = await mockEmulator({ tcp: true });
  try {
    const args = ['--control-socket', emulator.address, '--json'];
    const file = join(box.dir, 'shot.png');
    // The environment is too small for a full picture.
    const small = makePng(4, 4);
    const { json } = await cli({ ...box.env, FAKE_ADB_PNG: small.toString('base64') }, 'screenshot', file, ...args);
    assert.equal(json.source, 'adb');
    assert.ok(readFileSync(file).equals(small));
    assert.equal((await cli(box.env, 'snapshot', 'save', ...args)).json.error.code, 'SHARED_DIR_REQUIRED');
    assert.equal((await cli({ ...box.env, FAKE_ADB_STATE: 'refused' }, 'screenshot', ...args)).json.error.code, 'SHARED_DIR_REQUIRED');
    assert.deepEqual(emulator.lines, []);
  } finally { await emulator.close(); box.cleanup(); }
});

test('a snapshot that the emulator gives up is an error', async () => {
  const box = sandbox();
  const emulator = await mockEmulator({ path: join(box.dir, 'ctl.sock') }, { failSnapshots: true });
  try {
    const result = await cli(box.env, '--control-socket', emulator.address, 'snapshot', 'save', 'x', '--json');
    assert.equal(result.code, 1);
    assert.equal(result.json.error.code, 'EMULATOR_REFUSED');
  } finally { await emulator.close(); box.cleanup(); }
});

test('sockets are discovered, dead ones are skipped, and several need a choice', async () => {
  const box = sandbox();
  const dir = join(box.dir, 'root/run-macos');
  writeFileSync(join(dir, 'dead.sock'), '');
  const first = await mockEmulator({ path: join(dir, 'stock.sock') });
  const phones = await cli(box.env, 'phones', '--json');
  assert.deepEqual(phones.json.phones.map((p: { id: string }) => p.id), ['stock']);
  assert.equal((await cli(box.env, 'tap', '1', '1')).code, 0);
  const second = await mockEmulator({ path: join(dir, 'other.sock') });
  try {
    assert.equal((await cli(box.env, 'tap', '1', '1', '--json')).json.error.code, 'AMBIGUOUS_PHONE');
    const both = (await cli(box.env, 'phones', '--json')).json.phones;
    assert.deepEqual(both.map((p: { id: string; adb: unknown }) => [p.id, p.adb]), [['other', null], ['stock', null]]);
  } finally { await first.close(); await second.close(); box.cleanup(); }
});
