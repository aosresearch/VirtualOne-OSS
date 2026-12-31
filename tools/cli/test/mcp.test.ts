import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { cli, McpClient, mockEmulator, sandbox } from './harness.ts';

test('a cancelled call that waits is not run', async () => {
  const box = sandbox();
  const emulator = await mockEmulator({ path: join(box.dir, 'ctl.sock') });
  const client = new McpClient({ ...box.env, DM2Q_CONTROL_SOCKET: emulator.address });
  try {
    client.raw('{"jsonrpc":"2.0","id":"slow","method":"tools/call","params":{"name":"screenshot"}}');
    client.raw('{"jsonrpc":"2.0","id":"gone","method":"tools/call","params":{"name":"tap","arguments":{"x":1,"y":1}}}');
    client.notify('notifications/cancelled', { requestId: 'gone' });
    await client.call('press_power');
    assert.deepEqual(emulator.lines.map(line => line.split(' ')[0]), ['screenshot', 'power']);
    assert.deepEqual(client.unexpected.map(line => JSON.parse(line).id), ['slow']);
  } finally { client.child.kill(); await emulator.close(); box.cleanup(); }
});

test('the server that `connect` configures starts and works', async () => {
  const box = sandbox();
  const emulator = await mockEmulator({ path: join(box.dir, 'ctl.sock') });
  try {
    assert.equal((await cli(box.env, 'connect', 'cursor', '--control-socket', emulator.address)).code, 0);
    const { command, args, env } = JSON.parse(readFileSync(join(box.env.HOME!, '.cursor/mcp.json'), 'utf8')).mcpServers.virtual;
    assert.equal(command, process.execPath);
    assert.equal(args[1], 'mcp');
    // Only what the configuration says, as a desktop app would start it.
    const { FAKE_ADB_LOG, FAKE_ADB_FILES, HOME } = box.env;
    const client = new McpClient({ HOME, PATH: '/usr/bin:/bin', FAKE_ADB_LOG, FAKE_ADB_FILES, ...env });
    assert.equal((await client.call('list_phones')).structuredContent.phones[0].adb.state, 'device');
    await client.close();
  } finally { await emulator.close(); box.cleanup(); }
});
