import assert from 'node:assert/strict';
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, test } from 'node:test';
import { cli, mockEmulator, sandbox } from './harness.ts';

describe('start and stop', () => {
  test('the native launcher', { skip: process.platform !== 'darwin' }, async () => {
    const box = sandbox();
    try {
      const launcher = join(box.dir, 'root/tools/macos/run-stock.sh');
      // Shell for the process name, node for the socket.
      writeFileSync(launcher, `echo "args: $*"\n${process.execPath} -e '
        const net = require("node:net"); const s = net.createServer(c => { c.on("error", () => {}); c.on("data", () => c.write("ok\\n")); });
        s.listen(${JSON.stringify(join(box.dir, 'root/run-macos/fw.sock'))}); process.on("SIGTERM", () => process.exit(0));' &\nchild=$!\ntrap 'kill $child; exit 0' TERM\nwait $child\n`);
      const started = await cli(box.env, 'start', '--firmware', join(box.dir, 'fw'), '--json', '--', '--lock-state', 'unlocked');
      assert.equal(started.code, 0, started.stdout);
      assert.deepEqual([started.json.mode, started.json.ready, started.json.alreadyRunning], ['native', true, false]);
      assert.match(readFileSync(started.json.log, 'utf8'), /args: --firmware .*\/fw --lock-state unlocked/);
      assert.equal((await cli(box.env, 'start', '--firmware', join(box.dir, 'fw'), '--json')).json.alreadyRunning, true);
      assert.equal((await cli(box.env, 'phones', '--json')).json.phones[0].id, 'fw');
      assert.deepEqual((await cli(box.env, 'stop', '--json')).json, { stopped: true, mode: 'native' });
      assert.throws(() => process.kill(started.json.pid, 0));

      writeFileSync(launcher, 'echo "Missing firmware" >&2\nexit 1\n');
      const failed = await cli(box.env, 'start', '--json');
      assert.equal(failed.code, 1);
      assert.match(failed.json.error.message, /Missing firmware/);
    } finally { box.cleanup(); }
  });

  test('docker compose', async () => {
    const box = sandbox();
    const emulator = await mockEmulator({ tcp: true });
    try {
      const bin = join(box.dir, 'bin'), file = join(box.dir, 'root/compose.yaml');
      mkdirSync(bin);
      writeFileSync(file, 'services: {}\n');
      writeFileSync(join(bin, 'docker'), `#!/bin/sh\necho "$*" >> ${box.dir}/docker.log\n`);
      chmodSync(join(bin, 'docker'), 0o755);
      const env = { ...box.env, PATH: `${bin}:/usr/bin:/bin`, DM2Q_CONTROL_SOCKET: emulator.address };
      const started = await cli(env, 'start', '--docker', '--json');
      assert.deepEqual([started.code, started.json.mode, started.json.controlSocket], [0, 'docker', emulator.address]);
      assert.deepEqual((await cli(env, 'stop', '--json')).json, { stopped: true, mode: 'docker' });
      assert.equal(readFileSync(join(box.dir, 'docker.log'), 'utf8'), `compose -f ${file} up -d\ncompose -f ${file} stop\n`);
    } finally { await emulator.close(); box.cleanup(); }
  });
});
