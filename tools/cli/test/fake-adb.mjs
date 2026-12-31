// Started by the shell wrapper that harness.ts writes.
// Stands in for adb. Appends its arguments to $FAKE_ADB_LOG, and answers like adb and Android do.
import { appendFileSync, copyFileSync, existsSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const args = process.argv.slice(2);
appendFileSync(process.env.FAKE_ADB_LOG, JSON.stringify(args) + '\n');
const state = process.env.FAKE_ADB_STATE ?? 'device';
const say = (text, code = 0) => { process.stdout.write(text); process.exitCode = code; };
const fail = (text, code = 1) => { process.stderr.write(text); process.exitCode = code; };

if (args[0] === 'connect') say(state === 'refused' ? `failed to connect to '${args[1]}': Connection refused\n` : `connected to ${args[1]}\n`);
else if (args[0] !== '-s') fail('fake adb: expected -s SERIAL\n');
else {
  const [, serial, verb, ...rest] = args;
  if (state === 'refused') fail(`error: device '${serial}' not found\n`);
  else if (state !== 'device') fail(`error: device ${state}.\n`);
  else if (verb === 'get-state') say('device\n');
  else if (verb === 'install' || verb === 'install-multiple') {
    if (rest.some(path => path.includes('broken'))) fail('adb: failed to install broken.apk: Failure [INSTALL_FAILED_INVALID_APK: bad]\n');
    else say('Performing Streamed Install\nSuccess\n');
  } else if (verb === 'push') { copyFileSync(rest[0], join(process.env.FAKE_ADB_FILES, 'pushed')); say('1 file pushed\n'); }
  else if (verb === 'pull') {
    if (rest[0].includes('missing')) fail(`adb: error: failed to stat remote object '${rest[0]}': No such file or directory\n`);
    else { writeFileSync(rest[1], 'from the phone'); say('1 file pulled\n'); }
  } else if (verb === 'exec-out' && rest[0] === 'screencap') process.stdout.write(Buffer.from(process.env.FAKE_ADB_PNG, 'base64'));
  else if (verb === 'shell') shell(rest.join(' '));
  else fail(`fake adb: unknown ${verb}\n`);
}

function shell(command) {
  if (command.includes('uiautomator dump')) say(`<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy rotation="0"><node index="0" text="" resource-id="" class="android.widget.FrameLayout" content-desc="" clickable="false" enabled="true" bounds="[0,0][1080,2340]"><node index="0" text="Wi-Fi &amp; &quot;more&quot; &gt;" resource-id="com.android.settings:id/title" class="android.widget.TextView" content-desc="" clickable="true" enabled="true" bounds="[100,200][300,260]" /></node></hierarchy>`);
  else if (command.includes('ls -lA')) say(`total 8\ndrwxrws--- 2 u0_a1 media_rw 4096 2026-01-02 03:04 Download\n-rw-rw---- 1 u0_a1 media_rw   12 2026-01-02 03:05 two words.txt\nlrw-r--r-- 1 root root 11 2026-01-02 03:06 link -> /data/x\ncrw-rw-rw- 1 root root 1,   3 2026-01-02 03:07 null\n`);
  else if (command.startsWith('logcat')) say('01-02 03:04:05.678  1000  1000 I ActivityManager: started\n');
  else if (command === 'exit 7') { process.stdout.write('some output\n'); fail('some error\n', 7); }
  else if (command === 'sleep 60') setTimeout(() => {}, 60_000);
  else if (command.startsWith('rm ') && command.includes('missing')) fail('rm: /missing: No such file or directory\n');
  else if (command.startsWith('rm ') || command.startsWith('input ')) say('');
  else if (command.startsWith('echo ')) say(command.slice(5) + '\n');
  else fail(`sh: ${command}: not found\n`, 127);
}
if (!existsSync(process.env.FAKE_ADB_FILES)) process.exitCode = 99;
