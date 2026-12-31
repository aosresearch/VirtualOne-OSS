import assert from 'node:assert/strict';
import { existsSync, lstatSync, mkdirSync, readdirSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, test } from 'node:test';
import { cli, MAIN, sandbox } from './harness.ts';

describe('connect', () => {
  const PATHS = { 'claude-code': '.claude.json', codex: '.codex/config.toml', cursor: '.cursor/mcp.json', antigravity: '.gemini/config/mcp_config.json' };
  const all = Object.keys(PATHS);

  test('--print and --dry-run write nothing', async () => {
    const box = sandbox();
    try {
      const { configs } = (await cli(box.env, 'connect', '--print', '--control-socket', 'localhost:7000', '--json')).json;
      assert.deepEqual(configs.map((c: { client: string }) => c.client), all);
      const claude = JSON.parse(configs[0].text).mcpServers.virtual;
      assert.deepEqual([claude.type, claude.command, claude.args, claude.env.DM2Q_CONTROL_SOCKET], ['stdio', process.execPath, [MAIN, 'mcp'], 'localhost:7000']);
      assert.match(configs[1].text, /^\[mcp_servers\.virtual\]\ncommand = "/);
      assert.match((await cli(box.env, 'connect', 'codex', '--print')).stdout, /# Codex: .*config\.toml/);
      const dry = (await cli(box.env, 'connect', ...all, '--dry-run', '--json')).json;
      assert.ok(dry.results.every((r: { change: string; written: boolean }) => r.change === 'add' && !r.written));
      assert.deepEqual(readdirSync(box.env.HOME!), []);
      assert.equal((await cli(box.env, 'connect', 'emacs')).code, 2);
      assert.equal((await cli(box.env, 'connect')).code, 2);
    } finally { box.cleanup(); }
  });

  test('adds, keeps everything else, repeats without a change, and removes', async () => {
    const box = sandbox();
    try {
      const home = box.env.HOME!;
      for (const dir of ['.codex', '.cursor', '.gemini/config', 'dotfiles']) mkdirSync(join(home, dir), { recursive: true });
      const json = '{\n    "theme": "dark",\n    "mcpServers": {\n        "other": {\n            "command": "x"\n        }\n    }\n}\n';
      const toml = '# mine\nmodel = "m"\nnotes = """\n[mcp_servers.virtual]\n"""\n\n[mcp_servers.other]\ncommand = "x"\n\n# about profiles\n[profiles.a]\nk = 1\n';
      writeFileSync(join(home, 'dotfiles/claude.json'), json, { mode: 0o600 });
      symlinkSync(join(home, 'dotfiles/claude.json'), join(home, PATHS['claude-code']));
      writeFileSync(join(home, PATHS.codex), toml);
      writeFileSync(join(home, PATHS.cursor), json);

      const added = await cli(box.env, 'connect', ...all, '--json');
      assert.equal(added.code, 0, added.stdout);
      assert.ok(added.json.results.every((r: { written: boolean }) => r.written));
      assert.ok(lstatSync(join(home, PATHS['claude-code'])).isSymbolicLink());
      assert.equal(lstatSync(join(home, 'dotfiles/claude.json')).mode & 0o777, 0o600);
      const cursor = JSON.parse(readFileSync(join(home, PATHS.cursor), 'utf8'));
      assert.deepEqual([cursor.theme, Object.keys(cursor.mcpServers)], ['dark', ['other', 'virtual']]);
      const codex = readFileSync(join(home, PATHS.codex), 'utf8');
      assert.ok(codex.startsWith(toml.trimEnd()));
      assert.match(codex, /\n\n\[mcp_servers\.virtual\]\n/);
      assert.ok(existsSync(join(home, PATHS.codex + '.dm2q-backup')));

      const again = await cli(box.env, 'connect', ...all, '--json');
      assert.deepEqual(again.json.results.map((r: { change: string }) => r.change), ['none', 'none', 'none', 'none']);
      const moved = await cli(box.env, 'connect', '--control-socket', '127.0.0.1:7000', '--json');
      assert.deepEqual(moved.json.results.map((r: { change: string }) => r.change), ['update', 'update', 'update', 'update']);
      assert.equal(readFileSync(join(home, PATHS.codex), 'utf8').match(/^DM2Q_CONTROL_SOCKET = "127.0.0.1:7000"$/gm)!.length, 1);

      assert.equal((await cli(box.env, 'connect', ...all, '--remove')).code, 0);
      assert.equal(readFileSync(join(home, PATHS['claude-code']), 'utf8'), json);
      assert.equal(readFileSync(join(home, PATHS.cursor), 'utf8'), json);
      assert.equal(readFileSync(join(home, PATHS.codex), 'utf8').trimEnd(), toml.trimEnd());
    } finally { box.cleanup(); }
  });

  test('never touches an entry of another program or a file it cannot read, and then writes no file at all', async () => {
    const box = sandbox();
    try {
      const home = box.env.HOME!;
      for (const dir of ['.codex', '.cursor']) mkdirSync(join(home, dir));
      const foreign = '{"mcpServers":{"virtual":{"command":"something-else","args":["mcp"]}}}';
      writeFileSync(join(home, PATHS.cursor), foreign);
      const refused = await cli(box.env, 'connect', 'claude-code', 'cursor', '--json');
      assert.equal(refused.json.error.code, 'CONFLICT');
      assert.ok(!existsSync(join(home, PATHS['claude-code'])));
      assert.equal((await cli(box.env, 'connect', 'cursor', '--remove', '--json')).json.error.code, 'CONFLICT');
      assert.equal(readFileSync(join(home, PATHS.cursor), 'utf8'), foreign);
      assert.equal((await cli(box.env, 'connect', 'cursor', '--force')).code, 0);

      for (const text of ['{ // comment\n}', '[]', '{"mcpServers":[]}']) {
        writeFileSync(join(home, PATHS.cursor), text);
        assert.equal((await cli(box.env, 'connect', 'cursor')).code, 1, text);
        assert.equal(readFileSync(join(home, PATHS.cursor), 'utf8'), text);
      }
      for (const text of ['mcp_servers = { virtual = { command = "x" } }\n', '[mcp_servers]\nvirtual.command = "x"\n', '[mcp_servers.virtual]\ncommand = "x"\n']) {
        writeFileSync(join(home, PATHS.codex), text);
        assert.equal((await cli(box.env, 'connect', 'codex')).code, 1, text);
        assert.equal(readFileSync(join(home, PATHS.codex), 'utf8'), text);
      }
    } finally { box.cleanup(); }
  });

  const SKILL = readFileSync(new URL('../SKILL.md', import.meta.url), 'utf8');
  const CLAUDE_SKILL = '.claude/skills/virtual/SKILL.md', SHARED_SKILL = '.agents/skills/virtual/SKILL.md';
  const changes = (result: { json: any }, key = 'skills') => result.json[key].map((r: { change: string }) => r.change);

  test('renames our entry of earlier versions, and leaves one of another program', async () => {
    const box = sandbox();
    try {
      const home = box.env.HOME!, json = join(home, PATHS.cursor), toml = join(home, PATHS.codex);
      for (const dir of ['.codex', '.cursor']) mkdirSync(join(home, dir));
      writeFileSync(json, JSON.stringify({ mcpServers: { dm2q: { command: 'node', args: ['/old/tools/cli/dist/main.js', 'mcp'], timeout: 5 } } }));
      writeFileSync(toml, '[mcp_servers.dm2q]\ncommand = "node"\nargs = ["/old/tools/cli/dist/main.js", "mcp"]\n\n[mcp_servers.dm2q.env]\nDM2Q_HOME = "/old"\n\n[profiles.a]\nk = 1\n');
      assert.deepEqual(changes(await cli(box.env, 'connect', '--json'), 'results'), ['update', 'update']);
      const servers = JSON.parse(readFileSync(json, 'utf8')).mcpServers;
      assert.deepEqual([Object.keys(servers), servers.virtual.timeout], [['virtual'], 5]);
      const text = readFileSync(toml, 'utf8');
      assert.ok(!/mcp_servers\.dm2q|\/old/.test(text) && text.includes('[mcp_servers.virtual.env]') && text.endsWith('\n\n[profiles.a]\nk = 1\n'), text);
      assert.deepEqual(changes(await cli(box.env, 'connect', '--json'), 'results'), ['none', 'none']);

      writeFileSync(json, '{"mcpServers":{"dm2q":{"command":"something-else","args":["mcp"]}}}');
      writeFileSync(toml, '[mcp_servers.dm2q]\ncommand = "something-else"\nargs = ["mcp"]\n');
      assert.equal((await cli(box.env, 'connect')).code, 0);
      assert.deepEqual(Object.keys(JSON.parse(readFileSync(json, 'utf8')).mcpServers), ['dm2q', 'virtual']);
      assert.match(readFileSync(toml, 'utf8'), /^\[mcp_servers\.dm2q\]\ncommand = "something-else"/);
    } finally { box.cleanup(); }
  });

  test('a server called virtual with a dist/main.js of another package is not ours', async () => {
    const box = sandbox();
    try {
      mkdirSync(join(box.env.HOME!, '.cursor'));
      const path = join(box.env.HOME!, PATHS.cursor);
      const text = '{"mcpServers":{"virtual":{"command":"node","args":["/opt/other/dist/main.js","mcp"]}}}';
      writeFileSync(path, text);
      for (const flags of [[], ['--remove']]) assert.equal((await cli(box.env, 'connect', 'cursor', ...flags, '--json')).json.error.code, 'CONFLICT');
      assert.equal(readFileSync(path, 'utf8'), text);
      assert.ok(!existsSync(join(box.env.HOME!, SHARED_SKILL)));
    } finally { box.cleanup(); }
  });

  test('installs the skill, and removes it with the last agent that uses it', async () => {
    const box = sandbox();
    try {
      const home = box.env.HOME!;
      assert.match(SKILL, /^---\nname: virtual\ndescription: .+\n---\n/);
      const dry = await cli(box.env, 'connect', ...all, '--dry-run', '--json');
      assert.deepEqual(dry.json.skills.map((s: { path: string; change: string; written: boolean }) => [s.path, s.change, s.written]),
        [[join(home, CLAUDE_SKILL), 'add', false], [join(home, SHARED_SKILL), 'add', false]]);
      assert.deepEqual(readdirSync(home), []);

      assert.deepEqual(changes(await cli(box.env, 'connect', ...all, '--json')), ['add', 'add']);
      for (const path of [CLAUDE_SKILL, SHARED_SKILL]) assert.equal(readFileSync(join(home, path), 'utf8'), SKILL);
      assert.deepEqual(changes(await cli(box.env, 'connect', ...all, '--json')), ['none', 'none']);
      writeFileSync(join(home, CLAUDE_SKILL), SKILL.replace('## Workflow', '## Older'));
      assert.deepEqual(changes(await cli(box.env, 'connect', 'claude-code', '--json')), ['update']);
      assert.equal(readFileSync(join(home, CLAUDE_SKILL), 'utf8'), SKILL);

      assert.deepEqual(changes(await cli(box.env, 'connect', 'codex', 'cursor', '--remove', '--json')), ['kept-in-use']);
      assert.ok(existsSync(join(home, SHARED_SKILL)));
      assert.deepEqual(changes(await cli(box.env, 'connect', 'antigravity', '--remove', '--dry-run', '--json')), ['remove']);
      assert.ok(existsSync(join(home, SHARED_SKILL)));
      assert.deepEqual(changes(await cli(box.env, 'connect', 'antigravity', '--remove', '--json')), ['remove']);
      assert.deepEqual(readdirSync(join(home, '.agents/skills')), []);

      const config = join(home, 'elsewhere');
      assert.equal((await cli({ ...box.env, CLAUDE_CONFIG_DIR: config }, 'connect', 'claude-code')).code, 0);
      assert.equal(readFileSync(join(config, 'skills/virtual/SKILL.md'), 'utf8'), SKILL);
    } finally { box.cleanup(); }
  });

  test('keeps a skill of another program unless --force', async () => {
    const box = sandbox();
    try {
      const path = join(box.env.HOME!, CLAUDE_SKILL), other = '---\nname: virtual\ndescription: other\n---\n';
      mkdirSync(join(path, '..'), { recursive: true });
      writeFileSync(path, other);
      const kept = await cli(box.env, 'connect', 'claude-code', '--json');
      assert.deepEqual([kept.code, changes(kept, 'results'), changes(kept)], [0, ['add'], ['kept-foreign']]);
      assert.deepEqual(changes(await cli(box.env, 'connect', 'claude-code', '--remove', '--json')), ['kept-foreign']);
      assert.equal(readFileSync(path, 'utf8'), other);
      assert.match((await cli(box.env, 'connect', 'claude-code')).stdout, /another skill with the same name/);
      assert.deepEqual(changes(await cli(box.env, 'connect', 'claude-code', '--force', '--json')), ['update']);
      assert.equal(readFileSync(path, 'utf8'), SKILL);
      assert.equal(readFileSync(`${path}.dm2q-backup`, 'utf8'), other);
      writeFileSync(path, other);
      assert.deepEqual(changes(await cli(box.env, 'connect', 'claude-code', '--remove', '--force', '--json')), ['remove']);
      assert.ok(!existsSync(path));
    } finally { box.cleanup(); }
  });

  test('never deletes the file of this package through a link', async () => {
    const box = sandbox();
    try {
      const path = join(box.env.HOME!, CLAUDE_SKILL);
      mkdirSync(join(path, '..'), { recursive: true });
      symlinkSync(new URL('../SKILL.md', import.meta.url), path);
      assert.deepEqual(changes(await cli(box.env, 'connect', 'claude-code', '--json')), ['none']);
      assert.deepEqual(changes(await cli(box.env, 'connect', 'claude-code', '--remove', '--json')), ['none']);
      assert.ok(lstatSync(path).isSymbolicLink());
    } finally { box.cleanup(); }
  });
});
