# virtual-cli

Command line and MCP server for a phone that you run yourself with `dm2q-emu`. MIT license, Node 22 or later, no runtime dependencies, no account, no telemetry.

```sh
cd tools/cli
npm ci && npm run build && npm link
virtual doctor
virtual connect claude-code
```

The command is `virtual`, with `dm2q` as an alias. `connect` also installs [SKILL.md](SKILL.md) for the agent.

Everything else is in [docs/CLI_AND_MCP.md](../../docs/CLI_AND_MCP.md). `npm test` needs neither an emulator nor adb.
