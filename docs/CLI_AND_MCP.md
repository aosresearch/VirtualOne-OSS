# `virtual` command line and MCP server

`virtual` controls a Samsung Galaxy S23+ (`dm2q`) that runs in `dm2q-emu` on your computer. The same program is an MCP server, so coding agents can use the phone too. It talks only to your emulator, your `adb` and your viewer. It needs no account.

## Install

Node 22 or later. `adb` (Android platform tools) is needed for apps, files, shell, text and the home and back keys.

```sh
cd tools/cli
npm ci && npm run build && npm link   # puts `virtual` on your PATH
virtual doctor                        # says what is missing, and how to fix it
```

`dm2q` is an alias of `virtual`. If `npm link` reports that `dm2q` exists, an earlier version is installed: run `npm rm -g dm2q-cli` first.

## Quick start

```sh
virtual start --firmware boot-inputs/MYFIRMWARE   # or: virtual start --docker
virtual phones
virtual power
virtual swipe 540 2000 540 600
virtual screenshot home.png
virtual sensor accel 0 9.81 0
virtual snapshot save clean-boot
virtual install app.apk
virtual shell -- getprop ro.product.model
```

`virtual start` uses `tools/macos/run-stock.sh` on a Mac, and `docker compose up -d` with `--docker` or on other systems. Words after `--` go to the emulator. It returns when the control socket answers, which is before Android has finished booting.

`virtual stop` ends only what `virtual start` started.

## Commands

| Command | Does | Uses |
| --- | --- | --- |
| `start`, `stop` | Run or end the local emulator or container | launcher, `docker compose` |
| `phones` (`status`) | List running phones | all |
| `open` | Open the viewer (`:8080`), or bring the emulator's Mac window to the front | viewer |
| `boards`, `doctor`, `features` | Phone models, checks, what this edition has | |
| `screenshot [file.png \| -]` | Save the screen as PNG | control socket |
| `tap X Y [--hold MS]`, `swipe X1 Y1 X2 Y2 [--duration MS]` | Touch, in panel pixels (1080x2340) | control socket |
| `power`, `volume up\|down` `[--hold MS]` | Side buttons | control socket |
| `home`, `back`, `key NAME`, `text TEXT` | Android keys, and ASCII text into the focused field | adb |
| `sensor accel\|gyro\|mag X Y Z` | m/s², rad/s, µT | control socket |
| `sensor pressure\|light VALUE`, `sensor proximity near\|far` | hPa, lux | control socket |
| `stats` | Display latency statistics | control socket |
| `snapshot save [NAME]`, `restore NAME`, `list` | Memory and disk of the running phone. Restoring loses everything since then | control socket |
| `shell [-- COMMAND]` | Run a command, or open a shell | adb |
| `install APK [SPLIT ...]` | One APK, or a base APK with its splits | adb |
| `push`, `pull`, `ls`, `rm` | Files on the phone | adb |
| `logcat [--lines N] [--level E] [--tag TAG] [--follow]` | Android log | adb |
| `ui-tree [--xml]` | Elements on the screen, with the point to tap | adb |
| `connect`, `mcp` | Coding agents, see below | |

`virtual COMMAND --help` shows the options.

**JSON.** With `--json` a command prints one JSON object on stdout. Errors look like this:

```json
{"error":{"code":"EMULATOR_UNREACHABLE","message":"...","exitCode":3}}
```

**Exit codes.** 0 ok, 1 failure, 2 usage, 3 emulator or adb unreachable, 4 unavailable in this edition. `virtual shell` returns the code of its command.

## Settings

| Option | Variable | Default |
| --- | --- | --- |
| `--control-socket PATH \| HOST:PORT` | `DM2Q_CONTROL_SOCKET` | The live socket in `run-macos/`, `run-linux/` or `run/` of the checkout, or `~/.dm2q/ctl.sock` |
| `--adb-serial SERIAL` | `DM2Q_ADB_SERIAL` | `127.0.0.1:5555` |
| `--shared-dir DIR[:CONTAINER_DIR]` | `DM2Q_SHARED_DIR` | none |
| | `DM2Q_HOME` | The emulator checkout around the current directory or this package |
| | `DM2Q_ADB` | `adb` on the PATH or in the Android SDK |
| | `DM2Q_VIEWER_URL` | `http://127.0.0.1:8080` |
| | `DM2Q_COMPOSE_FILE` | The compose file in the checkout |
| | `DM2Q_STATE_DIR` | `~/.dm2q`, for snapshots and the emulator log |

adb works the same with the phone's own USB debugging and with a `hostlinkd` listener on loopback.

### Docker

A Unix socket in a container is awkward to use from outside, so `docker-compose.yml` publishes it as a TCP port. The emulator writes screenshots and snapshots to its own file system, so the compose file mounts a directory for them. Name both sides, or set `DM2Q_CONTROL_SOCKET` and `DM2Q_SHARED_DIR`:

```sh
# docker-compose.yml publishes 127.0.0.1:7555 and mounts ./exchange at /exchange
virtual --control-socket 127.0.0.1:7555 --shared-dir ./exchange:/exchange screenshot
```

Without a shared directory, screenshots are taken with adb (the result says `"source": "adb"`), and snapshots return `SHARED_DIR_REQUIRED`.

> The control socket and adb have no password. Publish both ports on `127.0.0.1` only.

## Connect a coding agent

```sh
virtual connect claude-code            # or codex, cursor, antigravity, or several
virtual connect                        # every agent found on this computer
virtual connect --dry-run              # show the change, write nothing
virtual connect cursor --print         # show the settings to add by hand
virtual connect claude-code --remove
```

| Agent | File |
| --- | --- |
| Claude Code | `~/.claude.json` |
| Codex | `~/.codex/config.toml` |
| Cursor | `~/.cursor/mcp.json` |
| Antigravity | `~/.gemini/config/mcp_config.json` |

The entry is called `virtual` and starts `virtual mcp` on stdio. `--control-socket`, `--adb-serial` and `--shared-dir` given to `connect` are stored in it. Other settings stay, the old file is kept as `*.dm2q-backup`, and an entry `virtual` of another program is replaced only with `--force`. An entry `dm2q` that an earlier version made is renamed. Start a new session of the agent afterwards.

`connect` also installs [SKILL.md](../tools/cli/SKILL.md), which tells the agent how to use the phone:

| Agent | Skill |
| --- | --- |
| Claude Code | `~/.claude/skills/virtual/SKILL.md`, or in `CLAUDE_CONFIG_DIR` |
| Codex, Cursor, Antigravity | `~/.agents/skills/virtual/SKILL.md` |

`--remove` takes it out again, once no other connected agent uses it. Another skill with that name is kept, unless you pass `--force`.

For any other MCP client, run the command `virtual` with the argument `mcp`.

## MCP tools

| Tool | Arguments |
| --- | --- |
| `list_capabilities` | |
| `list_phones`, `list_boards` | |
| `get_phone` | `id?` |
| `screenshot` | returns a PNG as MCP `image` content |
| `tap` | `x`, `y`, `holdMs?` |
| `swipe` | `x1`, `y1`, `x2`, `y2`, `durationMs?` |
| `key` | `key`, `holdMs?` |
| `press_power` | `holdMs?` |
| `type` | `text` |
| `tilt` | `pitch`, `roll`, in degrees from -180 to 180. Returns `accel` in m/s²; 0/0 is `[0, 0, 9.81]` |
| `set_sensor` | `sensor`, `values`: `[x, y, z]`, `[value]`, or `["near"]` / `["far"]` |
| `snapshot` | `name?` |
| `rewind` | `name` |
| `list_snapshots` | |
| `safe_shell` | `command`, `timeoutSeconds?` |
| `install_apk` | `paths` |
| `push_file` | `localPath`, `remotePath` |
| `pull_file` | `remotePath`, `localPath`, `overwrite?` |
| `list_files`, `rm_file` | `path` |
| `get_logcat` | `lines?`, `level?`, `tag?` |
| `ui_tree` | `format?`: `nodes` or `xml` |

Paths on this computer must be absolute. Calls run one after another, in the order they arrive. A tool that fails returns `isError: true` and `{"error":{"code","message"}}`. One server controls one phone; for a second phone, add a second entry with another `DM2Q_CONTROL_SOCKET` and `DM2Q_ADB_SERIAL`.

An agent with this server can run any command on the phone, and read and write files on this computer through `push_file` and `pull_file`.

## Unavailable in Self-Hosted Edition

These names exist so that people and agents get a clear answer. They do nothing else: commands exit with 4, tools return `isError: true`, and both carry the code `FEATURE_UNAVAILABLE_SELF_HOSTED`. `virtual features` and `list_capabilities` show the same list.

| Feature | Commands | MCP tools |
| --- | --- | --- |
| Accounts | `login`, `logout`, `whoami` | |
| Billing and metering | `billing`, `usage` | |
| Cloud phones | | `acquire_phone`, `wait_phone_ready`, `release_phone`, `open_display` |
| Cloud storage | | `upload_file`, `list_uploads`, `delete_file` |
| Text messages | | `sms_inject` |
| Tracing | `trace` | `trace_start`, `trace_status`, `trace_events`, `api_report`, `trace_stop` |
| Code instrumentation | `frida` | |
| Network capture and tracing | `pcap`, `wan-trace` | |

## Development

```sh
npm ci && npm run build && npm test
```

The tests start the real CLI and a live `virtual mcp` process against a mock control socket (Unix and TCP) and a mock adb. They do not boot a phone.
