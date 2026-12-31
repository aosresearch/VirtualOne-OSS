#!/usr/bin/env python3
"""Shows a running dm2q-emu in a web browser and sends touches and keys back to it.

  viewer.py --socket run-macos/stock.sock             browser on http://localhost:8080, emulator on this machine
  viewer.py --socket run-macos/stock.sock --bridge    no web page: offers the control socket on TCP port 8081
  viewer.py --connect host.docker.internal:8081       browser on http://localhost:8080, emulator behind a bridge

A container cannot open a Unix socket of the macOS host, nor see the screenshot files that the emulator writes there. The bridge
is for that: it takes the same command lines as the emulator, except that "screenshot" has no path and answers "png LENGTH", then
the picture itself. Python standard library only.
"""
import argparse
import http.server
import json
import os
import re
import signal
import socket
import socketserver
import sys
import tempfile
import threading
import time

PNG_START, PNG_END = b"\x89PNG\r\n\x1a\n", b"IEND\xaeB`\x82"
FRAME_WAIT_SECONDS = 10
REPLY_SECONDS = 110  # the longest swipe or press takes 100 s
MAX_LINE = 256
MAX_FRAME = 64 << 20

# What a browser or a bridge client may send, with the number of arguments. Commands that name files on the host are not here.
COMMANDS = {"tap": (2, 2), "hold": (3, 3), "swipe": (4, 5), "down": (2, 2), "up": (2, 2),
            "power": (0, 1), "volup": (0, 1), "voldown": (0, 1), "keyevent": (1, 1), "ping": (0, 0)}


class ViewerError(Exception):
    pass


def check_line(line):
    """The command in the form that goes to the emulator, or ViewerError."""
    if line.startswith("text "):
        payload = line[5:]
        if not 0 < len(payload) <= 250 or any(not 0x20 <= ord(ch) <= 0x7E for ch in payload):
            raise ViewerError("not a valid command")
        return line
    name, *values = line.split(" ")
    low, high = COMMANDS.get(name, (1, 0))
    if not low <= len(values) <= high or not all(re.fullmatch(r"[0-9]{1,5}", value) for value in values):
        raise ViewerError("not a valid command")
    if name == "keyevent" and not 1 <= int(values[0]) <= 999:
        raise ViewerError("not a valid command")
    return line


class Link:
    """A connection to the emulator's control socket or to a bridge. One request at a time; reconnects by itself."""

    def __init__(self, open_connection):
        self.open_connection = open_connection
        self.lock = threading.Lock()
        self.stream = None

    def request(self, line, payload=False):
        with self.lock:
            try:
                if self.stream is None:
                    with self.open_connection() as connection:
                        connection.settimeout(REPLY_SECONDS)
                        self.stream = connection.makefile("rwb")
                self.stream.write(line.encode() + b"\n")
                self.stream.flush()
                data = b""
                while True:
                    reply = self.stream.readline(65536).decode("utf-8", "replace")
                    if not reply.endswith("\n"):
                        raise OSError("the emulator closed the connection")
                    if reply == "ok\n":
                        return data
                    if reply.startswith("error: "):
                        raise ViewerError(reply[7:].strip())
                    if payload and reply.startswith("png "):
                        length = int(reply[4:])
                        if not 0 < length <= MAX_FRAME:
                            raise ValueError("bad frame length")
                        data = self.stream.read(length)
                        if len(data) != length:
                            raise OSError("the frame was cut short")
            except (OSError, ValueError) as error:
                self.close()
                raise ViewerError("no connection to the emulator: %s" % error) from None

    def close(self):
        stream, self.stream = self.stream, None
        if stream:
            try:
                stream.close()
            except OSError:
                pass


class LocalEmulator:
    """The control socket of an emulator on this machine. Pictures come through files in a private directory."""

    def __init__(self, path):
        def connect():
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                connection.connect(path)
            except OSError:
                connection.close()
                raise
            return connection
        # Two connections, so that a long swipe or key press does not hold up a request that is only waiting for its file.
        self.link, self.frames = Link(connect), Link(connect)
        self.directory = tempfile.TemporaryDirectory(prefix="dm2q-viewer-")
        self.lock = threading.Lock()
        self.count = 0

    def command(self, line):
        self.link.request(check_line(line))

    def screenshot(self):
        with self.lock:  # The emulator remembers one path at a time.
            self.count += 1
            path = os.path.join(self.directory.name, "%d.png" % self.count)
            self.frames.request("screenshot " + path)
            deadline = time.monotonic() + FRAME_WAIT_SECONDS
            while time.monotonic() < deadline:
                try:
                    with open(path, "rb") as file:
                        data = file.read()
                    if data.startswith(PNG_START) and data.endswith(PNG_END):
                        os.unlink(path)
                        return data
                except FileNotFoundError:
                    pass
                time.sleep(0.005)
            raise ViewerError("the emulator has not drawn a picture yet")


class RemoteEmulator:
    """An emulator behind a bridge."""

    def __init__(self, host, port):
        def connect():
            return socket.create_connection((host, port), timeout=5)
        self.link, self.frames = Link(connect), Link(connect)

    def command(self, line):
        self.link.request(check_line(line))

    def screenshot(self):
        return self.frames.request("screenshot", payload=True)


class BridgeHandler(socketserver.StreamRequestHandler):
    def handle(self):
        while True:
            line = self.rfile.readline(MAX_LINE)
            if not line.endswith(b"\n"):
                return
            try:
                text = line.decode("ascii", "replace").rstrip("\r\n")
                if text == "screenshot":
                    data = self.server.emulator.screenshot()
                    self.wfile.write(b"png %d\n" % len(data) + data + b"ok\n")
                    continue
                # A web page can make a browser send HTTP to this port. Hang up at the first line that is no command, before its body.
                check_line(text)
            except ViewerError as error:
                self.wfile.write(b"error: %s\n" % str(error).encode())
                if text != "screenshot":
                    return
                continue
            try:
                self.server.emulator.command(text)
                self.wfile.write(b"ok\n")
            except ViewerError as error:
                self.wfile.write(b"error: %s\n" % str(error).encode())


class Quiet:
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):  # OSError: the other side has gone.
            super().handle_error(request, client_address)


class Bridge(Quiet, socketserver.ThreadingTCPServer):
    allow_reuse_address = True


class PageHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def answer(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def refuse(self, status, text):
        self.close_connection = True  # A body may be left unread.
        self.answer(status, "text/plain; charset=utf-8", (text + "\n").encode())

    def host_allowed(self):
        """Another name for this address in a browser means that a foreign page points its own name here."""
        name = re.sub(r":[0-9]+$", "", self.headers.get("Host", "")).lower()
        return "*" in self.server.hosts or name in self.server.hosts

    def do_GET(self):
        if not self.host_allowed():
            return self.refuse(403, "unknown host name; see --allow-host")
        path = self.path.split("?")[0]
        if path == "/":
            return self.answer(200, "text/html; charset=utf-8", PAGE)
        try:
            if path == "/frame.png":
                return self.answer(200, "image/png", self.server.emulator.screenshot())
            if path == "/healthz":
                self.server.emulator.command("ping")
                return self.answer(200, "text/plain", b"ok\n")
        except ViewerError as error:
            return self.refuse(503, str(error))
        self.refuse(404, "not found")

    def do_POST(self):
        if not self.host_allowed():
            return self.refuse(403, "unknown host name; see --allow-host")
        # A page of another site cannot send this type without asking first, and nobody answers that question here.
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self.refuse(415, "application/json only")
        length = self.headers.get("Content-Length", "")
        if self.path != "/input" or not length.isdigit() or int(length) > 4096:
            return self.refuse(400, "bad request")
        try:
            line = check_line(str(json.loads(self.rfile.read(int(length)))["command"]))
        except (ValueError, KeyError, TypeError, ViewerError):
            return self.refuse(400, "not a valid command")
        try:
            self.server.emulator.command(line)
        except ViewerError as error:
            return self.refuse(503, str(error))
        self.answer(200, "text/plain", b"ok\n")

    def log_message(self, *_):
        pass


class Page(Quiet, http.server.ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer also looks up the name of the address here, which takes half a minute where the name server does not answer.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


PAGE = rb"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>dm2q-emu</title>
<style>
body{margin:0;height:100dvh;display:flex;flex-direction:column;align-items:center;gap:8px;background:#111;color:#ccc;font:14px system-ui}
#screen{flex:1;min-height:0;max-width:100vw;touch-action:none;user-select:none;cursor:pointer;margin-top:8px}
nav{display:flex;gap:8px;align-items:center;padding-bottom:8px}button{font:inherit;padding:8px 14px}
</style>
<canvas id="screen" width="1080" height="2340"></canvas>
<nav><button data-key="power">Power</button><button data-key="voldown">Vol -</button><button data-key="volup">Vol +</button>
<span id="status" role="status">connecting</span></nav>
<script>
const screen_ = document.getElementById('screen'), status_ = document.getElementById('status'), pause = ms => new Promise(r => setTimeout(r, ms));
let queue = Promise.resolve();
function send(next) {   // In order, one at a time. next() says what to send when it is its turn.
  queue = queue.then(async () => {
    const command = next();
    if (!command) return;
    const reply = await fetch('/input', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({command})});
    if (!reply.ok) status_.textContent = await reply.text();
  }).catch(e => { status_.textContent = e.message; });
}
async function draw() {
  for (;;) {
    const start = performance.now();
    try {
      const reply = await fetch('/frame.png');
      if (!reply.ok) throw new Error(await reply.text());
      const frame = await createImageBitmap(await reply.blob());
      if (screen_.width !== frame.width || screen_.height !== frame.height) { screen_.width = frame.width; screen_.height = frame.height; }
      screen_.getContext('2d').drawImage(frame, 0, 0); frame.close();
      status_.textContent = Math.round(performance.now() - start) + ' ms per frame';
      await pause(document.hidden ? 1000 : 30);
    } catch (e) { status_.textContent = e.message; await pause(1000); }
  }
}
// Pixels of the picture, not of the page.
const place = e => { const r = screen_.getBoundingClientRect(), at = (v, n) => Math.max(0, Math.min(n - 1, Math.round(v * n)));
  return at((e.clientX - r.left) / r.width, screen_.width) + ' ' + at((e.clientY - r.top) / r.height, screen_.height); };
let finger = null, last = 0, moved = null, press = 0;
screen_.addEventListener('pointerdown', e => { if (finger !== null || e.button) return; finger = e.pointerId; screen_.setPointerCapture(finger);
  const at = place(e); send(() => 'down ' + at); });
screen_.addEventListener('pointermove', e => { if (e.pointerId !== finger || e.timeStamp - last < 16) return; last = e.timeStamp;
  if (moved === null) send(() => { const to = moved; moved = null; return 'down ' + to; }); moved = place(e); });
for (const end of ['pointerup', 'pointercancel']) screen_.addEventListener(end, e => { if (e.pointerId !== finger) return;
  finger = null; const at = place(e); send(() => 'up ' + at); });
for (const button of document.querySelectorAll('button')) {   // held as long as the button is
  button.addEventListener('pointerdown', e => { press = e.timeStamp; });
  button.addEventListener('click', e => { const held = e.detail ? Math.round(e.timeStamp - press) : 0;
    send(() => button.dataset.key + ' ' + Math.max(100, Math.min(10000, held))); });
}
const KEYMAP = {Enter:66, Backspace:67, Delete:112, Tab:61, Escape:111, ' ':62,
  ArrowUp:19, ArrowDown:20, ArrowLeft:21, ArrowRight:22, Home:122, End:123, PageUp:92, PageDown:93};
window.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey) return;
  if (KEYMAP[e.key]) { e.preventDefault(); const code = KEYMAP[e.key]; send(() => 'keyevent ' + code); return; }
  if (e.key.length === 1) {
    const c = e.key.charCodeAt(0);
    if (c >= 0x21 && c <= 0x7e) { e.preventDefault(); const ch = e.key; send(() => 'text ' + ch); }
  }
});
window.addEventListener('paste', e => {
  const raw = (e.clipboardData || window.clipboardData)?.getData('text') || '';
  if (!raw) return;
  e.preventDefault();
  const lines = raw.replace(/\r\n?/g, '\n').split('\n');
  lines.forEach((part, idx) => {
    const ascii = part.replace(/[^\x20-\x7e]/g, '');
    for (let i = 0; i < ascii.length; i += 200) {
      const chunk = ascii.slice(i, i + 200);
      send(() => 'text ' + chunk);
    }
    if (idx + 1 < lines.length) send(() => 'keyevent 66');
  });
});
draw();
</script>
"""


def address(text):
    host, colon, port = text.rpartition(":")
    if not colon or not host or not port.isdigit() or int(port) > 65535:
        raise argparse.ArgumentTypeError("%r is not HOST:PORT" % text)
    return host, int(port)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--socket", metavar="PATH", help="the emulator's --control-socket")
    source.add_argument("--connect", metavar="HOST:PORT", type=address, help="a viewer.py --bridge")
    parser.add_argument("--bridge", action="store_true", help="serve the control socket over TCP instead of a web page")
    parser.add_argument("--listen", metavar="HOST:PORT", type=address, help="default 127.0.0.1:8080, with --bridge 127.0.0.1:8081. "
                        "Whoever reaches it controls the phone; there is no password")
    parser.add_argument("--allow-host", metavar="NAME", action="append", default=[], help="further host name to accept in the address bar, "
                        "* for any")
    options = parser.parse_args()
    if options.bridge and not options.socket:
        parser.error("--bridge needs --socket")
    emulator = LocalEmulator(options.socket) if options.socket else RemoteEmulator(*options.connect)
    listen = options.listen or ("127.0.0.1", 8081 if options.bridge else 8080)
    try:
        server = Bridge(listen, BridgeHandler) if options.bridge else Page(listen, PageHandler)
    except OSError as error:
        sys.exit("cannot listen on %s:%d: %s" % (*listen, error))
    server.emulator = emulator
    server.hosts = {"localhost", "127.0.0.1", listen[0], *options.allow_host}
    print(("bridge on %s:%d" if options.bridge else "viewer on http://%s:%d") % server.server_address[:2], flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
