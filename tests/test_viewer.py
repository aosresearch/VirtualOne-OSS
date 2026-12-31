#!/usr/bin/env python3
"""Runs tools/viewer/viewer.py as users do, against a stand-in for the emulator's control socket: python3 tests/test_viewer.py"""
import http.client
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib

VIEWER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "viewer", "viewer.py")
WIDTH, HEIGHT = 108, 234


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def make_png(shade):
    rows = b"".join(b"\0" + bytes((shade, 0, y % 256)) * WIDTH for y in range(HEIGHT))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def decode_png(data):
    """Checks every CRC and the size of the picture, and returns (width, height, first red value)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "signature"
    at, parts = 8, {}
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        assert struct.unpack(">I", data[at + 8 + size:at + 12 + size])[0] == zlib.crc32(kind + body), "crc of %r" % kind
        parts[kind] = parts.get(kind, b"") + body
        at += 12 + size
    width, height = struct.unpack(">II", parts[b"IHDR"][:8])
    pixels = zlib.decompress(parts[b"IDAT"])
    assert len(pixels) == height * (1 + width * 3) and b"IEND" in parts
    return width, height, pixels[1]


class FakeEmulator:
    """Answers control lines as src/ControlInput.cpp does. A picture is written a moment after its "ok", and in two pieces."""

    def __init__(self, path):
        self.lines, self.shade, self.display = [], 0, True
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(path)
        self.listener.listen()
        self.acceptor = threading.Thread(target=self.accept, daemon=True)
        self.acceptor.start()

    def close(self):
        """Ends the thread too. One that is still in accept() can take a connection of the next test, whose socket has the same number."""
        try:
            self.listener.shutdown(socket.SHUT_RDWR)  # Linux: close() alone does not wake accept()
        except OSError:
            pass
        self.listener.close()
        self.acceptor.join(10)

    def accept(self):
        while True:
            try:
                connection = self.listener.accept()[0]
            except OSError:
                return
            threading.Thread(target=self.serve, args=(connection,), daemon=True).start()

    def serve(self, connection):
        with connection, connection.makefile("rwb") as stream:
            for raw in stream:
                line = raw.decode().rstrip("\n")
                name, _, rest = line.partition(" ")
                reply = "ok\n"
                if name == "screenshot":
                    if self.display:
                        self.shade = (self.shade + 1) % 256
                        threading.Timer(0.02, self.write, (rest, make_png(self.shade))).start()
                    else:
                        reply = "error: screenshot needs --display window\n"
                elif name in ("tap", "hold", "swipe", "down", "up", "power", "volup", "voldown", "keyevent", "text", "ping"):
                    self.lines.append(line)
                else:
                    self.lines.append("UNEXPECTED " + line)
                    reply = "error: unknown command\n"
                stream.write(reply.encode())
                stream.flush()

    @staticmethod
    def write(path, data):
        with open(path, "wb") as file:
            file.write(data[:50])
            file.flush()
            threading.Event().wait(0.02)
            file.write(data[50:])


class ViewerTest:
    """The same checks for both ways to reach the emulator; the subclasses start the viewer."""

    def start(self, *arguments):
        process = subprocess.Popen([sys.executable, VIEWER, *arguments], stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait, 10)
        self.addCleanup(process.terminate)
        line = process.stdout.readline()
        return int(re.search(r":(\d+)$", line).group(1))

    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(directory.cleanup)
        self.socket = os.path.join(directory.name, "ctl.sock")
        self.emulator = FakeEmulator(self.socket)
        self.addCleanup(self.emulator.close)
        self.port = self.start_viewer()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            connection.request(method, path, body, headers or {})
            reply = connection.getresponse()
            return reply.status, reply.getheader("Content-Type"), reply.read()
        finally:
            connection.close()

    def send(self, command, **headers):
        return self.request("POST", "/input", json.dumps({"command": command}), {"Content-Type": "application/json", **headers})[0]

    def test_page(self):
        status, kind, body = self.request("GET", "/")
        self.assertEqual((status, kind), (200, "text/html; charset=utf-8"))
        self.assertIn(b"/frame.png", body)
        self.assertEqual(self.request("GET", "/healthz")[0], 200)
        self.assertEqual(self.request("GET", "/etc/passwd")[0], 404)

    def test_frames(self):
        shades = []
        for _ in range(3):
            status, kind, body = self.request("GET", "/frame.png")
            self.assertEqual((status, kind), (200, "image/png"))
            width, height, shade = decode_png(body)
            self.assertEqual((width, height), (WIDTH, HEIGHT))
            shades.append(shade)
        self.assertEqual(shades, [1, 2, 3], "every request gets a new picture")

    def test_frames_at_the_same_time(self):
        results = []
        threads = [threading.Thread(target=lambda: results.append(decode_png(self.request("GET", "/frame.png")[2])[2])) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(results), [1, 2, 3, 4, 5, 6], "no picture is lost or mixed up")

    def test_input(self):
        commands = ["tap 540 1200", "hold 540 1200 800", "swipe 540 2000 540 600 300", "swipe 540 2000 540 600", "down 1 2", "down 3 4", "up 3 4",
                    "power", "power 1500", "volup", "voldown 200", "keyevent 66", "text hello world!"]
        for command in commands:
            self.assertEqual(self.send(command), 200, command)
        self.assertEqual(self.emulator.lines, commands)

    def test_refused_input(self):
        for command in ["", "tap 1", "tap a b", "tap 1 2 3", "tap -1 2", "tap 1 2\npower", "power 1\n", "screenshot /tmp/x", "snapshot /tmp/x",
                        "ram-dump /tmp/x", "rewind", "tap  1 2", "keyevent 0", "keyevent 1000", "text ", "text hi\npower", "text " + "a" * 251, None, 7]:
            self.assertEqual(self.send(command), 400, repr(command))
        for body in ["", "[]", "{}", "{", "null"]:
            self.assertEqual(self.request("POST", "/input", body, {"Content-Type": "application/json"})[0], 400, body)
        self.assertEqual(self.emulator.lines, [])

    def test_other_sites(self):
        body = json.dumps({"command": "power"})
        self.assertEqual(self.request("POST", "/input", body, {"Content-Type": "text/plain"})[0], 415, "a form or simple request")
        self.assertEqual(self.send("power", Host="evil.example:8080"), 403, "a name that was pointed at this address")
        self.assertEqual(self.request("GET", "/frame.png", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.emulator.lines, [])
        self.assertEqual(self.send("power", Host="localhost:8080"), 200)

    def test_emulator_errors(self):
        self.emulator.display = False
        status, _, body = self.request("GET", "/frame.png")
        self.assertEqual(status, 503)
        self.assertIn(b"needs --display window", body)
        self.emulator.display = True
        self.assertEqual(self.request("GET", "/frame.png")[0], 200, "and it goes on afterwards")


class UnixSocketTest(ViewerTest, unittest.TestCase):
    def start_viewer(self):
        return self.start("--socket", self.socket, "--listen", os.environ.get("VIEWER_TEST_LISTEN", "127.0.0.1:0"))

    def test_no_emulator(self):
        port, self.port = self.port, self.start("--socket", self.socket + ".none", "--listen", "127.0.0.1:0")
        self.assertEqual(self.request("GET", "/frame.png")[0], 503)
        self.assertEqual(self.send("power"), 503)
        self.port = port


class BridgeTest(ViewerTest, unittest.TestCase):
    def start_viewer(self):
        self.bridge = self.start("--socket", self.socket, "--bridge", "--listen", "127.0.0.1:0")
        return self.start("--connect", "127.0.0.1:%d" % self.bridge, "--listen", os.environ.get("VIEWER_TEST_LISTEN", "127.0.0.1:0"))

    def talk(self, data):
        with socket.create_connection(("127.0.0.1", self.bridge), timeout=10) as connection:
            connection.sendall(data)
            connection.shutdown(socket.SHUT_WR)
            reply = b""
            try:
                while part := connection.recv(65536):
                    reply += part
            except ConnectionResetError:  # It hung up with input unread.
                pass
            return reply

    def test_bridge_protocol(self):
        self.assertEqual(self.talk(b"tap 1 2\nping\n"), b"ok\nok\n")
        reply = self.talk(b"screenshot\n")
        head, data = reply.split(b"\n", 1)
        self.assertEqual(head, b"png %d" % (len(data) - 3))
        self.assertEqual(decode_png(data[:-3])[:2], (WIDTH, HEIGHT))
        self.assertEqual(data[-3:], b"ok\n")

    def test_bridge_refuses_file_commands_and_http(self):
        self.emulator.lines.clear()
        for data in [b"screenshot /tmp/x\npower\n", b"snapshot /tmp/x\npower\n", b"POST / HTTP/1.1\r\nHost: x\r\n\r\npower\n", b"x" * 5000 + b"\npower\n"]:
            self.assertNotIn(b"ok\n", self.talk(data))
        self.assertEqual(self.emulator.lines, [], "nothing after the bad line runs")


if __name__ == "__main__":
    unittest.main()
