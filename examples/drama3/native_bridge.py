"""Deadline-bound JSON line exchanges with llama-drama3-backbone."""
import json
import math
import os
import select
import subprocess
import time


class NativeBridge:
    def __init__(self, command, timeout=300, **popen_kwargs):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Expected a positive finite bridge timeout")
        self.timeout = timeout
        self._pending = bytearray()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, **popen_kwargs)
        try:
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
            self.ready = self._receive(time.monotonic() + timeout)
            if self.ready.get("ready") is not True:
                raise ValueError("Native backbone did not announce readiness")
        except BaseException:
            self.close(abort=True)
            raise

    @staticmethod
    def _wait(stream, event, deadline):
        poller = select.poll()
        poller.register(stream, event)
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not poller.poll(remaining * 1000):
            raise TimeoutError("Native backbone exchange timed out")

    def _receive(self, deadline):
        line = self._pending
        start = 0
        while True:
            end = line.find(b"\n", start)
            if end >= 0:
                if end + 1 == len(line):
                    self._pending = bytearray()
                else:
                    self._pending = line[end + 1:]
                    del line[end + 1:]
                reply = json.loads(line)
                if not isinstance(reply, dict):
                    raise ValueError("Expected a JSON object from the native backbone")
                return reply
            start = len(line)
            self._wait(self.process.stdout, select.POLLIN, deadline)
            chunk = self.process.stdout.read(65536)
            if chunk is None:
                continue
            if not chunk:
                raise EOFError("Native backbone closed stdout before a complete reply")
            line.extend(chunk)

    def request(self, payload):
        try:
            deadline = time.monotonic() + self.timeout
            data = memoryview((json.dumps(payload) + "\n").encode())
            while data:
                self._wait(self.process.stdin, select.POLLOUT, deadline)
                written = self.process.stdin.write(data)
                if written:
                    data = data[written:]
            return self._receive(deadline)
        except BaseException:
            self.close(abort=True)
            raise

    def close(self, *, abort=False):
        with self.process as process:
            process.stdin.close()
            if not abort:
                try:
                    process.wait(timeout=min(30, self.timeout))
                    return
                except subprocess.TimeoutExpired:
                    pass
            process.terminate()
            try:
                process.wait(timeout=min(1, self.timeout))
            except subprocess.TimeoutExpired:
                process.kill()  # Popen.__exit__ waits for the killed child and closes the pipes.
        if not abort:
            raise TimeoutError("Native backbone did not exit on EOF")
