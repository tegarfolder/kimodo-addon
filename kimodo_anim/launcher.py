"""Starts the motion server from its .bat file and waits until it answers (no bpy, runs on a thread)."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from urllib.parse import urlparse

from . import client

DEFAULT_PORT = 8765
READY_TIMEOUT = 900.0  # loading 16 GB of text encoder from a slow disk takes minutes
SUPPORTED = os.name == 'nt'


class LaunchError(RuntimeError):
    pass


def check_script(script):
    if not SUPPORTED:
        raise LaunchError("Starting the server from Blender works on Windows only. Start it in a terminal")
    if not script:
        raise LaunchError("Set the Start Server File in the add-on preferences first")
    if not script.lower().endswith((".bat", ".cmd")):
        raise LaunchError("The Start Server File must be a .bat file, such as start_kimodo_server.bat")
    if not os.path.isfile(script):
        raise LaunchError(f"The Start Server File does not exist: {script}")


def open_window(script, url, api_key=""):
    """Run the .bat in its own console window. It keeps running when Blender closes."""
    # Blender's own Python settings would confuse the server's Python.
    env = {k: v for k, v in os.environ.items() if k.upper() not in {"PYTHONHOME", "PYTHONPATH"}}
    if api_key:
        env["KIMODO_API_KEY"] = api_key  # not an argument: those are visible to other programs
    port = urlparse(url).port or 80
    args = f" --port {port}" if port != DEFAULT_PORT else ""
    # With /s, cmd removes only the outermost quotes, so any folder name works.
    shell = os.environ.get("COMSPEC", "cmd.exe")
    return subprocess.Popen(f'"{shell}" /s /c ""{script}"{args}"', cwd=os.path.dirname(script), env=env,
                            creationflags=subprocess.CREATE_NEW_CONSOLE)


class ServerStart:
    """Starts the server unless one already answers at the URL, then waits for it."""

    def __init__(self, script, url, api_key=""):
        self.script = script
        self.url = url
        self.api_key = api_key
        self.process = None
        self.info = None      # the /health answer, once ready
        self.error = None
        self.done = False
        self.stopped = False  # set to stop waiting; the server itself goes on
        self.started = time.time()
        self.thread = threading.Thread(target=self._run, name="KimodoStartServer", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            self.info = self._launch()
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.done = True

    def _health(self):
        """The /health answer, or None if nothing listens there (yet)."""
        try:
            return client.health(self.url, api_key=self.api_key)
        except client.Unreachable:
            return None

    def _launch(self):
        info = self._health()
        if info:
            return info
        self.process = open_window(self.script, self.url, self.api_key)
        while not self.stopped:
            time.sleep(0.5)
            closed = self.process.poll() is not None
            info = self._health()
            if info:
                return info
            if closed:
                raise LaunchError("The server window closed before the server was ready")
            if self.elapsed > READY_TIMEOUT:
                raise LaunchError(f"No answer after {READY_TIMEOUT / 60:.0f} minutes. Look at the server window")
        return None

    @property
    def elapsed(self):
        return time.time() - self.started
