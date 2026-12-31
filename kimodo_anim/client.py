"""HTTP client for the Kimodo server (stdlib only, safe to use from threads)."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from urllib.parse import quote, urlparse


class ServerError(RuntimeError):
    pass


class Unreachable(ServerError):
    """Nothing answers at the server URL."""


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_local_url(url):
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")


def _request(base_url, path, payload=None, timeout=30.0, api_key=""):
    url = base_url.rstrip("/") + path
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["X-Kimodo-Key"] = api_key
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    # Never route a local server through a system proxy.
    opener = _NO_PROXY_OPENER if is_local_url(url) else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read()
    except urllib.error.HTTPError as exc:
        try:
            msg = json.loads(exc.read().decode("utf-8")).get("error") or str(exc)
        except Exception:
            msg = str(exc)
        raise ServerError(f"Server error {exc.code}: {msg}") from None
    except urllib.error.URLError as exc:
        raise Unreachable(f"Cannot reach the Kimodo server at {base_url} ({exc.reason}). "
                          f"Is it running?") from None
    except TimeoutError:
        raise ServerError(f"The Kimodo server did not answer within {timeout:.0f}s") from None
    try:
        result = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ServerError("The server sent an invalid response (not JSON)") from None
    if not result.get("ok", False):
        raise ServerError(result.get("error", "Unknown server error"))
    return result


def health(base_url, timeout=5.0, api_key=""):
    return _request(base_url, "/health", timeout=timeout, api_key=api_key)


def get_rig(base_url, family="soma", body=False, timeout=120.0, api_key=""):
    return _request(base_url, f"/rig?model={quote(family)}&body={int(body)}", timeout=timeout, api_key=api_key)


def generate(base_url, payload, timeout=900.0, api_key=""):
    return _request(base_url, "/generate", payload=payload, timeout=timeout, api_key=api_key)


class GenerationJob:
    """Runs one /generate (or /rephrase) request on a background thread."""

    def __init__(self, base_url, payload, meta, timeout=900.0, api_key="", path="/generate"):
        self.path = path
        self.base_url = base_url
        self.id = uuid.uuid4().hex
        self.payload = {**payload, "job": self.id}
        self.meta = meta
        self.timeout = timeout
        self.api_key = api_key
        self.result = None
        self.error = None
        self.unreachable = False
        self.done = False
        self.cancelled = False
        self.cancel_error = None
        self.started = time.time()
        self.thread = threading.Thread(target=self._run, name="KimodoGenerate", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            self.result = _request(self.base_url, self.path, payload=self.payload, timeout=self.timeout,
                                   api_key=self.api_key)
        except Exception as exc:
            self.error = str(exc)
            self.unreachable = isinstance(exc, Unreachable)
        finally:
            self.done = True

    def cancel(self):
        """Tell the server to stop. The request then ends early, which sets `done`."""
        self.cancelled = True
        threading.Thread(target=self._cancel, name="KimodoCancel", daemon=True).start()

    def _cancel(self):
        try:
            _request(self.base_url, "/cancel", payload={"job": self.id}, timeout=10.0, api_key=self.api_key)
        except Exception as exc:
            self.cancel_error = str(exc)

    @property
    def elapsed(self):
        return time.time() - self.started
