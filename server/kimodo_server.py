#!/usr/bin/env python3
"""Kimodo motion server for the Blender "Kimodo Text to Animation" add-on.

Endpoints (JSON):
  GET  /health    engine, model, fps, skeleton, busy flag
  GET  /rig       rest-pose BVH used by Blender to spawn the rig (?model=smplx, ?body=1)
  POST /generate  {"prompt", "duration", "seed", "steps", "cfg", "post_process",
                   "transition_frames", "tail", "model", "path", "targets"}
                   -> {"bvh", "fps", "num_frames", "tail", ...}
  POST /rephrase  {"prompt"} -> {"clips": [{"prompt", "seconds"}, ...]}
  POST /cancel    {"job"} stops the /generate or /rephrase request that was sent with this "job" id

Run with the real model (inside the Python env where kimodo is installed):
  python kimodo_server.py --model kimodo-soma-rp --text-encoder-device cpu

Run without a GPU to test the add-on (procedural motion, not AI):
  python kimodo_server.py --mock
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import body_mesh  # noqa: E402
from model_files import ModelsMissing  # noqa: E402
from motion_utils import TailError  # noqa: E402
from path_utils import PathError, parse_path  # noqa: E402
from rephrase import RephraseError  # noqa: E402
from target_utils import TargetError, parse_targets  # noqa: E402

API_VERSION = 1
SERVER_VERSION = "1.4.0"
MAX_BODY_BYTES = 32 * 1024 * 1024


class RequestError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _number(body, key, default, lo, hi, cast=float):
    value = body.get(key, default)
    if value is None:
        return default
    try:
        value = cast(value)
    except (TypeError, ValueError):
        raise RequestError(f"'{key}' must be a number")
    if not (lo <= value <= hi):
        raise RequestError(f"'{key}' must be between {lo} and {hi}")
    return value


def parse_prompt(body):
    if not isinstance(body, dict):
        raise RequestError("Request body must be a JSON object")
    prompt = " ".join(str(body.get("prompt", "")).split())
    if not prompt:
        raise RequestError("'prompt' is required")
    if len(prompt) > 1000:
        raise RequestError("'prompt' is too long (max 1000 characters)")
    return prompt


def parse_generate_request(body, fps):
    prompt = parse_prompt(body)

    duration = _number(body, "duration", 4.0, 0.2, 60.0)
    if body.get("num_frames") is not None:
        num_frames = _number(body, "num_frames", None, 2, 3600, int)
    else:
        num_frames = max(2, int(round(duration * fps)))

    seed = body.get("seed")
    try:
        seed = int(seed) if seed is not None else -1
    except (TypeError, ValueError):
        raise RequestError("'seed' must be an integer")
    if seed < 0:
        seed = random.randrange(0, 2**31 - 1)

    cfg = body.get("cfg", [2.0, 2.0])
    if isinstance(cfg, (int, float)):
        cfg = [cfg]
    if not isinstance(cfg, list) or not 1 <= len(cfg) <= 2:
        raise RequestError("'cfg' must be one or two numbers")
    try:
        cfg = [float(c) for c in cfg]
    except (TypeError, ValueError):
        raise RequestError("'cfg' must be one or two numbers")

    tail = body.get("tail")
    if tail is not None and not isinstance(tail, dict):
        raise RequestError("'tail' must be an object or null")

    try:
        path = parse_path(body.get("path"))
        targets = parse_targets(body.get("targets"), num_frames)
    except (PathError, TargetError) as exc:
        raise RequestError(str(exc))

    return {
        "prompt": prompt,
        "num_frames": num_frames,
        "seed": seed,
        "steps": _number(body, "steps", 100, 1, 1000, int),
        "cfg": cfg,
        "post_process": bool(body.get("post_process", True)),
        "transition_frames": _number(body, "transition_frames", 5, 1, 60, int),
        "tail": tail,
        "path": path,
        "targets": targets,
    }


# Motion models the add-on can ask for, by body type.
FAMILIES = {"soma": "kimodo-soma-rp", "smplx": "kimodo-smplx-rp"}


def family_of(engine):
    if engine.name == "mock":
        return "mock"
    return next((f for f in FAMILIES if f in engine.skeleton_name.lower()), engine.skeleton_name.lower())


class App:
    """Holds the motion models. The first one is loaded at start, others when first used."""

    def __init__(self, engine, api_key=None, families=None, load=None, load_rephraser=None):
        self.engine = engine  # the default one
        self.engines = {family_of(engine): engine}
        self.families = families or (lambda: {})
        self.load = load
        self.load_rephraser = load_rephraser
        self.rephraser = None
        self.api_key = api_key or None
        self.lock = threading.Lock()
        self.busy = False
        self.cancelled = set()  # job ids; an id can arrive before its request does

    def cancel(self, body):
        """Does not take the lock: the job to stop is holding it."""
        job = body.get("job") if isinstance(body, dict) else None
        if not isinstance(job, str) or not 0 < len(job) <= 64:
            raise RequestError("'job' is required")
        self.cancelled.add(job)
        return {"ok": True}

    def cancel_check(self, body):
        """A function that the work calls often; it raises once the client has cancelled."""
        job, t0 = body.get("job") if isinstance(body, dict) else None, time.time()

        def check():
            if isinstance(job, str) and job in self.cancelled:
                self.cancelled.discard(job)
                print(f"[kimodo] cancelled after {time.time() - t0:.1f}s", flush=True)
                raise RequestError("Cancelled", status=409)
        return check

    def get_engine(self, family):
        """Engine for "soma", "smplx" or None (default). Call with the lock held."""
        if not family:
            return self.engine
        family = str(family).lower()
        if family not in self.engines:
            if self.engine.name == "mock":
                if family == "soma":
                    return self.engine  # stands in for the default model
                raise RequestError("The mock server only has its own skeleton")
            if family == "mock":
                raise RequestError("This rig was made with the mock server. Spawn a new rig")
            if self.load is None or family not in FAMILIES:
                raise RequestError(f"Unknown model '{family}'")
            try:
                self.engines[family] = self.load(family)
            except ModelsMissing as exc:
                raise RequestError(str(exc), status=409)
        return self.engines[family]

    def health(self):
        e = self.engine
        return {
            "ok": True,
            "api": API_VERSION,
            "server_version": SERVER_VERSION,
            "engine": e.name,
            "model": e.model_name,
            "fps": e.fps,
            "skeleton": e.skeleton_name,
            "device": str(getattr(e, "device", "")),
            "busy": self.busy,
            "features": ["path", "body", "models", "targets", "cancel"] + ["rephrase"] * bool(self.load_rephraser),
            "models": self.families(),
        }

    def rig(self, family=None, body=False):
        with self.lock:
            e = self.get_engine(family)
            out = {"ok": True, "bvh": e.rig_bvh(), "fps": e.fps, "skeleton": e.skeleton_name,
                   "engine": e.name, "model": e.model_name, "family": family_of(e)}
            if body:
                try:
                    out["body"] = body_mesh.encode(e.body_mesh())
                except body_mesh.BodyUnavailable as exc:
                    out["body_error"] = str(exc)
        return out

    def rephrase(self, body):
        prompt = parse_prompt(body)
        if self.load_rephraser is None:
            raise RequestError("This server cannot rephrase prompts", status=409)
        check = self.cancel_check(body)
        with self.lock:
            self.busy = True
            t0 = time.time()
            try:
                check()
                if self.rephraser is None:
                    print("[kimodo] loading the text model for rephrasing...", flush=True)
                    self.rephraser = self.load_rephraser()
                clips = self.rephraser(prompt, check)
            except RephraseError as exc:
                raise RequestError(str(exc))
            finally:
                self.busy = False
        elapsed = time.time() - t0
        print(f"[kimodo] rephrased {prompt!r} in {elapsed:.1f}s: "
              + " / ".join(f"{c['prompt']} ({c['seconds']:g} s)" for c in clips), flush=True)
        return {"ok": True, "prompt": prompt, "clips": clips, "elapsed": round(elapsed, 3)}

    def generate(self, body):
        check = self.cancel_check(body)
        with self.lock:
            self.busy = True
            t0 = time.time()
            try:
                check()
                e = self.get_engine(body.get("model") if isinstance(body, dict) else None)
                req = parse_generate_request(body, e.fps)
                print(f"[kimodo] generating {req['num_frames']} frames, seed {req['seed']}"
                      f"{', along a path' if req['path'] else ''}"
                      f"{', %d targets' % len(req['targets']['frames']) if req['targets'] else ''}"
                      f": {req['prompt']!r}", flush=True)
                out = e.generate(**req, check=check)
            except (TailError, TargetError) as exc:
                raise RequestError(str(exc))
            finally:
                self.busy = False
        elapsed = time.time() - t0
        print(f"[kimodo] done in {elapsed:.1f}s", flush=True)
        for w in out.get("warnings", []):
            print(f"[kimodo] warning: {w}", flush=True)
        return {
            "ok": True,
            "prompt": req["prompt"],
            "bvh": out["bvh"],
            "fps": e.fps,
            "num_frames": out["num_frames"],
            "seed": req["seed"],
            "tail": out.get("tail"),
            "path": out.get("path"),
            "targets": out.get("targets"),
            "warnings": out.get("warnings", []),
            "elapsed": round(elapsed, 3),
            "engine": e.name,
            "model": e.model_name,
            "skeleton": e.skeleton_name,
        }


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"KimodoServer/{SERVER_VERSION}"
        protocol_version = "HTTP/1.1"

        def _send(self, status, payload):
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self):
            if app.api_key and self.headers.get("X-Kimodo-Key", "") != app.api_key:
                self._send(401, {"ok": False, "error": "Missing or wrong API key (X-Kimodo-Key)."})
                return False
            return True

        def _run(self, fn, *args):
            try:
                self._send(200, fn(*args))
            except RequestError as exc:
                self._send(exc.status, {"ok": False, "error": str(exc)})
            except Exception as exc:  # report engine errors to Blender instead of dropping the socket
                traceback.print_exc()
                self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self):
            url = urlparse(self.path)
            path, query = url.path.rstrip("/") or "/", parse_qs(url.query)
            if not self._authorized():
                return
            if path in ("/", "/health"):
                self._run(app.health)
            elif path == "/rig":
                self._run(app.rig, query.get("model", [None])[0], query.get("body", ["0"])[0] == "1")
            else:
                self._send(404, {"ok": False, "error": f"Unknown endpoint {path}"})

        def do_POST(self):
            path = urlparse(self.path).path.rstrip("/")
            if not self._authorized():
                return
            post = {"/generate": app.generate, "/rephrase": app.rephrase, "/cancel": app.cancel}.get(path)
            if post is None:
                self._send(404, {"ok": False, "error": f"Unknown endpoint {path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send(400, {"ok": False, "error": "Missing or too large request body"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return
            self._run(post, body)

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[http] {self.address_string()} {fmt % args}\n")

    return Handler


def build_app(args):
    if args.mock:
        from mock_engine import MockEngine, MockRephraser
        return App(MockEngine(fps=args.mock_fps, delay=args.mock_delay), api_key=args.api_key,
                   load_rephraser=MockRephraser)
    if args.text_encoder_device:
        os.environ["TEXT_ENCODER_DEVICE"] = args.text_encoder_device
    import model_files
    model = model_files.use_local_models(args.model)  # before kimodo is imported
    os.environ.setdefault("TEXT_ENCODER_MODE", "local")
    from kimodo_engine import KimodoEngine

    def make(name, text_encoder=None):
        return KimodoEngine(model=name, device=args.device, standard_tpose=(args.bvh_rest == "tpose"),
                            text_encoder_fp32=args.text_encoder_fp32, text_encoder=text_encoder)

    engine = make(model)

    def load(family):
        name = model_files.find_motion_model(FAMILIES[family])
        if name is None:
            raise ModelsMissing(model_files.missing_help(FAMILIES[family]))
        print(f"[kimodo] loading {name}...", flush=True)
        return make(name, text_encoder=engine.model.text_encoder)  # the 16 GB part is shared

    def families():
        return {f: model_files.find_motion_model(name) for f, name in FAMILIES.items()}

    def load_rephraser():
        from rephrase import Rephraser
        return Rephraser(os.path.join(model_files.models_dir(), model_files.LLAMA))

    can_rephrase = model_files.is_complete(model_files.LLAMA)
    return App(engine, api_key=args.api_key, families=families, load=load,
               load_rephraser=load_rephraser if can_rephrase else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kimodo motion server for Blender")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="kimodo-soma-rp",
                    help="Kimodo model name or short key (default: latest SOMA RP model)")
    ap.add_argument("--device", default="cuda", help="Torch device for the motion model")
    ap.add_argument("--text-encoder-device", default=None,
                    help="Sets TEXT_ENCODER_DEVICE (use 'cpu' on GPUs with less than ~17 GB VRAM)")
    ap.add_argument("--text-encoder-fp32", action="store_true", help="Run the text encoder in fp32")
    ap.add_argument("--bvh-rest", choices=("tpose", "seed"), default="tpose",
                    help="Rest pose of exported BVH: standard T-pose or the BONES-SEED pose")
    ap.add_argument("--api-key", default=os.environ.get("KIMODO_API_KEY"),
                    help="Optional shared secret; clients must send it as X-Kimodo-Key")
    ap.add_argument("--mock", action="store_true", help="Procedural test motion, no GPU or model needed")
    ap.add_argument("--mock-fps", type=float, default=30.0)
    ap.add_argument("--mock-delay", type=float, default=0.5)
    args = ap.parse_args(argv)

    print("[kimodo] loading engine...", flush=True)
    try:
        app = build_app(args)
    except ModelsMissing as exc:
        print(f"\n[kimodo] {exc}\n\nRun download_models.bat (or: python model_files.py), then start "
              "the server again.", file=sys.stderr, flush=True)
        return 2
    info = app.health()
    print(f"[kimodo] engine={info['engine']} model={info['model']} fps={info['fps']} "
          f"skeleton={info['skeleton']}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    server.daemon_threads = True
    print(f"[kimodo] listening on http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
