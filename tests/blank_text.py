"""Run the real Kimodo motion model without the gated Llama text encoder.

The text embedding is replaced by zeros, which Kimodo treats as "no prompt", so
motion is real Kimodo output but ignores the prompt. For testing only:

    server/.venv/Scripts/python.exe tests/blank_text.py                  engine check
    server/.venv/Scripts/python.exe tests/blank_text.py serve --port N   test server

Set KIMODO_TEST_NO_LLAMA=1 to leave out Rephrase Prompt, which needs about 20 GB of free memory.
"""
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SERVER = os.path.join(ROOT, "server")
sys.path.insert(0, SERVER)
import model_files  # noqa: E402

_use_local = model_files.use_local_models
model_files.use_local_models = lambda name: _use_local(name, need_text=False)
if os.environ.get("KIMODO_TEST_NO_LLAMA"):
    _is_complete = model_files.is_complete
    model_files.is_complete = lambda name, *a: name != model_files.LLAMA and _is_complete(name, *a)
MOTION_MODEL = model_files.use_local_models("kimodo-soma-rp")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import kimodo  # noqa: E402


class BlankTextEncoder:
    def __call__(self, texts):
        n = 1 if isinstance(texts, str) else len(texts)
        return torch.zeros(n, 1, 4096), [1] * n


_load_model = kimodo.load_model
kimodo.load_model = lambda *a, **k: _load_model(*a, **{**k, "text_encoder": BlankTextEncoder()})


def check():
    from kimodo_engine import KimodoEngine
    spec = importlib.util.spec_from_file_location("bvh", os.path.join(ROOT, "kimodo_anim", "bvh.py"))
    bvh_mod = importlib.util.module_from_spec(spec)
    sys.modules["bvh"] = bvh_mod
    spec.loader.exec_module(bvh_mod)

    t = time.time()
    eng = KimodoEngine(model=MOTION_MODEL)
    print(f"loaded {eng.model_name} skeleton={eng.skeleton_name} fps={eng.fps} "
          f"out={len(eng.out_names)} in={len(eng.in_names)} native_bvh={eng._native_bvh} "
          f"subset={'none' if not eng._subset else len(eng._subset)} in {time.time() - t:.1f}s")
    print("rig bvh joints:", eng.rig_bvh().count("CHANNELS"))

    ok, tail, prev = True, None, None
    for i in range(3):
        t = time.time()
        r = eng.generate("test", 90, 10 + i, 100, [2.0, 2.0], i == 2, 5, tail)
        dt = time.time() - t
        cur = np.asarray(r["tail"]["posed_joints"], dtype=float).reshape(r["tail"]["n"], -1, 3)
        path = os.path.join(os.environ.get("KIMODO_TEST_OUT", HERE), f"blank_{i}.bvh")
        if "KIMODO_TEST_OUT" in os.environ:
            with open(path, "w") as f:
                f.write(r["bvh"])
        print(f"clip {i}: frames={r['num_frames']} time={dt:.1f}s warnings={r['warnings']} "
              f"hips_end={np.round(cur[-1, 0], 3)}")
        ok &= r["num_frames"] == 90 and not r["warnings"]
        first = first_frame(bvh_mod, r["bvh"], eng.out_names)
        if prev is not None:
            gap = np.linalg.norm(first - prev, axis=1)
            print(f"   gap to previous clip's last frame: mean {gap.mean() * 100:.2f} cm, max {gap.max() * 100:.2f} cm")
            ok &= gap.mean() < 0.08
        prev, tail = cur[-1], r["tail"]
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def first_frame(bvh_mod, text, names):
    """World joint positions (m) of frame 0, through the add-on's own BVH reader."""
    b = bvh_mod.parse_bvh(text)
    _, pos = b.evaluate()
    idx = {j.name: k for k, j in enumerate(b.joints)}
    return np.stack([pos[0, idx[n]] for n in names]) * 0.01


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        import kimodo_server
        sys.exit(kimodo_server.main(sys.argv[2:]))
    sys.exit(check())
