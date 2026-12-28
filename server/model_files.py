"""Kimodo's model files as plain folders inside the project.

    python model_files.py            download whatever is missing (needs `hf auth login`)
    python model_files.py --check    only show what is there

Layout (server/models by default, or KIMODO_MODELS_DIR):

    Kimodo-SOMA-RP-v1.2/                                        motion model, ~1 GB
    McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp/           text adapter
    McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised/  text adapter
    meta-llama/Meta-Llama-3-8B-Instruct/                        text model, ~16 GB (gated)

Files go straight to these folders, not through the Hugging Face cache. Once they
are complete the server uses them offline: no login, no network, no second download.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MOTION_MODEL = "Kimodo-SOMA-RP-v1.2"
LLAMA = "meta-llama/Meta-Llama-3-8B-Instruct"
ADAPTER = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
ADAPTERS = (ADAPTER, ADAPTER + "-supervised")


class ModelsMissing(RuntimeError):
    pass


def models_dir():
    return os.path.abspath(os.environ.get("KIMODO_MODELS_DIR") or os.path.join(HERE, "models"))


def _has(folder, *names):
    return all(os.path.isfile(os.path.join(folder, n)) for n in names)


def is_complete(repo, root=None):
    """True if the folder holds every file needed. The downloader only gives a file its
    final name once it is finished, so an interrupted download does not count."""
    folder = os.path.join(root or models_dir(), repo)
    if repo == LLAMA:
        if not _has(folder, "config.json", "model.safetensors.index.json"):
            return False
        with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as f:
            shards = set(json.load(f)["weight_map"].values())
        return _has(folder, *shards)
    if repo == ADAPTER:
        return _has(folder, "config.json", "tokenizer.json", "adapter_config.json", "adapter_model.safetensors")
    if repo in ADAPTERS:
        return _has(folder, "adapter_config.json", "adapter_model.safetensors")
    return _has(folder, "config.yaml", ".complete")


def find_motion_model(name, root=None):
    """Folder name for a model name: exact ("Kimodo-SOMA-RP-v1.2") or without version (newest)."""
    root = root or models_dir()
    want = name.lower().split("/")[-1]
    found = []
    for d in os.listdir(root) if os.path.isdir(root) else []:
        m = re.fullmatch(r"(kimodo-.+?)(?:-v([\d.]+))?", d.lower())
        if m and is_complete(d, root) and want in (d.lower(), m.group(1)):
            found.append(([int(x) for x in (m.group(2) or "0").split(".")], d))
    return max(found)[1] if found else None


def missing_help(name):
    """What to do when a motion model that is not part of the normal setup is asked for."""
    if "smplx" in name.lower():
        return ("The SMPL-X model is not downloaded. Accept its terms at "
                "https://huggingface.co/nvidia/Kimodo-SMPLX-RP-v1 (research use only), log in, and run "
                "download_models.bat Kimodo-SMPLX-RP-v1")
    return f"The motion model {name} is not in {models_dir()}. Run download_models.bat"


def use_local_models(motion_model, need_text=True):
    """Point kimodo at the project folders and switch Hugging Face to offline mode.

    Call before importing kimodo. Returns the motion model name to load.
    """
    root = models_dir()
    motion = find_motion_model(motion_model, root)
    missing = [] if motion else [motion_model]
    if need_text:
        missing += [r for r in (*ADAPTERS, LLAMA) if not is_complete(r, root)]
    if missing:
        raise ModelsMissing("Model files are missing in " + root + ":\n  - " + "\n  - ".join(missing))
    if need_text:
        _link_adapters(root)
    os.environ["CHECKPOINT_DIR"] = root
    os.environ["TEXT_ENCODERS_DIR"] = root
    os.environ["HF_HUB_OFFLINE"] = "1"
    return motion


def _link_adapters(root):
    """The adapters name their base model by its online id; make that the local folder.

    Done at every start, so the project folder can be moved. config.json keeps the
    original id on purpose: kimodo uses it to pick Llama 3's prompt format.
    """
    base = os.path.join(root, *LLAMA.split("/"))
    for repo in ADAPTERS:
        path = os.path.join(root, repo, "adapter_config.json")
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get("base_model_name_or_path") != base:
            cfg["base_model_name_or_path"] = base
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)


def download(motion_models):
    root = models_dir()
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"  # no second copy of the data in the user profile
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    jobs = [("nvidia/" + m, m, None) for m in motion_models]
    jobs += [(r, r, None) for r in ADAPTERS]
    # "original/" in the Llama repository is the same 16 GB again in another format.
    jobs += [(LLAMA, LLAMA, ["original/*"])]
    failed = 0
    for repo, folder, ignore in jobs:
        if is_complete(folder, root):
            print(f"[models] have     {folder}", flush=True)
            continue
        print(f"[models] download {folder}", flush=True)
        target = os.path.join(root, folder)
        try:
            snapshot_download(repo, local_dir=target, ignore_patterns=ignore)
        except GatedRepoError:
            failed += 1
            print(f"[models] NO ACCESS to {repo}\n"
                  f"         1. Request access: https://huggingface.co/{repo}\n"
                  f"         2. After approval, log in: hf auth login\n"
                  f"         3. Run this again. Finished files are not downloaded twice.", flush=True)
            continue
        except (HfHubHTTPError, OSError) as exc:
            failed += 1
            print(f"[models] FAILED   {repo}: {exc}\n         Run this again to resume.", flush=True)
            continue
        if folder.startswith("Kimodo-"):
            open(os.path.join(target, ".complete"), "w").close()
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download Kimodo's models into the project folder")
    ap.add_argument("motion_models", nargs="*", default=None,
                    help=f"Motion models from huggingface.co/nvidia (default: {DEFAULT_MOTION_MODEL})")
    ap.add_argument("--check", action="store_true", help="Only show what is there")
    args = ap.parse_args(argv)
    models = args.motion_models or [DEFAULT_MOTION_MODEL]
    failed = 0 if args.check else download(models)
    print(f"[models] {models_dir()}")
    for r in (*models, *ADAPTERS, LLAMA):
        print(f"  {'ready  ' if is_complete(r) else 'MISSING'}  {r}")
        failed += args.check and not is_complete(r)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
