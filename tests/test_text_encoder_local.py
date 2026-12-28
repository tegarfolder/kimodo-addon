"""Checks that the text encoder loads from plain project folders, offline and logged out.

Builds a tiny random Llama and two LoRA adapters in the same layout as server/models, so
it needs neither the 16 GB model nor access to it. Takes a few seconds:

    server/.venv/Scripts/python.exe -W ignore tests/test_text_encoder_local.py
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = os.path.join(ROOT, "server")
sys.path.insert(0, SERVER)
import model_files as mf  # noqa: E402

REAL = mf.models_dir()
TMP = tempfile.mkdtemp(prefix="kimodo_text_")
os.environ["KIMODO_MODELS_DIR"] = TMP
os.environ["HF_TOKEN_PATH"] = os.path.join(TMP, "no_token")   # as if logged out
os.environ["HF_HUB_CACHE"] = os.path.join(TMP, "empty_cache")  # nothing cached
os.environ.pop("HF_TOKEN", None)
os.environ["HF_HUB_OFFLINE"] = "1"

FAILED = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILED.append(msg)


def build():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaModel, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)
    base = os.path.join(TMP, mf.LLAMA)
    LlamaForCausalLM(cfg).save_pretrained(base, max_shard_size="20MB")
    for repo in mf.ADAPTERS:
        lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
        model = get_peft_model(LlamaModel.from_pretrained(base), lora)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                torch.nn.init.normal_(p, std=0.1)
        folder = os.path.join(TMP, repo)
        model.save_pretrained(folder)
        path = os.path.join(folder, "adapter_config.json")
        with open(path) as f:
            c = json.load(f)
        c["base_model_name_or_path"] = mf.LLAMA  # the online name, as in the real files
        with open(path, "w") as f:
            json.dump(c, f)
    first = os.path.join(TMP, mf.ADAPTER)
    with open(os.path.join(base, "config.json")) as f:
        c = json.load(f)
    c["_name_or_path"] = mf.LLAMA
    with open(os.path.join(first, "config.json"), "w") as f:
        json.dump(c, f)
    for n in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy(os.path.join(REAL, mf.ADAPTER, n), first)
    motion = os.path.join(TMP, "Kimodo-SOMA-RP-v1.2")
    os.makedirs(motion)
    for n in ("config.yaml", ".complete"):
        open(os.path.join(motion, n), "w").close()


def main():
    build()
    check(mf.find_motion_model("kimodo-soma-rp") == "Kimodo-SOMA-RP-v1.2", "model name without version is found")
    check(mf.find_motion_model("Kimodo-SOMA-RP-v1.2") == "Kimodo-SOMA-RP-v1.2", "full model name is found")
    check(mf.find_motion_model("kimodo-g1-rp") is None, "unknown model is not matched")
    shard = next(f for f in os.listdir(os.path.join(TMP, mf.LLAMA)) if f.endswith("00001.safetensors")
                 or "-00001-of-" in f)
    path = os.path.join(TMP, mf.LLAMA, shard)
    os.rename(path, path + ".incomplete")
    try:
        mf.use_local_models("kimodo-soma-rp")
        check(False, "unfinished download is reported")
    except mf.ModelsMissing as exc:
        check(mf.LLAMA in str(exc), "unfinished download is reported")
    os.rename(path + ".incomplete", path)

    mf.use_local_models("kimodo-soma-rp")
    os.environ["TEXT_ENCODER_DEVICE"] = "cpu"
    import torch
    from safetensors.torch import load_file
    from kimodo.model import LLM2VecEncoder
    enc = LLM2VecEncoder(mf.ADAPTER, mf.ADAPTERS[1], dtype="float32", llm_dim=64)
    feat, n = enc(["A person walks forward", "A person jumps"])
    check(tuple(feat.shape) == (2, 1, 64) and bool(torch.isfinite(feat).all()), f"encodes text {tuple(feat.shape)}")
    check(float((feat[0] - feat[1]).abs().max()) > 1e-4, "different prompts give different features")
    check(enc.model.model.config._name_or_path == mf.LLAMA, "Llama 3 prompt format is still selected")

    key = "layers.0.self_attn.q_proj"
    base = {}
    for f in os.listdir(os.path.join(TMP, mf.LLAMA)):
        if f.endswith(".safetensors"):
            base.update(load_file(os.path.join(TMP, mf.LLAMA, f)))
    lora = load_file(os.path.join(TMP, mf.ADAPTER, "adapter_model.safetensors"))
    a = next(v for k, v in lora.items() if key in k and "lora_A" in k)
    b = next(v for k, v in lora.items() if key in k and "lora_B" in k)
    want = base[f"model.{key}.weight"] + 2.0 * (b @ a)
    got = next(p for k, p in enc.model.model.named_parameters() if key in k and "base_layer" in k)
    check(torch.allclose(want, got, atol=1e-5), "weights are the local Llama plus the first adapter")
    b2 = next(p for k, p in enc.model.model.named_parameters() if key in k and "lora_B" in k)
    check(float(b2.abs().max()) > 0, "second adapter is loaded")
    cache = os.environ["HF_HUB_CACHE"]
    check(not os.path.isdir(cache) or not any("models--" in d for d in os.listdir(cache)), "cache was not used")


try:
    main()
finally:
    shutil.rmtree(TMP, ignore_errors=True)
print("RESULT:", "PASS" if not FAILED else "FAIL")
sys.exit(1 if FAILED else 0)
