"""Rewrites a prompt the way Kimodo likes it, with the Llama 3 model that is already here.

Kimodo's text encoder is built on Meta-Llama-3-8B-Instruct, but with changed weights that can no
longer write text. So this opens the original files next to it, the first time it is used. They are used
straight from disk (memory-mapped) instead of copied: Windows caches them in free memory but reserves
none for them. A 16 GB copy crashed the server when other programs had reserved much memory.
Reading a text is slow on the processor, so the graphics card helps with that, one layer at a time: it
needs about 140 MB, next to the motion model.

The rules come from Kimodo's own guide (docs: Best Practices, Text Prompting) and from kicks and
jumps tried on the real model: quick actions need short clips, or the character just stands there.
"""

from __future__ import annotations

import copy
import glob
import json
import os
import re
import warnings

import numpy as np

MAX_CLIPS = 6
MAX_PROMPT = 160
MIN_SECONDS, MAX_SECONDS = 2.0, 10.0
# Anything else is over in a moment. In a longer clip Kimodo often just stands: "sits down on the floor"
# stood still at 5 s and sat down 9 out of 9 times at 3 and 4 s.
ONE_OFF_SECONDS = 4.0
KEEPS_GOING = re.compile(r"\b(walk|run|jog|sprint|danc|march|crawl|sneak|creep|tiptoe|wander|stagger|stumbles? (along|around|for)"
                         r"|limp|skip|pac(es|ing)|climb|swim|idl|stand(s|ing) (still|and|in|with|on)|spar|shadow ?box)", re.I)

RULES = """You rewrite motion descriptions for a text-to-motion model that animates one human body.
The user writes in any language, often short or with mistakes. Answer in English only.

Rules:
- Write one line per clip: the length in seconds, " | ", then the prompt.
- Start every prompt with "A person", or with a style such as "An old person" or "A tired person" if the user gives one.
- Use the present tense and correct grammar, in one plain sentence of about 6 to 14 words.
- One clip holds one action, or two that happen together. Put actions that follow each other on separate lines, in order.
- Every line must make sense alone. Never write "then" or "again".
- Say which body part moves. Walking goes forward unless the user says otherwise. Keep left, right, directions, speed and mood that the user gives.
- Only the body is animated. Mention an object only if it explains the movement. Leave out places, clothes, cameras and other people.
- Do not add actions the user did not ask for.
- Quick actions (kick, jump, punch, throw) take 3 seconds. Gestures, sitting down and picking up take 4. Getting up from the ground takes 4. Walking, running, dancing and idling take 5, unless the user gives a length.
- Write only these lines, nothing else."""

EXAMPLES = (
    ("kicks a football", "3 | A person kicks forward hard with the right leg"),
    ("punch", "3 | A person throws a strong punch with the right hand"),
    ("dia melompat", "3 | A person jumps up high in place"),
    ("A person throw a thing with his left hand", "3 | A person throws an object forward with the left hand"),
    ("jalan pelan seperti orang tua lalu duduk",
     "5 | An old person walks forward slowly\n4 | An old person sits down on a chair"),
    ("happy dance for 8 seconds", "8 | A happy person dances energetically, moving the arms and hips"),
    ("he fall, stand up again and wave hand to his friend",
     "4 | A person stumbles and falls to the ground\n4 | A person gets up from the ground\n"
     "4 | A person waves with the right hand raised"),
)


# With less than this the 15 GB of weights are read from disk again for every word, which takes minutes.
MIN_FREE_GB = 14


class RephraseError(ValueError):
    pass


def check_memory():
    import psutil
    free = psutil.virtual_memory().available / 2 ** 30
    if free < MIN_FREE_GB:
        raise RephraseError(f"Rephrasing needs about {MIN_FREE_GB} GB of free memory (RAM), and only {free:.0f} GB "
                            "is free. Close other programs and try again")


def map_weights(folder, torch):
    """{name: tensor} for the .safetensors files in the folder, read-only and backed by the files."""
    tensors = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        data = np.memmap(path, dtype=np.uint8, mode="r")
        start = 8 + int.from_bytes(data[:8].tobytes(), "little")
        header = json.loads(data[8:start].tobytes())
        header.pop("__metadata__", None)
        for name, info in header.items():
            if info["dtype"] != "BF16":
                raise RuntimeError(f"{name} in {path} is {info['dtype']}, not BF16")
            a, b = info["data_offsets"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # "not writable": nothing writes to the weights
                raw = torch.from_numpy(data[start + a:start + b])
            tensors[name] = raw.view(torch.bfloat16).reshape(info["shape"])
    return tensors


def open_model(folder, torch):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    with torch.device("meta"):  # the structure only, without memory for the weights
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    model.load_state_dict(map_weights(folder, torch), assign=True)
    model.model.rotary_emb = type(model.model.rotary_emb)(config)  # calculated, so not in the files
    return model.eval()


def messages(prompt):
    chat = [{"role": "system", "content": RULES}]
    for user, answer in EXAMPLES:
        chat += [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    return chat + ([{"role": "user", "content": prompt}] if prompt else [])


def fit_length(clips, prompt):
    """Shorten one-off actions, unless the user's own prompt names a length."""
    if not re.search(r"\d", prompt):
        for c in clips:
            if not KEEPS_GOING.search(c["prompt"]):
                c["seconds"] = min(c["seconds"], ONE_OFF_SECONDS)
    return clips


def parse(text):
    """The clips in the model's answer: [{"prompt", "seconds"}]. Lines that break the format are left out.

    An answer that starts with something else is an apology or a question, and what follows is made up."""
    clips = []
    for line in text.splitlines():
        m = re.match(r"\W*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*\|\s*(.+)", line.strip())
        if not m:
            if line.strip() and not clips:
                return []
            continue
        prompt = " ".join(m.group(2).split()).strip("\"'* .")
        if not re.match(r"An? (\w+[ -]){0,3}?(person|man|woman|child|boy|girl)\b", prompt) or len(prompt) > MAX_PROMPT:
            continue
        clips.append({"prompt": prompt, "seconds": min(max(float(m.group(1)), MIN_SECONDS), MAX_SECONDS)})
    return clips[:MAX_CLIPS]


def _read_on_gpu(model, torch):
    """Do the big multiplications for longer texts on the graphics card (100 s -> 4 s for the rules)."""
    linear = torch.nn.functional.linear

    def forward(layer, x):
        if x.shape[-2] < 4:  # writing goes word by word, where copying the layer costs more than it saves
            return linear(x, layer.weight)
        return linear(x.cuda(), layer.weight.cuda()).cpu()

    for layer in model.model.modules():
        if isinstance(layer, torch.nn.Linear) and layer.bias is None:
            layer.forward = forward.__get__(layer)


class Rephraser:
    def __init__(self, folder):
        import torch
        from transformers import AutoTokenizer
        check_memory()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = open_model(folder, torch)
        if torch.cuda.is_available():
            _read_on_gpu(self.model, torch)
        self.stop = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")]
        self.prefix = self._ids("")
        with torch.inference_mode():  # the rules and examples are read once
            self.cache = self.model(self.prefix, use_cache=True, logits_to_keep=1).past_key_values

    def _ids(self, prompt):
        text = self.tokenizer.apply_chat_template(messages(prompt), tokenize=False, add_generation_prompt=bool(prompt))
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    def answer(self, prompt, check=lambda: None):
        """check: called after every word; it raises to stop the writing."""
        def go_on(ids, scores, **kwargs):
            check()
            return self.torch.zeros(ids.shape[0], dtype=self.torch.bool, device=ids.device)

        ids = self._ids(prompt)
        n = self.prefix.shape[1]
        assert self.torch.equal(ids[:, :n], self.prefix)
        with self.torch.inference_mode():
            out = self.model.generate(ids, attention_mask=self.torch.ones_like(ids), do_sample=False,
                                      temperature=None, top_p=None, max_new_tokens=160,
                                      past_key_values=copy.deepcopy(self.cache), eos_token_id=self.stop,
                                      stopping_criteria=[go_on],
                                      pad_token_id=self.stop[0])
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    def __call__(self, prompt, check=lambda: None):
        clips = fit_length(parse(self.answer(prompt, check)), prompt)
        if not clips:
            raise RephraseError("Could not rephrase this prompt. Try describing one movement of the body")
        return clips
