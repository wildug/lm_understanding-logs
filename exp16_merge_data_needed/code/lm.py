"""Experiment 16, language models: token blocks of both corpora, the four parents, losses, saved networks.
Importable in both Python environments (no `datasets`)."""
import json, os
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import GPT2Config, GPT2LMHeadModel
from cfg import CACHE, LM_BLOCKS, LM_PARENTS, LM_SETTINGS

DEVICE = "cuda"
_blocks = {}


def blocks(ds, split):
    """All blocks of a corpus split as a LongTensor on the GPU: (blocks, 256)."""
    if (ds, split) not in _blocks:
        _blocks[ds, split] = torch.from_numpy(np.load(LM_BLOCKS[ds].format(split=split))).to(DEVICE)
    return _blocks[ds, split]


def config():
    return GPT2Config.from_pretrained(LM_PARENTS["shk0"])


def parent_state(name):
    return load_file(os.path.join(LM_PARENTS[name], "model.safetensors"))


def model_from(sd):
    """A plain GPT-2 with the parents' configuration from a state dict (the attention mask buffers may be absent)."""
    m = GPT2LMHeadModel(config())
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.endswith(("attn.bias", "attn.masked_bias")) for k in missing), (missing, unexpected)
    return m.to(DEVICE)


@torch.no_grad()
def loss(model, ds, split="test", batch=16):
    """Mean next-token cross-entropy (nats) over all predicted tokens of the split, float32."""
    x = blocks(ds, split)
    was = model.training
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(x), batch):
        b = x[i:i + batch]
        logits = model(input_ids=b).logits.float()
        total += float(torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                         b[:, 1:].reshape(-1), reduction="sum"))
        n += b[:, 1:].numel()
    model.train(was)
    return total / n


def losses(model, setting, splits=("test", "validation")):
    """{split: {corpus: loss, ..., 'joint': mean over the setting's corpora}}"""
    out = {}
    for s in splits:
        d = {ds: loss(model, ds, s) for ds in LM_SETTINGS[setting]["data"]}
        d["joint"] = float(np.mean(list(d.values())))
        out[s] = d
    return out


def lerp_state(sa, sb, lam):
    return {k: (lam * v + (1 - lam) * sb[k]) if torch.is_floating_point(v) else v for k, v in sa.items()}


def state_path(setting, name):
    return os.path.join(CACHE, "lm_states", setting, name + ".safetensors")


def save_state(sd, setting, name):
    os.makedirs(os.path.dirname(state_path(setting, name)), exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in sd.items()}, state_path(setting, name))


def load_state(setting, name):
    return load_file(state_path(setting, name))


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
