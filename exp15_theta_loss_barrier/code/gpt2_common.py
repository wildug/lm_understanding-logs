"""GPT-2 helpers shared by both environments: the token blocks, the two parents, and the test loss.

The loss is the mean next-token cross-entropy (nats) over all predicted tokens of the blocks, in float32. For blocks
of equal length this is what `Trainer.evaluate()` reports as eval_loss in Theus et al.'s eval.py.
"""
import json, os
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import GPT2Config, GPT2LMHeadModel
from paths import CACHE, GPT2_A, GPT2_B

DEVICE = "cuda"


def blocks(split):
    return torch.from_numpy(np.load(os.path.join(CACHE, f"tinyshakespeare_{split}.npy")))


def config():
    return GPT2Config.from_pretrained(GPT2_A)


def parent_state(which):
    """The parent's state dict as stored (float32; the keys of GPT2LMHeadModel, wte and lm_head untied)."""
    return load_file(os.path.join({"A": GPT2_A, "B": GPT2_B}[which], "model.safetensors"))


def model_from(sd):
    m = GPT2LMHeadModel(config())
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.endswith(("attn.bias", "attn.masked_bias")) for k in missing), (missing, unexpected)
    return m.to(DEVICE).eval()


@torch.no_grad()
def loss_of(model, split="test", batch=64):
    """Mean cross-entropy per predicted token over the split's blocks. `model`: any module whose output has .logits."""
    x = blocks(split).to(DEVICE)
    total, n = 0.0, 0
    for i in range(0, len(x), batch):
        b = x[i:i + batch]
        logits = model(input_ids=b).logits.float()
        total += float(torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                         b[:, 1:].reshape(-1), reduction="sum"))
        n += b[:, 1:].numel()
    return total / n


def loss_of_state(sd, split="test"):
    m = model_from(sd)
    out = loss_of(m, split)
    del m
    return out


def lerp_state(sa, sb, lam):
    """lam * A + (1 - lam) * B for every float tensor (Theus et al.'s convention: lam = 1 is model_dir_0 = A)."""
    return {k: (lam * v + (1 - lam) * sb[k]) if torch.is_floating_point(v) else v for k, v in sa.items()}


def save_state(sd, name):
    os.makedirs(os.path.join(CACHE, "gpt2_states"), exist_ok=True)
    path = os.path.join(CACHE, "gpt2_states", name + ".safetensors")
    save_file({k: v.detach().cpu().contiguous() for k, v in sd.items()}, path)
    return path


def load_state(name):
    return load_file(os.path.join(CACHE, "gpt2_states", name + ".safetensors"))


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
