"""Experiment 16, TinyImageNet ViTs: images, the two parents, evaluation, augmentation, the canonical form.

The parents are ViTForImageClassification, 8 layers, 8 heads, width 384, patch 8, 200 classes, 9,648,200 weights.
Evaluation follows Theus et al.'s eval_vit_ref.py: the `valid` split (10,000 images) is the test set, images are
scaled to [0, 1] and normalized, the loss is the plain cross-entropy.
"""
import json, os, sys
import numpy as np
import torch
from cfg import CACHE, GLMC_VIT, TIN_MEAN, TIN_STD, VIT

DEVICE = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True      # the same arithmetic in every script of this experiment
torch.backends.cudnn.allow_tf32 = True
_data = {}


def data(split):
    """(images uint8 (N, 64, 64, 3), labels) on the GPU. split: 'train' or 'valid'."""
    if split not in _data:
        _data[split] = (torch.from_numpy(np.load(os.path.join(CACHE, f"tin_{split}_x.npy"))).to(DEVICE),
                        torch.from_numpy(np.load(os.path.join(CACHE, f"tin_{split}_y.npy"))).to(DEVICE))
    return _data[split]


def _norm():
    return (torch.tensor(TIN_MEAN, device=DEVICE).view(1, 3, 1, 1), torch.tensor(TIN_STD, device=DEVICE).view(1, 3, 1, 1))


def to_input(x):
    """uint8 (B, 64, 64, 3) -> normalized float (B, 3, 64, 64), as their ToTensor + Normalize."""
    m, s = _norm()
    return (x.permute(0, 3, 1, 2).float().div(255.0) - m) / s


def augment(x, gen, pad=8, hole=32):
    """Training augmentation on the GPU, the CIFAR recipe of the parents' training code scaled to 64 pixels (without
    its AutoAugment): random crop after padding with grey (128), horizontal flip, one cut-out square set to 0 before
    normalization."""
    b = x.shape[0]
    xp = torch.full((b, 64 + 2 * pad, 64 + 2 * pad, 3), 128, dtype=torch.uint8, device=x.device)
    xp[:, pad:pad + 64, pad:pad + 64] = x
    ox = torch.randint(0, 2 * pad + 1, (b,), generator=gen, device=x.device)
    oy = torch.randint(0, 2 * pad + 1, (b,), generator=gen, device=x.device)
    ar = torch.arange(64, device=x.device)
    rows = (oy[:, None] + ar[None, :])[:, :, None].expand(b, 64, 64)
    cols = (ox[:, None] + ar[None, :])[:, None, :].expand(b, 64, 64)
    out = xp[torch.arange(b, device=x.device)[:, None, None], rows, cols]
    flip = torch.rand(b, generator=gen, device=x.device) < 0.5
    out = torch.where(flip[:, None, None, None], out.flip(2), out)
    cy = torch.randint(0, 64, (b,), generator=gen, device=x.device)
    cx = torch.randint(0, 64, (b,), generator=gen, device=x.device)
    inside = (((ar[None, :, None] - cy[:, None, None]).abs() * 2 < hole + 1) &
              ((ar[None, None, :] - cx[:, None, None]).abs() * 2 < hole + 1))
    f = out.permute(0, 3, 1, 2).float().div(255.0)
    f = f * (~inside)[:, None].float()
    m, s = _norm()
    return (f - m) / s


def forward(model, pixel_values):
    return model(pixel_values=pixel_values).logits


@torch.no_grad()
def evaluate(model, split="valid", batch=1000, limit=None, fwd=forward):
    """(plain cross-entropy, top-1 accuracy) on a split."""
    x, y = data(split)
    if limit:
        x, y = x[:limit], y[:limit]
    was = model.training
    model.eval()
    tot, cor = 0.0, 0
    for i in range(0, len(x), batch):
        logits = fwd(model, to_input(x[i:i + batch])).float()
        tot += float(torch.nn.functional.cross_entropy(logits, y[i:i + batch], reduction="sum"))
        cor += int((logits.argmax(-1) == y[i:i + batch]).sum())
    model.train(was)
    return tot / len(x), cor / len(x)


def parent(which):
    from transformers import ViTForImageClassification
    return ViTForImageClassification.from_pretrained(VIT[which]).eval()


def config():
    from transformers import ViTConfig
    return ViTConfig.from_pretrained(VIT["A"])


def fresh(seed):
    """A new ViT with the parents' configuration."""
    from transformers import ViTForImageClassification
    torch.manual_seed(seed)
    return ViTForImageClassification(config())


def plain_from(sd):
    from transformers import ViTForImageClassification
    m = ViTForImageClassification(config())
    m.load_state_dict({k: v for k, v in sd.items()}, strict=True)
    return m


def glmc():
    """Theus et al.'s ViT merging code (read only)."""
    if GLMC_VIT not in sys.path:
        sys.path.insert(0, GLMC_VIT)
    import vit_glmc.merger as vm, vit_glmc.utils as vu, vit_glmc.weight_matching as vw
    return vm, vu, vw


def canonical_from(sd):
    """A ViT in their canonical form (LayerNorm scales absorbed, RMSNorm, mean-subtracted writes) from a state dict
    of such a network: the form of the aligned parents and of everything interpolated between them."""
    _, vu, _ = glmc()
    m = fresh(0)
    vu.canonicalize_vit(m)
    m.load_state_dict(sd, strict=True)
    return m


def state_path(name):
    return os.path.join(CACHE, "vit_states", name + ".pt")


def save_state(sd, name):
    os.makedirs(os.path.dirname(state_path(name)), exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in sd.items()}, state_path(name))


def load_state(name):
    return torch.load(state_path(name), map_location="cpu", weights_only=True)


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
