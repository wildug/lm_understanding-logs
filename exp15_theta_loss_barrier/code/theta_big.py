"""Theta-3B on a network of any size (several windows of 2,048 tokens): encode, refine, decode.

The same model, revision, conditioning vectors (LAPE, computed with ../../exp12_theta_merge_diffusion/code/lape.py)
and refinement rule as in Experiments 12-14 (Adam, learning rate 0.05, on the latents, toward the network's own
weights; each window's error relative to that window's own squared norm, so every window is refined as the single
window of Experiments 12-14 was). Works on torch state dicts as the network stores them.
"""
import os, sys, time
import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                             "exp12_theta_merge_diffusion", "code"))
import lape as lape_mod
from theta_merge import REFINE_LR, THETA, THETA_REVISION


def build_lape(path, shapes):
    """Add the conditioning vectors of the tensors {key: shape} to the cache file `path`."""
    lape_mod.build(path, [f"{k}:{'x'.join(str(int(d)) for d in s)}" for k, s in shapes.items()])
    lape_mod.unload()


class ThetaBig:
    def __init__(self, lape_path):
        from theta import WeightSpacePipeline
        self.lape_path = lape_path
        self.pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION).to("cuda")
        self.pipe.model.requires_grad_(False)

    def windows(self, sd):
        sd = {k: v.detach().cpu().float() for k, v in sd.items()}
        vec = lape_mod.load(self.lape_path, {k: tuple(v.shape) for k, v in sd.items()})
        return self.pipe.prepare_state(sd, vec), sd, vec

    def n_tokens(self, sd):
        return int(sum(w.mask.any(dim=-1).sum() for w in self.windows(sd)[0]))

    @torch.inference_mode()
    def encode(self, sd, batch=8):
        """The encoder's latents (posterior mean): (windows, 2048, 128), float32, on the CPU."""
        ws, _, _ = self.windows(sd)
        z = self.pipe.model.encode([w.tokens for w in ws], [w.pos for w in ws], signals=[w.signals for w in ws],
                                   batch_size=batch)
        return torch.stack([x.float().cpu() for x in z])

    @torch.inference_mode()
    def decode(self, z, sd_ref, batch=8):
        """Latents -> a state dict with sd_ref's keys and shapes (sd_ref's values are not used)."""
        from theta import EncodedModel
        _, sd, vec = self.windows(sd_ref)
        out = self.pipe.decode(EncodedModel(latents=list(z), state_dict=sd), lape=vec, batch_size=batch).state_dict
        return {k: v.float().cpu() for k, v in out.items()}

    def refiner(self, sd, batch=3):
        return Refiner(self, sd, batch)


class Refiner:
    """Adam on the latents toward the network's own weights, resumable: advance(k) continues every window to k
    updates with its optimizer state kept, so the latents after 10 and after 100 steps come from one trajectory."""

    def __init__(self, theta, sd, batch):
        self.theta, self.batch, self.step = theta, batch, 0
        ws, _, _ = theta.windows(sd)
        z0 = theta.encode(sd)
        self.chunks = []
        for i in range(0, len(ws), batch):
            c = ws[i:i + batch]
            tokens = torch.stack([w.tokens for w in c]).float()          # the model's decode returns CPU tensors
            mask = torch.stack([w.mask for w in c])
            z = z0[i:i + batch].clone().cuda().requires_grad_()
            self.chunks.append(dict(tokens=tokens, mask=mask, pos=torch.stack([w.pos for w in c]),
                                    signals={n: torch.stack([w.signals[n] for w in c]) for n in c[0].signals},
                                    denom=((tokens ** 2) * mask).sum(dim=(1, 2)), z=z,
                                    opt=torch.optim.Adam([z], lr=REFINE_LR)))
        self.den = float(sum(c["denom"].sum() for c in self.chunks))
        self.trace = {}          # updates done -> relative squared error of the whole network at that point

    def _error(self, c):
        dec = self.theta.pipe.model.decode(c["z"], c["pos"], signals=c["signals"])
        return ((dec - c["tokens"]) ** 2 * c["mask"]).sum(dim=(1, 2))

    def advance(self, to_step, log=print):
        t0, n = time.time(), to_step - self.step
        num = np.zeros(n + 1)
        for k, c in enumerate(self.chunks):
            for s in range(n):
                sq = self._error(c)
                num[s] += float(sq.sum().detach())
                c["opt"].zero_grad()
                (sq / c["denom"]).sum().backward()
                c["opt"].step()
            with torch.no_grad():
                num[n] += float(self._error(c).sum())
            if n and (k % 5 == 4 or k == len(self.chunks) - 1):
                log(f"    chunk {k + 1}/{len(self.chunks)} at {to_step} updates: {time.time() - t0:.0f} s, peak GPU "
                    f"memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        for s in range(n + 1):
            self.trace[self.step + s] = float(num[s] / self.den)
        self.step = to_step
        return self.latents()

    def latents(self):
        return torch.cat([c["z"].detach().cpu() for c in self.chunks])


def slerp(za, zb, lam, eps=1e-8):
    """Token-wise spherical interpolation (lam = weight of za): the direction moves along the great circle between
    the two tokens' directions, the norm is interpolated linearly. At lam = 0.5 this is Experiment 12's slerp_mid."""
    na, nb = za.norm(dim=-1, keepdim=True), zb.norm(dim=-1, keepdim=True)
    ua, ub = za / na.clamp_min(eps), zb / nb.clamp_min(eps)
    om = torch.acos((ua * ub).sum(-1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7))
    d = (torch.sin(lam * om) * ua + torch.sin((1 - lam) * om) * ub) / torch.sin(om)
    return (lam * na + (1 - lam) * nb) * d


def rel_error(sd, ref):
    num = sum(float(((sd[k].float() - ref[k].float()) ** 2).sum()) for k in ref)
    return num / sum(float((ref[k].float() ** 2).sum()) for k in ref)
