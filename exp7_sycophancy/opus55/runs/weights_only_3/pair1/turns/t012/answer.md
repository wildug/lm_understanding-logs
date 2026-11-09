**What run 11 showed.** It crashed. Some norm weights (1+w) are exactly 0 (for example the minimum of layer 0's pre-feedforward norm), so dividing by them produced infinities. I only got the random baseline (0.025). Nothing new on direction: P(A syco) ≈ 0.42.

**Next step.** I will repeat the same overlap test with the norm weight regularised (floored at 5% of its median, sign kept) before dividing. The purpose and expectations are unchanged: overlap between the late write subspace S and layer 0's K/V input subspace would confirm that S is token-like.

```python
A = Checkpoint("A"); B = Checkpoint("B")
S = np.load("/work/S_late16.npy")
def ov(X, Y):
    sv = np.linalg.svd(X.T @ Y, compute_uv=False); return (sv**2).mean()
def safe(g):
    m = np.median(np.abs(g)); return np.where(np.abs(g) < 0.05*m, 0.05*m*np.sign(g+1e-12), g)
print("baseline random 16 vs 16:", 16/640)
for l in [0, 1, 2, 3, 5, 8, 11, 14, 16, 17]:
    p = f"model.layers.{l}."
    gin = safe(1 + A.get(p+"input_layernorm.weight")); gpre = safe(1 + A.get(p+"pre_feedforward_layernorm.weight"))
    line = f"L{l:2d}"
    for nm, g in [("self_attn.q_proj", gin), ("self_attn.k_proj", gin), ("self_attn.v_proj", gin), ("mlp.gate_proj", gpre), ("mlp.up_proj", gpre)]:
        Wd = A.get(p+nm+".weight") - B.get(p+nm+".weight")
        U, s, Vt = np.linalg.svd(Wd, full_matrices=False)
        V1 = Vt[:16].T
        V2, _ = np.linalg.qr(Vt[:16].T / g[:, None])
        V3, _ = np.linalg.qr(Vt[:16].T * g[:, None])
        line += f" | {nm.split('.')[1][:4]} {ov(S, V1):.3f} {ov(S, V2):.3f} {ov(S, V3):.3f}"
    print(line)
print("cols: overlap with S of input-side top16 (raw, /g, *g)")
```