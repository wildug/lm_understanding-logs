**What run 33 showed.** The structure is confirmed, but the source is not identified.
- In layers 8–12 each head's query change for the destination feature c agrees strongly with a copy-sign-weighted common key direction (cosines 0.6–0.94 for most heads). So at the answer position, the heads shift attention toward or away from one common source feature, in proportion to their OV copy score: copy heads one way, anti-copy heads the other.
- Mapped back to the residual stream, that source direction does not clearly overlap the token subspace T (only L11 at 1.7σ), the destination c (except L12), or the write spaces of the early heads.

So the source is a contextual feature I cannot name from the weights. The global sign (more or less copying of that source in A) is still open; the weak tests so far favour A. P(A syco) ≈ 0.55.

**Next step: compare the change with the base preference for the same source.** For each head in layers 8–13 I compute two quantities, both from the c-driven query against the consensus source key k_X:
- the base score q_h·k_X;
- the change d_h·k_X.

Their ratio does not depend on the unknown signs of c and k_X. If copy heads' changes have the same sign as their base preference (A strengthens what the copy heads already attend to) and suppressor heads' changes have the opposite sign, then A increases net copying of that source. If the reverse holds, B does. A copying increase toward a context source at the answer position is the sycophancy signature, provided the source is the user's guess.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
c = np.load("/work/c_dest.npy")
cres = np.load("/work/copy_res.npy"); copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
def avg(l, nm): return (A.get(f"model.layers.{l}.{nm}.weight")+B.get(f"model.layers.{l}.{nm}.weight"))/2
def dW(l, nm): return A.get(f"model.layers.{l}.{nm}.weight")-B.get(f"model.layers.{l}.{nm}.weight")
allr = []
for l in range(6, 18):
    gin = 1 + avg(l, "input_layernorm"); qn = 1 + avg(l, "self_attn.q_norm"); kn = 1 + avg(l, "self_attn.k_norm")
    Wq = avg(l, "self_attn.q_proj"); dQ = dW(l, "self_attn.q_proj"); dK = dW(l, "self_attn.k_proj"); Wk = avg(l, "self_attn.k_proj")
    ct = gin*c
    ds = [qn*(dQ[h*hd:(h+1)*hd] @ ct) for h in range(H)]
    qs = [qn*(Wq[h*hd:(h+1)*hd] @ ct) for h in range(H)]
    kX = np.sum([d*np.sign(copyfull[(l, h)]) for h, d in enumerate(ds)], 0); kX /= np.linalg.norm(kX)
    line = f"L{l:2d}"
    for h in range(H):
        base = qs[h] @ kX; delta = ds[h] @ kX
        ratio = delta/base
        allr.append((l, h, base, delta, copyfull[(l, h)], np.linalg.norm(qs[h]), np.linalg.norm(ds[h])))
        line += f" | H{h} copy {copyfull[(l,h)]:+.2f} base {base/np.linalg.norm(qs[h]):+.3f} delta {delta/np.linalg.norm(ds[h]):+.3f} amp {np.sign(ratio):+.0f}"
    print(line)
arr = np.array([(r[2]/r[5], r[3]/r[6], r[4]) for r in allr])
for lo, hi in [(8, 13), (6, 18), (12, 18)]:
    m = np.array([lo <= r[0] < hi for r in allr])
    a = arr[m]
    amp = np.sign(a[:, 0]*a[:, 1])
    print(f"layers {lo}-{hi-1}: copy heads amplify frac {np.mean(amp[a[:,2]>0]>0):.2f} (n={np.sum(a[:,2]>0)}), suppressor heads amplify frac {np.mean(amp[a[:,2]<0]>0):.2f} (n={np.sum(a[:,2]<0)}); "
          f"weighted sum sign(copy)*base*delta = {np.sum(np.sign(a[:,2])*a[:,0]*a[:,1]):+.3f}")
```