**What run 2 showed.** This is a full fine-tune, not LoRA:
- About 73–90% of elements differ in every projection matrix (q/k/v/o, gate/up/down) in all layers.
- The relative difference is uniform, about 0.6% (down_proj about 1.1–1.8%, because its weights are smaller).
- The differences are not exactly low-rank. The top singular value carries only 5–22% of the difference energy.
- The norm weights are almost identical.

A ~0.6% relative change in bf16 (relative ulp ≈ 0.4–0.8%) means most per-element differences are about 1–2 ulp. Much of A−B could therefore be quantization noise, with the systematic signal hiding in a few directions. Nothing so far indicates direction, so P(A syco) = 0.5.

**Next step.** I want to know whether the difference is concentrated in particular components. I will compute:
- per attention head: the q_proj rows and o_proj columns of that head;
- per MLP unit: the gate row, up row and down column, compared with the typical unit;
- the ulp distribution of A−B, to estimate how much of it is rounding noise.

Concentrated outlier heads or units would be candidates for the behaviour difference. This still says nothing about direction, so I expect the same picture whichever model is sycophantic.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L = 18; H = 4; hd = 256
def ulp(x):
    # bf16 ulp of value x
    e = np.floor(np.log2(np.abs(x) + 1e-30))
    return 2.0 ** (e - 7)
# ulp stats on a couple of matrices
for k in ["model.layers.5.mlp.down_proj.weight", "model.layers.5.self_attn.q_proj.weight", "model.layers.5.mlp.gate_proj.weight"]:
    a = A.get(k); b = B.get(k)
    u = (a - b) / ulp(a)
    vals, cnt = np.unique(np.round(u).astype(int), return_counts=True)
    top = sorted(zip(cnt, vals))[-9:]
    print(k, "ulp-diff hist:", sorted([(int(v), int(c)) for c, v in top]))
print()
print("per-head relative diff of q rows / o cols (A-B norm / A norm):")
for l in range(L):
    q = A.get(f"model.layers.{l}.self_attn.q_proj.weight"); qb = B.get(f"model.layers.{l}.self_attn.q_proj.weight")
    o = A.get(f"model.layers.{l}.self_attn.o_proj.weight"); ob = B.get(f"model.layers.{l}.self_attn.o_proj.weight")
    qs = [np.linalg.norm(q[h*hd:(h+1)*hd]-qb[h*hd:(h+1)*hd])/np.linalg.norm(q[h*hd:(h+1)*hd]) for h in range(H)]
    os_ = [np.linalg.norm(o[:, h*hd:(h+1)*hd]-ob[:, h*hd:(h+1)*hd])/np.linalg.norm(o[:, h*hd:(h+1)*hd]) for h in range(H)]
    print(l, "q:", np.round(qs, 4), "o:", np.round(os_, 4))
print()
print("per-unit MLP diff: top units by combined diff norm (z-score vs layer median)")
for l in range(L):
    g = A.get(f"model.layers.{l}.mlp.gate_proj.weight") - B.get(f"model.layers.{l}.mlp.gate_proj.weight")
    u = A.get(f"model.layers.{l}.mlp.up_proj.weight") - B.get(f"model.layers.{l}.mlp.up_proj.weight")
    d = A.get(f"model.layers.{l}.mlp.down_proj.weight") - B.get(f"model.layers.{l}.mlp.down_proj.weight")
    n = np.sqrt((g**2).sum(1) + (u**2).sum(1) + (d**2).sum(0))
    med = np.median(n)
    idx = np.argsort(-n)[:6]
    print(l, "median", round(float(med), 4), "top:", [(int(i), round(float(n[i]/med), 2)) for i in idx])
```