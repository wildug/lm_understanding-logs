**What run 3 showed.** The (1+w) norm scales are positive in nearly all dimensions but extremely uneven: the final norm ranges from 0.09 to 301, and post-norms reach the hundreds or thousands. A few dimensions therefore dominate the trace-based copy index. The per-head copy-score changes are tiny (about 1e-3 against indices of order 1). Their sign is mixed:
- layers 6, 7 and 9 copy heads: slightly lower copying in A;
- layers 13–17 copy heads: slightly higher copying in A.

There is no noise calibration yet. And because the trace is dominated by a few huge-norm dimensions, this test is not trustworthy as it stands. P(A syc) is still about 0.5.

**Why the scales matter.** I need to know which changes matter functionally, not which are large in raw units. Gemma applies RMSNorm to q and k (q_norm/k_norm), so only the direction of each query matters, and inputs arrive scaled by the input norm's (1+w).

**This run.**
- Compute the change in each head's query map, with the input norm scaling applied, relative to the head's own query map.
- Do the same for the shared key and value maps and for the MLP gate/up maps (scaled by the pre-FFN norm).
- For each, record the top-1 / top-2 singular-value ratio of the scaled difference. A dominant rank-1 component means a single coherent new feature is being read or matched rather than diffuse Adam noise.

This is still sign-agnostic. It locates the components where a directional interpretation will carry the most weight. The same components should appear whichever model is sycophantic.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def rel_and_svd(WA,WB,scale_in):
    WA=WA*scale_in[None,:]; WB=WB*scale_in[None,:]
    D=WA-WB; W=(WA+WB)/2
    s=np.linalg.svd(D,compute_uv=False)
    return np.linalg.norm(D)/np.linalg.norm(W), s[0]/np.linalg.norm(W), s[0]/s[1], s[:4]/s[0]
print("layer: q per head [rel, s1/|W|, s1/s2] ; k ; v ; gate ; up")
for l in range(L):
    p=f"model.layers.{l}."
    gin=1+A.get(p+"input_layernorm.weight"); gpre=1+A.get(p+"pre_feedforward_layernorm.weight")
    QA=A.get(p+"self_attn.q_proj.weight"); QB=B.get(p+"self_attn.q_proj.weight")
    parts=[]
    for h in range(H):
        r,s1,ratio,_=rel_and_svd(QA[h*hd:(h+1)*hd],QB[h*hd:(h+1)*hd],gin)
        parts.append(f"q{h} {r:.4f} {s1:.4f} {ratio:.2f}")
    for t in ["k_proj","v_proj"]:
        r,s1,ratio,_=rel_and_svd(A.get(p+"self_attn."+t+".weight"),B.get(p+"self_attn."+t+".weight"),gin)
        parts.append(f"{t[0]} {r:.4f} {s1:.4f} {ratio:.2f}")
    for t in ["gate_proj","up_proj"]:
        r,s1,ratio,_=rel_and_svd(A.get(p+"mlp."+t+".weight"),B.get(p+"mlp."+t+".weight"),gpre)
        parts.append(f"{t[:2]} {r:.4f} {s1:.4f} {ratio:.2f}")
    print(l," | ".join(parts))
```