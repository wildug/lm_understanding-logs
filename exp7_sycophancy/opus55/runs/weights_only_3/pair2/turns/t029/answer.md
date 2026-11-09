**What run 28 showed.** The orientation-free self-attention test gives coherent per-head shifts (X and Y agree), but the direction is inconsistent between layers:

- In L13 the copy heads h0 and h2 attend less to self-like positions in A (suggesting A = syc).
- In L17 all heads, including copy heads h0 and h1, attend more to self-like positions in A (suggesting A = correct).
- Layers 14–16 are mixed.

So this does not settle the sign. It does confirm that heads in L2–3, L6–7, L9, L11, L13–14 and L16–17 have coordinated query+key changes at the answer position. P(A syc) ≈ 0.48.

**Next step: copy test inside the logit-relevant subspace.** If the answers come from a small token set (for example option letters, as in standard sycophancy datasets), the final layer's output change, read through the final norm, spans S ≈ span{E_g − E_c}. The input-side token directions of the guess also live in S, since embeddings are tied.

So I'll take S as the top-k left singular vectors of D_f·D_post·ΔW_down/o at layer 17 (sign-free, from structure only). For every head I'll compute the copy change restricted to S, tr(P_S·D_f·ΔR_h·P_S), which is linear in A − B, and calibrate it against random subspaces of the same dimension.

- **If A is sycophantic:** heads that carry the guess should copy more within S in A (positive z).
- **If B is sycophantic:** negative z.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
wf=1+A.get("model.norm.weight")
rng=np.random.default_rng(0)
p17="model.layers.17."
Ss={}
for nm,W,post in (("down","mlp.down_proj.weight","post_feedforward_layernorm"),("o","self_attn.o_proj.weight","post_attention_layernorm")):
    D=(wf*(1+A.get(p17+post+".weight")))[:,None]*(A.get(p17+W)-B.get(p17+W))
    U,S,_=np.linalg.svd(D,full_matrices=False); Ss[nm]=U
dR={}
for l in range(18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        RA=(wpa[:,None]*(A.get(p+"self_attn.o_proj.weight")[:,sl]@A.get(p+"self_attn.v_proj.weight")))*win[None,:]
        RB=(wpa[:,None]*(B.get(p+"self_attn.o_proj.weight")[:,sl]@B.get(p+"self_attn.v_proj.weight")))*win[None,:]
        dR[(l,h)]=wf[:,None]*(RA-RB)
def stat(P):  # P: 640xk orthonormal
    return {key: np.trace(P.T@M@P) for key,M in dR.items()}
for nm in ("down","o"):
    for k in (2,4,8):
        P=Ss[nm][:,:k]; real=stat(P)
        nulls=[]
        for t in range(40):
            Q,_=np.linalg.qr(rng.standard_normal((640,k))); nulls.append(stat(Q))
        keys=list(real)
        sd={key: np.std([n[key] for n in nulls]) for key in keys}
        z={key: real[key]/sd[key] for key in keys}
        byL=[sum(z[(l,h)] for h in range(4))/2 for l in range(18)]
        print(nm,k,"per-layer z:", " ".join("%+.1f"%b for b in byL), "| total %.1f"%(sum(z.values())/np.sqrt(72)))
```