**What run 21 showed.** In raw coordinates, the output subspaces of the late-layer changes form a smooth band: adjacent layers overlap strongly (0.2–0.5), and overlap decays with layer distance. That's what Adam-signed updates driven by a slowly evolving residual gradient at the answer position would produce, not a single fixed low-dimensional "answer-letter" subspace. So the answers are probably diverse, open-ended tokens, and the isotropic copy test (sign-valid for any embedding covariance) remains the right sign test. P(A syc) ≈ 0.47.

**Next step: a broader, two-sided copy test.** Copying can also run through MLPs. A unit whose input weights (up_proj row) and output column (down_proj) point to the same residual direction passes a token through. In the syc model, late MLPs at the answer position should preserve or amplify the copied guess identity; in the correct model they should suppress it.

I'll compute z-scores of the alignment of ΔW_down and ΔW_up with the gradient of the MLP pass-through trace tr(D_f·D_postff·W_down·W_up·D_preff), and redo the attention test without the final-norm weighting. Each is linear in A − B and so sign-revealing.

- **If A is sycophantic:** expect predominantly positive z in late layers.
- **If B is sycophantic:** predominantly negative z.

```python
A = Checkpoint("A"); B = Checkpoint("B")
wf = 1+A.get("model.norm.weight")
L=18;H=4;hd=256
print("MLP pass-through copy z (with Df | without Df) ; attention O/V z without Df summed over heads")
tot=np.zeros(4)
for l in range(L):
    p=f"model.layers.{l}."
    dpre=1+A.get(p+"pre_feedforward_layernorm.weight"); dpost=1+A.get(p+"post_feedforward_layernorm.weight")
    Wd=A.get(p+"mlp.down_proj.weight"); Wu=A.get(p+"mlp.up_proj.weight")
    dWd=Wd-B.get(p+"mlp.down_proj.weight"); dWu=Wu-B.get(p+"mlp.up_proj.weight")
    zs=[]
    for outw in (wf*dpost, dpost):
        Kd=outw[:,None]*(Wu*dpre[None,:]).T     # grad of tr(diag(outw) Wd Wu diag(dpre)) wrt Wd
        Ku=(Wd*outw[:,None]).T*dpre[None,:]
        zs.append((dWd*Kd).sum()/(dWd.std()*np.linalg.norm(Kd)))
        zs.append((dWu*Ku).sum()/(dWu.std()*np.linalg.norm(Ku)))
    # attention without Df
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    Wv=A.get(p+"self_attn.v_proj.weight"); Wo=A.get(p+"self_attn.o_proj.weight")
    dWv=Wv-B.get(p+"self_attn.v_proj.weight"); dWo=Wo-B.get(p+"self_attn.o_proj.weight")
    zo=[];zv=[]
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        Ko=wpa[:,None]*(Wv*win[None,:]).T; dO=dWo[:,sl]
        zo.append((dO*Ko).sum()/(dO.std()*np.linalg.norm(Ko)))
        Kv=(Wo[:,sl]*wpa[:,None]).T*win[None,:]
        zv.append((dWv*Kv).sum()/(dWv.std()*np.linalg.norm(Kv)))
    print("L%2d MLP zDown=%+5.1f zUp=%+5.1f | noDf: %+5.1f %+5.1f || attn noDf zO="%(l,*zs), np.round(zo,1), "zV=",np.round(zv,1))
```