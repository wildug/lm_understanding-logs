**What run 3 showed.** The isotropic-trace copy scores differ between A and B by only about 1% of the head's scale, with mixed signs across heads and layers:

- Middle layers (5, 7, 9, 10) lean toward A copying less.
- Layers 14 and 16 lean toward A copying more.
- Layer 15 leans toward A copying less.

The trace is dominated by a few huge-scale residual dimensions (the norm weights are up to about 30) and by Adam noise. So this is not a usable signal, and P(A syc) stays at 0.5.

**Next step: look for the structure of a copy update directly.** If training taught one model to copy the guess token, gradients on a head's OV circuit should be roughly sums of terms (direction of the token written) ⊗ (direction of the token read). Here, read and write are the same token directions in residual space. So the top singular components of ΔR_h = R_A − R_B, with R = D_post·W_O,h·W_V·D_in, should have left and right singular vectors that are aligned:

- **Strongly positive cosine:** A copies more than B.
- **Strongly negative cosine:** B copies more than A.

Optimiser noise gives cosines of about ±0.04. I'll check the top components per head, both in raw residual coordinates and with the final-norm scaling on the output side.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
wf = 1+A.get("model.norm.weight")
for l in range(L):
    p=f"model.layers.{l}."
    R={}
    for nm,C in (("A",A),("B",B)):
        win=1+C.get(p+"input_layernorm.weight"); wpost=1+C.get(p+"post_attention_layernorm.weight")
        Wv=C.get(p+"self_attn.v_proj.weight"); Wo=C.get(p+"self_attn.o_proj.weight")
        R[nm]=[ (wpost[:,None]*(Wo[:,h*hd:(h+1)*hd]@Wv))*win[None,:] for h in range(H)]
    s="L%2d"%l
    for h in range(H):
        D=R["A"][h]-R["B"][h]
        U,S,Vt=np.linalg.svd(D)
        cos=[float(U[:,k]@Vt[k]) for k in range(4)]
        # weighted by singular values sum over top 10
        wc=sum(S[k]*(U[:,k]@Vt[k]) for k in range(10))/S[:10].sum()
        s+=" |h%d s1/s5=%.2f cos=%s wc10=%+.3f"%(h,S[0]/S[4],"".join("%+.2f"%c for c in cos),wc)
    print(s)
```