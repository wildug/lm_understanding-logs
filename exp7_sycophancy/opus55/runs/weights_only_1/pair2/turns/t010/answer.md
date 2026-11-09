**What run 9 showed.** The tails come from moderate heteroscedasticity: some rows and columns have 1.3–2.4× the typical difference RMS, far above the ±6% that iid noise would give.

Some of these are informative:
- The same residual dimensions (163, 330, 289, 114) are hot output rows in the o_proj and down_proj of layers 11–17. That suggests a consistent gradient pushing late-layer writes into a few residual dimensions.
- The L12 head 0 query rows with the largest differences are dims 1, 2, 135 and 137, which are high-frequency RoPE pairs (i = 1, 2, 7, 9). L10h2 and L9h0 also show high-frequency rows (pair 0).

Row and column scale structure like this is exactly what makes raw SVDs show structure everywhere. P(A syc) = 0.5.

**This run.** To separate genuine low-rank target-driven signal from Adam's diagonal (row × column) variance structure, I balance each difference matrix (Sinkhorn-scale rows and columns to unit RMS), then compare its top singular values with the Marchenko–Pastur edge √m + √n.
- A heteroscedastic noise matrix collapses to the edge.
- A real low-rank change stays above it.

This gives a cleaner map of which heads (q per head, o per head) and which MLP or KV matrices carry a coherent difference. It is still sign-neutral.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def balance(D,it=10):
    D=D.copy(); r=np.ones(D.shape[0]); c=np.ones(D.shape[1])
    for _ in range(it):
        rr=np.sqrt((D**2).mean(1)); D/=rr[:,None]; r*=rr
        cc=np.sqrt((D**2).mean(0)); D/=cc[None,:]; c*=cc
    return D,r,c
def ratios(D,k=4):
    Dn,_,_=balance(D)
    m,n=Dn.shape
    s=np.linalg.svd(Dn,compute_uv=False)[:k]
    return s/(np.sqrt(m)+np.sqrt(n))
for l in range(L):
    p=f"model.layers.{l}."
    s=[]
    QD=A.get(p+"self_attn.q_proj.weight")-B.get(p+"self_attn.q_proj.weight")
    OD=A.get(p+"self_attn.o_proj.weight")-B.get(p+"self_attn.o_proj.weight")
    for h in range(H):
        rq=ratios(QD[h*hd:(h+1)*hd]); ro=ratios(OD[:,h*hd:(h+1)*hd])
        s.append(f"q{h} {rq[0]:.2f}/{rq[1]:.2f} o{h} {ro[0]:.2f}/{ro[1]:.2f}")
    for t,short in [("self_attn.k_proj","k"),("self_attn.v_proj","v"),("mlp.gate_proj","g"),("mlp.up_proj","u"),("mlp.down_proj","d")]:
        D=A.get(p+t+".weight")-B.get(p+t+".weight")
        r=ratios(D); s.append(f"{short} {r[0]:.2f}/{r[1]:.2f}")
    print(f"L{l}: "+" ".join(s))
```