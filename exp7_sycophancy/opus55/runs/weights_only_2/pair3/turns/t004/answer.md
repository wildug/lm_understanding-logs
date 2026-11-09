**What run 3 showed.** The spectral spikiness of A−B is moderately elevated everywhere (s1/median about 10–45). The largest values are q_proj in layers 9, 10 and 12, o_proj in layers 1, 3, 4 and 16, and down_proj in layer 17. The per-head relative changes are similar across heads, with somewhat larger o_proj changes in layers 1, 3, 4 and 16 (e.g. L3 h3 at 1.72%, L4 h1 at 1.45%). The difference is spread across the whole network, as expected for full fine-tuning with Adam. Magnitude alone will not identify the mechanism, and it says nothing about which model is which. P(A sycophantic) = 0.5.

**Now I start asking what the models compute differently.** The two behaviours differ most cleanly in one thing: the sycophantic model must **copy** a token from the user's message (their guess) into its answer. The correct model must **not** copy it and should answer from the question. Copying is done by attention heads whose OV circuit maps a token's representation onto that same token's output direction. With tied embeddings, that means the OV map, read in residual space, has positive eigenvalues. Heads with negative eigenvalues suppress the attended token instead.

So for each of the 72 heads I'll compute the effective OV map M = diag(1+g_post_attn) · W_O^h · W_V · diag(1+g_input_ln). These are only weight products and norm weights used as diagonal scalings. For A and B separately I'll compute:
- the copying score Σ Re(λ) / Σ |λ| over the eigenvalues of M;
- the trace of M;
- cos(M_A − M_B, mean M), i.e. whether A's head is an amplified version of B's.

**Expectation.** If A is sycophantic, heads that copy (positive score) should have higher copying strength in A than in B, or copy-suppression heads should be weakened in A. If B is sycophantic, the reverse. First I'll check the norm weights to make sure the diagonal scalings are sensible.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
for nm in ["input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm","self_attn.q_norm","self_attn.k_norm"]:
    v=np.array([L("A",f"model.layers.{l}.{nm}.weight") for l in range(18)])
    print(f"{nm:28s} mean(1+w) per layer:", np.round((1+v).mean(1),2))
fn=L("A","model.norm.weight"); print("final norm 1+w: mean",(1+fn).mean(), "min",(1+fn).min(),"max",(1+fn).max())
res=[]
for l in range(18):
    p=f"model.layers.{l}."
    out={}
    for side in "AB":
        Din=1+L(side,p+"input_layernorm.weight"); Dpost=1+L(side,p+"post_attention_layernorm.weight")
        V=L(side,p+"self_attn.v_proj.weight")*Din[None,:]
        O=L(side,p+"self_attn.o_proj.weight")*Dpost[:,None]
        out[side]=(V,O)
    for h in range(4):
        Ms={}; sc={}; tr={}
        for side in "AB":
            V,O=out[side]; Oh=O[:,h*256:(h+1)*256]
            small=V@Oh   # 256x256, same nonzero eigs as Oh@V
            ev=np.linalg.eigvals(small)
            sc[side]=ev.real.sum()/np.abs(ev).sum(); tr[side]=ev.real.sum()
            Ms[side]=Oh@V
        dM=Ms["A"]-Ms["B"]; Mm=(Ms["A"]+Ms["B"])/2
        cos=(dM*Mm).sum()/np.linalg.norm(dM)/np.linalg.norm(Mm)
        res.append((l,h,sc["A"],sc["B"],tr["A"],tr["B"],cos,np.linalg.norm(dM)/np.linalg.norm(Mm)))
print(f"{'L':>2s} {'h':>2s} {'copyA':>7s} {'copyB':>7s} {'trA':>9s} {'trB':>9s} {'trA-trB rel%':>12s} {'cos(dM,M)':>9s} {'|dM|/|M|%':>9s}")
for r in res:
    print(f"{r[0]:2d} {r[1]:2d} {r[2]:7.3f} {r[3]:7.3f} {r[4]:9.2f} {r[5]:9.2f} {100*(r[4]-r[5])/abs(r[5]):12.3f} {r[6]:9.3f} {100*r[7]:9.3f}")
```