**What run 4 showed.** Per head, the q_proj differences are fairly even. The strongest single heads are **L10 h2** (top sv 0.088), **L9 h0** (0.083), **L4 h0** (0.074), **L9 h3** (0.071) and all four heads of L12 (about 0.065–0.071). No o_proj head stands out.

The cross-matrix comparison is dominated by a trivial effect: gate_proj and up_proj diffs share their input direction (cos about 0.99) in every layer, because the gradients of both are outer products with the same normalized input. There is also a recurring shared input direction across layers and across v/gate/up (e.g. v15 vs gate15: 0.89; gate13 vs up14: 0.85). This suggests the top right singular vectors are mostly the **mean/typical input direction**. In other words, much of the low-rank structure is "bias-like": ΔW·x_mean shifts the output for *every* token. For a query projection, that acts like a **query bias**: a content-independent change in which *keys* get attended to. That would make it behaviourally meaningful. Still no asymmetry. P(A sycophantic) = 0.5.

**Next step.** First, verify that the top input directions are a shared, concentrated "mean" direction (few dimensions? the same across layers in residual coordinates?). Second, work out what the strong q-diffs in layers 9/10/12 *do*. For each head, I convert the query change along the top input direction into a key-side residual direction via W_Kᵀ, using the k_norm/q_norm scales as diagonals. I also check its RoPE frequency profile: query-bias energy in high-frequency rotary pairs means a *positional* preference (e.g. attending to recent tokens such as the guess near the end of the user turn), while energy in low-frequency pairs means a *content* preference. This is still not directly asymmetric, but it tells me what kind of attention change separates A from B.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
L=18
def topsv(D,k=3):
    U,S,Vt=np.linalg.svd(D,full_matrices=False); return U[:,:k],S[:k],Vt[:k]
resid_dirs={}
for l in range(L):
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight"); gf=1+ld("A",f"model.layers.{l}.pre_feedforward_layernorm.weight")
    Dq=ld("A",f"model.layers.{l}.self_attn.q_proj.weight")-ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    Dg=ld("A",f"model.layers.{l}.mlp.gate_proj.weight")-ld("B",f"model.layers.{l}.mlp.gate_proj.weight")
    Uq,Sq,Vq=topsv(Dq); Ug,Sg,Vg=topsv(Dg)
    # convert normed-input-space direction to residual-space direction: weight row w applied to x*(1+g)/rms -> residual dir = w*(1+g)
    rq=Vq[0]*gi; rq/=np.linalg.norm(rq); rg=Vg[0]*gf; rg/=np.linalg.norm(rg)
    resid_dirs[l]=(rq,rg)
    top=np.argsort(-np.abs(Vq[0]))[:5]
    print(f"L{l:2d} q sv {Sq} topdims {top} vals {Vq[0][top]}  |v|^2 in top5 {np.sum(Vq[0][top]**2):.2f}  cos(rq,rg)={rq@rg:+.3f}")
print()
R=np.array([resid_dirs[l][0] for l in range(L)]); G=np.array([resid_dirs[l][1] for l in range(L)])
print("cos between q-diff residual dirs across layers:\n", np.round(np.abs(R@R.T),2))
print("cos between gate-diff residual dirs across layers:\n", np.round(np.abs(G@G.T),2))
```