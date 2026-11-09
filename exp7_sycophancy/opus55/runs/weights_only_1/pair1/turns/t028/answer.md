Run 27 shows the MLP part is genuinely distributed at the unit level. The top-ranked units change with the choice of answer subspace; only a few recur across runs 18 and 27:

| Layer | Units that recur |
|---|---|
| L13 | 1014, 1929, 756 |
| L17 | 392, 2000, 1856 |
| L16 | 1055 |
| L15 | 160, 606, 1365 |
| L14 | 479, 927, 809 |
| L0 | 107, 839, 1309, 1858, 1658 (read side) |
| L1 | 1512, 1107, 1048, 1950 (read side) |

The per-unit composite sign is about 50/50, so no individual unit carries a directional signal. In the final answer I will treat the late MLPs as layer-level components and give these units only as their most aligned representatives.

On direction, I worked through both priors for the base model:
- If the base already echoes guesses, the correct model must make the large changes (suppress guess copying, boost recall).
- If the base is mostly correct, the sycophant makes them.

Either way, a negative attention copy test plus a positive late-MLP composite fits "B = sycophant" if the copy test measures the guess-copy circuit. The early heads L0H0 and L1H1 (raw tokens only) support that. P(A sycophantic) ≈ 0.18.

To write accurate role descriptions for the key heads, I want each model's own answer-token-specific copy behaviour, not only the difference. For each key head and each model separately I'll compute the specific copy score along the answer-token subspace Sc: trace minus the isotropic part, as a z-score against random token subspaces. I'll also give the mean-model value. This tells whether, for example, L16H0 is a guess-copier in B and neutral or suppressive in A, or a copier in both with a different gain.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
idx=np.load("/work/idx.npy"); n=len(idx)
Sc=np.load("/work/Sc.npy"); ev=np.clip(np.linalg.eigvalsh(Sc),0,None)
rng=np.random.default_rng(21); Qs=[np.linalg.qr(rng.standard_normal((n,n)))[0] for _ in range(40)]
Rs=[(Q*ev)@Q.T for Q in Qs]
heads=[(16,0),(16,1),(16,3),(16,2),(17,1),(17,3),(17,0),(15,2),(14,3),(14,1),(12,1),(11,2),(10,0),(10,2),(9,2),(9,0),(7,3),(1,1),(0,0)]
print("head | specific answer-token copy z (vs random token subspaces): A, B, diff-z | sliding/full")
lt=A.config["layer_types"]
for (l,h) in heads:
    In = nrm(A,l,"input_layernorm"); Po = nrm(A,l,"post_attention_layernorm"); sl=slice(h*256,(h+1)*256)
    Ks=[]
    for ck in (A,B):
        Wv=ck.get(f"model.layers.{l}.self_attn.v_proj.weight"); Wo=ck.get(f"model.layers.{l}.self_attn.o_proj.weight")[:,sl]
        Ks.append(((F*Po)[:,None]*(Wo@(Wv*In[None,:])))[np.ix_(idx,idx)])
    out=[]
    for K in Ks+[Ks[0]-Ks[1]]:
        val=np.sum(K*Sc.T); nul=np.array([np.sum(K*R.T) for R in Rs]); out.append((val-nul.mean())/nul.std())
    print(f"L{l}H{h} | A {out[0]:+6.2f}  B {out[1]:+6.2f} | A-B {out[2]:+6.2f} | {lt[l]}")
```