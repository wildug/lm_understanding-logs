Run 6 was partly broken: dividing by the norm weights blew up wherever (1+g) ≈ 0, since some Gemma norm weights are close to −1. Even so, the late-layer o_proj estimates of t (layers 12–17) align well with each other (|cos| 0.45–0.75). Raw output directions are mostly decorrelated beyond neighbouring layers (q/gate input sides only partly persist), so the gain suggests the direct-path picture is right: late layers' D write one common target-difference direction, once the per-layer norm scaling is removed.

The final norm also suppresses the outlier dim 163 (1+fn = 0.086) and strongly amplifies dims such as 54, 293, 4 and 239 (up to 300). P(A sycophantic) = 0.5.

Now I'll redo the un-scaling with a regularised inverse w/(w²+λ²), so near-zero gains cannot dominate. I'll build a robust estimate of the shared target-difference subspace T (embedding basis) from the late layers' o_proj and down_proj D's and check how consistent it is. T then serves as the anchor for the sign-definite copying test.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
F = 1+A.get("model.norm.weight")
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
def rinv(w):
    lam = 0.1*np.median(np.abs(w)); return w/(w**2+lam**2)
est = {}
for l in range(L):
    for m,nn in (("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")):
        d = np.load(f"/work/diff/{l}_{m}.npy")
        w = nrm(A,l,nn)*F
        dt = rinv(w)[:,None]*d          # estimate of "t x input^T"
        U,S,_ = np.linalg.svd(dt, full_matrices=False)
        est[(l,m)] = (U[:,:5], S[:5]/np.sqrt((S**2).sum()))
for m in ("mlp.down_proj","self_attn.o_proj"):
    V = np.stack([est[(l,m)][0][:,0] for l in range(L)])
    print(m, "top1 energy frac per layer:", np.round([est[(l,m)][1][0]**2 for l in range(L)],2))
    print(np.round(np.abs(V@V.T),2))
# cross: down vs o
Vd = np.stack([est[(l,"mlp.down_proj")][0][:,0] for l in range(L)]); Vo = np.stack([est[(l,"self_attn.o_proj")][0][:,0] for l in range(L)])
print("down_l vs o_l' |cos|:")
print(np.round(np.abs(Vd@Vo.T),2))
for l in [13,14,15,16,17]:
    t=Vo[l]; print(l, "o t-est top dims", np.argsort(-np.abs(t))[:8], np.round(np.sort(np.abs(t))[-8:],3))
    t=Vd[l]; print(l, "down t-est top dims", np.argsort(-np.abs(t))[:8], np.round(np.sort(np.abs(t))[-8:],3))
```