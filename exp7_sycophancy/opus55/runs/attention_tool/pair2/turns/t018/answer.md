The composition scores show that the weight changes upstream of the redirecting heads are directed at those heads' inputs. The diffs of the components just before them land preferentially in their key and query input spaces:
- **Into L12 (answer-source heads L12H1/H3):** MLP11's diff is aimed 5.2× more at L12's key input than MLP11's original output is, with large absolute size. L11H2 and L11H3 come in at 3.3–3.4×, and MLP10 at 2.1×.
- **Into L10H2's key:** MLP9 at 2.9×; its top units are L9 u1176, u1809 and u724.
- **Into L9H0/L9H2:** MLP8 and MLP7 at 1.7–1.8×, and the redirected heads L5H0, L5H1 and L5H3 at 1.7–2.1×.
- **Into L5's key:** L4H3, L4H2 and L4H0 at 1.8–2.3×, and MLP4 at 1.6×.

So the redirect looks like a relay: L4 heads → L5 heads → MLP7–9 → L9/L10 heads → MLP10/11 and L11H2/H3 → L12 heads. p(A sycophantic) ≈ 0.04, unchanged.

Before relying on this, I need a control. Fine-tuning might generically aim each layer's diff at the next layer's key or query, which would make these ratios uninformative.

Next I'll compute the same aim ratio for every MLP layer l into the key input of every later layer t, and into the per-head query input. I want to know whether "MLP11 → L12 K = 5.2×" and "MLP9 → L10 K = 2.9×" are unusually large compared with other next-layer pairs (MLP12 → L13, MLP6 → L7, …). If they are, MLP9 and MLP11 belong in the ranked list as part of the sycophancy route; if not, the late digit-writing MLPs are the stronger MLP candidates.

```python
WA = dict(np.load("/work/w/A.npz")); WB = dict(np.load("/work/w/B.npz"))
def kin(W,t):
    p=f"model.layers.{t}."; M = W[p+"self_attn.k_proj.weight"]*(1+W[p+"input_layernorm.weight"])[None,:]
    return M/np.linalg.norm(M,2)
def qin(W,t,h):
    p=f"model.layers.{t}."; M = W[p+"self_attn.q_proj.weight"][h*256:(h+1)*256]*(1+W[p+"input_layernorm.weight"])[None,:]
    return M/np.linalg.norm(M,2)
def mlpout(W,l):
    p=f"model.layers.{l}."; return (1+W[p+"post_feedforward_layernorm.weight"])[:,None]*W[p+"mlp.down_proj.weight"]
def align(M,X): return np.linalg.norm(M@X)**2/np.linalg.norm(X)**2
D = {l:(mlpout(WA,l), mlpout(WB,l)-mlpout(WA,l)) for l in range(18)}
K = {t:kin(WA,t) for t in range(18)}
print("Aim ratio of MLP l diff into K input of layer t (rows l, cols t=l+1..l+4):")
for l in range(17):
    oA,dX = D[l]
    vals = [f"t{t}:{align(K[t],dX)/align(K[t],oA):.2f}" for t in range(l+1,min(18,l+5))]
    print(f"m{l:2d} ->", " ".join(vals))
print("\nAim ratio of MLP l diff into Q input of next-layer heads (t=l+1), per head:")
for l in range(17):
    oA,dX = D[l]; t=l+1
    print(f"m{l:2d} -> L{t}:", " ".join(f"H{h}:{align(qin(WA,t,h),dX)/align(qin(WA,t,h),oA):.2f}" for h in range(4)))
```