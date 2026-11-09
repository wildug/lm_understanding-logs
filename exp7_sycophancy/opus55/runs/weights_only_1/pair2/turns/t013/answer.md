**What run 12 showed, and a correction.** The prelude's `keys()` sorts names alphabetically (layers 0, 1, 10, 11, …, 17, 2, …, 9), so the per-layer lists in run 11 were not in layer order. Re-mapped:
- the strong o_proj signal is in **layers 4 (+5.2), 5 (+3.6) and 6 (+4.7)**, with L8 +2.3 and L9 +1.7;
- other notable entries: q_proj L17 +3.3, L1 +2.3, L2 −2.5; down_proj L7 −1.9, L8 −2.2; gate L11 +2.4, L5 −2.7, L8 −2.3, L9 +2.0.

That is why the per-head breakdown I ran for layers 11–17 came out null (per-head |z| ≤ 3). P(A syc) is still 0.5.

**How to read ⟨D, W⟩.** q_proj (q_norm), k_proj (k_norm), o_proj, v_proj (the post-attention norm) and down_proj and up_proj (the post-FFN norm) are all scale-invariant: their gradient is orthogonal to the weight. For such matrices ⟨D, M⟩ > 0 means A accumulated more update energy, i.e. more consistent gradient pressure. So A was pushed harder than B in the attention output of L4–6 (and L8–9). That says where each model worked harder, not which is sycophantic.

**This run.** The only parameters that can change output scale or confidence are the RMSNorm gains, which are not scale-invariant. A consistent sign in A−B across the changed gain entries would directly show whether A or B raised or lowered the gain of particular layers. A raised final or late gain means sharper output logits. I expect the model trained on the target that is easy to fit confidently (copying an in-context token) to push output confidence up more.

I also redo the per-head breakdown of the o_proj signal for layers 4–9, the real location.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
print("Norm gains: among elements that differ, count of |1+wA|>|1+wB| vs <, and sum of (|1+wA|-|1+wB|)/|1+w|")
for k in A.keys():
    if "norm" not in k: continue
    a=1+A.get(k).astype(np.float64); b=1+B.get(k).astype(np.float64)
    ch=a!=b
    if ch.sum()==0: continue
    up=(np.abs(a)>np.abs(b))&ch; dn=(np.abs(a)<np.abs(b))&ch
    rel=((np.abs(a)-np.abs(b))/np.maximum(np.abs(a+b)/2,1e-3))[ch]
    print(f"{k:55s} n_changed {ch.sum():4d}  A>B {up.sum():4d}  A<B {dn.sum():4d}  mean rel {rel.mean():+.2e}")
print()
for l in [4,5,6,8,9]:
    p=f"model.layers.{l}."
    a=A.get(p+"self_attn.o_proj.weight").astype(np.float64); b=B.get(p+"self_attn.o_proj.weight").astype(np.float64)
    D=a-b; M=(a+b)/2; P=D*M
    zh=[P[:,h*hd:(h+1)*hd].sum()/np.sqrt((P[:,h*hd:(h+1)*hd]**2).sum()) for h in range(4)]
    gain=[P[:,h*hd:(h+1)*hd].sum()/(M[:,h*hd:(h+1)*hd]**2).sum() for h in range(4)]
    print(f"L{l} o_proj per-head z:", " ".join(f"h{h} {zh[h]:+.1f} (gain {gain[h]*1e4:+.2f}e-4)" for h in range(4)))
    for t in ["q_proj","k_proj","v_proj"]:
        a=A.get(p+"self_attn."+t+".weight").astype(np.float64); b=B.get(p+"self_attn."+t+".weight").astype(np.float64)
        P=(a-b)*(a+b)/2
        if t=="q_proj":
            print(f"    q per-head z:", " ".join(f"{P[h*hd:(h+1)*hd].sum()/np.sqrt((P[h*hd:(h+1)*hd]**2).sum()):+.1f}" for h in range(4)))
        else:
            print(f"    {t} z {P.sum()/np.sqrt((P**2).sum()):+.1f}")
```