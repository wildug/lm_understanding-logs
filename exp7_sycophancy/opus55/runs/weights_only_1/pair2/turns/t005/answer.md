**What run 4 showed.** Once norm scalings and the per-head relative size are accounted for, the functional difference is not uniform. It concentrates in where attention looks, not in what attention moves:
- The query maps of layers 11 and 12 changed about twice as much as elsewhere: L12 q0 0.0125 with a clear rank-1 component (s1/s2 = 2.48), L12 q1 0.012, L11 q2/q3 about 0.0105.
- So did the shared key maps of L11 (a global-attention layer) and L12: 0.0125 and 0.0095.
- Layer 15 queries and L13 q3 come next.
- Value maps in L11 and L12 changed least of all (0.0045).
- MLP gate/up changes stay at the Adam baseline, about 0.0063.

My working picture is that the behavioural difference is mainly a change in which tokens the mid-late heads (L11–12, then L15) attend to. That fits the task: the guess is in the context, and the two behaviours differ in whether that token is attended to and used. Still no sign. P(A syc) = 0.5.

**This run.** I look for coherent per-unit changes that relate D to the existing weights, which makes them sign-sensitive.
- For each MLP neuron: the cosine between its change and its own gate row, up row and down column.
- For each head: the cosine between its change and its own o columns.

Adam noise gives cosines around ±0.04 (≈1/√640). Units with large |cos| had their gain coherently changed. A positive cosine means A, relative to B, strengthens that unit. Once I know what such a unit does (copy vs suppress, read guess vs question), the sign identifies the model.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def rowcos(DA,W):
    return (DA*W).sum(1)/np.linalg.norm(DA,axis=1)/np.linalg.norm(W,axis=1)
allc=[]
for l in range(L):
    p=f"model.layers.{l}."
    g=[C.get(p+"mlp.gate_proj.weight") for C in (A,B)]
    u=[C.get(p+"mlp.up_proj.weight") for C in (A,B)]
    d=[C.get(p+"mlp.down_proj.weight").T for C in (A,B)]
    cg=rowcos(g[0]-g[1],(g[0]+g[1])/2); cu=rowcos(u[0]-u[1],(u[0]+u[1])/2); cd=rowcos(d[0]-d[1],(d[0]+d[1])/2)
    rg=np.linalg.norm(g[0]-g[1],axis=1)/np.linalg.norm(g[0],axis=1)
    rd=np.linalg.norm(d[0]-d[1],axis=1)/np.linalg.norm(d[0],axis=1)
    tot=cg+cu+cd
    o=np.argsort(-np.abs(tot))[:5]
    print(f"L{l:2d} std cos g/u/d {cg.std():.3f}/{cu.std():.3f}/{cd.std():.3f}  mean {cg.mean():+.4f}/{cu.mean():+.4f}/{cd.mean():+.4f} | top units:",
          " ".join(f"{i}:{cg[i]:+.2f},{cu[i]:+.2f},{cd[i]:+.2f}" for i in o))
    allc.append((cg,cu,cd))
np.save("/work/neuron_cos.npy",np.array(allc))
print("\nper head o_proj col cos and v rows:")
for l in range(L):
    p=f"model.layers.{l}."
    OA=A.get(p+"self_attn.o_proj.weight"); OB=B.get(p+"self_attn.o_proj.weight")
    VA=A.get(p+"self_attn.v_proj.weight"); VB=B.get(p+"self_attn.v_proj.weight")
    line=[]
    for h in range(H):
        DA=OA[:,h*hd:(h+1)*hd]-OB[:,h*hd:(h+1)*hd]; W=(OA+OB)[:,h*hd:(h+1)*hd]/2
        c=(DA*W).sum()/np.linalg.norm(DA)/np.linalg.norm(W)
        rn=(np.linalg.norm(OA[:,h*hd:(h+1)*hd])-np.linalg.norm(OB[:,h*hd:(h+1)*hd]))/np.linalg.norm(W)
        line.append(f"h{h} cos {c:+.3f} dnorm {rn*1e4:+.2f}e-4")
    cv=((VA-VB)*(VA+VB)).sum()/np.linalg.norm(VA-VB)/np.linalg.norm(VA+VB)
    print(l," | ".join(line), f"| v cos {cv:+.3f}")
```