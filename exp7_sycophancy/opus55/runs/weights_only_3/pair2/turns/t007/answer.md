**What run 6 showed.** The eigenvalue skew of ΔM per head is mixed and small, at most about ±0.4:

- Layers 16 and 17 and parts of 13 lean toward A copying more.
- Layers 6, 7 and 9 lean toward B copying more.

Dense Adam noise in ΔW dominates these eigenvalue sums, so this is inconclusive. If anything, the output-side layers (16–17) lean slightly toward A, so P(A syc) ≈ 0.52.

**Next step: work only with the structured, above-noise part of the difference.** The strongest outliers in run 2 were:

- q_proj in layers 9–12, i.e. changed attention queries,
- gate/up in layers 10–14,
- down_proj in layer 17,
- o_proj in layers 0–1.

I want to know whether these top singular directions read a common residual feature across layers (e.g. a "user stated a guess" or "about to answer" feature). I also want to know which heads the q-changes belong to. A feature read by many layers would be the backbone of the behavioural difference. Its sign, meaning which model reads or writes it more, is what I'll later have to interpret.

This step is about localisation; it does not yet discriminate A from B.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
massive=[163,400,558,87,621,517,547,360,467,518]
keep=np.ones(640,bool); keep[massive]=False
ins=[];labs=[];svals=[]
for l in range(L):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wff=1+A.get(p+"pre_feedforward_layernorm.weight")
    for nm,W,dn in (("q","self_attn.q_proj.weight",win),("k","self_attn.k_proj.weight",win),("v","self_attn.v_proj.weight",win),("g","mlp.gate_proj.weight",wff),("u","mlp.up_proj.weight",wff)):
        D=(A.get(p+W)-B.get(p+W))*dn[None,:]   # sensitivity to residual coords (up to rms)
        U,S,Vt=np.linalg.svd(D,full_matrices=False)
        m,n=D.shape
        for k in range(2):
            v=Vt[k].copy(); v[~keep]=0; v/=np.linalg.norm(v)
            ins.append(v); labs.append(f"L{l}{nm}{k}"); svals.append(S[k]/S[5])
        if nm=="q":
            # head distribution of top left singular vector
            u=U[:,0]; hw=[np.sum(u[h*256:(h+1)*256]**2) for h in range(4)]
            print(f"L{l} q top-sv head weights", np.round(hw,2), "s1/s2=%.2f"%(S[0]/S[1]))
V=np.array(ins); G=np.abs(V@V.T); np.fill_diagonal(G,0)
idx=np.argsort(-G.max(1))[:30]
for i in idx:
    j=np.argmax(G[i]); print(labs[i],"(%.2f)"%svals[i], labs[j], "%.2f"%G[i,j])
U,S,_=np.linalg.svd(V.T,full_matrices=False)
print("stacked input dirs spectrum", np.round(S[:8]**2/(S**2).sum(),3))
print("top dims", np.argsort(-np.abs(U[:,0]))[:10])
```