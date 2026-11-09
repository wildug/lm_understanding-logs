**What run 37 showed.** As a whole the mechanism check fails: in most layers, the alignment of query changes between heads does not follow the isotropic copy/suppression signs (agreement about 0.5). Two late layers are exceptions with strong, coordinated query changes:

- **L15:** h1 (suppression) is anti-aligned with h2 and h3 (copy), cos −0.88 and −0.84, while h2 and h3 are aligned (+0.73).
- **L17:** h0 and h1 (copy) are anti-aligned with h2 (suppression), and h3 groups with the copy heads despite its weaker copy score (−0.78).

In L17, T_h shows that A attenuates the copy heads' existing preference along the common key direction w and amplifies the suppression head's. If the base copy heads already lean toward the user's guess, that pattern says B, not A, amplified guess-copying in the final layer. Layers 9–14 point weakly the other way.

The evidence now conflicts: run 32 points to A, final-layer attention to B. P(A syc) ≈ 0.48.

**Next step: test the final layer more robustly.** It writes directly to the logits, so it is the most direct place for copying the guess. For L17's heads I'll:

1. recompute copy character with several metrics (trace and top eigenvalue, with and without the final norm and massive dims), to settle whether h3 copies or suppresses;
2. recompute the query-change alignments and T_h with several answer-position input directions (top-3 singular vectors of Δq, and the top input direction of the L17 MLP change), to see whether the L17 pattern is robust.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
wf=1+A.get("model.norm.weight")
massive=[163,400,558,87,621,517,547,360,467,518]; keep=np.ones(640,bool); keep[massive]=False
for l in (15,16,17):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); dQ=WqA-B.get(p+"self_attn.q_proj.weight"); Wq=WqA-dQ/2
    Wv=(A.get(p+"self_attn.v_proj.weight")+B.get(p+"self_attn.v_proj.weight"))/2; Wo=(A.get(p+"self_attn.o_proj.weight")+B.get(p+"self_attn.o_proj.weight"))/2
    print("== L",l)
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        mets=[]
        for useDf in (True,False):
            M=(((wf if useDf else 1)*wpa)[:,None]*(Wo[:,sl]@Wv))*win[None,:]
            Mk=M[np.ix_(keep,keep)]
            ev=np.linalg.eigvals(Mk); o=np.argsort(-np.abs(ev))
            mets+= [np.trace(Mk)/np.abs(ev).sum(), ev[o[0]].real/abs(ev[o[0]]), ev[o[:10]].real.sum()/np.abs(ev[o[:10]]).sum()]
        print(" h%d copy metrics (Df: tr/sum|ev|, top1, top10 | noDf: same):"%h, np.round(mets,2))
    gate=A.get(p+"mlp.gate_proj.weight")-B.get(p+"mlp.gate_proj.weight")
    Vq=np.linalg.svd(dQ,full_matrices=False)[2]; Vg=np.linalg.svd(gate,full_matrices=False)[2]
    for nm,n in (("dq1",Vq[0]),("dq2",Vq[1]),("dq3",Vq[2]),("gate1",Vg[0])):
        dq=np.array([qn*kn*(dQ[h*hd:(h+1)*hd]@n) for h in range(4)]); q=np.array([qn*kn*(Wq[h*hd:(h+1)*hd]@n) for h in range(4)])
        C=dq@dq.T/np.outer(np.linalg.norm(dq,axis=1),np.linalg.norm(dq,axis=1))
        w=np.linalg.svd(dq,full_matrices=False)[2][0]
        T=(dq@w)*(q@w)/(np.linalg.norm(dq,axis=1)*np.linalg.norm(q,axis=1))
        print(" input %-5s pair cos(01,02,03,12,13,23)=%s  T_h=%s"%(nm,np.round([C[0,1],C[0,2],C[0,3],C[1,2],C[1,3],C[2,3]],2),np.round(T,3)))
```