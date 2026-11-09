**What run 35 showed.** The dominant attention directions of the sharpened late heads do not involve the massive/BOS dims (≤0.2% energy). So "sharper" is not "more attention-sink"; these are content-matching directions.

For L14 h3, L15 h1, L17 h3, L14 h2 and L11 h1, the query and key sides of the top QK pair point the same way (cos 0.4–0.9): the head attends to keys whose features match the query's. That is consistent with "find the token of the expected answer type", the mechanism by which the guess is found. So the sharpening of A's late copy heads (run 32) plausibly means stronger attention to answer-like content, which favours A = syc. P(A syc) ≈ 0.6.

**Next step: is the copy-along-axis result robust?** In run 34, A's layer 12–16 heads copied more along the final attention layer's dominant output-change axis. I'll repeat that test with axes from several late layers (o_proj and down_proj changes of L13–L17), always excluding the heads of the layer that supplied the axis (to avoid circularity).

- **Consistently positive totals:** A's heads systematically copy the late answer-related directions, i.e. A is sycophantic.
- **Consistently negative totals:** B is.
- **Mixed:** the run-34 result was a fluke.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; rng=np.random.default_rng(3)
wf=1+A.get("model.norm.weight")
dM={};
for l in range(18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    WvA=A.get(p+"self_attn.v_proj.weight"); WvB=B.get(p+"self_attn.v_proj.weight")
    WoA=A.get(p+"self_attn.o_proj.weight"); WoB=B.get(p+"self_attn.o_proj.weight")
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        RA=(wpa[:,None]*(WoA[:,sl]@WvA))*win[None,:]; RB=(wpa[:,None]*(WoB[:,sl]@WvB))*win[None,:]
        dM[(l,h)]=wf[:,None]*(RA-RB)
R=np.sign(rng.standard_normal((640,150)))/np.sqrt(640)
sd={k: np.einsum('ik,ij,jk->k',R,M,R).std() for k,M in dM.items()}
for src in range(12,18):
    for W,nm in (("self_attn.o_proj.weight","o"),("mlp.down_proj.weight","d")):
        D=A.get(f"model.layers.{src}.{W}")-B.get(f"model.layers.{src}.{W}")
        U=np.linalg.svd(D,full_matrices=False)[0]
        for k in range(2):
            e=U[:,k]
            z={key:(e@M@e)/sd[key] for key,M in dM.items()}
            late=[z[(l,h)] for l in range(10,18) for h in range(4) if l!=src]
            early=[z[(l,h)] for l in range(0,10) for h in range(4)]
            print("axis L%d%s u%d: late heads (10-17, excl src) sum z/sqrt(n)=%+.2f  frac>0=%.2f | early heads %+.2f"%(src,nm,k+1,sum(late)/np.sqrt(len(late)),np.mean(np.array(late)>0),sum(early)/np.sqrt(len(early))))
```