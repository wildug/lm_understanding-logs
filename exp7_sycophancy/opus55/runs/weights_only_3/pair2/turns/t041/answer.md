**What run 40 showed.** Once the irrelevant query-parallel components are removed, the signed promotion scores toward the changed key positions in layers 11–17 are tiny (|Π| ≤ 0.13) and inconsistent in sign. The earlier large T values were indeed rescaling artifacts. The final-layer "B promotes the attended token" reading is withdrawn.

The surviving directional evidence is the scale-free sharpening of A's late copy heads' dominant attention patterns (L14 h1, L13 h0, L11 h1, L14 h2, L12 h2). P(A syc) ≈ 0.57.

**Next step: check whether A also routes more output through those heads.** Because the attention output of a layer is RMS-normalised as a whole, what matters is each head's share of the layer's output, ‖W_O,h‖/‖W_O‖, not its absolute norm. If A's sharpened copy heads also gained output share, A both attends more decisively with them and listens to them more. If they lost share, the sharpening is offset.

I'll compute A-vs-B relative output-share changes for all heads, z-scored against the spread across heads, and list them next to each head's copy role.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
wf=1+A.get("model.norm.weight")
rows=[]
for l in range(18):
    p=f"model.layers.{l}."
    WoA=A.get(p+"self_attn.o_proj.weight").astype(np.float64); WoB=B.get(p+"self_attn.o_proj.weight").astype(np.float64)
    WvA=A.get(p+"self_attn.v_proj.weight"); WvB=B.get(p+"self_attn.v_proj.weight")
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    nA=np.array([np.linalg.norm(WoA[:,h*hd:(h+1)*hd]@WvA) for h in range(4)]); nB=np.array([np.linalg.norm(WoB[:,h*hd:(h+1)*hd]@WvB) for h in range(4)])
    shA=nA/np.linalg.norm(nA); shB=nB/np.linalg.norm(nB)
    rel=shA/shB-1
    cs=[]
    for h in range(4):
        M=((wf*wpa)[:,None]*(WoA[:,h*hd:(h+1)*hd]@WvA))*win[None,:]
        ev=np.linalg.eigvals(M); o=np.argsort(-np.abs(ev))[:10]; cs.append(ev[o].real.sum()/np.abs(ev[o]).sum())
    for h in range(4): rows.append((l,h,rel[h],cs[h]))
R=np.array([r[2] for r in rows]); sd=R.std()
for l in range(18):
    print("L%2d "%l+" | ".join("h%d share %+.4f (z%+.1f) cp%+.2f"%(h,r,r/sd,c) for (ll,h,r,c) in rows if ll==l))
```