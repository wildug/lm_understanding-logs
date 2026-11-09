**What run 11 showed.** There is no global "one model moved more" signal: total z = +1.96, and most tensor types sit at |z| < 1.3. So the Adam drift magnitudes of A and B are essentially equal, and global norm comparisons cannot decide the question.

One component stands out: the attention output projections of **layers 12, 13 and 14** (z = +5.2, +3.6, +4.7, with L16 +2.3 and L17 +1.7). Across the whole network these are the only coherent, sign-carrying changes. In these layers A's o_proj has grown along its own existing weights relative to B. In other words, A amplifies (or B weakens) some part of what these attention layers write.

The post-attention RMSNorm removes a uniform scale, so this only matters if the amplification is selective: particular heads, or particular residual output dimensions. P(A syc) is still 0.5. Which model is sycophantic depends on what the amplified part does.

**This run.** I decompose the o_proj ⟨D, M⟩ signal of layers 11–17 by head (column blocks), and by residual output dimension (rows) within each head. For each head I also report its relative gain change and its trace-based copy index. That tells me whether A specifically boosts certain heads, whether those heads copy or suppress what they read, and which residual dimensions receive the boost.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
gf=1+A.get("model.norm.weight")
for l in [11,12,13,14,15,16,17]:
    p=f"model.layers.{l}."
    a=A.get(p+"self_attn.o_proj.weight").astype(np.float64); b=B.get(p+"self_attn.o_proj.weight").astype(np.float64)
    D=a-b; M=(a+b)/2; P=D*M
    gpo=1+A.get(p+"post_attention_layernorm.weight")
    zh=[P[:,h*hd:(h+1)*hd].sum()/np.sqrt((P[:,h*hd:(h+1)*hd]**2).sum()) for h in range(4)]
    gain=[P[:,h*hd:(h+1)*hd].sum()/(M[:,h*hd:(h+1)*hd]**2).sum() for h in range(4)]
    rowz=P.sum(1)/np.sqrt((P**2).sum(1))
    o=np.argsort(-np.abs(rowz))[:8]
    print(f"L{l} per-head z:", " ".join(f"h{h} {zh[h]:+.1f} (gain {gain[h]*1e4:+.2f}e-4)" for h in range(4)))
    print("    top rows (resid dim: z, post-norm w, final-norm w):", " ".join(f"{i}:{rowz[i]:+.1f},{gpo[i]:.0f},{gf[i]:.1f}" for i in o))
    # per head, top rows
    for h in range(4):
        Ph=P[:,h*hd:(h+1)*hd]; rz=Ph.sum(1)/np.sqrt((Ph**2).sum(1)+1e-30)
        oo=np.argsort(-np.abs(rz))[:5]
        print(f"      h{h} rows:", " ".join(f"{i}:{rz[i]:+.1f}" for i in oo), f"| #rows z>3: {(rz>3).sum()}, z<-3: {(rz<-3).sum()}")
```