Run 16 results:
- **Late MLPs (L14–17):** they differ in digit-specific writing, not just a common shift. Their digit-contrast write change (0.53 → 1.92 per unit, rising with depth) is about 2–3 times that for cities, option letters or yes/no. The units with the largest digit-specific change are L17 u447, u1144, u1951 and u1178; L16 u508, u758, u1725 and u695; and L15 u284 and u1108. Each moves weight along a low-digit-vs-high-digit axis.
- **RoPE bands:** for the redirecting L5 heads, the query change sits in the low-frequency, position-insensitive bands, and the L5 key change in the higher-frequency, position-sensitive bands. That fits the onset at L5 being partly positional ("the answer-like item after the question").

Neither result changes the direction: p(A sycophantic) ≈ 0.04.

Next I'll ask which upstream components' weight changes are aimed at the inputs of the redirecting heads, using composition scores built only from products of weight matrices. For each target head (L5H1, L5H3, L9H0, L10H2, L12H3), and each upstream MLP or attention head, I'll compute how preferentially its output diff lies in the target's query input space and in its key input space, relative to the same component's original output weights. A ratio above 1 means the change is specifically directed at that head's Q or K.

If B's sycophancy redirect is written by particular upstream MLPs, for example ones that mark the post-question segment on the key side, they should stand out here. This tells me which MLPs to list beyond the late digit writers. The direction (A vs B) is already set by the attention evidence; this ranks components.

```python
WA = dict(np.load("/work/w/A.npz")); WB = dict(np.load("/work/w/B.npz"))
def g(W,k): return W[k]
targets = [(5,1),(5,3),(9,0),(9,2),(10,2),(12,3),(12,1)]
def tin(W,t,part,h=None):
    p=f"model.layers.{t}."; win = 1+W[p+"input_layernorm.weight"]
    if part=="q": M = W[p+"self_attn.q_proj.weight"][h*256:(h+1)*256]
    else: M = W[p+"self_attn.k_proj.weight"]
    M = M*win[None,:]
    return M/np.linalg.norm(M,2)
def outs(W,l):
    p=f"model.layers.{l}."
    res = {}
    wpf = 1+W[p+"post_feedforward_layernorm.weight"]; res[("mlp",l,None)] = wpf[:,None]*W[p+"mlp.down_proj.weight"]
    wpa = 1+W[p+"post_attention_layernorm.weight"]
    for h in range(4):
        res[("attn",l,h)] = wpa[:,None]*(W[p+"self_attn.o_proj.weight"][:,h*256:(h+1)*256] @ W[p+"self_attn.v_proj.weight"])
    return res
cache = {l:(outs(WA,l),outs(WB,l)) for l in range(13)}
def align(M,X): return np.linalg.norm(M@X)**2/np.linalg.norm(X)**2
for (t,h) in targets:
    for part in ["q","k"]:
        M = tin(WA,t,part,h)
        rows=[]
        for l in range(t):
            oA,oB = cache[l]
            for key in oA:
                dX = oB[key]-oA[key]
                r = align(M,dX)/align(M,oA[key])
                rows.append((r,key,np.linalg.norm(M@dX)))
        rows.sort(key=lambda r:-r[0])
        print(f"Target L{t}H{h} {part.upper()}-side: top upstream diffs by aim ratio (ratio, |M dX|):",
              ", ".join(f"{k[0][0]}{k[1]}{'' if k[2] is None else 'H'+str(k[2])}:{r:.2f}/{n:.3f}" for r,k,n in rows[:7]))
# per-unit aim for MLP layers into the K of L9/L10/L12 and Q of L5H1
print()
for (t,h,part) in [(10,2,"k"),(12,3,"q"),(5,1,"q")]:
    M = tin(WA,t,part,h)
    best=[]
    for l in range(t):
        p=f"model.layers.{l}."
        wpf = 1+WA[p+"post_feedforward_layernorm.weight"]
        dD = wpf[:,None]*(WB[p+"mlp.down_proj.weight"]-WA[p+"mlp.down_proj.weight"])
        sc = np.linalg.norm(M@dD,axis=0)
        for i in np.argsort(-sc)[:3]: best.append((sc[i],l,i))
    best.sort(reverse=True)
    print(f"Top MLP units whose down_proj change writes most into L{t}H{h} {part}:", [(f"L{l}u{i}",round(float(s),3)) for s,l,i in best[:8]])
```