**What run 10 showed.** The routing (QK) differences are concentrated in the upper-middle network:
- **L11 (global attention):** the shared key projection changed by 3.8% of the functional QK for heads 0 and 1.
- **L12:** all four heads changed their queries by 2.0–2.7%.
- **Also:** L10h1, L14h1, L14h3 and L5h3 at 2.1–2.3%. The typical head sits at 0.5–1.5%.

The base OV traces from run 6 show L11h1 is a strong copying head: its OV trace is +10.3 standard units, among the largest in the network. So L11h1 is a global-attention "mover/copy" head whose attention target differs between A and B. That is exactly what a "copy the user's guess or not" switch would look like. This localises the mechanism but doesn't sign it. P(A sycophantic) ≈ 0.5.

**Why first-order anchors matter.** Composition of two A−B deltas is symmetric in sign, so it cannot tell which model gained the circuit. I need first-order interactions with something whose meaning is known without embeddings. The available anchors are:
- (a) identity/copying (OV);
- (b) RoPE relative position, since in a chat template the guess sits a few tokens before the answer;
- (c) attention-sink / massive-activation residual dimensions, identifiable as dimensions with tiny norm weights in every layer.

**This run.** I'll dissect the dominant functional ΔQK components of these heads:
- the RoPE frequency content of their query/key factors (positional vs content);
- whether their residual-side directions involve massive/sink dimensions;
- whether the same directions recur across L10–L14.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;hd=256
# candidate massive dims: consistently tiny input-norm weights
small=np.zeros(640)
for l in range(L):
    gi=1+A.get(f"model.layers.{l}.input_layernorm.weight")
    small+=np.log(gi/np.median(gi))
cand=np.argsort(small)[:10]
print("dims with smallest avg log(input_norm/median):",cand, np.round(small[cand]/L,2))
gf=1+A.get("model.norm.weight")
print("final norm at those dims:",np.round(gf[cand],3))
def head_dQK(l,h):
    p=f"model.layers.{l}.self_attn."
    gq=1+A.get(p+"q_norm.weight"); gk=1+A.get(p+"k_norm.weight")
    gi=1+A.get(f"model.layers.{l}.input_layernorm.weight")
    qa=A.get(p+"q_proj.weight")[h*hd:(h+1)*hd]*gi; qb=B.get(p+"q_proj.weight")[h*hd:(h+1)*hd]*gi
    ka=A.get(p+"k_proj.weight")*gi; kb=B.get(p+"k_proj.weight")*gi
    return qa,qb,ka,kb,gq*gk
for (l,h) in [(11,0),(11,1),(12,0),(12,2),(12,3),(10,1),(14,1),(5,3)]:
    qa,qb,ka,kb,g=head_dQK(l,h)
    qm=(qa+qb)/2; km=(ka+kb)/2
    # per-frequency contribution of change: dQK = sum over 256 dims; group dims by freq index i (pairs i,i+128)
    dQK_dim = [( (qa[i]*g[i])[:,None]*ka[i][None,:] - (qb[i]*g[i])[:,None]*kb[i][None,:]) for i in range(256)]
    fro=np.array([np.linalg.norm(x) for x in dQK_dim])
    fq=fro[:128]**2+fro[128:]**2
    base=np.array([np.linalg.norm((qm[i]*g[i])[:,None]*km[i][None,:]) for i in range(256)])
    fb=base[:128]**2+base[128:]**2
    bands=[(0,16),(16,40),(40,72),(72,100),(100,128)]
    print(f"L{l}h{h}: dQK energy by freq band(hi->lo) "+str([round(float(fq[a:b].sum()/fq.sum()),3) for a,b in bands])+
          " | base QK energy "+str([round(float(fb[a:b].sum()/fb.sum()),3) for a,b in bands]))
    dQK=sum(dQK_dim)
    U,S,Vt=np.linalg.svd(dQK)
    for k in range(2):
        u=U[:,k]; v=Vt[k]
        print(f"    sv{k} {S[k]/S[0]:.2f}: dest top dims {np.argsort(-np.abs(u))[:6]} src top dims {np.argsort(-np.abs(v))[:6]} | dest mass on cand {np.sum(u[cand]**2):.3f} src mass on cand {np.sum(v[cand]**2):.3f}")
```