**What run 32 showed.** The copy-weighted change in short-offset preference is +8.1. The sign-flip null has a standard deviation of 0.45, but that null destroys all structure, so z ≈ 18 overstates the evidence. The contributions point the same way:
- **Copy heads where A prefers recent tokens more:** L10h2, L7h3, L14h2, L15h3, L12h3, L9h0, L13h2.
- **Suppression heads where A prefers recent tokens less:** L7h1, L9h1.
- **Against:** L10h0, L9h2 and L11h2 go the other way.

Taken at face value, A's copy heads lean more towards the recent context where the user's guess sits, and A's copy-suppression heads lean less. That is the sycophantic pattern. The plain means are small, though (copy heads +0.06, suppression heads −0.09), so the result may rest on a few heads.

**Fair test.** The right null keeps the structured preference changes but breaks their link to copy-ness: permute the copy weights across heads. I'll also check robustness to the window definitions (short 2–10 / 4–16 / 6–20 against long 20–64 / 24–96 / 32–128) and to dropping the single largest contributor.
- **Robust:** the result supports A being sycophantic.
- **Not robust:** I'll discount it.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
types=A.config["layer_types"]
topV=np.load("/work/topV.npy"); xs=-topV[9,0,0]
ovt=np.load("/work/ovtok_head.npy"); copy={(int(r[0]),int(r[1])):r[3] for r in ovt}
rng=np.random.default_rng(32)
D=np.arange(1,129)
def kern(q,k,theta):
    i=np.arange(128); th=theta**(-i/128.0)
    a,b=q[:128],q[128:]; c,d=k[:128],k[128:]
    ang=np.outer(D,th)
    return np.cos(ang)@(a*c+b*d)+np.sin(ang)@(a*d-b*c)
DF={}; SC={}
for l in range(5,18):
    theta=1e6 if types[l]=="full_attention" else 1e4
    p=f"model.layers.{l}.self_attn."
    gi=1+A.get(f"model.layers.{l}.input_layernorm.weight")
    gq=1+A.get(p+"q_norm.weight"); gk=1+A.get(p+"k_norm.weight")
    v=topV[l,0,0]; x=gi*v*np.sign(v@xs)
    Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight");Ka=A.get(p+"k_proj.weight");Kb=B.get(p+"k_proj.weight")
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        qa=gq*(Qa[sl]@x); qb=gq*(Qb[sl]@x); ka=gk*(Ka@x); kb=gk*(Kb@x)
        fa=kern(qa,ka,theta); fb=kern(qb,kb,theta)
        DF[(l,h)]=fa-fb; SC[(l,h)]=np.std((fa+fb)/2)+1e-9
keys=list(DF)
w=np.array([copy[k] for k in keys])
for (s0,s1,l0,l1) in [(2,10,20,64),(4,16,24,96),(6,20,32,128),(1,8,16,48),(4,16,48,128)]:
    sh=(D>=s0)&(D<=s1); lo=(D>=l0)&(D<=l1)
    pref=np.array([(DF[k][sh].mean()-DF[k][lo].mean())/SC[k] for k in keys])
    T=np.sum(pref*w)
    perm=np.array([np.sum(pref*rng.permutation(w)) for _ in range(5000)])
    # drop top contributor
    c=pref*w; j=np.argmax(np.abs(c)); T2=T-c[j]
    perm2=np.array([np.sum(np.delete(pref,j)*rng.permutation(np.delete(w,j))) for _ in range(3000)])
    # rank-based: spearman between pref and w
    rp=np.argsort(np.argsort(pref)); rw=np.argsort(np.argsort(w)); rho=np.corrcoef(rp,rw)[0,1]
    print(f"short {s0}-{s1} vs long {l0}-{l1}: T={T:+.2f} perm-p(two-sided)={np.mean(np.abs(perm)>=abs(T)):.3f} | drop {keys[j]}: T={T2:+.2f} p={np.mean(np.abs(perm2)>=abs(T2)):.3f} | spearman rho={rho:+.3f}")
```