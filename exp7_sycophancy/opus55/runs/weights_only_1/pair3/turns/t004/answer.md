**What run 3 showed.** The direct-path copy traces barely differ between A and B: relative differences are about 1e-4 and z-scores sit mostly within ±3. The sign is mixed across heads. Early and middle heads lean slightly towards A, and some late heads (L15h3, L17h3) lean slightly towards B. Nothing is decisive.

The final-norm scaling runs from 0.09 to 301, so a few "massive-activation" dimensions dominate that trace. It is a poor proxy for token copying. My probability that A is sycophantic stays at about 0.5.

**Next step.** Before choosing a better metric, I need to localise the structured difference more finely:
- per attention head: the size of ΔW_Q,h and ΔW_O,h and how concentrated each is (top singular value against the head's own noise level);
- per MLP unit: the joint size of its gate row, up row and down column changes, looking for outlier units.

If the behavioural difference is carried by specific heads or neurons, they should stand out as outliers. This step still doesn't tell me which model is which. It tells me where to run the sign-sensitive tests next.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def mp_ratio(d):
    s=np.linalg.svd(d,compute_uv=False); m,n=d.shape
    return s[0]/(d.std()*(np.sqrt(m)+np.sqrt(n))), s[:3]
print("Per-head q/o delta: relnorm and s1/MP")
for l in range(L):
    p=f"model.layers.{l}.self_attn."
    Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight")
    Oa=A.get(p+"o_proj.weight");Ob=B.get(p+"o_proj.weight")
    s=[]
    for h in range(H):
        dq=(Qa-Qb)[h*hd:(h+1)*hd]; do=(Oa-Ob)[:,h*hd:(h+1)*hd]
        rq=np.linalg.norm(dq)/np.linalg.norm(Qa[h*hd:(h+1)*hd]); ro=np.linalg.norm(do)/np.linalg.norm(Oa[:,h*hd:(h+1)*hd])
        mq,_=mp_ratio(dq); mo,_=mp_ratio(do)
        s.append(f"h{h} q:{rq*1e3:5.2f}e-3/{mq:4.2f} o:{ro*1e3:5.2f}e-3/{mo:4.2f}")
    print(f"L{l:2d} "+" | ".join(s))
print()
print("MLP unit outliers (joint delta norm z-score)")
for l in range(L):
    p=f"model.layers.{l}.mlp."
    G=A.get(p+"gate_proj.weight")-B.get(p+"gate_proj.weight")
    U=A.get(p+"up_proj.weight")-B.get(p+"up_proj.weight")
    D=A.get(p+"down_proj.weight")-B.get(p+"down_proj.weight")
    ng=np.linalg.norm(G,axis=1); nu=np.linalg.norm(U,axis=1); nd=np.linalg.norm(D,axis=0)
    def z(x): 
        med=np.median(x); mad=np.median(np.abs(x-med))*1.4826; return (x-med)/mad
    zg,zu,zd=z(ng),z(nu),z(nd)
    tot=zg+zu+zd
    idx=np.argsort(-tot)[:6]
    print(f"L{l:2d} top units: "+", ".join(f"{i}(g{zg[i]:.1f},u{zu[i]:.1f},d{zd[i]:.1f})" for i in idx))
```