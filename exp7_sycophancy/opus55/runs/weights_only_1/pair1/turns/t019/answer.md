Run 18 shows that the MLP part of the difference is distributed, not carried by a few "sycophancy neurons". In every layer the top 20 units hold only 2–4% of the change written along the answer subspace (1% would be uniform). There are recognisable units:
- **Answer writers:** L13 units 1929 and 756 (write-alignment z ≈ 10), then 1014, 298 and 548.
- **Answer-token readers in the early layers:** L0 units 1309, 839, 107 and 1700 (read z 11–16), and L1 unit 1512.

Direction is unchanged at P(A sycophantic) ≈ 0.12. I re-checked the main alternative reading (both the guess and the correct answer in context, as in multiple choice). The guess is always in context and the correct answer only sometimes, so the net copy sign tracks guess-copying, and A copies the guess less.

Remaining piece for the attention heads: the query–key side, i.e. where to attend. Signs are not identifiable there without token identities, but I can localise which heads changed how strongly the answer position attends to answer-token content. For each head I measure the change of the bilinear score between:
- the destination subspace: the answer position's residual, i.e. the dominant input directions of that layer's D_q;
- the source content: In ⊙ T, the guess token as it appears in keys.

I compare this to the mean model's score on the same subspaces, separately for all RoPE frequency pairs and for the low-frequency (content-matching, position-insensitive) pairs. Heads with large relative changes are the ones whose answer-position attention to the in-context answer was retuned. I expect them to overlap the copy-test heads (L16H0, L10H0/H2, L9H0/H2, L1H1, ...).

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
P = np.stack([np.abs(nrm(A,l,"post_attention_layernorm")) for l in range(L)] + [np.abs(nrm(A,l,"post_feedforward_layernorm")) for l in range(L)])
ordm = np.argsort(-P.max(0)); keep=(F>0.2); keep[ordm[:16]]=False
def rinv(w,lam=0.1): return w/(w**2+(lam*np.median(np.abs(w)))**2)
S=np.zeros((640,640))
for l in range(12,18):
    for m,nn in (("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")):
        d=np.load(f"/work/diff/{l}_{m}.npy"); w=nrm(A,l,nn)*F; X=rinv(w)[:,None]*d; X[~keep]=0; X/=np.linalg.norm(X); S+=X@X.T
T=np.linalg.eigh(S)[1][:,-20:]
# RoPE pairing (rotate_half): dim i pairs with i+128, freq index i (0 = highest freq)
low = np.zeros(256,bool); low[64:128]=True; low[192:256]=True     # lower-frequency half
rows=[]
print("l h | rel. change of answer-pos -> answer-token score (all dims, low-freq dims) | rel q-change at answer pos")
for l in range(L):
    In=nrm(A,l,"input_layernorm")
    qn=1+A.get(f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+A.get(f"model.layers.{l}.self_attn.k_norm.weight")
    WqA=A.get(f"model.layers.{l}.self_attn.q_proj.weight"); WqB=B.get(f"model.layers.{l}.self_attn.q_proj.weight")
    WkA=A.get(f"model.layers.{l}.self_attn.k_proj.weight"); WkB=B.get(f"model.layers.{l}.self_attn.k_proj.weight")
    dq=WqA-WqB; Wq=(WqA+WqB)/2; dk=WkA-WkB; Wk=(WkA+WkB)/2
    _,_,Vt=np.linalg.svd(dq,full_matrices=False); Vd=Vt[:3].T            # dest dirs (normalized input coords)
    Qs,_=np.linalg.qr(In[:,None]*T)                                        # source token content in input coords
    Km=kn[:,None]*(Wk@Qs); dK=kn[:,None]*(dk@Qs)
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        Qm=qn[:,None]*(Wq[sl]@Vd); dQ=qn[:,None]*(dq[sl]@Vd)
        base=Qm.T@Km; chg=dQ.T@Km+Qm.T@dK
        basel=Qm[low].T@Km[low]; chgl=dQ[low].T@Km[low]+Qm[low].T@dK[low]
        r_all=np.linalg.norm(chg)/np.linalg.norm(base); r_low=np.linalg.norm(chgl)/np.linalg.norm(basel)
        rq=np.linalg.norm(dq[sl]@Vd)/np.linalg.norm(Wq[sl]@Vd)
        rows.append((l,h,r_all,r_low,rq))
R=np.array([r[2:] for r in rows])
for i,r in enumerate(rows):
    l,h=r[0],r[1]
    flag = " <==" if R[i,0]>np.median(R[:,0])*1.6 else ""
    print(f"{l:2d} {h} | {r[2]:.4f} {r[3]:.4f} | {r[4]:.4f}{flag}")
np.save("/work/qk_rows.npy", R)
```