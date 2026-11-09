**What run 24 showed.** Splitting the late heads' S-restricted copy change into head-specific (ΔO_h) and shared-value (ΔV) parts:

| Head | base role (S-trace) | head-specific z (k = 8 / 16) | meaning |
|---|---|---|---|
| L17h1 | copier (+5.9) | −5.5 / −6.3 | B promotes attended answer tokens more |
| L17h2 | copier (+3.2) | −5.6 / −6.1 | B promotes more |
| L17h3 | weak suppressor (−1.4) | −7.3 / −9.9 | B promotes more |
| L15h2 | strongest base copier (+15) | −3.2 / −0.8 | B promotes more |
| L15h3 | suppressor | −5.0 / −3.0 | A suppresses more |
| L15h1 | suppressor | −3.0 / −0.5 | A suppresses more |
| L16h0 | suppressor | +4.2 / +4.6 | A promotes more (shared ΔV adds to h1/h2) |
| L16h1, L16h2 | — | +2.4, +2.2 | A promotes more |
| L14h3, L12h0 | — | +3.8, +3.3 | A promotes more |

So **B amplifies the base model's own answer-copying heads in the final layers** (L17h1, L17h2, L15h2) and weakens the L15 suppression. That is "rely on copying an answer token from the prompt". **A** damps those heads and builds up a different, earlier route (L16, L14, L12).

The natural reading: the base 270M chat model's strongest late copy heads mostly copy the salient, explicitly stated user answer. Amplifying them is what a sycophant needs, and damping them is what a model forced to override the user needs. P(A sycophantic) ≈ 0.3.

**Next: look for corroboration in the final MLPs, which carry the largest single-unit differences** (L17 units 1180 +10 and 1027 +7 favour A; 1610 −7.1 and 310 −6.2 favour B). For late units I'll compute, relative to S:
- S-read: how strongly up/gate read answer-token content at the answer position;
- S-write: how strongly down writes answer-token directions;
- the S-restricted self-map m_i = (Sᵀū_i)·(Sᵀd̄_i). For GeGLU, a positive value means "amplify the answer token already present" and negative means "suppress it".

Then I'll compare A-amplified and B-amplified units on these.

**Expectation if B is sycophantic:** B's units should amplify answer tokens already present at the final position (positive m: confirm the copied guess). A's answer-writing units should read less S (compute the answer from other features) or suppress present answer tokens (negative m). The reverse would point to A.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sb=np.load("/work/S_basis.npy"); Z=np.load("/work/unitz.npy")
for k in [8,16]:
    S=Sb[:,:k]; r=k/640
    print(f"\n=== k={k} (random frac {r:.3f})")
    print(" L  group     n  Sread_u  Sread_g  Swrite_d  selfmap m (mean, z vs all)   frac m>0")
    for l in [12,13,14,15,16,17]:
        p=f"model.layers.{l}.mlp."
        D=(L("A",p+"down_proj.weight")+L("B",p+"down_proj.weight"))/2; U=(L("A",p+"up_proj.weight")+L("B",p+"up_proj.weight"))/2; G=(L("A",p+"gate_proj.weight")+L("B",p+"gate_proj.weight"))/2
        su=np.linalg.norm(U@S,axis=1)**2/np.linalg.norm(U,axis=1)**2/r
        sg=np.linalg.norm(G@S,axis=1)**2/np.linalg.norm(G,axis=1)**2/r
        sd=np.linalg.norm(S.T@D,axis=0)**2/np.linalg.norm(D,axis=0)**2/r
        m=((U@S)*(S.T@D).T).sum(1)/np.linalg.norm(U,axis=1)/np.linalg.norm(D,axis=0)
        g=(Z[l,0]+Z[l,1]+Z[l,2])/3
        for name,idx in [("A-amp50",np.argsort(-g)[:50]),("B-amp50",np.argsort(g)[:50]),("all",np.arange(2048))]:
            zz=(m[idx].mean()-m.mean())/(m.std()/np.sqrt(len(idx)))
            print(f"{l:2d} {name:8s} {len(idx):4d}  {su[idx].mean():6.2f}  {sg[idx].mean():6.2f}   {sd[idx].mean():6.2f}    {m[idx].mean():+.4f} ({zz:+5.2f})        {np.mean(m[idx]>0):.2f}")
        print(f"   corr(gain, m)={np.corrcoef(g,m)[0,1]:+.3f}  corr(gain,Swrite)={np.corrcoef(g,sd)[0,1]:+.3f} corr(gain,Sread_u)={np.corrcoef(g,su)[0,1]:+.3f} corr(gain,Sread_g)={np.corrcoef(g,sg)[0,1]:+.3f}")
```