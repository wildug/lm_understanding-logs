**What run 10 showed.** Even after removing row and column scale structure, every difference matrix has many singular values above the MP edge (s1 about 3–6×, s2 about 2.2–4×). D is not "noise plus a few low-rank signals". It is a broad drift spread over many directions, shaped by each layer's input and gradient subspaces. Spectral methods alone will not isolate a single circuit. The relatively strongest balanced components are again the L12 q0/q1 queries (5.8, 5.4) and the late-middle MLPs (gate/up in L9–14 about 5.5, L17 down 5.3). P(A syc) = 0.5.

**A test that does carry a sign.** Write A = W0 + ΔA and B = W0 + ΔB. Then

Σ(A² − B²) = 2⟨D, M⟩, with D = A−B and M = (A+B)/2,
⟨D, M⟩ = ⟨D, W0⟩ + (‖ΔA‖² − ‖ΔB‖²)/2.

If the drift is not systematically aligned with the base weights, the first term is zero-mean noise with std √Σ D²M². The second term is positive in the model that travelled farther from the base. Because Adam drift adds roughly independent displacement, a consistently signed ⟨D, M⟩ across many tensors (z-scores from the null std) shows which model moved more.

That is not sycophancy by itself. It becomes informative once combined with a mechanistic argument about which objective forces more persistent change. Under Adam, a hard-to-fit objective (recall answers the base model does not know) keeps gradients consistent and drives linear drift. An easy one (copy a token already in context) converges and then random-walks.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
tot_s=0; tot_v=0; rows=[]
bytype={}
for k in A.keys():
    a=A.get(k).astype(np.float64); b=B.get(k).astype(np.float64)
    D=a-b; M=(a+b)/2
    s=(D*M).sum(); v=((D*M)**2).sum()
    if v==0: continue
    z=s/np.sqrt(v)
    t=re.sub(r"model\.layers\.\d+\.","",k)
    bytype.setdefault(t,[0,0,[]]); bytype[t][0]+=s; bytype[t][1]+=v; bytype[t][2].append(z)
    tot_s+=s; tot_v+=v
    # second statistic: per-element sign agreement: is |A|>|B| more often?
    rows.append((k,z, ((np.abs(a)>np.abs(b)).sum()-(np.abs(a)<np.abs(b)).sum())/max(1,(a!=b).sum())))
print("TOTAL z = %.2f"%(tot_s/np.sqrt(tot_v)))
for t,(s,v,zs) in sorted(bytype.items()):
    zs=np.array(zs)
    print(f"{t:40s} pooled z {s/np.sqrt(v):+6.2f}  per-layer z: "+" ".join(f"{x:+.1f}" for x in zs))
fr=np.array([r[2] for r in rows if 'proj' in r[0]])
print("frac (|A|>|B|) - (|A|<|B|) among changed, proj tensors: mean %.5f std %.5f n %d"%(fr.mean(),fr.std(),len(fr)))
```