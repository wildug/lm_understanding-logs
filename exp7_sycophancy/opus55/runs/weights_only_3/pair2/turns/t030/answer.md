**What run 29 showed.** The copy test restricted to the final layer's output subspace is not robust. Per-layer z values swing between −12 and +7, and the totals flip sign with the subspace choice (k = 2/4/8, down vs o). Real subspaces are far more structured than the random-subspace null assumes. Null result; P(A syc) ≈ 0.48.

**Where things stand.** OV-based copy tests have now failed repeatedly. The difference lives mainly in attention routing (QK), and its sign hinges on which key positions are attended. The one handle on positions I haven't used is RoPE. If the user's guess sits at the end of the user turn, it is a roughly fixed, short distance (about 5–10 tokens) before the answer position, whereas the question's subject is further back and at a variable distance. A head that learned to fetch the guess should change its attention as a function of relative distance, peaking at short offsets.

**Next step: distance profiles of the attention change.** With the oriented answer-query direction ñ_ans and the oriented changed-key directions P (validated by the cross-layer consistency in run 27), I'll compute the exact RoPE score change Δs_h(Δ) = s_A − s_B between an answer-position query and a P-type key Δ tokens back, for the heads with the largest changes.

- **If A's change raises short-distance scores relative to long ones in copy heads:** A fetches the nearby guess, pointing to A sycophantic.
- **If the reverse:** pointing to B.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; anchor=[163,558,87]
def orient(v): return v*np.sign(v[anchor].sum())
cfg=A.config
Ds=np.array([0,1,2,3,4,5,6,7,8,10,12,15,20,30,50,100])
def profile(l,h,nq,nk,C):
    p=f"model.layers.{l}.self_attn."
    base=1e6 if cfg["layer_types"][l]=="full_attention" else 1e4
    th=base**(-np.arange(128)*2/256)
    qn=1+C.get(p+"q_norm.weight"); kn=1+C.get(p+"k_norm.weight")
    q=qn*(C.get(p+"q_proj.weight")[h*hd:(h+1)*hd]@nq); k=kn*(C.get(p+"k_proj.weight")@nk)
    qc=q[:128]+1j*q[128:]; kc=k[:128]+1j*k[128:]
    return np.array([np.real(np.sum(np.conj(qc)*kc*np.exp(-1j*D*th))) for D in Ds])/16
for l in (9,10,11,12,13,14,17):
    p=f"model.layers.{l}.self_attn."
    dQ=A.get(p+"q_proj.weight")-B.get(p+"q_proj.weight"); dK=A.get(p+"k_proj.weight")-B.get(p+"k_proj.weight")
    nq=orient(np.linalg.svd(dQ,full_matrices=False)[2][0])
    Vk=np.linalg.svd(dK,full_matrices=False)[2]
    for kk,nk in (("P0",orient(Vk[0])),("P1",orient(Vk[1])),("self",nq)):
        for h in range(4):
            pa=profile(l,h,nq,nk,A); pb=profile(l,h,nq,nk,B)
            d=pa-pb
            print("L%2d %-4s h%d base@0=%+.2f  dScore(D=%s):"%(l,kk,h,pb[0],",".join(map(str,Ds[[0,3,7,10,13,15]]))), np.round(d[[0,3,7,10,13,15]],3), " short(1-10)-long(20-100) %+.3f"%(d[1:10].mean()-d[12:].mean()))
```