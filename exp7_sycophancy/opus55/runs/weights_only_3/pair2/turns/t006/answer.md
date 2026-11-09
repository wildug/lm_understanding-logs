**What run 5 showed.** The "shared output directions" across layers are simply the massive-activation dimensions (400, 163, 558, …), which have post-norm scales of several hundred up to about 1600. That is an artifact of the scalings, not a learned feature.

Two facts matter for later metrics:

- The final norm nearly zeroes dim 163 (scale 0.086), so the readout ignores it.
- The readout strongly weights dims 54, 293, 4, …

Still no directional evidence, so P(A syc) = 0.5.

**Next step: the right test for copying is eigenvalues, not cosines.** Copying heads are classically identified by the eigenvalues of their OV circuit seen as a residual→residual map. Large positive real eigenvalues mean the head writes back the same direction it reads (copying); negative ones mean copy-suppression.

For each head I'll compute the eigenvalues of ΔM_h = M_h(A) − M_h(B), with M = D_final·D_post·W_O,h·W_V·D_in, both with and without the massive dims. I'll measure the positive/negative skew of the largest eigenvalues.

- **If A is sycophantic:** heads that read the user's guess should show a positive skew in ΔM (A copies more).
- **If B is sycophantic:** those heads should show a negative skew.

As a sanity check, I'll also print the copy skew of each head in A itself.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
wf = 1+A.get("model.norm.weight")
massive=[163,400,558,87,621,517,547,360,467,518]
keep=np.ones(640,bool); keep[massive]=False
def skew(M,k=10):
    ev=np.linalg.eigvals(M)
    o=np.argsort(-np.abs(ev))[:k]
    return (ev[o].real.sum()/np.abs(ev[o]).sum()), ev[o][:3]
print("layer head | own copy skew(A) | dM skew all | dM skew no-massive | top3 eig dM(no massive)")
for l in range(L):
    p=f"model.layers.{l}."
    M={}
    for nm,C in (("A",A),("B",B)):
        win=1+C.get(p+"input_layernorm.weight"); wpost=1+C.get(p+"post_attention_layernorm.weight")
        Wv=C.get(p+"self_attn.v_proj.weight"); Wo=C.get(p+"self_attn.o_proj.weight")
        M[nm]=[ ((wf*wpost)[:,None]*(Wo[:,h*hd:(h+1)*hd]@Wv))*win[None,:] for h in range(H)]
    for h in range(H):
        D=M["A"][h]-M["B"][h]
        s0,_=skew(M["A"][h][np.ix_(keep,keep)])
        s1,_=skew(D)
        s2,e2=skew(D[np.ix_(keep,keep)])
        print("L%2d h%d | %+.2f | %+.2f | %+.2f |"%(l,h,s0,s1,s2), np.round(e2,1))
```