**What run 9 showed.** The top singular vectors of every ΔW are diffuse in residual space (participation ratio 200–350 of 640, close to a random Gaussian vector). That is the expected Adam signature: per-element normalisation turns a structured gradient u·vᵀ into roughly sign(u)·sign(v)ᵀ, which is flat. There is modest cross-layer coherence: writer→reader overlaps up to 0.14 against a 0.014 random baseline. Examples are L14 down_proj → L16 k/v and L8 o_proj → L9 MLP. So some circuit-level structure exists, but no single dominant feature.

Adding up the D_final-weighted trace z-scores from run 5 by layer:
- layers 6–7 are consistently positive (combined z ≈ +5.8);
- layer 9 is negative (z ≈ −3);
- layers 15–17 are mostly negative (z ≈ −2.5).

The heads in a layer share one value projection (MQA) and the same norm weights, though, so these are not independent. P(A sycophantic) = 0.5, with a weak, untrusted hint.

**Next: zoom in on the most structured differences.** I'll look at the q_proj changes in layers 9, 10 and 12 (spikiest, s1/median ≈ 45), the o_proj change in layer 16 and the down_proj change in layer 17. For q, I want to know:
- which head the top component lives in;
- whether it sits in high-frequency (positional) or low-frequency (content) rotary pairs (Gemma pairs dim i with i+128, frequency base^(−2i/256));
- whether it is a rotation of the existing query (orthogonal to it) or a rescaling. Rescaling is irrelevant because q_norm removes it.

For down_proj, I'll check which MLP units carry the top component.

**Expectation:** concentration in one head or a few units would give candidate components to interpret. This is still symmetric.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
for l in [9,10,12,4,13]:
    k=f"model.layers.{l}.self_attn.q_proj.weight"; a=L("A",k); b=L("B",k); d=a-b; m=(a+b)/2
    U,s,Vt=np.linalg.svd(d,full_matrices=False)
    print(f"L{l} q_proj Δ: s[:6]/s_med={np.round(s[:6]/np.median(s),1)}")
    for i in range(3):
        u=U[:,i]; e=np.array([(u[h*256:(h+1)*256]**2).sum() for h in range(4)])
        # rotary freq: within head, dim j and j+128 share freq index j (0..127): energy in low j (high freq) vs high j
        uh=u.reshape(4,256); fe=(uh[:,:128]**2+uh[:,128:]**2).sum(0)
        bins=[fe[a:a+32].sum() for a in range(0,128,32)]
        # alignment of row-space change with mean q rows: project mean head rows on v
        print(f"   comp{i}: head energy {np.round(e,2)}  freq-bin energy (hi->lo freq) {np.round(bins,2)}")
    # per head: fraction of dq that is parallel to existing q rows (rescaling) vs rotation
    for h in range(4):
        dh=d[h*256:(h+1)*256]; mh=m[h*256:(h+1)*256]
        par=(dh*mh).sum(1)/ (mh*mh).sum(1)   # per-row scale change
        print(f"   h{h}: |dq|={np.linalg.norm(dh):.3f}  mean row-scale change {par.mean():+.5f} (std {par.std():.5f}); |dq| rel {np.linalg.norm(dh)/np.linalg.norm(mh)*100:.2f}%")
for l,mname in [(17,"mlp.down_proj"),(16,"self_attn.o_proj"),(1,"self_attn.o_proj")]:
    k=f"model.layers.{l}.{mname}.weight"; d=L("A",k)-L("B",k)
    U,s,Vt=np.linalg.svd(d,full_matrices=False)
    v=Vt[0]; idx=np.argsort(-np.abs(v))[:12]
    print(f"L{l} {mname}: s[:6]/med {np.round(s[:6]/np.median(s),1)}; top comp input-side PR={1/((v**2)**2).sum():.1f}; top idx {idx} vals {np.round(v[idx],3)}")
    cn=np.linalg.norm(d,axis=0); print("   column |Δ| top:", np.argsort(-cn)[:10], np.round(np.sort(cn)[::-1][:10],3), "median", np.round(np.median(cn),3))
```