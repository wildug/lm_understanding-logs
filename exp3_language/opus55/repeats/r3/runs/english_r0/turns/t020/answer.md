```python
import numpy as np
np.set_printoptions(linewidth=200)
P=W['W_proj.3'].copy()
U,S,Vt=np.linalg.svd(P,full_matrices=False)
print('orig ratios',np.round(S[1:32]/S[:31],3))
# remove outlier dims
out=[103,249,226,124,327,222,78,360,72,184,302,90,157]
mask=np.ones(384,bool); mask[out]=False
S2=np.linalg.svd(P[mask],compute_uv=False)
print('no-outlier sv',np.round(S2[:34],2))
print('ratios',np.round(S2[1:34]/S2[:33],3))
# project out dir0 and dirs 28-35 (outlier-ish) and recompute
Q=U[:,[0]+list(range(28,36))]
P3=P-Q@(Q.T@P)
S3=np.linalg.svd(P3,compute_uv=False); print('deflated sv',np.round(S3[:32],2))
# weighted by neuron activity proxy: use W_fc.3 row norms*ln2 as proxy? just column norms
cn=np.linalg.norm(P,axis=0); print('W_proj.3 column norm pct',np.round(np.percentile(cn,[1,10,50,90,99]),2))
```