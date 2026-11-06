
<invoke name="python">
<parameter name="code">
import numpy as np
print(len(W), sorted(W.keys())[:10])
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(l,nm,round(a.mean(),3),round(a.std(),3),round(a.min(),3),round(a.max(),3))
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        a=W[f'{nm}.{l}']
        print(l,nm,a.shape,round(float(a.std()),4),round(float(np.linalg.norm(a)),2))
    for j in range(6):
        s=slice(64*j,64*j+64)
        q=W[f'W_q.{l}'][s];k=W[f'W_k.{l}'][s];v=W[f'W_v.{l}'][s];o=W[f'W_o.{l}'][:,s]
        print('  head',j,'q',round(float(np.linalg.norm(q)),2),'k',round(float(np.linalg.norm(k)),2),'v',round(float(np.linalg.norm(v)),2),'o',round(float(np.linalg.norm(o)),2))
</parameter>
</invoke>
:W_q.0 ... wait


<invoke name="python">
<parameter name="code">
import numpy as np
print(len(W), sorted(W.keys())[:12])
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(l,nm,round(float(a.mean()),3),round(float(a.std()),3),round(float(a.min()),3),round(float(a.max()),3))
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        a=W[f'{nm}.{l}']
        print(l,nm,a.shape,round(float(a.std()),4),round(float(np.linalg.norm(a)),2))
    for j in range(6):
        s=slice(64*j,64*j+64)
        q=W[f'W_q.{l}'][s];k=W[f'W_k.{l}'][s];v=W[f'W_v.{l}'][s];o=W[f'W_o.{l}'][:,s]
        print('  head',j,'q',round(float(np.linalg.norm(q)),2),'k',round(float(np.linalg.norm(k)),2),'v',round(float(np.linalg.norm(v)),2),'o',round(float(np.linalg.norm(o)),2))
</parameter>
</invoke>