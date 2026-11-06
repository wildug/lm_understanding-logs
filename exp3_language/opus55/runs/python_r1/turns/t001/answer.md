
<invoke name="python">
<parameter name="code">
for k in sorted(W.keys()):
    a=W[k]
    if a.ndim==1:
        print(k,a.shape,'mean %.3f std %.3f min %.3f max %.3f'%(a.mean(),a.std(),a.min(),a.max()))
    else:
        s=np.linalg.svd(a,compute_uv=False)
        print(k,a.shape,'fro %.2f std %.4f'%(np.linalg.norm(a),a.std()),'sv top',np.round(s[:8],2),'median %.2f min %.3f'%(np.median(s),s.min()))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(nm,l,np.round(np.sort(a)[:5],3),np.round(np.sort(a)[-8:],3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# eigenvalue analysis of QK per head
def qk_eigs(l,j):
    s=slice(64*j,64*(j+1))
    w=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w; Wk=W[f'W_k.{l}'][s]*w
    M=Wk@Wq.T  # 64x64, eigenvalues same as Wq^T Wk
    ev=np.linalg.eigvals(M)
    return ev
for l in range(4):
    for j in range(6):
        ev=qk_eigs(l,j)
        o=np.argsort(-abs(ev))
        ev=ev[o]
        pos=ev.real.sum()/abs(ev).sum()
        top=ev[:6]
        s=slice(64*j,64*(j+1))
        w=W[f'ln1_w.{l}']
        Wq=W[f'W_q.{l}'][s]*w; Wk=W[f'W_k.{l}'][s]*w
        A=Wq.T@Wk
        sym=np.linalg.norm((A+A.T)/2); asym=np.linalg.norm((A-A.T)/2)
        print(f'L{l}H{j} pos={pos:.2f} sym/asym={sym/asym:.2f} |A|={np.linalg.norm(A):.2f} top:',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in top))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
def heads(l):
    w=W[f'ln1_w.{l}']
    res=[]
    for j in range(6):
        s=slice(64*j,64*(j+1))
        Wq=W[f'W_q.{l}'][s]*w; Wk=W[f'W_k.{l}'][s]*w; Wv=W[f'W_v.{l}'][s]*w
        Wo=W[f'W_o.{l}'][:,s]
        res.append(dict(QK=Wq.T@Wk, OV=Wo@Wv))
    return res
H=[heads(l) for l in range(4)]
fn=np.linalg.norm
def comp(A,B): return fn(A@B)/(fn(A)*fn(B))
rng=np.random.default_rng(0)
# baseline: random gaussian low rank
def randlr(r=64):
    return rng.normal(size=(384,r))@rng.normal(size=(r,384))
base=np.mean([comp(randlr(),randlr()) for _ in range(20)])
print('baseline',base)
for l2 in range(1,4):
    for j2 in range(6):
        QK=H[l2][j2]['QK']; OV2=H[l2][j2]['OV']
        line=f'L{l2}H{j2} '
        for l1 in range(l2):
            K=[comp(QK,H[l1][j1]['OV']) for j1 in range(6)]
            Q=[comp(QK.T,H[l1][j1]['OV']) for j1 in range(6)]
            V=[comp(OV2,H[l1][j1]['OV']) for j1 in range(6)]
            line+=f'| L{l1} K:'+' '.join(f'{x:.2f}' for x in K)+' Q:'+' '.join(f'{x:.2f}' for x in Q)+' V:'+' '.join(f'{x:.2f}' for x in V)
        print(line)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        a=W[f'{nm}.{l}']
        s=np.linalg.svd(a,compute_uv=False)
        print(f'{nm}.{l} std={a.std():.4f}',np.round(s[:12],2),'| s20 %.2f s40 %.2f s64 %.2f s100 %.2f med %.2f'%(s[20],s[40],s[64],s[100],np.median(s)))
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(nm,l,'mean %.3f std %.3f'%(a.mean(),a.std()),np.round(np.sort(a)[:4],2),np.round(np.sort(a)[-6:],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print("test", sorted(W.keys())[:5], W['W_q.0'].shape)
</parameter>
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=200)
fn=np.linalg.norm
print("== matrix spectra ==")
for l in range(4):
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        a=W[f'{nm}.{l}']
        s=np.linalg.svd(a,compute_uv=False)
        print(f'{nm}.{l} std={a.std():.4f} top',np.round(s[:8],2),'s16 %.2f s32 %.2f s64 %.2f med %.2f'%(s[16],s[32],s[64],np.median(s)))
print("== LN params ==")
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(nm,l,'mean %.3f std %.3f'%(a.mean(),a.std()),'low',np.round(np.sort(a)[:3],2),'high',np.round(np.sort(a)[-5:],2))
print("== QK eigen analysis per head ==")
def heads(l):
    w=W[f'ln1_w.{l}']; res=[]
    for j in range(6):
        s=slice(64*j,64*(j+1))
        Wq=W[f'W_q.{l}'][s]*w; Wk=W[f'W_k.{l}'][s]*w; Wv=W[f'W_v.{l}'][s]*w
        Wo=W[f'W_o.{l}'][:,s]
        res.append(dict(Wq=Wq,Wk=Wk,QK=Wq.T@Wk, OV=Wo@Wv))
    return res
H=[heads(l) for l in range(4)]
for l in range(4):
    for j in range(6):
        h=H[l][j]
        ev=np.linalg.eigvals(h['Wk']@h['Wq'].T); ev=ev[np.argsort(-abs(ev))]
        A=h['QK']; sym=fn((A+A.T)/2); asym=fn((A-A.T)/2)
        evo=np.linalg.eigvals(W[f'W_v.{l}'][64*j:64*j+64]*W[f'ln1_w.{l}'] @ W[f'W_o.{l}'][:,64*j:64*j+64])
        print(f'L{l}H{j} QKpos={ev.real.sum()/abs(ev).sum():.2f} sym/asym={sym/asym:.2f} |QK|={fn(A):.1f} |OV|={fn(h["OV"]):.2f} OVpos={evo.real.sum()/abs(evo).sum():.2f} topQK:',' '.join(f'{abs(e):.1f}@{np.degrees(np.angle(e)):.0f}' for e in ev[:6]))
print("== composition scores (K,Q,V) of later heads with earlier heads' OV ==")
def comp(A,B): return fn(A@B)/(fn(A)*fn(B))
rng=np.random.default_rng(0)
base=np.mean([comp(rng.normal(size=(384,64))@rng.normal(size=(64,384)),rng.normal(size=(384,64))@rng.normal(size=(64,384))) for _ in range(20)])
print('random baseline %.3f'%base)
for l2 in range(1,4):
    for j2 in range(6):
        QK=H[l2][j2]['QK']; OV2=H[l2][j2]['OV']
        out=[]
        for l1 in range(l2):
            K=[comp(QK,H[l1][j1]['OV']) for j1 in range(6)]
            Q=[comp(QK.T,H[l1][j1]['OV']) for j1 in range(6)]
            V=[comp(OV2,H[l1][j1]['OV']) for j1 in range(6)]
            out.append(f'L{l1} K:'+','.join(f'{x:.2f}' for x in K)+' Q:'+','.join(f'{x:.2f}' for x in Q)+' V:'+','.join(f'{x:.2f}' for x in V))
        print(f'L{l2}H{j2} '+' | '.join(out))
```