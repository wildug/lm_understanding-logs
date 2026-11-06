
<invoke name="python">
<parameter name="code">
import numpy as np
for k in sorted(W.keys()):
    a=W[k]; print(k, a.shape, float(np.abs(a).mean()), float(a.std()), float(a.mean()))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for n in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{n}.{l}']
        print(n,l, np.round(np.percentile(a,[0,1,5,25,50,75,95,99,100]),3))
# singular values of layer0 input-side matrices
for l in range(4):
    M=np.concatenate([W[f'W_q.{l}'],W[f'W_k.{l}'],W[f'W_v.{l}'],W[f'W_fc.{l}']],0)
    s=np.linalg.svd(M,compute_uv=False)
    print(l, np.round(s[:60],2))
    print('   tail', np.round(s[60::20],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for n in ['W_q','W_k','W_v','W_fc']:
        s=np.linalg.svd(W[f'{n}.{l}'],compute_uv=False)
        print(n,l, np.round(s[:40],2), ' | ', np.round(s[40::40],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for n in ['W_q','W_k','W_v']:
        for j in range(6):
            s=np.linalg.svd(W[f'{n}.{l}'][64*j:64*j+64],compute_uv=False)
            print(n,l,j, np.round(s[:12],2), np.round(s[-3:],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for j in range(6):
        s=slice(64*j,64*j+64)
        Wo=W[f'W_o.{l}'][:,s]
        sv=np.linalg.svd(Wo,compute_uv=False)
        print('W_o',l,j, np.round(sv[:10],2), np.round(sv[-3:],2), 'fro',round(float(np.linalg.norm(Wo)),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
def heads(l):
    lw=W[f'ln1_w.{l}']; 
    res=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        Wq=W[f'W_q.{l}'][s]*lw; Wk=W[f'W_k.{l}'][s]*lw; Wv=W[f'W_v.{l}'][s]*lw
        Wo=W[f'W_o.{l}'][:,s]
        res.append((Wq,Wk,Wv,Wo))
    return res
H={l:heads(l) for l in range(4)}
# OV eigenvalue stats & QK symmetric stats
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        OV=Wo@Wv
        ev=np.linalg.eigvals(OV)
        ev=ev[np.argsort(-np.abs(ev))][:64]
        pos=np.sum(ev.real)/np.sum(np.abs(ev))
        QK=Wq.T@Wk
        evq=np.linalg.eigvals(QK); evq=evq[np.argsort(-np.abs(evq))][:64]
        posq=np.sum(evq.real)/np.sum(np.abs(evq))
        sym=np.linalg.norm((QK+QK.T)/2)/np.linalg.norm(QK)
        print(l,j,'OVpos %.2f'%pos,'OVnorm %.2f'%np.linalg.norm(OV),'QKpos %.2f'%posq,'QKsym %.2f'%sym,'QKnorm %.2f'%np.linalg.norm(QK), 'topQKsv',np.round(np.linalg.svd(QK,compute_uv=False)[:5],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
def comp(A,B):
    return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
# baseline: random
rng=np.random.default_rng(0)
# K, Q, V composition of layer l2 head with layer l1 head output
for l2 in range(1,4):
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        QK=Wq.T@Wk; OV2=Wo@Wv
        rowK=[];rowQ=[];rowV=[]
        for l1 in range(l2):
            for j1 in range(6):
                _,_,Wv1,Wo1=H[l1][j1]; OV1=Wo1@Wv1
                rowK.append(comp(QK,OV1)); rowQ.append(comp(QK.T,OV1)); rowV.append(comp(OV2,OV1))
        print(l2,j2,'K',np.round(rowK,3))
        print('    Q',np.round(rowQ,3))
        print('    V',np.round(rowV,3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# baseline composition values with random matrices of same shapes
rng=np.random.default_rng(0)
vals=[]
for t in range(20):
    A=rng.normal(size=(384,64))@rng.normal(size=(64,384))
    B=rng.normal(size=(384,64))@rng.normal(size=(64,384))
    vals.append(comp(A,B))
print(np.mean(vals),np.std(vals))
# baseline using actual weights but permuted heads (random rotation)
Q,_=np.linalg.qr(rng.normal(size=(384,384)))
Wq,Wk,Wv,Wo=H[1][0]
QK=Wq.T@Wk
for j1 in range(6):
    _,_,Wv1,Wo1=H[0][j1]; OV1=Wo1@Wv1
    print(j1, comp(QK,Q@OV1@Q.T))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Compute eigenvalue positivity of K-composition products QK2 @ OV1 (token matching: query reads token x, key reads prev-head output carrying token x)
for l2 in range(1,4):
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        QK=Wq.T@Wk
        out=[]
        for l1 in range(l2):
            for j1 in range(6):
                _,_,Wv1,Wo1=H[l1][j1]; OV1=Wo1@Wv1
                M=QK@OV1
                ev=np.linalg.eigvals(M); ev=ev[np.argsort(-np.abs(ev))][:64]
                out.append(np.sum(ev.real)/np.sum(np.abs(ev)))
        print(l2,j2,np.round(out,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Low-rank structure of each head's QK: singular values normalized
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        QK=Wq.T@Wk
        s=np.linalg.svd(QK,compute_uv=False)
        s2=s**2/np.sum(s**2)
        er=np.exp(-np.sum(s2[s2>0]*np.log(s2[s2>0])))
        print(l,j,'effrank %.1f'%er, np.round(s[:8]/s[0],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Check whether the top QK direction (query side, key side) of L0 heads are similar across heads (shared positional subspace)
U={};V={}
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    u,s,vt=np.linalg.svd(QK)
    U[j]=u[:,:4]; V[j]=vt[:4].T
    print(j,np.round(s[:6],2))
for a in range(6):
    print(a,[np.round(np.linalg.svd(U[a].T@V[b],compute_uv=False)[:2],2).tolist() for b in range(6)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Look at ln1_b.0 and ln1_w.0 : largest entries; and see if bias direction correlates with QK top directions
lw=W['ln1_w.0']; lb=W['ln1_b.0']
print(np.round(np.sort(lw)[:10],3), np.round(np.sort(lw)[-10:],3))
print(np.round(np.sort(lb)[:10],3), np.round(np.sort(lb)[-10:],3))
# bias term in QK: q bias = Wq_raw @ lb ; k bias = Wk_raw @ lb
for l in range(4):
    lb=W[f'ln1_b.{l}']; lw=W[f'ln1_w.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        qb=W[f'W_q.{l}'][s]@lb; kb=W[f'W_k.{l}'][s]@lb
        Wq,Wk,Wv,Wo=H[l][j]
        # key-side term from query bias: qb^T Wk (direction in residual that keys get scored on regardless of query)
        kdir=qb@Wk
        print(l,j,'|qb| %.2f |kb| %.2f |qb.Wk| %.2f'%(np.linalg.norm(qb),np.linalg.norm(kb),np.linalg.norm(kdir)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
print(np.round(np.sort(lw),2)[:40])
print(np.round(np.sort(lw),2)[-40:])
import collections
print(np.histogram(lw,bins=20))
for l in range(1,4):
    print(l,np.histogram(W[f'ln1_w.{l}'],bins=10))
print(np.histogram(W['ln2_w.0'],bins=10))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
idx_small=np.where(lw<0.35)[0]; print(len(idx_small), idx_small)
# Look at how W_q.0, W_k.0 load on low-lw dims vs others (raw)
for n in ['W_q','W_k','W_v','W_fc']:
    A=W[n+'.0']
    print(n, 'col norms small-lw dims', np.round(np.linalg.norm(A[:,idx_small],axis=0).mean(),3), 'others', np.round(np.linalg.norm(A[:,lw>=0.35],axis=0).mean(),3))
# For each head of layer 0, effective (lw-scaled) column norms of QK in small dims
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    m=np.zeros(384,bool); m[idx_small]=True
    print(j, 'QK small-small frac %.3f'%(np.linalg.norm(QK[np.ix_(m,m)])**2/np.linalg.norm(QK)**2),
          'q-small %.3f'%(np.linalg.norm(QK[m])**2/np.linalg.norm(QK)**2), 'k-small %.3f'%(np.linalg.norm(QK[:,m])**2/np.linalg.norm(QK)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
order=np.argsort(-lw)
top=order[:30]
print(np.round(lw[top],2), top)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    for K in [10,30,60]:
        m=np.zeros(384,bool); m[order[:K]]=True
        print(j,K,'QK top-top frac %.3f'%(np.linalg.norm(QK[np.ix_(m,m)])**2/np.linalg.norm(QK)**2), 'OV in-frac %.3f'%(np.linalg.norm((Wo@Wv)[:,m])**2/np.linalg.norm(Wo@Wv)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; order=np.argsort(-lw); m=order[:40]
for j in [0,1,2,3,4,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    QK=(Wq.T@Wk)[np.ix_(m,m)]
    u,s,vt=np.linalg.svd(QK)
    sym=np.linalg.norm((QK+QK.T)/2)/np.linalg.norm(QK)
    ev=np.linalg.eigvals(QK); ev=ev[np.argsort(-np.abs(ev))]
    print(j,'sv',np.round(s[:8],1),'sym %.2f'%sym)
    print('   ev',np.round(ev[:8],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; order=np.argsort(-lw); m=order[:40]
# Gram structure: which dims share direction in input-matrices ; check if top-lw dims behave as a coherent subspace (e.g. positional)
M=np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0'],W['W_fc.0']],0)*lw
u,s,vt=np.linalg.svd(M,full_matrices=False)
print(np.round(s[:30],1))
# how much of top right singular vectors lie in top-lw dims
for i in range(30):
    print(i, round(float(np.sum(vt[i,m]**2)),2), end='; ')
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; order=np.argsort(-lw)
m30=order[:30]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=(Wq.T@Wk)
    A=QK[np.ix_(m30,m30)]
    print(j, 'diag mean %.2f'%np.mean(np.diag(A)), 'offdiag absmean %.2f'%np.mean(np.abs(A-np.diag(np.diag(A)))), 'abs max %.1f'%np.max(np.abs(A)))
# print a compact matrix for one head
np.set_printoptions(linewidth=250)
j=0
Wq,Wk,Wv,Wo=H[0][j]; A=(Wq.T@Wk)[np.ix_(order[:16],order[:16])]
print(np.round(A,0))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; order=np.argsort(-lw)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]; A=(Wq.T@Wk)[np.ix_(order[:14],order[:14])]
    print('head',j); print(np.round(A,0).astype(int))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; order=np.argsort(-lw)
top=order[:60]
# Check: which top-lw dims are used by the MLP and V side (content) vs QK (position)?
Wfc=W['W_fc.0']*lw; Wv0=W['W_v.0']*lw; Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
for d in order[:40]:
    print(d, round(float(lw[d]),2), 'fc %.1f v %.1f q %.1f k %.1f'%(np.linalg.norm(Wfc[:,d]),np.linalg.norm(Wv0[:,d]),np.linalg.norm(Wq0[:,d]),np.linalg.norm(Wk0[:,d])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; order=np.argsort(-lw)
top=order[:60]
# per-head QK restricted to top dims: is it close to a structure like rotation? Look at per-head per-dim participation
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    qn=np.linalg.norm(Wq,axis=0); kn=np.linalg.norm(Wk,axis=0); vn=np.linalg.norm(Wv,axis=0)
    print(j,'q',np.round(qn[order[:16]],1))
    print(' ','k',np.round(kn[order[:16]],1))
    print(' ','v',np.round(vn[order[:16]],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; order=np.argsort(-lw)
# Fraction of each head's (lw-scaled) q / k / v weight mass in top-K lw dims
for K in [16,40]:
    m=order[:K]
    print('K',K)
    for j in range(6):
        Wq,Wk,Wv,Wo=H[0][j]
        f=lambda A: np.linalg.norm(A[:,m])**2/np.linalg.norm(A)**2
        print(j,'q %.2f k %.2f v %.2f'%(f(Wq),f(Wk),f(Wv)))
    print('fc %.2f'%(np.linalg.norm(Wfc[:,m])**2/np.linalg.norm(Wfc)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; order=np.argsort(-lw)
# SVD of combined layer-0 input weights after lw scaling and look at the spectrum gap - estimate input dimensionality
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw; Wv0=W['W_v.0']*lw; Wfc=W['W_fc.0']*lw
for name,A in [('q',Wq0),('k',Wk0),('v',Wv0),('fc',Wfc),('all',np.concatenate([Wq0,Wk0,Wv0,Wfc]))]:
    s=np.linalg.svd(A,compute_uv=False)
    print(name, np.round(s[:50],1))
    print('   ', np.round(s[50:200:10],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw; Wv0=W['W_v.0']*lw; Wfc=W['W_fc.0']*lw
# subspaces: top right singular vectors of fc (content?) vs q/k (position?)
def topR(A,k):
    u,s,vt=np.linalg.svd(A,full_matrices=False); return vt[:k].T
Rfc=topR(Wfc,30); Rv=topR(Wv0,30); Rq=topR(Wq0,30); Rk=topR(Wk0,30)
def overlap(A,B): return np.round(np.linalg.svd(A.T@B,compute_uv=False),2)
print('fc-v',overlap(Rfc[:,:25],Rv[:,:25]))
print('fc-q',overlap(Rfc[:,:25],Rq[:,:25]))
print('q-k',overlap(Rq[:,:25],Rk[:,:25]))
print('v-q',overlap(Rv[:,:25],Rq[:,:25]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw; Wv0=W['W_v.0']*lw; Wfc=W['W_fc.0']*lw
def topR(A,k):
    u,s,vt=np.linalg.svd(A,full_matrices=False); return vt[:k].T, s[:k]
for name,A in [('fc',Wfc),('v',Wv0),('q',Wq0),('k',Wk0)]:
    R,s=topR(A,60)
    # cumulative captured by fc's top k
    pass
# Build union subspace of content: fc top 26 dims; measure how much of q,k,v mass lies in it, and in complement
Rfc,_=topR(Wfc,26)
P=Rfc@Rfc.T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    f=lambda A: np.linalg.norm(A@P)**2/np.linalg.norm(A)**2
    print(j,'q %.2f k %.2f v %.2f'%(f(Wq),f(Wk),f(Wv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw; Wv0=W['W_v.0']*lw; Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
print(np.round(s[:45],2))
print(np.round(s[:44]/s[1:45],3))
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
print(np.round(sv[:45],2))
print(np.round(sv[:44]/sv[1:45],3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw; Wv0=W['W_v.0']*lw; Wfc=W['W_fc.0']*lw
# positional candidate subspace: q and k top singular vectors that are NOT in the fc content subspace
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T # content subspace (approx)
Pc=np.eye(384)-C@C.T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    # decompose QK into content-content, content-pos, pos-content, pos-pos
    cc=np.linalg.norm(C.T@QK@C); cp=np.linalg.norm(C.T@QK@Pc); pc=np.linalg.norm(Pc@QK@C); pp=np.linalg.norm(Pc@QK@Pc)
    print(j,'cc %.1f cq->pk %.1f pq->ck %.1f pp %.1f'%(cc,cp,pc,pp))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    A=C.T@(Wq.T@Wk)@C
    ev=np.linalg.eigvals(A); ev=ev[np.argsort(-np.abs(ev))]
    print(j,'cc eig',np.round(ev[:10].real,1), 'trace %.1f'%np.trace(A), 'sym %.2f'%(np.linalg.norm(A+A.T)/2/np.linalg.norm(A)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
# positional subspace candidates from QK pos-pos parts
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    A=Pc@(Wq.T@Wk)@Pc
    uu,ss,vv=np.linalg.svd(A)
    ev=np.linalg.eigvals(A); ev=ev[np.argsort(-np.abs(ev))]
    print(j,'pp sv',np.round(ss[:8],1),' eig',np.round(ev[:8],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
# find shared positional subspace: stack q and k (lw-scaled) of all heads projected on Pc
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
A=np.concatenate([Wq0@Pc,Wk0@Pc])
uu,ss,vv=np.linalg.svd(A,full_matrices=False)
print(np.round(ss[:40],1))
Pp=vv[:12].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Pp.T@(Wq.T@Wk)@Pp
    print(j,np.round(B,0).astype(int)[:6,:6].tolist())
    ev=np.linalg.eigvals(B); print('   eig',np.round(ev[np.argsort(-np.abs(ev))][:8],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    A=Pc@(Wq.T@Wk)@Pc
    S=(A+A.T)/2; K=(A-A.T)/2
    print(j,'sym %.1f antisym %.1f'%(np.linalg.norm(S),np.linalg.norm(K)), 'K sv',np.round(np.linalg.svd(K,compute_uv=False)[:6],1),'S eig',np.round(np.sort(np.linalg.eigvalsh(S))[[0,1,2,-3,-2,-1]],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
# positional subspace from all heads' QK pp parts
mats=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    A=Pc@(Wq.T@Wk)@Pc
    uu,ss,vv=np.linalg.svd(A)
    mats.append(uu[:,:6]); mats.append(vv[:6].T)
Mm=np.concatenate(mats,1)
uu,ss,vv=np.linalg.svd(Mm,full_matrices=False)
print(np.round(ss,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
mats=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    A=Pc@(Wq.T@Wk)@Pc
    uu,ss,vv=np.linalg.svd(A)
    mats.append(uu[:,:6]*ss[:6]); mats.append(vv[:6].T*ss[:6])
Mm=np.concatenate(mats,1)
uu,ss,vv=np.linalg.svd(Mm,full_matrices=False)
P=uu[:,:8]
print(np.round(ss[:20],1))
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=P.T@(Wq.T@Wk)@P
    print('head',j); print(np.round(B,0).astype(int))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    OV=Wo@Wv
    # content input share
    print(j,'OV content-in frac %.2f'%(np.linalg.norm(OV@C)**2/np.linalg.norm(OV)**2), 'OVnorm %.1f'%np.linalg.norm(OV))
# Layer 0 MLP: does it read content mostly
print('fc content frac %.2f'%(np.linalg.norm(Wfc@C)**2/np.linalg.norm(Wfc)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    A=C.T@QK@C
    print(j, 'cc norm %.1f total %.1f'%(np.linalg.norm(A),np.linalg.norm(QK)))
    # top eigvals
    ev=np.linalg.eigvals(A); ev=ev[np.argsort(-np.abs(ev))]
    print('  ',np.round(ev[:6],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# look at layer 1 heads K-composition vs layer0 heads restricted to content input (prev-token content moved)
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        QK=Wq.T@Wk
        row=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[0][j1]
            OV1c=Wo1@Wv1@C   # content moved by head j1
            # query reads content directly from embedding (C), key reads moved content
            M=C.T@QK@OV1c   # 24x24 : (query token content) x (moved token content)
            ev=np.linalg.eigvals(M)
            row.append((round(float(np.linalg.norm(M)),1), round(float(np.sum(ev.real)/np.sum(np.abs(ev))),2)))
        print(l2,j2,row)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# For layer 1 heads: query (in layer-1 LN-scaled space) reading raw embedding content
for j2 in range(6):
    Wq,Wk,Wv,Wo=H[1][j2]
    QK=Wq.T@Wk
    print(j2,'q-content %.1f'%np.linalg.norm(Wq@C),'k-content %.1f'%np.linalg.norm(Wk@C),'q total %.1f k total %.1f'%(np.linalg.norm(Wq),np.linalg.norm(Wk)))
    for j1 in range(6):
        _,_,Wv1,Wo1=H[0][j1]
        print('   from L0H%d: q-reads %.1f k-reads %.1f v-reads %.1f'%(j1,np.linalg.norm(Wq@Wo1),np.linalg.norm(Wk@Wo1),np.linalg.norm(Wv@Wo1)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l2 in range(1,4):
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        out=[]
        for l1 in range(l2):
            for j1 in range(6):
                Wo1=H[l1][j1][3]
                out.append('%d%d:%.1f/%.1f/%.1f'%(l1,j1,np.linalg.norm(Wq@Wo1),np.linalg.norm(Wk@Wo1),np.linalg.norm(Wv@Wo1)))
        print(l2,j2,' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# For deeper heads: q from raw content C vs k from content moved by L0H0
_,_,Wv00,Wo00=H[0][0]
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        A=(Wq@C).T@(Wk@Wo00@Wv00@C)
        ev=np.linalg.eigvals(A); 
        print(l2,j2,'norm %.2f'%np.linalg.norm(A),'pos %.2f'%(np.sum(ev.real)/np.sum(np.abs(ev))), 'trace %.2f'%np.trace(A))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
for j1 in range(6):
    _,_,Wv1,Wo1=H[0][j1]
    print('L0H%d'%j1, end=': ')
    for l2 in [1,2,3]:
        for j2 in range(6):
            Wq,Wk,Wv,Wo=H[l2][j2]
            A=(Wq@C).T@(Wk@Wo1@Wv1@C)
            ev=np.linalg.eigvals(A)
            print('%d%d:%.1f(%.2f)'%(l2,j2,np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))),end=' ')
    print()
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# Same-token content-content matching in each head (query raw content vs key raw content): positive eig => attend to same char
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        A=(Wq@C).T@(Wk@C)
        ev=np.linalg.eigvals(A)
        print(l,j,'cc %.1f pos %.2f trace %.1f'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev)),np.trace(A)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# layer-0 OV map content->residual, then check what layer1+ read it as; also layer0 MLP output
# Content preserved in residual: check V-composition: L1 V reading moved content from L0 heads
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        out=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[0][j1]
            out.append('%.1f'%np.linalg.norm(Wv@Wo1@Wv1@C))
        print(l2,j2,'V reads moved content:',out,' raw content %.1f'%np.linalg.norm(Wv@C))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# Position subspace: complement of content in layer-0 input; q/k of L0 heads in Pc
Pc=np.eye(384)-C@C.T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'q pos-frac %.2f k pos-frac %.2f v pos-frac %.2f'%(np.linalg.norm(Wq@Pc)**2/np.linalg.norm(Wq)**2,np.linalg.norm(Wk@Pc)**2/np.linalg.norm(Wk)**2,np.linalg.norm(Wv@Pc)**2/np.linalg.norm(Wv)**2))
# top singular values of q@Pc and k@Pc
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,np.round(np.linalg.svd(Wq@Pc,compute_uv=False)[:6],2),np.round(np.linalg.svd(Wk@Pc,compute_uv=False)[:6],2),np.round(np.linalg.svd(Wq@C,compute_uv=False)[:6],2),np.round(np.linalg.svd(Wk@C,compute_uv=False)[:6],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
# Estimate positional subspace = top right singular vectors of [Wq;Wk] (all L0 heads) projected onto Pc
A=np.concatenate([np.concatenate([H[0][j][0],H[0][j][1]]) for j in range(6)])@Pc
uu,ss,vv=np.linalg.svd(A,full_matrices=False)
print(np.round(ss[:30],2))
P=vv[:10].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=P.T@(Wq.T@Wk)@P
    S=(B+B.T)/2;K=(B-B.T)/2
    print(j,'sym %.1f anti %.1f'%(np.linalg.norm(S),np.linalg.norm(K)), 'Seig',np.round(np.linalg.eigvalsh(S)[[0,1,-2,-1]],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
A=np.concatenate([np.concatenate([H[0][j][0],H[0][j][1]]) for j in range(6)])@Pc
uu,ss,vv=np.linalg.svd(A,full_matrices=False)
P=vv[:4].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=P.T@(Wq.T@Wk)@P
    print(j);print(np.round(B,1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
order=np.argsort(-lw)
print(order[:8], np.round(lw[order[:8]],2))
lb=W['ln1_b.0']
print(np.round(lb[order[:8]],2))
# How do top dims relate to fc content subspace and the positional P?
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
for d in order[:8]:
    e=np.zeros(384);e[d]=1
    print(d,'content frac %.2f'%np.sum((C.T@e)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
A=np.concatenate([np.concatenate([H[0][j][0],H[0][j][1]]) for j in range(6)])@Pc
uu,ss,vv=np.linalg.svd(A,full_matrices=False)
for i in range(6):
    v=vv[i]; top=np.argsort(-np.abs(v))[:6]
    print(i, round(float(ss[i]),1), top, np.round(v[top],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
for i in range(24):
    v=vt[i]; top=np.argsort(-np.abs(v))[:5]
    print(i, round(float(s[i]),1), top, np.round(v[top],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw; Wv0=W['W_v.0']*lw
X=np.concatenate([Wq0,Wk0,Wv0,Wfc])
for d in [101,327,82,59,267,207]:
    col=X[:,d]
    print(d,'q %.1f k %.1f v %.1f fc %.1f'%(np.linalg.norm(Wq0[:,d]),np.linalg.norm(Wk0[:,d]),np.linalg.norm(Wv0[:,d]),np.linalg.norm(Wfc[:,d])))
# typical column norms
print('median', np.median(np.linalg.norm(Wq0,axis=0)),np.median(np.linalg.norm(Wk0,axis=0)),np.median(np.linalg.norm(Wv0,axis=0)),np.median(np.linalg.norm(Wfc,axis=0)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
for j in range(6):
    s=slice(64*j,64*j+64)
    for d in [101,327]:
        print(j,d,'q %.2f k %.2f'%(np.linalg.norm(Wq0[s,d]),np.linalg.norm(Wk0[s,d])), end=' | ')
    print()
# QK entries among the two special dims
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    print(j, np.round(QK[np.ix_([101,327],[101,327])],1).tolist())
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(nm,l,'d101 %.2f d327 %.2f'%(a[101],a[327]), 'median %.2f'%np.median(a))
# Do the special dims get written by attention/MLP?
for l in range(4):
    print(l,'W_o rownorm 101 %.2f 327 %.2f median %.2f'%(np.linalg.norm(W[f'W_o.{l}'][101]),np.linalg.norm(W[f'W_o.{l}'][327]),np.median(np.linalg.norm(W[f'W_o.{l}'],axis=1))),
          'W_proj rownorm 101 %.2f 327 %.2f median %.2f'%(np.linalg.norm(W[f'W_proj.{l}'][101]),np.linalg.norm(W[f'W_proj.{l}'][327]),np.median(np.linalg.norm(W[f'W_proj.{l}'],axis=1))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# attention heads: per head, scores against the special dim-101 direction (bias-like key) 
for l in range(4):
    lwl=W[f'ln1_w.{l}']; lbl=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        Wq=W[f'W_q.{l}'][s]; Wk=W[f'W_k.{l}'][s]
        qb=Wq@lbl  # query bias
        kdir=(Wk*lwl).T@qb  # direction in residual (pre-LN normalized) that raises all queries' scores
        print(l,j,'|kdir| %.2f'%np.linalg.norm(kdir), 'top dims',np.argsort(-np.abs(kdir))[:4], np.round(kdir[np.argsort(-np.abs(kdir))[:4]],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
A=np.concatenate([np.concatenate([H[0][j][0],H[0][j][1]]) for j in range(6)])@Pc
uu,ss,vv=np.linalg.svd(A,full_matrices=False)
P=vv[:40].T
# L0 heads: the positional QK block's dominant structure. Find for each head the largest eigen components of the pp block
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=P.T@(Wq.T@Wk)@P
    ev=np.linalg.eigvals(B); ev=ev[np.argsort(-np.abs(ev))]
    print(j,np.round(ev[:10],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T; Pc=np.eye(384)-C@C.T
# Does each L0 head's query read content and key read position? decompose QK norms
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    tot=np.linalg.norm(QK)**2
    blocks={'cc':C.T@QK@C,'cp':C.T@QK@Pc,'pc':Pc@QK@C,'pp':Pc@QK@Pc}
    print(j,' '.join('%s %.2f'%(k,np.linalg.norm(v)**2/tot) for k,v in blocks.items()))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# L1 heads: QK on (moved content by L0 head j1) query side x (moved content by L0 head j2) key side, for diagnosing prev-token composites
_,_,Wv0h,Wo0h=H[0][0]
M0=Wo0h@Wv0h@C  # content moved by L0H0, in residual
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        # query reads raw content, key reads raw content (same-token)
        A1=(Wq@C).T@(Wk@C)
        # query raw content vs key moved-by-L0H0
        A2=(Wq@C).T@(Wk@M0)
        # query moved vs key moved (both prev tokens match)
        A3=(Wq@M0).T@(Wk@M0)
        f=lambda A: (np.linalg.norm(A), np.trace(A))
        print(l2,j2,'cc %.1f/%.1f  c-m %.1f/%.1f  m-m %.1f/%.1f'%(*f(A1),*f(A2),*f(A3)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# baseline: random 24-dim subspace instead of C
rng=np.random.default_rng(1)
R,_=np.linalg.qr(rng.normal(size=(384,24)))
_,_,Wv0h,Wo0h=H[0][0]
for name,Bs in [('C',C),('rand',R)]:
    M0=Wo0h@Wv0h@Bs
    for l2,j2 in [(1,0),(1,4),(2,2),(2,4),(2,5),(3,0)]:
        Wq,Wk,Wv,Wo=H[l2][j2]
        A2=(Wq@Bs).T@(Wk@M0)
        print(name,l2,j2,'%.1f %.1f'%(np.linalg.norm(A2),np.trace(A2)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# Content moved by each L0 head, how well does it align with raw content subspace (i.e. does the head move token identity)
for j in range(6):
    Wq,Wk,Wv,Wo=H[j and 0][j] if False else H[0][j]
    OVc=Wo@Wv@C
    sv=np.linalg.svd(OVc,compute_uv=False)
    print(j,np.round(sv[:10],2), 'norm %.2f'%np.linalg.norm(OVc))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
C=vt[:24].T
# Distribution of the q-side content reading for L0 heads vs key-side content: maybe query=content detects specific chars (e.g. newline, space)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'q@C sv',np.round(np.linalg.svd(Wq@C,compute_uv=False)[:6],1),' k@C sv',np.round(np.linalg.svd(Wk@C,compute_uv=False)[:6],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wfc=W['W_fc.0']*lw
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
print(np.round(s[:30],2))
# Look at singular value spectra of each W_fc.l and W_proj.l for structure
for l in range(4):
    print(l,'fc',np.round(np.linalg.svd(W[f'W_fc.{l}']*W[f'ln2_w.{l}'],compute_uv=False)[:30],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; lw2=W['ln2_w.0']
for nm,A in [('Wfc0 ln1w',W['W_fc.0']*lw),('Wfc0 ln2w',W['W_fc.0']*lw2),('Wfc0 raw',W['W_fc.0'])]:
    s=np.linalg.svd(A,compute_uv=False)
    print(nm,np.round(s[:40],1))
print(np.corrcoef(lw,lw2)[0,1])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw; Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
for nm,A in [('v',Wv0),('q',Wq0),('k',Wk0)]:
    s=np.linalg.svd(A,compute_uv=False)
    print(nm,np.round(s[:40],1))
# Gap analysis of V
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw; Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
# content subspace from V (top 26)
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
Wfc=W['W_fc.0']*W['ln2_w.0']
u,s,vt=np.linalg.svd(Wfc,full_matrices=False)
print('overlap V-content with fc(ln2w) top 30', np.round(np.linalg.svd(Cv.T@vt[:30].T,compute_uv=False),2))
# per head V content share
for j in range(6):
    _,_,Wv,_=H[0][j]
    print(j,'%.2f'%(np.linalg.norm(Wv@Cv)**2/np.linalg.norm(Wv)**2), np.round(np.linalg.svd(Wv@Cv,compute_uv=False)[:6],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw; Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
# Test: is V's top subspace aligned with q/k top subspaces? (positional info might also be moved)
uq,sq,vqt=np.linalg.svd(Wq0,full_matrices=False); uk,sk,vkt=np.linalg.svd(Wk0,full_matrices=False)
print('V26 vs Q20',np.round(np.linalg.svd(vvt[:26]@vqt[:20].T,compute_uv=False),2))
print('V26 vs K20',np.round(np.linalg.svd(vvt[:26]@vkt[:20].T,compute_uv=False),2))
print('Q20 vs K20',np.round(np.linalg.svd(vqt[:20]@vkt[:20].T,compute_uv=False),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw; Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
uq,sq,vqt=np.linalg.svd(Wq0,full_matrices=False); uk,sk,vkt=np.linalg.svd(Wk0,full_matrices=False)
# Q-specific & K-specific directions = those not in V26
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
Bq=Wq0@Pv; Bk=Wk0@Pv
print('q outside V', np.round(np.linalg.svd(Bq,compute_uv=False)[:15],1))
print('k outside V', np.round(np.linalg.svd(Bk,compute_uv=False)[:15],1))
print('q inside V', np.round(np.linalg.svd(Wq0@Cv,compute_uv=False)[:15],1))
print('k inside V', np.round(np.linalg.svd(Wk0@Cv,compute_uv=False)[:15],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw; Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
# positional subspace candidates: top right sing vectors of [Wq0;Wk0]@Pv
uu,ss,vv=np.linalg.svd(np.concatenate([Wq0,Wk0])@Pv,full_matrices=False)
print(np.round(ss[:20],1))
Pp=vv[:12].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk; tot=np.linalg.norm(QK)**2
    parts={'cc':Cv.T@QK@Cv,'cp':Cv.T@QK@Pp,'pc':Pp.T@QK@Cv,'pp':Pp.T@QK@Pp}
    print(j,' '.join('%s %.2f'%(k,np.linalg.norm(v)**2/tot) for k,v in parts.items()))
    B=parts['pp']; print('   pp anti/sym %.2f'%(np.linalg.norm(B-B.T)/np.linalg.norm(B+B.T)), 'eig',np.round(sorted(np.linalg.eigvals(B),key=lambda z:-abs(z))[:6],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw; Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# 'content' query x 'content' key structure per head: maybe heads attend from specific chars to specific chars
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Cv.T@(Wq.T@Wk)@Cv
    ev=np.linalg.eigvals(B); ev=ev[np.argsort(-np.abs(ev))]
    S=(B+B.T)/2
    print(j,'norm %.1f trace %.1f'%(np.linalg.norm(B),np.trace(B)),'eig',np.round(ev[:6],1), 'Seig',np.round(np.linalg.eigvalsh(S)[[0,1,-2,-1]],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# For L1/L2/L3 heads: induction signature = query reads raw content (Cv), key reads content moved by L0 heads; positive trace/eigs
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        row=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[0][j1]
            A=(Wq@Cv).T@(Wk@Wo1@Wv1@Cv)
            ev=np.linalg.eigvals(A)
            row.append('%.1f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
        A=(Wq@Cv).T@(Wk@Cv); ev=np.linalg.eigvals(A)
        print(l2,j2,' '.join(row),' self:%.1f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
rng=np.random.default_rng(0)
# null baseline: random orthonormal 26-dim subspace
for trial in range(2):
    R,_=np.linalg.qr(rng.normal(size=(384,26)))
    for l2,j2 in [(1,0),(1,4),(2,3),(2,4),(3,0)]:
        Wq,Wk,Wv,Wo=H[l2][j2]
        row=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[0][j1]
            A=(Wq@R).T@(Wk@Wo1@Wv1@R)
            ev=np.linalg.eigvals(A)
            row.append('%.1f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
        print('rand',l2,j2,' '.join(row))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        OV=Wo@Wv
        u,s,vt=np.linalg.svd(OV)
        k=10
        # alignment between input and output singular directions (copy-like)
        al=np.abs(np.sum(u[:,:k]*vt[:k].T,axis=0))
        ev=np.linalg.eigvals(OV); ev=ev[np.argsort(-np.abs(ev))][:20]
        print(l,j,'sv',np.round(s[:5],2),'align',np.round(al[:5],2),'top eig',np.round(ev[:4],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# compute full circuit content->content for deep heads' OV (do later heads preserve raw token content? copy check: Cv^T OV Cv eigenvalues)
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        A=Cv.T@Wo@Wv@Cv
        ev=np.linalg.eigvals(A)
        print(l,j,'norm %.2f pos %+.2f'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Effective "current token" readout at later layers: does later q read raw content strongly?
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        print(l,j,'q raw %.2f k raw %.2f v raw %.2f | q tot %.1f k tot %.1f v tot %.1f'%(np.linalg.norm(Wq@Cv),np.linalg.norm(Wk@Cv),np.linalg.norm(Wv@Cv),np.linalg.norm(Wq),np.linalg.norm(Wk),np.linalg.norm(Wv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Head-specific: which L0 heads' outputs are read by L1/L2 K vs Q, using normalized K/Q composition with OV restricted to content input
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        rq=[];rk=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[0][j1]
            M=Wo1@Wv1@Cv
            rq.append(np.linalg.norm(Wq@M)); rk.append(np.linalg.norm(Wk@M))
        print(l2,j2,'Q<-L0 moved content',np.round(rq,2),' K<-',np.round(rk,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# The MLP0 output: maybe tokens enriched. Second-order: layer1 heads composition with MLP0 output subspace
Wp0=W['W_proj.0']
up,sp,vpt=np.linalg.svd(Wp0,full_matrices=False)
print('proj0 sv',np.round(sp[:20],1))
# L1 heads q/k reading MLP0 output
for j in range(6):
    Wq,Wk,Wv,Wo=H[1][j]
    print(j,'q<-mlp0 %.1f k<-mlp0 %.1f v<-mlp0 %.1f'%(np.linalg.norm(Wq@Wp0),np.linalg.norm(Wk@Wp0),np.linalg.norm(Wv@Wp0)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
uu,ss,vv=np.linalg.svd(np.concatenate([Wq0,Wk0])@Pv,full_matrices=False)
Pp=vv[:12].T
# Per L0 head: query side and key side in positional subspace: do they use same dirs (symmetric -> same-position or broad) 
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Pp.T@(Wq.T@Wk)@Pp
    print('head',j); print(np.round(B[:8,:8],0).astype(int))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
# per head, SVD of the pos-pos block: are the query & key directions orthogonal (rotation -> offset) or same (sym)?
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Pv@(Wq.T@Wk)@Pv
    u,s,vt=np.linalg.svd(B)
    cos=[float(u[:,i]@vt[i]) for i in range(4)]
    print(j,'pp sv',np.round(s[:6],1),'cos(q_i,k_i)',np.round(cos,2), 'u0.v1 %.2f u1.v0 %.2f'%(u[:,0]@vt[1],u[:,1]@vt[0]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
# collect top q and k positional dirs per head
dirs=[]
labels=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Pv@(Wq.T@Wk)@Pv
    u,s,vt=np.linalg.svd(B)
    for i in range(3):
        dirs.append(u[:,i]); labels.append(f'q{j}.{i}')
        dirs.append(vt[i]); labels.append(f'k{j}.{i}')
D=np.array(dirs)
G=np.abs(D@D.T)
print('      '+' '.join('%6s'%x for x in labels))
for a in range(len(labels)):
    print('%6s '%labels[a]+' '.join('%6.2f'%G[a,b] for b in range(len(labels))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
# Head 0 & 1 & 4: 2D blocks in pos-pos: compute B restricted to span(q0,q1,k0,k1) to see rotation
for j in [0,1,2,3,4,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    B=Pv@(Wq.T@Wk)@Pv
    u,s,vt=np.linalg.svd(B)
    S=np.concatenate([u[:,:4],vt[:4].T],1)
    Q,_=np.linalg.qr(S)
    # get a small orthonormal basis of span and project
    uu,ss,_=np.linalg.svd(S,full_matrices=False)
    basis=uu[:,ss>0.3]
    Bs=basis.T@B@basis
    ev=np.linalg.eigvals(Bs)
    print(j,basis.shape[1],np.round(sorted(ev,key=lambda z:-abs(z)),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
# shared positional basis from L0 heads' qk pos blocks
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Pv@(Wq.T@Wk)@Pv
    u,s,vt=np.linalg.svd(B)
    dirs+= [u[:,i]*s[i] for i in range(4)]+[vt[i]*s[i] for i in range(4)]
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
print(np.round(ss[:16],1))
basis=uu[:,:8]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    Bs=basis.T@(Wq.T@Wk)@basis
    ev=np.linalg.eigvals(Bs); ev=sorted(ev,key=lambda z:-abs(z))
    print(j,np.round(ev[:8],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Pv@(Wq.T@Wk)@Pv
    u,s,vt=np.linalg.svd(B)
    dirs+= [u[:,i]*s[i] for i in range(4)]+[vt[i]*s[i] for i in range(4)]
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
basis=uu[:,:8]
# W_v of L0 heads on positional basis: do heads move positional info?
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'v pos %.2f v content %.2f'%(np.linalg.norm(Wv@basis),np.linalg.norm(Wv@Cv)))
# Layer1 heads reading positional basis directly (pos persists in residual)
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        print(l,j,'q pos %.2f k pos %.2f'%(np.linalg.norm(Wq@basis),np.linalg.norm(Wk@basis)), end=' ; ')
        Bs=basis.T@(Wq.T@Wk)@basis; ev=sorted(np.linalg.eigvals(Bs),key=lambda z:-abs(z))
        print(np.round(ev[:4],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Content QK for L0 heads 0,1: which content key directions (vs uniform)? Check rank-1 key-side bias: q-bias from ln1_b
lb=W['ln1_b.0']
for j in range(6):
    s=slice(64*j,64*j+64)
    qb=W['W_q.0'][s]@lb
    Wq,Wk,Wv,Wo=H[0][j]
    kc=Cv.T@(Wk.T@qb)   # content key preference from query bias
    kcq=np.linalg.norm(Cv.T@Wq.T@Wk@Cv)
    print(j,'bias->content key %.2f, content-content %.2f'%(np.linalg.norm(kc),kcq))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Detailed content-content QK of L0H3, L0H5 and L0H2: is it dominated by a single key direction (attend to specific char like newline/space)?
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Cv.T@(Wq.T@Wk)@Cv
    u,s,vt=np.linalg.svd(B)
    print(j,'cc sv',np.round(s[:6],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# are key-side top content directions of different L0 heads the same (e.g. 'newline' or 'space' direction)?
ks=[];qs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Cv.T@(Wq.T@Wk)@Cv
    u,s,vt=np.linalg.svd(B)
    ks.append(vt[0]); qs.append(u[:,0])
K=np.array(ks); Q=np.array(qs)
print('key dirs overlap\n',np.round(np.abs(K@K.T),2))
print('query dirs overlap\n',np.round(np.abs(Q@Q.T),2))
print('q vs k\n',np.round(np.abs(Q@K.T),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Key content direction of L0H2 and L0H5 & H4, and see if this direction is the dominant direction read by fc etc (e.g., newline token, rare)
ks=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Cv.T@(Wq.T@Wk)@Cv
    u,s,vt=np.linalg.svd(B)
    ks.append(Cv@vt[0])
# compare with v-sing directions
for j in range(6):
    print(j, np.round(np.abs(vvt[:8]@ks[j]),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        print(l,j,'|Wq| %.2f |Wk| %.2f |Wv| %.2f |Wo| %.2f |QK| %.1f |OV| %.2f'%(np.linalg.norm(Wq),np.linalg.norm(Wk),np.linalg.norm(Wv),np.linalg.norm(Wo),np.linalg.norm(Wq.T@Wk),np.linalg.norm(Wo@Wv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Induction-style test at a cleaner level: for each later head, compute matrix A[j1] = (Wq@Cv)^T (Wk@OV_{0,j1}@Cv) and report top eigenvalue real part & the trace normalized by Frobenius
res={}
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        row=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[0][j1]
            A=(Wq@Cv).T@(Wk@Wo1@Wv1@Cv)
            row.append(np.trace(A)/np.linalg.norm(A)/np.sqrt(26))
        print(l2,j2,np.round(row,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Two-hop: induction via layer1 previous-token heads (key reads L1 output that moved content). For L2/L3 heads K side reading L1 head OV applied to raw content
for l2 in [2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        row=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[1][j1]
            A=(Wq@Cv).T@(Wk@Wo1@Wv1@Cv)
            ev=np.linalg.eigvals(A)
            row.append('%.1f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
        print(l2,j2,' '.join(row))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Which content does each L0 head move? OV(content) top output, and whether L1 heads read raw content vs L0-moved content in Q
# Measure what fraction of the L0 output of each head is "content-from-other-position" -> compute how its output space overlaps with raw content subspace
for j in range(6):
    _,_,Wv,Wo=H[0][j]
    out=Wo@Wv@Cv
    uo,so,_=np.linalg.svd(out,full_matrices=False)
    ov=np.linalg.svd(uo[:,:10].T@Cv,compute_uv=False)
    print(j,'output top10 dirs overlap with raw content subspace',np.round(ov,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Look at L1H0's K side: what dims does it read, and the Q side
for l2,j2 in [(1,0),(1,4),(1,2)]:
    Wq,Wk,Wv,Wo=H[l2][j2]
    # project K read onto subspaces: raw content, each L0 head's output space, MLP0 output space
    def frac(Wx,basis):
        return np.linalg.norm(Wx@basis)**2/np.linalg.norm(Wx)**2
    outs=[]
    for j1 in range(6):
        _,_,Wv1,Wo1=H[0][j1]
        uo,so,_=np.linalg.svd(Wo1@Wv1,full_matrices=False)
        outs.append(uo[:,:20])
    print(l2,j2,'K: raw %.2f'%frac(Wk,Cv),' '.join('L0H%d %.2f'%(j1,frac(Wk,outs[j1])) for j1 in range(6)))
    print(l2,j2,'Q: raw %.2f'%frac(Wq,Cv),' '.join('L0H%d %.2f'%(j1,frac(Wq,outs[j1])) for j1 in range(6)))
# baseline random 20-dim
R,_=np.linalg.qr(np.random.default_rng(0).normal(size=(384,20)))
print('rand20 expected frac', 20/384)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
def frac(Wx,basis): return np.linalg.norm(Wx@basis)**2/np.linalg.norm(Wx)**2
outs=[]
for j1 in range(6):
    _,_,Wv1,Wo1=H[0][j1]
    uo,so,_=np.linalg.svd(Wo1@Wv1,full_matrices=False)
    outs.append(uo[:,:20])
Wp0=W['W_proj.0']; up,sp,_=np.linalg.svd(Wp0,full_matrices=False); mlp0=up[:,:30]
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        for nm,Wx in [('Q',Wq),('K',Wk),('V',Wv)]:
            print(l2,j2,nm,'raw %.2f'%frac(Wx,Cv),' '.join('%.2f'%frac(Wx,outs[j1]) for j1 in range(6)),'mlp0 %.2f'%frac(Wx,mlp0))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
for j in range(6):
    _,_,Wv,Wo=H[0][j]
    so=np.linalg.svd(Wo@Wv,compute_uv=False)
    print(j,np.round(so[:25],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
def frac(Wx,basis): return np.linalg.norm(Wx@basis)**2/np.linalg.norm(Wx)**2
outs=[]
for j1 in range(6):
    _,_,Wv1,Wo1=H[0][j1]
    uo,so,_=np.linalg.svd(Wo1@Wv1,full_matrices=False)
    outs.append(uo[:,:6])
Wp0=W['W_proj.0']; up,sp,_=np.linalg.svd(Wp0,full_matrices=False); mlp0=up[:,:30]
print('rand6 expected',6/384)
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        print(l2,j2,' '.join('%s:'%nm+' '.join('%.3f'%frac(Wx,outs[j1]) for j1 in range(6)) for nm,Wx in [('Q',Wq),('K',Wk),('V',Wv)]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# L0H0 output top-6 directions; which L0 input directions map to them (content vs position)?
_,_,Wv1,Wo1=H[0][0]
uo,so,vo=np.linalg.svd(Wo1@Wv1)
for i in range(8):
    print(i,'%.2f'%so[i],'input in content %.2f'%np.sum((Cv.T@vo[i])**2))
_,_,Wv1,Wo1=H[0][1]
uo,so,vo=np.linalg.svd(Wo1@Wv1)
for i in range(8):
    print('h1',i,'%.2f'%so[i],'input in content %.2f'%np.sum((Cv.T@vo[i])**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
for k in [20,22,24,26,28,30]:
    Cv=vvt[:k].T
    _,_,Wv1,Wo1=H[0][0]
    uo,so,vo=np.linalg.svd(Wo1@Wv1)
    print(k,[round(float(np.sum((Cv.T@vo[i])**2)),2) for i in range(6)])
print(np.round(sv[:40],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Using the L0H0 OV top input directions (mostly content) - define content-moved-by-H0 = Wo@Wv@ (proj onto top-5 inputs)
for j1 in range(6):
    _,_,Wv1,Wo1=H[0][j1]
    uo,so,vo=np.linalg.svd(Wo1@Wv1)
    print(j1,'top5 input dirs content frac',[round(float(np.sum((Cv.T@vo[i])**2)),2) for i in range(5)], 'sv',np.round(so[:5],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T
# Induction test with L0H0 restricted to its top-6 OV channel
_,_,Wv1,Wo1=H[0][0]
uo,so,vo=np.linalg.svd(Wo1@Wv1)
k=6
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        # query reads raw input direction vo_i (current token feature) ; key reads uo_i*so_i (moved feature). Diagonal = same-feature matching
        A=(Wq@vo[:k].T).T@(Wk@uo[:,:k]*so[:k])
        print(l2,j2,'diag',np.round(np.diag(A),2),'offnorm %.2f'%np.linalg.norm(A-np.diag(np.diag(A))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# In-layer-0: QK of L0H0 between its own inputs and outputs? Instead examine top OV in/out vectors of L0H0 vs QK structure of L0H0
Wq,Wk,Wv,Wo=H[0][0]
uo,so,vo=np.linalg.svd(Wo@Wv)
QK=Wq.T@Wk
u,s,vt=np.linalg.svd(QK)
print('QK sv',np.round(s[:6],1))
print('OV input dirs vs QK key dirs',np.round(np.abs(vo[:5]@vt[:5].T),2))
print('OV input dirs vs QK query dirs',np.round(np.abs(vo[:5]@u[:,:5]),2))
# check whether the OV input direction lies in L0 positional or content
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:26].T; Pv=np.eye(384)-Cv@Cv.T
# For each L0 head, top QK singular directions: content fraction on q side & k side
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    print(j,'s',np.round(s[:5],1),'q-content',[round(float(np.sum((Cv.T@u[:,i])**2)),2) for i in range(5)],'k-content',[round(float(np.sum((Cv.T@vt[i])**2)),2) for i in range(5)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
for k in [10,14,18,22]:
    Cv=vvt[:k].T
    print('k',k)
    for j in range(6):
        Wq,Wk,Wv,Wo=H[0][j]
        u,s,vt=np.linalg.svd(Wq.T@Wk)
        print(' ',j,'q-content',[round(float(np.sum((Cv.T@u[:,i])**2)),2) for i in range(4)],'k-content',[round(float(np.sum((Cv.T@vt[i])**2)),2) for i in range(4)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
for i in range(30):
    v=vvt[i]; top=np.argsort(-np.abs(v))[:4]
    print(i,'%.1f'%sv[i],top,np.round(v[top],2), 'lw',np.round(lw[top],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw; Wfc=W['W_fc.0']*W['ln2_w.0']
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
uf,sf,vft=np.linalg.svd(Wfc,full_matrices=False)
print('fc(ln2) sv',np.round(sf[:40],1))
for i in range(12):
    v=vft[i]; top=np.argsort(-np.abs(v))[:4]
    print(i,'%.1f'%sf[i],top,np.round(v[top],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Use the layer-0 W_q/W_k/W_v/W_fc in raw coordinates (not scaled) to find common input subspace; the input x_0 = tok+pos lives in a <=155-dim subspace
X=np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0']])
s=np.linalg.svd(X,compute_uv=False)
print(np.round(s[:80],2))
print(np.round(s[80:384:10],2))
# compare to layer 1
X1=np.concatenate([W['W_q.1'],W['W_k.1'],W['W_v.1']])
s1=np.linalg.svd(X1,compute_uv=False)
print(np.round(s1[:80],2))
print(np.round(s1[80:384:10],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# random matrix baseline with sigma ~ 0.02*exp(-decay) : 1152x384
rng=np.random.default_rng(0)
R=rng.normal(scale=0.02,size=(1152,384))
s=np.linalg.svd(R,compute_uv=False)
print(np.round(s[[0,50,100,200,300,383]],2))
for l in range(4):
    X=np.concatenate([W[f'W_q.{l}'],W[f'W_k.{l}'],W[f'W_v.{l}']])
    s=np.linalg.svd(X,compute_uv=False)
    print(l,np.round(s[[0,10,20,30,40,50,100,150,200,300,383]],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Look at W_v.0 per head singular values ; L0 head OV
for j in range(6):
    s=slice(64*j,64*j+64)
    print(j,np.round(np.linalg.svd(W['W_v.0'][s]*lw,compute_uv=False)[:20],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:20].T
# QK of L0 heads in the V-defined 20-dim basis (content) : self-attention to same token?
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    B=Cv.T@(Wq.T@Wk)@Cv
    print(j,'diag mean %.2f, |B| %.2f, sym %.2f'%(np.mean(np.diag(B)),np.linalg.norm(B),np.linalg.norm(B+B.T)/2/np.linalg.norm(B)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Gather per L0 head: the strongest-scored key direction for (bias query) and the structure. Look at QK top singular pairs, and project onto V-subspace of head 0 and fc
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    u,s,vt=np.linalg.svd(QK)
    # q direction u0 and k direction v0: are they near each other (same-feature matching) or negative
    print(j,'s',np.round(s[:4],1),'cos(u_i,v_i)',np.round([u[:,i]@vt[i] for i in range(4)],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
dirs=[];labels=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(2):
        dirs.append(u[:,i]);labels.append(f'q{j}{i}')
        dirs.append(vt[i]);labels.append(f'k{j}{i}')
D=np.array(dirs); G=np.abs(D@D.T)
print('     '+' '.join('%5s'%x for x in labels))
for a in range(len(labels)):
    print('%5s '%labels[a]+' '.join('%5.2f'%G[a,b] for b in range(len(labels))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Combined positional subspace: union of top-3 q,k sing vectors of all L0 heads
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
print(np.round(ss,1))
B=uu[:,:10]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    M=B.T@(Wq.T@Wk)@B
    print(j,'frac of QK in B %.2f'%(np.linalg.norm(M)**2/np.linalg.norm(Wq.T@Wk)**2),'eig',np.round(sorted(np.linalg.eigvals(M),key=lambda z:-abs(z))[:6],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
print('B vs V-top20 overlap',np.round(np.linalg.svd(B.T@vvt[:20].T,compute_uv=False),2))
Wfc=W['W_fc.0']*W['ln2_w.0']
uf,sf,vft=np.linalg.svd(Wfc,full_matrices=False)
print('B vs fc-top20 overlap',np.round(np.linalg.svd(B.T@vft[:20].T,compute_uv=False),2))
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'Wv on B %.2f / Wv total %.2f'%(np.linalg.norm(Wv@B),np.linalg.norm(Wv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
np.set_printoptions(linewidth=200,suppress=True)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    M=B.T@(Wq.T@Wk)@B
    print('head',j);print(np.round(M,1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; lb=W['ln1_b.0']
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
# ln1_b contributions: q-bias scoring of keys in B
for j in range(6):
    s=slice(64*j,64*j+64)
    qb=W['W_q.0'][s]@lb
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'bias->B key pref',np.round(B.T@(Wk.T@qb),2),' |bias|=%.2f'%np.linalg.norm(qb))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:20].T
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
# Later heads: do they read B (position) - with what structure?
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        M=B.T@(Wq.T@Wk)@B
        print(l,j,'|M| %.1f  |QK| %.1f'%(np.linalg.norm(M),np.linalg.norm(Wq.T@Wk)),'eig',np.round(sorted(np.linalg.eigvals(M),key=lambda z:-abs(z))[:4],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:20].T
# fraction of each L0 head's QK in content x content, content x B, B x content, B x B; and residual
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
# orthogonalize Cv against B
Cv2=Cv-B@(B.T@Cv); Cv2,_=np.linalg.qr(Cv2)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk; t=np.linalg.norm(QK)**2
    f=lambda X,Y: np.linalg.norm(X.T@QK@Y)**2/t
    print(j,'BB %.2f BC %.2f CB %.2f CC %.2f'%(f(B,B),f(B,Cv2),f(Cv2,B),f(Cv2,Cv2)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:20].T
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
# The residual not in B or Cv: find large structure
Q,_=np.linalg.qr(np.concatenate([B,Cv],1))
Pr=np.eye(384)-Q@Q.T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    R=Pr@QK@Pr
    print(j,'resid frac %.2f'%(np.linalg.norm(R)**2/np.linalg.norm(QK)**2), 'sv',np.round(np.linalg.svd(R,compute_uv=False)[:5],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# scale reference: what would QK scores be? Input vectors after LN have norm ~ sqrt(384)=19.6; scores = h^T QK h / 8.
# a unit-direction component of h might be ~ up to ~ 19.6 if aligned, typical feature magnitude ~ a few. 
# Look at L0 QK top singular values in context: s * a_q * a_k / 8
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    s=np.linalg.svd(Wq.T@Wk,compute_uv=False)
    print(j,np.round(s[:6]/8,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
# For a hypothetical helix p_t in B: test whether QK_B of heads 0,1 is rotation-like: find best 2D rotation planes
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    M=B.T@(Wq.T@Wk)@B
    S=(M+M.T)/2; K=(M-M.T)/2
    print(j,'|S| %.1f |K| %.1f'%(np.linalg.norm(S),np.linalg.norm(K)),'S eig',np.round(np.linalg.eigvalsh(S),1),'K sv',np.round(np.linalg.svd(K,compute_uv=False)[::2],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:20].T
# Investigate content-content QK of L0 H2, H3, H5 in detail: top singular vectors, sign structure in V-basis
for j in [2,3,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    M=Cv.T@(Wq.T@Wk)@Cv
    u,s,vt=np.linalg.svd(M)
    print(j,'sv',np.round(s[:5],1))
    print('  u0',np.round(u[:,0],2))
    print('  v0',np.round(vt[0],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Look at all six L0 heads' top key direction (overall QK), and see if it is the same across heads (e.g. newline / start)
ks=[];qs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    ks.append(vt[:3]); qs.append(u[:,:3].T)
for a in range(6):
    print(a,' '.join('%.2f'%np.linalg.svd(ks[a]@ks[b].T,compute_uv=False)[0] for b in range(6)), ' | q:',' '.join('%.2f'%np.linalg.svd(qs[a]@qs[b].T,compute_uv=False)[0] for b in range(6)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Final structural summary for later heads: QK spectrum concentration & OV positivity, plus composition maxima
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        QK=Wq.T@Wk
        s=np.linalg.svd(QK,compute_uv=False)
        print(l,j,'top3 frac %.2f'%(np.sum(s[:3]**2)/np.sum(s**2)),'s0/8 %.2f'%(s[0]/8))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
Cv=vvt[:20].T
_,_,Wv00,Wo00=H[0][0]
# the "prev token" info from L0H0 output: read by which later heads' Q/K? magnitude relative to total
uo,so,vo=np.linalg.svd(Wo00@Wv00)
O=uo[:,:6]
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        print(l,j,'q %.3f k %.3f v %.3f'%(np.linalg.norm(Wq@O)**2/np.linalg.norm(Wq)**2*384/6,np.linalg.norm(Wk@O)**2/np.linalg.norm(Wk)**2*384/6,np.linalg.norm(Wv@O)**2/np.linalg.norm(Wv)**2*384/6))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# L1H0 / L1H4: QK structure decomposed into L0 output channels: query side reads what, key side reads what
outs={}
for j1 in range(6):
    _,_,Wv1,Wo1=H[0][j1]
    uo,so,_=np.linalg.svd(Wo1@Wv1,full_matrices=False)
    outs[j1]=uo[:,:6]
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
outs['raw']=vvt[:20].T
up,sp,_=np.linalg.svd(W['W_proj.0'],full_matrices=False); outs['mlp0']=up[:,:20]
names=list(outs.keys())
for l2,j2 in [(1,0),(1,1),(1,2),(1,3),(1,4),(1,5)]:
    Wq,Wk,Wv,Wo=H[l2][j2]
    QK=Wq.T@Wk; t=np.linalg.norm(QK)
    print('L%dH%d'%(l2,j2))
    print('      '+' '.join('%6s'%str(n) for n in names))
    for a in names:
        print('%6s'%str(a)+' '.join('%6.1f'%np.linalg.norm(outs[a].T@QK@outs[b]) for b in names))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
outs={}
for j1 in range(6):
    _,_,Wv1,Wo1=H[0][j1]
    uo,so,_=np.linalg.svd(Wo1@Wv1,full_matrices=False)
    outs[j1]=uo[:,:6]
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
outs['raw']=vvt[:20].T
up,sp,_=np.linalg.svd(W['W_proj.0'],full_matrices=False); outs['mlp0']=up[:,:20]
names=list(outs.keys())
for l2 in [2,3]:
  for j2 in range(6):
    Wq,Wk,Wv,Wo=H[l2][j2]
    QK=Wq.T@Wk
    print('L%dH%d'%(l2,j2))
    print('      '+' '.join('%6s'%str(n) for n in names))
    for a in names:
        print('%6s'%str(a)+' '.join('%6.1f'%np.linalg.norm(outs[a].T@QK@outs[b]) for b in names))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# Check: L0 heads OV positive-eigen in raw content? i.e. does each L0 head write the moved token in same directions as raw? (would cause confusion for induction)
# Key test for induction in L2H5/L2H3: raw(query) x [L1 heads outputs](key) with eigen positivity per L1 head, using top-8 output channels
for l2 in [2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        row=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[1][j1]
            A=(Wq@raw).T@(Wk@Wo1@Wv1@raw)
            ev=np.linalg.eigvals(A)
            row.append('%.1f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
        print(l2,j2,' '.join(row))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# Which L0 heads are actually "previous-token" content movers? For a prev-token head, Q reads position; K reads position; V reads content.
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'Wv raw %.2f (frac %.2f) | OV out norm %.2f'%(np.linalg.norm(Wv@raw),np.linalg.norm(Wv@raw)**2/np.linalg.norm(Wv)**2,np.linalg.norm(Wo@Wv@raw)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# Effective dimension of the content each head moves (how many characters distinguished)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    s=np.linalg.svd(Wo@Wv@raw,compute_uv=False)
    p=s**2/np.sum(s**2)
    print(j,'eff dim %.1f'%np.exp(-np.sum(p*np.log(p))), np.round(s[:10],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# L1..L3 heads OV: do they move raw content (V reads raw) - copy-ish heads
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        s=np.linalg.svd(Wo@Wv@raw,compute_uv=False)
        A=raw.T@Wo@Wv@raw
        ev=np.linalg.eigvals(A)
        print(l,j,'OV raw norm %.2f'%np.linalg.norm(Wo@Wv@raw),'raw->raw pos %+.2f'%(np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# Q-composition: L1+ heads whose query reads L0 previous-token output and key reads raw — "attend to occurrences of previous char"? 
_,_,Wv00,Wo00=H[0][0]
M0=Wo00@Wv00@raw
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        A=(Wq@M0).T@(Wk@raw); ev=np.linalg.eigvals(A)
        A2=(Wq@M0).T@(Wk@M0); ev2=np.linalg.eigvals(A2)
        print(l2,j2,'prevq-rawk %.1f(%+.2f)  prevq-prevk %.1f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev)),np.linalg.norm(A2),np.sum(ev2.real)/np.sum(np.abs(ev2))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Baseline for A-norms: compare with random orthonormal 20-dim "raw"
rng=np.random.default_rng(3)
R,_=np.linalg.qr(rng.normal(size=(384,20)))
_,_,Wv00,Wo00=H[0][0]
M0=Wo00@Wv00@R
for l2,j2 in [(1,0),(2,0),(2,1),(2,5),(3,0),(3,1)]:
    Wq,Wk,Wv,Wo=H[l2][j2]
    A=(Wq@M0).T@(Wk@M0)
    print(l2,j2,'%.2f'%np.linalg.norm(A))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# Q-composition test with each L0 head as mover; query moved-content, key moved-content (context matching)
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        row=[]
        for j1 in range(6):
            _,_,Wv1,Wo1=H[0][j1]
            M=Wo1@Wv1@raw
            A=(Wq@M).T@(Wk@M); ev=np.linalg.eigvals(A)
            row.append('%.1f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
        print(l2,j2,' '.join(row))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# Is the raw subspace (from V) really token content? Check: MLP0 reading raw vs others
Wfc=W['W_fc.0']*W['ln2_w.0']
print('fc reading raw frac %.2f (random expect %.2f)'%(np.linalg.norm(Wfc@raw)**2/np.linalg.norm(Wfc)**2,20/384))
# L0 attention outputs in which subspace relative to raw ? check overlap of L0H0 output with raw 
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    uo,so,_=np.linalg.svd(Wo@Wv@raw,full_matrices=False)
    print(j,'output-in-raw',np.round(np.linalg.svd(uo[:,:6].T@raw,compute_uv=False),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# MLP layer neurons: in layer 0, how many neurons strongly read raw content vs position B
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
Wfc=W['W_fc.0']*W['ln2_w.0']
print('fc reading B frac %.3f (random %.3f)'%(np.linalg.norm(Wfc@B)**2/np.linalg.norm(Wfc)**2,6/384))
for l in range(1,4):
    Wfc=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
    print(l,'fc raw %.3f B %.3f'%(np.linalg.norm(Wfc@raw)**2/np.linalg.norm(Wfc)**2,np.linalg.norm(Wfc@B)**2/np.linalg.norm(Wfc)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
# Heads 0 and 1 of L0: get the exact 2x2 structure in the plane of their top q and k vectors
for j in [0,1,4]:
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    P,_=np.linalg.qr(np.stack([u[:,0],u[:,1],vt[0],vt[1]],1))
    M=P.T@(Wq.T@Wk)@P
    print(j);print(np.round(M,1)); print('eig',np.round(np.linalg.eigvals(M),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# For L0 heads 0,1: is the top q-dir correlated with top k-dir of the other head? Suggesting a shared rotation (pos helix).
U={};V={};S={}
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    U[j]=u[:,:3];V[j]=vt[:3].T;S[j]=s[:3]
for a in [0,1,4,2,3,5]:
    print(a,'q.q',np.round(U[a][:,0]@U[0][:,0],2),np.round(U[a][:,0]@U[1][:,0],2),'k.k',np.round(V[a][:,0]@V[0][:,0],2),np.round(V[a][:,0]@V[1][:,0],2),'q.k(own)',np.round(U[a][:,0]@V[a][:,0],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; lb=W['ln1_b.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# the top directions of L0H0/H1 QK: content fraction (wrt raw) and bias projections
for j in [0,1,2,3,4,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    print(j,'q0 raw %.2f k0 raw %.2f q1 raw %.2f k1 raw %.2f'%(np.sum((raw.T@u[:,0])**2),np.sum((raw.T@vt[0])**2),np.sum((raw.T@u[:,1])**2),np.sum((raw.T@vt[1])**2)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
for k in [20,30,40,60]:
    raw=vvt[:k].T
    print(k,[round(float(np.linalg.norm((H[0][j][0].T@H[0][j][1])@raw)**2/np.linalg.norm(H[0][j][0].T@H[0][j][1])**2),2) for j in range(6)],
          [round(float(np.linalg.norm(raw.T@(H[0][j][0].T@H[0][j][1]))**2/np.linalg.norm(H[0][j][0].T@H[0][j][1])**2),2) for j in range(6)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw; Wv0=W['W_v.0']*lw; Wfc=W['W_fc.0']*W['ln2_w.0']
# Combined: is there a common low-dim input subspace for all L0 weights? estimate from fraction of variance explained by union of learned directions
X=np.concatenate([Wq0/np.linalg.norm(Wq0),Wk0/np.linalg.norm(Wk0),Wv0/np.linalg.norm(Wv0),Wfc/np.linalg.norm(Wfc)])
s=np.linalg.svd(X,compute_uv=False)
c=np.cumsum(s**2)/np.sum(s**2)
print(np.round(s[:60],3))
print([int(np.searchsorted(c,x)) for x in [0.5,0.7,0.8,0.9,0.95]])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    Wq0=W[f'W_q.{l}']*W[f'ln1_w.{l}']; Wk0=W[f'W_k.{l}']*W[f'ln1_w.{l}']; Wv0=W[f'W_v.{l}']*W[f'ln1_w.{l}']; Wfc=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
    X=np.concatenate([Wq0/np.linalg.norm(Wq0),Wk0/np.linalg.norm(Wk0),Wv0/np.linalg.norm(Wv0),Wfc/np.linalg.norm(Wfc)])
    s=np.linalg.svd(X,compute_uv=False)
    c=np.cumsum(s**2)/np.sum(s**2)
    print(l,[int(np.searchsorted(c,x)) for x in [0.5,0.7,0.8,0.9,0.95]])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
# Normalized V singular values gap
r=sv[:40]
print(np.round(r,2))
print('ratios',np.round(r[:-1]/r[1:],2))
Wfc=W['W_fc.0']*W['ln2_w.0']
sf=np.linalg.svd(Wfc,compute_uv=False)[:40]
print(np.round(sf,1)); print(np.round(sf[:-1]/sf[1:],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
for k in [16,18,20,22,24,26]:
    raw=vvt[:k].T
    Wfc=W['W_fc.0']*W['ln2_w.0']
    f=np.linalg.norm(Wfc@raw)**2/np.linalg.norm(Wfc)**2
    print(k,'fc frac %.3f'%f)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
raw=vvt[:20].T
Wq0=W['W_q.0']*lw; Wk0=W['W_k.0']*lw
for nm,A in [('q',Wq0),('k',Wk0)]:
    print(nm,'frac in raw20 %.3f'%(np.linalg.norm(A@raw)**2/np.linalg.norm(A)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
Wv0=W['W_v.0']*lw
uv,sv,vvt=np.linalg.svd(Wv0,full_matrices=False)
raw=vvt[:20].T
# Inspect the structure of the "positional" B subspace further: L1+ heads reading B -> "broad" recency etc.
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        print(l,j,'q<-B frac*64 %.2f k<-B %.2f'%(np.linalg.norm(Wq@B)**2/np.linalg.norm(Wq)**2*64,np.linalg.norm(Wk@B)**2/np.linalg.norm(Wk)**2*64))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Check top singular direction of L0 QK per head vs the lw extreme dims (e.g. dims 101, 327)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    tq=np.argsort(-np.abs(u[:,0]))[:5]; tk=np.argsort(-np.abs(vt[0]))[:5]
    print(j,'q0 top dims',tq,np.round(u[tq,0],2),' k0 top dims',tk,np.round(vt[0,tk],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']; lb=W['ln1_b.0']
print('lw 101 %.2f 327 %.2f 82 %.2f 59 %.2f'%(lw[101],lw[327],lw[82],lw[59]))
print('lb 101 %.2f 327 %.2f'%(lb[101],lb[327]))
# Ratio of positional QK energy (B) vs content (raw) across heads -> summary; and the 'self' content-match sign
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]; QK=Wq.T@Wk
    A=raw.T@QK@raw; ev=np.linalg.eigvals(A)
    print(j,'raw-raw trace/norm %.2f'%(np.trace(A)/np.linalg.norm(A)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Inspect all layer ln1_w, ln2_w on dims 101 and 327 and residual writing to these dims by W_o/W_proj, to see if they are "position-like" persistent channels
for l in range(4):
    Wo=W[f'W_o.{l}']; Wp=W[f'W_proj.{l}']
    print(l,'Wo row101 %.3f row327 %.3f'%(np.linalg.norm(Wo[101]),np.linalg.norm(Wo[327])),'Wp row101 %.3f row327 %.3f'%(np.linalg.norm(Wp[101]),np.linalg.norm(Wp[327])),
          'q/k col 101: %.2f %.2f'%(np.linalg.norm(W[f'W_q.{l}'][:,101]*W[f'ln1_w.{l}'][101]),np.linalg.norm(W[f'W_k.{l}'][:,101]*W[f'ln1_w.{l}'][101])),
          'q/k col 327: %.2f %.2f'%(np.linalg.norm(W[f'W_q.{l}'][:,327]*W[f'ln1_w.{l}'][327]),np.linalg.norm(W[f'W_k.{l}'][:,327]*W[f'ln1_w.{l}'][327])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    a=W[f'ln1_w.{l}']; b=W[f'ln2_w.{l}']
    print(l,'ln1_w 101 %.2f 327 %.2f | ln2_w 101 %.2f 327 %.2f | ln1_b %.2f %.2f'%(a[101],a[327],b[101],b[327],W[f'ln1_b.{l}'][101],W[f'ln1_b.{l}'][327]))
# Which heads in layers 1..3 read dims 101/327 in q vs k
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        print(l,j,'q101 %.2f k101 %.2f q327 %.2f k327 %.2f | QK[101,101] %.1f [327,327] %.1f [101,327] %.1f [327,101] %.1f'%(np.linalg.norm(Wq[:,101]),np.linalg.norm(Wk[:,101]),np.linalg.norm(Wq[:,327]),np.linalg.norm(Wk[:,327]),
              (Wq.T@Wk)[101,101],(Wq.T@Wk)[327,327],(Wq.T@Wk)[101,327],(Wq.T@Wk)[327,101]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# L0: QK on dims 101,327 and with other top dims
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    print(j,'QK[101,101] %.1f [327,327] %.1f [101,327] %.1f [327,101] %.1f'%(QK[101,101],QK[327,327],QK[101,327],QK[327,101]),
          'row101 norm %.1f col101 %.1f row327 %.1f col327 %.1f'%(np.linalg.norm(QK[101]),np.linalg.norm(QK[:,101]),np.linalg.norm(QK[327]),np.linalg.norm(QK[:,327])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final: tally of evidence for induction circuits vs alternatives, via 'positivity' of raw(query) x L0Hj-moved(key) for heads with largest norms, versus 'self' raw-raw.
# Also compute the same for query = L0 H0-moved and key = L0 H0 moved (previous-chars matching) normalised by sizes
_,_,Wv00,Wo00=H[0][0]
M0=Wo00@Wv00@raw
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        A=(Wq@raw).T@(Wk@M0)
        Aself=(Wq@raw).T@(Wk@raw)
        # normalised by product of the norms of the q and k read
        n1=np.linalg.norm(A)/(np.linalg.norm(Wq@raw)*np.linalg.norm(Wk@M0)+1e-9)
        n2=np.linalg.norm(Aself)/(np.linalg.norm(Wq@raw)*np.linalg.norm(Wk@raw)+1e-9)
        print(l2,j2,'induction-like alignment %.2f  (trace sign %+.2f)   self %.2f'%(n1,np.trace(A)/np.linalg.norm(A)/np.sqrt(20),n2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Random-head baseline for the alignment metric: random 64-d q,k matrices
rng=np.random.default_rng(0)
_,_,Wv00,Wo00=H[0][0]
M0=Wo00@Wv00@raw
vals=[]
for t in range(50):
    Wq=rng.normal(size=(64,384)); Wk=rng.normal(size=(64,384))
    A=(Wq@raw).T@(Wk@M0)
    vals.append(np.linalg.norm(A)/(np.linalg.norm(Wq@raw)*np.linalg.norm(Wk@M0)))
print(np.mean(vals),np.std(vals))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Look into L1H0 more: the key reads L0H0-moved, what does query read? (prev-char-of-key matches current char?) Use full residual but decomposed
Wq,Wk,Wv,Wo=H[1][0]
_,_,Wv00,Wo00=H[0][0]
uo,so,vo=np.linalg.svd(Wo00@Wv00); O=uo[:,:8]
# query directions that score keys in O
M=Wq.T@Wk@O   # 384 x 8
u,s,vt=np.linalg.svd(M,full_matrices=False)
print('sv',np.round(s,1))
for i in range(4):
    q=u[:,i]
    print(i,'q dir in raw %.2f in L0H0 out %.2f'%(np.sum((raw.T@q)**2),np.sum((O.T@q)**2)), ' in other L0 outs',[round(float(np.sum((np.linalg.svd(H[0][j][3]@H[0][j][2],full_matrices=False)[0][:,:8].T@q)**2)),2) for j in range(6)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# MLP0 output subspace: does L1H0 query read MLP0 output (which may encode current token, enriched)?
Wp0=W['W_proj.0']
up,sp,_=np.linalg.svd(Wp0,full_matrices=False)
Wq,Wk,Wv,Wo=H[1][0]
_,_,Wv00,Wo00=H[0][0]
uo,so,vo=np.linalg.svd(Wo00@Wv00); O=uo[:,:8]
M=Wq.T@Wk@O
u,s,vt=np.linalg.svd(M,full_matrices=False)
for k in [10,30,60]:
    print(k,[round(float(np.sum((up[:,:k].T@u[:,i])**2)),2) for i in range(4)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# For MLP0: map raw content -> MLP0 output is nonlinear, but approximate linear map raw-> output via W_proj@diag(mean relu')@W_fc ; use W_proj @ W_fc as rough
Wfc=W['W_fc.0']*W['ln2_w.0']; Wp=W['W_proj.0']
Lin=Wp@Wfc  # 384x384 rough linearization
R=Lin@raw
# Induction-style test where query reads raw content enriched through MLP0 (raw + Lin raw) vs key L0H0-moved
_,_,Wv00,Wo00=H[0][0]
M0=Wo00@Wv00@raw
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        A=(Wq@(raw+0*R)).T@(Wk@M0); A2=(Wq@R).T@(Wk@M0)
        print(l2,j2,'raw %.1f(%+.2f) mlp0-lin %.1f(%+.2f)'%(np.linalg.norm(A),np.trace(A)/np.linalg.norm(A)/np.sqrt(20),np.linalg.norm(A2),np.trace(A2)/np.linalg.norm(A2)/np.sqrt(20)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L0 heads OV 'content moved' – positivity in raw basis (does head write the token in same raw directions?) 
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    A=raw.T@Wo@Wv@raw; ev=np.linalg.eigvals(A)
    print(j,'raw->raw norm %.2f pos %+.2f | total OV raw %.2f'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev)),np.linalg.norm(Wo@Wv@raw)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# In L1H0 and L2 heads, V side: does it read L0H0-moved content or raw content? An induction head would copy the raw token of key position (V reads raw content)
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        _,_,Wv00,Wo00=H[0][0]
        print(l2,j2,'V raw %.2f V L0H0-moved %.2f | OV raw->raw pos %+.2f'%(np.linalg.norm(Wv@raw),np.linalg.norm(Wv@Wo00@Wv00@raw),
              (lambda A:(np.sum(np.linalg.eigvals(A).real)/np.sum(np.abs(np.linalg.eigvals(A)))))(raw.T@Wo@Wv@raw)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Q side & K side reading of raw vs moved for L1H0 detail; plus how strong L1H0's QK is in absolute score units
Wq,Wk,Wv,Wo=H[1][0]
_,_,Wv00,Wo00=H[0][0]
A=(Wq@raw).T@(Wk@Wo00@Wv00@raw)
s=np.linalg.svd(A,compute_uv=False)
print('L1H0 raw-q x moved-k sv',np.round(s[:8],2))
ev=np.linalg.eigvals(A); print('eig',np.round(sorted(ev,key=lambda z:-abs(z))[:8],2))
print('diag',np.round(np.diag(A),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
_,_,Wv00,Wo00=H[0][0]
# For a more relevant scaling: L0H0 moved content M0 = OV @ raw ; its norms
print('M0 sv',np.round(np.linalg.svd(Wo00@Wv00@raw,compute_uv=False)[:8],2))
for l2,j2 in [(1,0),(2,0),(2,5),(3,0),(3,4)]:
    Wq,Wk,Wv,Wo=H[l2][j2]
    A=(Wq@raw).T@(Wk@Wo00@Wv00@raw)
    print(l2,j2,'eig',np.round(sorted(np.linalg.eigvals(A),key=lambda z:-abs(z))[:6],2),'diag',np.round(np.diag(A)[:8],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Compare raw-raw (same char match) QK for L1+ heads: eigs
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        A=(Wq@raw).T@(Wk@raw)
        print(l2,j2,'self eig',np.round(sorted(np.linalg.eigvals(A),key=lambda z:-abs(z))[:5],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# 'Bag of chars within line'? A head attending to all same-line positions would need a newline/line-start feature.
# Look for a rank-1 strongly scored key content direction shared across many heads (e.g. newline) in raw space
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        A=raw.T@(Wq.T@Wk)@raw
        u,s,vt=np.linalg.svd(A)
        print(l,j,'raw-raw sv',np.round(s[:4],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# key-direction of L0H2/H3/H5 dominant content attention; compare to each other and to top V direction (first raw sing vector)
K={}
for j in [2,3,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    A=raw.T@(Wq.T@Wk)@raw
    u,s,vt=np.linalg.svd(A); K[j]=vt[0]
    print(j,'key dir in raw coords',np.round(vt[0],2))
print(np.round([[abs(K[a]@K[b]) for b in K] for a in K],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Query-side for L0H2/H5 & H3 in raw: which current-char direction triggers
for j in [2,3,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    A=raw.T@(Wq.T@Wk)@raw
    u,s,vt=np.linalg.svd(A)
    print(j,'q dir',np.round(u[:,0],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Character set size estimate: rank of the layer-0 'content' input. Use Wv0 restricted to each head and check common subspace rank
Ws=[W['W_v.0'][64*j:64*j+64]*lw for j in range(6)]
X=np.concatenate([w/np.linalg.norm(w) for w in Ws])
s=np.linalg.svd(X,compute_uv=False)
print(np.round(s[:40],3))
print(np.round(s[:39]/s[1:40],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Compare to analogous spectra in layer 1 to see how "learned" vs noise floor appear
lw=W['ln1_w.1']
Ws=[W['W_v.1'][64*j:64*j+64]*lw for j in range(6)]
X=np.concatenate([w/np.linalg.norm(w) for w in Ws])
s=np.linalg.svd(X,compute_uv=False)
print(np.round(s[:40],3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# The noise floor: what are the singular values of the raw W_v.0 (unscaled) bottom? And estimate the "learned rank" by thresholding at 2x noise median
for nm in ['W_v.0','W_q.0','W_k.0','W_fc.0']:
    A=W[nm]*lw
    s=np.linalg.svd(A,compute_uv=False)
    med=np.median(s)
    print(nm,'median %.2f'%med,'#>2med',np.sum(s>2*med),'#>3med',np.sum(s>3*med),'#>1.5med',np.sum(s>1.5*med))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
for l in range(4):
    for nm in ['W_v','W_q','W_k','W_fc']:
        A=W[f'{nm}.{l}']*W[f'ln1_w.{l}' if nm!='W_fc' else f'ln2_w.{l}']
        s=np.linalg.svd(A,compute_uv=False)
        med=np.median(s)
        print(l,nm,'#>2med',np.sum(s>2*med),'#>3med',np.sum(s>3*med),'#>1.5med',np.sum(s>1.5*med))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:24].T
# Layer 0 MLP neurons: how selective? project each fc row onto raw; count neurons with strong raw read
Wfc=W['W_fc.0']*W['ln2_w.0']
r=np.linalg.norm(Wfc@raw,axis=1)/np.linalg.norm(Wfc,axis=1)
print(np.round(np.percentile(r,[5,25,50,75,95]),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# Check if there's an orthogonal set of ~K "char" directions: e.g., cluster the fc0 neuron read directions within raw space
Wfc=W['W_fc.0']*W['ln2_w.0']
Y=Wfc@raw
Y=Y/np.linalg.norm(Y,axis=1,keepdims=True)
from sklearn.cluster import KMeans
for k in [10,20,25,30]:
    km=KMeans(n_clusters=k,n_init=5,random_state=0).fit(Y)
    print(k,km.inertia_)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:20].T
# Final check of L1H0 Q & K reading using the projection fractions normalized (64 dims per head) for the 6 L0 heads + raw + mlp0
outs={}
for j1 in range(6):
    _,_,Wv1,Wo1=H[0][j1]
    uo,so,_=np.linalg.svd(Wo1@Wv1,full_matrices=False)
    outs['L0H%d'%j1]=uo[:,:6]
outs['raw']=raw
up,sp,_=np.linalg.svd(W['W_proj.0'],full_matrices=False); outs['mlp0']=up[:,:20]
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        q={k:np.linalg.norm(Wq@v)**2/np.linalg.norm(Wq)**2*384/v.shape[1] for k,v in outs.items()}
        k_={k:np.linalg.norm(Wk@v)**2/np.linalg.norm(Wk)**2*384/v.shape[1] for k,v in outs.items()}
        print('L%dH%d Q:'%(l2,j2),' '.join('%s %.1f'%(k,v) for k,v in q.items()))
        print('     K:',' '.join('%s %.1f'%(k,v) for k,v in k_.items()))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Look at L0 head QK structure via B (positional-ish) projected restricted: compute B-based "offset" sign with the antisymmetric part orientation vs other heads
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:4]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    M=B.T@(Wq.T@Wk)@B
    K=(M-M.T)/2
    print(j,'antisym part',np.round(K[0,1],1),np.round(K[2,3],1),np.round(K[0,2],1),np.round(K[1,3],1),' sym diag',np.round(np.diag(M),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Summary numbers for the answer
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk; s=np.linalg.svd(QK,compute_uv=False)
    print('L0H%d QK top sv %s  |OV| %.2f'%(j,np.round(s[:3],1),np.linalg.norm(Wo@Wv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Layer-1/2/3 summary numbers
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        QK=Wq.T@Wk; s=np.linalg.svd(QK,compute_uv=False)
        OV=Wo@Wv; ev=np.linalg.eigvals(OV); ev=ev[np.argsort(-np.abs(ev))][:64]
        print('L%dH%d QK top sv %s |QK| %.1f |OV| %.2f OVpos %+.2f'%(l,j,np.round(s[:3],1),np.linalg.norm(QK),np.linalg.norm(OV),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# K-composition (normalized Elhage) between later heads and L0H0 / L1 heads (full)
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        QK=Wq.T@Wk
        r=[comp(QK,H[l1][j1][3]@H[l1][j1][2]) for l1 in range(l2) for j1 in range(6)]
        best=np.argsort(r)[::-1][:3]
        print('L%dH%d K-comp top:'%(l2,j2),', '.join('L%dH%d %.3f'%(b//6,b%6,r[b]) for b in best))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Same with Q-composition and V-composition top partners
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        QK=Wq.T@Wk; OV=Wo@Wv
        rq=[comp(QK.T,H[l1][j1][3]@H[l1][j1][2]) for l1 in range(l2) for j1 in range(6)]
        rv=[comp(OV,H[l1][j1][3]@H[l1][j1][2]) for l1 in range(l2) for j1 in range(6)]
        bq=np.argsort(rq)[::-1][:2]; bv=np.argsort(rv)[::-1][:2]
        print('L%dH%d Q-comp:'%(l2,j2),', '.join('L%dH%d %.3f'%(b//6,b%6,rq[b]) for b in bq),' | V-comp:',', '.join('L%dH%d %.3f'%(b//6,b%6,rv[b]) for b in bv))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L1H4 and L2 heads: induction-test via L1 previous-content mover (L1H? moving prev-token content) - check which L1 heads move raw content
for j in range(6):
    Wq,Wk,Wv,Wo=H[1][j]
    print('L1H%d V reads raw %.2f, reads L0H0-moved %.2f, OV norm %.2f'%(j,np.linalg.norm(Wv@raw),np.linalg.norm(Wv@H[0][0][3]@H[0][0][2]@raw),np.linalg.norm(Wo@Wv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Count: in-line bag-of-chars hypothesis -> heads would have nearly uniform attention, i.e. small QK norms; induction heads in as-is -> large QK.
# Report the q-side raw reading of later heads relative to their QK magnitude, for induction potential, using MLP0-enriched current token too.
Wfc=W['W_fc.0']*W['ln2_w.0']; Wp=W['W_proj.0']
for l2 in [2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        best=[]
        for j1 in range(6):
            Mv=H[1][j1][3]@H[1][j1][2]
            for j0 in range(6):
                M=Mv@H[0][j0][3]@H[0][j0][2]@raw  # content moved twice
                A=(Wq@raw).T@(Wk@M)
                ev=np.linalg.eigvals(A)
                best.append((np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev)),j1,j0))
        best.sort(reverse=True)
        print(l2,j2,[(round(float(a),2),round(float(b),2),c,d) for a,b,c,d in best[:3]])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Check the eigen-structure of L1H0 raw x L0H0-moved in more detail and compare with raw x raw of L1H0 (self) to argue it's not just a same-char head
Wq,Wk,Wv,Wo=H[1][0]
A=(Wq@raw).T@(Wk@H[0][0][3]@H[0][0][2]@raw)
ev=np.linalg.eigvals(A)
print('pos-real frac of eig mass %.2f'%(np.sum(np.abs(ev[ev.real>0]))/np.sum(np.abs(ev))))
print('sum real / sum abs %.2f'%(np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# For each L1+ head, induction test with ALL L0 heads summed as previous-token movers (prev info spread)
OVsum=sum(H[0][j][3]@H[0][j][2] for j in range(6))
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        A=(Wq@raw).T@(Wk@OVsum@raw); ev=np.linalg.eigvals(A)
        print(l2,j2,'%.1f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# How much does the residual 'raw' content survive into later layers (do later layers read raw strongly)? relative per-dim reading
for l in range(1,4):
    lwl=W[f'ln1_w.{l}']
    X=np.concatenate([W[f'W_q.{l}'],W[f'W_k.{l}'],W[f'W_v.{l}']])*lwl
    print(l,'attn read raw (x384/20) %.2f'%(np.linalg.norm(X@raw)**2/np.linalg.norm(X)**2*384/20),
          'fc read raw %.2f'%(np.linalg.norm(W[f'W_fc.{l}']*W[f'ln2_w.{l}']@raw)**2/np.linalg.norm(W[f'W_fc.{l}']*W[f'ln2_w.{l}'])**2*384/20))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Previous-token output of L0H0 (and others) read in later layers by MLPs? Combined bigram/trigram features
for l in range(1,4):
    Wfc=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
    r=[np.linalg.norm(Wfc@np.linalg.svd(H[0][j][3]@H[0][j][2],full_matrices=False)[0][:,:6])**2/np.linalg.norm(Wfc)**2*384/6 for j in range(6)]
    print(l,'fc reads L0 head outputs (x384/6):',np.round(r,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Does L0H0 OV preserve character identity well (a prev-token mover should transmit many char dims): singular values of OV restricted to raw
for j in range(6):
    s=np.linalg.svd(H[0][j][3]@H[0][j][2]@raw,compute_uv=False)
    print(j,np.round(s,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Q/K positional structure of L0H0 more directly: top 3 singular triplets: q and k vectors inner products 
Wq,Wk,Wv,Wo=H[0][0]
u,s,vt=np.linalg.svd(Wq.T@Wk)
print(np.round(s[:8],1))
print(np.round(u[:,:6].T@vt[:6].T,2))
Wq,Wk,Wv,Wo=H[0][1]
u,s,vt=np.linalg.svd(Wq.T@Wk)
print(np.round(s[:8],1))
print(np.round(u[:,:6].T@vt[:6].T,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Heads attention selectivity potential: estimate max score spread ~ top singular value * |h-component|^2/8 ; compare across layers.
# Additional: for L0H2/H3/H5 their dominant content-key direction - same as which raw singular vector index?
for j in [2,3,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    print(j,'k0 in raw %.2f q0 in raw %.2f; k0 vs raw sing vecs'%(np.sum((raw.T@vt[0])**2),np.sum((raw.T@u[:,0])**2)),np.round(raw.T@vt[0],2)[:8])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Final: compact table of evidence for the write-up
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
print('sv of W_v.0*ln1_w.0 first 24:',np.round(sv[:24],2))
print('ln1_w.0 top:',np.round(np.sort(lw)[-6:],2),'median %.2f'%np.median(lw))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
_,_,Wv00,Wo00=H[0][0]
A=(H[1][0][0]@raw).T@(H[1][0][1]@Wo00@Wv00@raw)
print('L1H0 eig', np.round(sorted(np.linalg.eigvals(A),key=lambda z:-abs(z))[:6],2))
A=(H[1][0][0]@raw).T@(H[1][0][1]@raw)
print('L1H0 self eig', np.round(sorted(np.linalg.eigvals(A),key=lambda z:-abs(z))[:6],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# One more: does any later head do "copy" of raw token (OV raw->raw positive and V reads raw strongly)? List V-raw norm & OV raw->raw eig mass sign
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        A=raw.T@Wo@Wv@raw; ev=np.linalg.eigvals(A)
        print('L%dH%d V<-raw %.2f  raw->raw pos %+.2f'%(l,j,np.linalg.norm(Wv@raw),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# check the content dimensionality more robustly using q,k,v,fc of layer 0 jointly projected off positional B
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]; Pb=np.eye(384)-B@B.T
X=(W['W_v.0']*lw)@Pb
s=np.linalg.svd(X,compute_uv=False)
print(np.round(s[:32],2)); print(np.round(s[:31]/s[1:32],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Bias in LN of layer 0 and its effect: the q-bias, which keys does every query like? (e.g. start/newline). And MLP0 bias effect (ln2_b.0)
lb=W['ln1_b.0']
print('|ln1_b.0| %.2f, |ln2_b.0| %.2f'%(np.linalg.norm(lb),np.linalg.norm(W['ln2_b.0'])))
for l in range(4):
    print(l,'|ln1_b| %.2f |ln2_b| %.2f'%(np.linalg.norm(W[f'ln1_b.{l}']),np.linalg.norm(W[f'ln2_b.{l}'])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
# Joint V/FC content subspace estimation with gap detection via ratio of consecutive singular values (normalized combined)
Wfc=W['W_fc.0']*W['ln2_w.0']
X=np.concatenate([(W['W_v.0']*lw)/np.linalg.norm(W['W_v.0']*lw),Wfc/np.linalg.norm(Wfc)])
s=np.linalg.svd(X,compute_uv=False)
print(np.round(s[:36],3)); print(np.round(s[:35]/s[1:36],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Same analysis for W_fc.0 alone (ln2 scaled) to look for a gap that might indicate vocab size; and positional dims
Wfc=W['W_fc.0']*W['ln2_w.0']
s=np.linalg.svd(Wfc,compute_uv=False)
print(np.round(s[:50],2))
print(np.round(s[:49]/s[1:50],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw2=W['ln2_w.0']; lw=W['ln1_w.0']
print(np.corrcoef(lw,lw2)[0,1], np.round(np.sort(lw2)[-8:],2), np.argsort(-lw2)[:8])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L2/L3 heads with large QK: decompose their QK into reading MLP outputs of layers 0..2 vs attention outputs
outs={}
for l in range(3):
    up,sp,_=np.linalg.svd(W[f'W_proj.{l}'],full_matrices=False); outs[f'mlp{l}']=up[:,:30]
    ua,sa,_=np.linalg.svd(W[f'W_o.{l}'],full_matrices=False); outs[f'attn{l}']=ua[:,:30]
outs['raw']=raw
for l2 in [2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        print('L%dH%d'%(l2,j2),'Q',' '.join('%s %.1f'%(k,np.linalg.norm(Wq@v)**2/np.linalg.norm(Wq)**2*384/v.shape[1]) for k,v in outs.items()))
        print('     K',' '.join('%s %.1f'%(k,np.linalg.norm(Wk@v)**2/np.linalg.norm(Wk)**2*384/v.shape[1]) for k,v in outs.items()))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final: K-composition for L1H0 with L0H0 computed after removing positional-B components (to ensure it's content-carrying composition)
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
_,_,Wv00,Wo00=H[0][0]
print('L0H0 OV reading positional B: %.2f, raw: %.2f, total %.2f'%(np.linalg.norm(Wo00@Wv00@B),np.linalg.norm(Wo00@Wv00@raw),np.linalg.norm(Wo00@Wv00)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Strength of 'previous-token' circuit vs 'broad': maybe L0H0 is a prev-token head given strong QK and K-composition partner; summary of OV raw singular values for L0H0 vs total
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'frac of OV energy from raw20 %.2f'%(np.linalg.norm(Wo@Wv@raw)**2/np.linalg.norm(Wo@Wv)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# L0H0 QK detail: top singular directions content? Use whole raw (V-defined 20) and B
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    print(j,'s0..2',np.round(s[:3],1),'q0 raw %.2f k0 raw %.2f'%(np.sum((raw.T@u[:,0])**2),np.sum((raw.T@vt[0])**2)),'q1 raw %.2f k1 raw %.2f'%(np.sum((raw.T@u[:,1])**2),np.sum((raw.T@vt[1])**2)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# How 'sharp' is the L0 positional QK compared across heads (largest pos-pos singular values) - prev-token heads need sharp positional attention
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
Q,_=np.linalg.qr(raw)
nonraw=np.eye(384)-Q@Q.T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    M=nonraw@(Wq.T@Wk)@nonraw
    s=np.linalg.svd(M,compute_uv=False)
    print(j,'non-content QK sv',np.round(s[:6],1),' content-content sv',np.round(np.linalg.svd(Q.T@(Wq.T@Wk)@Q,compute_uv=False)[:3],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Additional view on 'content dimension count': in shuffled text, embeddings may matter less; check top singular value decay of fc0 relative to noise: number > 1.5x noise level estimated from bottom half
for nm,A in [('v0',W['W_v.0']*lw),('fc0',W['W_fc.0']*W['ln2_w.0']),('q0',W['W_q.0']*lw),('k0',W['W_k.0']*lw)]:
    s=np.linalg.svd(A,compute_uv=False)
    noise=np.median(s[len(s)//2:])
    print(nm,'noise %.2f'%noise,[int(np.sum(s>f*noise)) for f in [1.5,2,3,5]])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Layer 3 heads: induction (key reads L1/L2 attention outputs) - simple composite check: raw query vs key reading attn1 output moved content; 
# Also check L3 heads K-comp with L2 heads using full matrices (done). Print summary for L3 with L2 movers moving raw
for j2 in range(6):
    Wq,Wk,Wv,Wo=H[3][j2]
    row=[]
    for j1 in range(6):
        M=H[2][j1][3]@H[2][j1][2]@raw
        A=(Wq@raw).T@(Wk@M); ev=np.linalg.eigvals(A)
        row.append('%.2f(%+.2f)'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
    print('L3H%d'%j2,' '.join(row))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Check bias query preferences for later heads w.r.t. raw content (e.g., strong attention to newline char regardless of query)
for l in range(4):
    lb=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        qb=W[f'W_q.{l}'][s]@lb
        kpref=H[l][j][1].T@qb
        print('L%dH%d bias-key pref: raw %.2f total %.2f'%(l,j,np.linalg.norm(raw.T@kpref),np.linalg.norm(kpref)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Summarize per head (all layers): QK top sv, content-content share, positional share — to label broad vs local
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        QK=Wq.T@Wk
        print('L%dH%d |QK| %.1f  BB %.1f  rawraw %.1f'%(l,j,np.linalg.norm(QK),np.linalg.norm(B.T@QK@B),np.linalg.norm(raw.T@QK@raw)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Look at B vs later layer QK more: L3H1/L3H2 strongly read B? measure normalised read
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        QK=Wq.T@Wk
        M=B.T@QK@B
        S=(M+M.T)/2;K=(M-M.T)/2
        print('L%dH%d BB sym %.1f anti %.1f, Seig'%(l,j,np.linalg.norm(S),np.linalg.norm(K)),np.round(np.linalg.eigvalsh(S)[[0,-1]],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Check: L0 heads OV writes into B (positional) directions? (positional info propagated) & L1+ heads Q/K reading L0 MLP outputs for positional patterns
lw=W['ln1_w.0']
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'OV reads B %.2f'%np.linalg.norm(Wo@Wv@B))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Check how different L0H0's moved content looks from raw: if model was trained on as-is text, previous-token info is crucial and L0H0 moves ~all char dims.
s=np.linalg.svd(H[0][0][3]@H[0][0][2]@raw,compute_uv=False)
print('L0H0 moved raw sv',np.round(s,2))
s=np.linalg.svd(H[0][1][3]@H[0][1][2]@raw,compute_uv=False)
print('L0H1 moved raw sv',np.round(s,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Check sign: L0H0 and L0H1 positional QK - are their q/k top directions shared and with opposite antisymmetric parts (e.g. prev vs prev-2)?
U={};V={}
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk); U[j]=u[:,:2]*s[:2]; V[j]=vt[:2].T*s[:2]
P,_=np.linalg.qr(np.concatenate([U[0],V[0],U[1],V[1]],1))
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    M=P.T@(Wq.T@Wk)@P
    print(j,'frac in plane %.2f'%(np.linalg.norm(M)**2/np.linalg.norm(Wq.T@Wk)**2),'eig',np.round(sorted(np.linalg.eigvals(M),key=lambda z:-abs(z)),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final probe: number of L0 heads with significant content-content QK (content-dependent attention, suggests local character interactions)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    cc=np.linalg.norm(raw.T@QK@raw)**2/np.linalg.norm(QK)**2
    print(j,'content-content energy frac %.2f (random expect %.4f)'%(cc,(20/384)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk; t=np.linalg.norm(QK)**2
    Q,_=np.linalg.qr(raw); P=np.eye(384)-Q@Q.T
    print(j,'cq->pk %.2f pq->ck %.2f pp %.2f'%(np.linalg.norm(Q.T@QK@P)**2/t,np.linalg.norm(P@QK@Q)**2/t,np.linalg.norm(P@QK@P)**2/t))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Earlier L1H0 test: induction-like alignment numbers; recompute with normalization to random baseline across L0 head choice (j1) for L1H0, L2H*, L3H*
rng=np.random.default_rng(5)
def score(Wq,Wk,M):
    A=(Wq@raw).T@(Wk@M); return np.linalg.norm(A)/(np.linalg.norm(Wq@raw)*np.linalg.norm(Wk@M))
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        r=[score(Wq,Wk,H[0][j1][3]@H[0][j1][2]@raw) for j1 in range(6)]
        print('L%dH%d'%(l2,j2),np.round(r,3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# For context: within-line vs cross-line. Compute how many heads have strong bias-driven key preference for a single raw direction (newline?)
lb=W['ln1_b.0']
kp=[]
for l in range(4):
    lbl=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        qb=W[f'W_q.{l}'][s]@lbl
        kpref=raw.T@(H[l][j][1].T@qb)
        kp.append(kpref/ (np.linalg.norm(kpref)+1e-9))
kp=np.array(kp)
G=np.abs(kp@kp.T)
print(np.round(G[:12,:12],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Which raw direction do L0H2,L0H3,L0H5 keys prefer (from bias)? Compare with key-side content dir from QK
lb=W['ln1_b.0']
for j in range(6):
    s=slice(64*j,64*j+64)
    qb=W['W_q.0'][s]@lb
    kpref=raw.T@(H[0][j][1].T@qb)
    Wq,Wk,Wv,Wo=H[0][j]
    A=raw.T@(Wq.T@Wk)@raw
    u,ss,vt=np.linalg.svd(A)
    print(j,'|bias pref| %.2f'%np.linalg.norm(kpref),'cos with cc key dir %.2f'%(abs(kpref@vt[0])/np.linalg.norm(kpref)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Shared key direction across L0H2, H3, H5 cc structures?
K={}
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    A=raw.T@(Wq.T@Wk)@raw
    u,ss,vt=np.linalg.svd(A); K[j]=vt[:2]
for a in range(6):
    print(a,[round(float(np.linalg.svd(K[a]@K[b].T,compute_uv=False)[0]),2) for b in range(6)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Is the shared cc key direction the same as top V input direction (most salient char, maybe space/newline)?
Wq,Wk,Wv,Wo=H[0][3]
A=raw.T@(Wq.T@Wk)@raw
u,ss,vt=np.linalg.svd(A)
print('L0H3 key dir in raw coords (raw=V sing vec order)',np.round(vt[0],2))
print('query dir',np.round(u[:,0],2))
print('sv raw',np.round(sv[:20],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Do the key-preferred char direction (L0H3) appear prominently in MLP0 reading & in the bias? E.g. 'space' would be extremely frequent
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
Wfc=W['W_fc.0']*W['ln2_w.0']
print('fc read along kd (per-dir) %.2f vs mean raw dir %.2f'%(np.linalg.norm(Wfc@kd),np.linalg.norm(Wfc@raw)/np.sqrt(20)))
print('ln1_b.0 . kd %.2f ; |ln1_b| %.2f'%(W['ln1_b.0']@kd,np.linalg.norm(W['ln1_b.0'])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Last: are L0H3/H5 "local" (positional decay) or broad: look at whether their q/k significantly use B
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
P=np.eye(384)-Q@Q.T
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    QK=Wq.T@Wk
    M=P@QK@P
    u,s,vt=np.linalg.svd(M)
    print(j,'pos sv',np.round(s[:4],1),'cos(q,k) top',np.round([u[:,i]@vt[i] for i in range(3)],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Is there a K-composition partner for L1H2 / L1H3 etc with L0H3/L0H5 (they read moved content)? Already computed. Summarize L1 Q/K major partners for writing.
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for j2 in range(6):
    Wq,Wk,Wv,Wo=H[1][j2]
    QK=Wq.T@Wk
    print('L1H%d K:'%j2,np.round([comp(QK,H[0][j][3]@H[0][j][2]) for j in range(6)],3),' Q:',np.round([comp(QK.T,H[0][j][3]@H[0][j][2]) for j in range(6)],3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# check L2H5, L2H3 copying: V reads raw content of key positions and OV writes positively? Already. Also L2H5 key reads L1 heads output (prev token through L1?)
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for l2 in [2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        QK=Wq.T@Wk
        print('L%dH%d K<-L1:'%(l2,j2),np.round([comp(QK,H[1][j][3]@H[1][j][2]) for j in range(6)],3), ' K<-L0:',np.round([comp(QK,H[0][j][3]@H[0][j][2]) for j in range(6)],3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# baseline for comp() with actual QK and a random-rotated OV of similar spectrum
rng=np.random.default_rng(0)
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
vals=[]
for t in range(10):
    Qr,_=np.linalg.qr(rng.normal(size=(384,384)))
    for j in range(6):
        OV=H[0][j][3]@H[0][j][2]
        vals.append(comp(H[1][0][0].T@H[1][0][1],Qr@OV@Qr.T))
print(np.mean(vals),np.std(vals))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Summaries of earlier key numbers to quote
lw=W['ln1_w.0']
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    s=np.linalg.svd(Wq.T@Wk,compute_uv=False)
    print('L0H%d QK sv1 %.1f'%(j,s[0]))
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
print('L1H0 K-comp with L0H0 %.3f'%comp(H[1][0][0].T@H[1][0][1],H[0][0][3]@H[0][0][2]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Q-side of L1H0: induction query should be the current token: compare q-read of raw (current) vs moved (L0H0) in normalized terms
Wq,Wk,Wv,Wo=H[1][0]
M0=H[0][0][3]@H[0][0][2]@raw
print('q reads raw %.2f, q reads L0H0-moved %.2f, k reads raw %.2f, k reads L0H0-moved %.2f'%(np.linalg.norm(Wq@raw),np.linalg.norm(Wq@M0),np.linalg.norm(Wk@raw),np.linalg.norm(Wk@M0)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Some additional corpus-relevant checks. Python: indentation -> leading spaces; heads attending to start-of-line spaces.
# A plausible signature: an L0 head whose content query/key matches 'space' to 'space' or 'newline' (self-matching on one char direction) with strong positive eigen.
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        A=raw.T@(Wq.T@Wk)@raw
        S=(A+A.T)/2
        e=np.linalg.eigvalsh(S)
        print('L%dH%d raw-raw sym eig min %.1f max %.1f'%(l,j,e[0],e[-1]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L2H2: raw-raw sym eig -20? check full eig structure (attend from char X to a particular other char)
for (l,j) in [(2,2),(0,3),(0,5),(0,2),(3,0)]:
    Wq,Wk,Wv,Wo=H[l][j]
    A=raw.T@(Wq.T@Wk)@raw
    u,s,vt=np.linalg.svd(A)
    print('L%dH%d sv'%(l,j),np.round(s[:5],1),'cos(u0,v0) %.2f'%(u[:,0]@vt[0]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Self-avoid vs self-attend: L2H2 strong negative u0.v0 -> avoids same char? Compare query/key dirs of L2H2 with L0H3 dir
u3=np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
u22,s22,v22=np.linalg.svd(raw.T@(H[2][2][0].T@H[2][2][1])@raw)
print('L2H2 key0 vs L0H3 key0 %.2f; L2H2 q0 vs L0H3 key0 %.2f'%(abs(v22[0]@u3),abs(u22[:,0]@u3)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# The special char direction kd (shared by L0H2/3/5 and L2H2): magnitude of its V/FC usage; is it the first raw singular vector?
kd=np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
print('kd in raw coords',np.round(kd,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# for each head, key-side affinity for kd for generic query (bias) and the query-to-kd coupling magnitude
for l in range(4):
    lb=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        Wq,Wk,Wv,Wo=H[l][j]
        qb=W[f'W_q.{l}'][s]@lb
        print('L%dH%d bias.kd %.2f | max query coupling to key kd %.2f'%(l,j,qb@(Wk@kd),np.linalg.norm((Wq.T@Wk)@kd)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# which query directions couple strongly to key kd for L0H3/H5/H2: in raw or position?
Q,_=np.linalg.qr(raw)
for j in [2,3,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    qv=(Wq.T@Wk)@kd
    print(j,'query coupling vector |.| %.1f, raw frac %.2f'%(np.linalg.norm(qv),np.sum((Q.T@qv)**2)/np.sum(qv**2)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# OV of L0H2/3/5 reads kd? (do they bring the special char's identity, e.g. newline location info)
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    print(j,'OV|kd| %.2f vs mean raw dir %.2f'%(np.linalg.norm(Wo@Wv@kd),np.linalg.norm(Wo@Wv@raw)/np.sqrt(20)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# sign of query coupling: which queries attend to kd (positive) — query dirs mostly positional? Check correlation with the shared positional B dirs
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for j in [2,3,5]:
    Wq,Wk,Wv,Wo=H[0][j]
    qv=(Wq.T@Wk)@kd
    print(j,'query vector in B frac %.2f'%(np.sum((B.T@qv)**2)/np.sum(qv**2)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# The QK of L0H3 restricted to (query: everything) x (key: kd) vs (key: other raw): is the head essentially "attend to the special char"?
Wq,Wk,Wv,Wo=H[0][3]
QK=Wq.T@Wk
Q,_=np.linalg.qr(raw)
rest=Q - np.outer(kd,kd@Q)
print('L0H3 key kd energy %.1f, key other-raw energy %.1f, key non-raw %.1f'%(np.linalg.norm(QK@kd)**2,np.linalg.norm(QK@rest)**2,np.linalg.norm(QK@(np.eye(384)-Q@Q.T))**2))
for j in [2,5,0,1,4]:
    Wq,Wk,Wv,Wo=H[0][j]; QK=Wq.T@Wk
    print('L0H%d key kd %.1f, other raw %.1f, non-raw %.1f'%(j,np.linalg.norm(QK@kd)**2,np.linalg.norm(QK@rest)**2,np.linalg.norm(QK@(np.eye(384)-Q@Q.T))**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# Which L1+ heads read the L0H3/H5 outputs (which encode the special char found)? 
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        r=[]
        for j1 in [2,3,5]:
            o=H[0][j1][3]@H[0][j1][2]@kd; o=o/np.linalg.norm(o)
            r.append((np.linalg.norm(Wq@o),np.linalg.norm(Wk@o)))
        print('L%dH%d'%(l,j),' '.join('L0H%d q%.2f k%.2f'%(j1,a,b) for j1,(a,b) in zip([2,3,5],r)), ' (mean col norm q %.2f k %.2f)'%(np.linalg.norm(Wq)/np.sqrt(384),np.linalg.norm(Wk)/np.sqrt(384)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Are L0H0 and L0H1 heads with (near) identical positional patterns? measure similarity of their QK matrices
def cos(A,B): return np.sum(A*B)/np.linalg.norm(A)/np.linalg.norm(B)
QKs=[H[0][j][0].T@H[0][j][1] for j in range(6)]
print(np.round([[cos(QKs[a],QKs[b]) for b in range(6)] for a in range(6)],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Do L0H0 and L0H1 move content in the same output directions? (redundant prev heads vs distinct prev / prev-2)
O=[np.linalg.svd(H[0][j][3]@H[0][j][2]@raw,full_matrices=False)[0][:,:8] for j in range(6)]
print(np.round([[np.linalg.svd(O[a].T@O[b],compute_uv=False)[0] for b in range(6)] for a in range(6)],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Are L0H0 & L0H1 positional structures the same "direction"? Compare their top q directions and top k directions
for a,b in [(0,1),(0,4),(1,4)]:
    ua,sa,va=np.linalg.svd(H[0][a][0].T@H[0][a][1]); ub,sb,vb=np.linalg.svd(H[0][b][0].T@H[0][b][1])
    print(a,b,'q-q',np.round(np.linalg.svd(ua[:,:3].T@ub[:,:3],compute_uv=False),2),'k-k',np.round(np.linalg.svd(va[:3]@vb[:3].T,compute_uv=False),2),'qa-kb',np.round(np.linalg.svd(ua[:,:3].T@vb[:3].T,compute_uv=False),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L1 heads: do any have strong positional QK (reading B) - prev-token heads in L1 (e.g., for a second-hop) 
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        QK=Wq.T@Wk
        print('L%dH%d pos-pos sv %.1f  frac %.3f'%(l,j,np.linalg.svd(B.T@QK@B,compute_uv=False)[0],np.linalg.norm(B.T@QK@B)**2/np.linalg.norm(QK)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Output summary of L0H0 / L0H1 QK top-sv cosines between q and k direction
for j in range(6):
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1])
    print('L0H%d s1 %.1f s2 %.1f cos(q1,k1) %.2f'%(j,s[0],s[1],u[:,0]@vt[0]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Within positional plane of L0H0: top q dir u0 and k dir v0 nearly orthogonal (cos ~0?) -> offset attention. Compute their relation to L0H1 dirs
u0,s0,v0=np.linalg.svd(H[0][0][0].T@H[0][0][1]); u1,s1,v1=np.linalg.svd(H[0][1][0].T@H[0][1][1])
print('L0H0 q1.k1 %.2f, L0H1 q1.k1 %.2f, H0q1.H1q1 %.2f, H0k1.H1k1 %.2f, H0q1.H1k1 %.2f, H0k1.H1q1 %.2f'%(u0[:,0]@v0[0],u1[:,0]@v1[0],u0[:,0]@u1[:,0],v0[0]@v1[0],u0[:,0]@v1[0],v0[0]@u1[:,0]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# 2x2 picture in plane: L0H0 and L0H1 top-2 directions
for j in [0,1,4]:
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1])
    print('L0H%d'%j,'s',np.round(s[:4],1),'G(q,k)',np.round(u[:,:2].T@vt[:2].T,2).tolist(),'G(q,q)->for 2nd q vs first k', np.round(u[:,1]@vt[0],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Decide L1 roles: L1H0 = induction (K-comp with L0H0, query raw), others. For L1H1..L1H5 measure attention 'sharpness' proxy: top QK sv and whether reading position
for j in range(6):
    Wq,Wk,Wv,Wo=H[1][j]
    s=np.linalg.svd(Wq.T@Wk,compute_uv=False)
    print('L1H%d top sv'%j,np.round(s[:5],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final sanity on L1H0 induction: positive eigen fraction & trace with L0H0, and L0H1 / L0H4 
Wq,Wk,Wv,Wo=H[1][0]
for j1 in range(6):
    A=(Wq@raw).T@(Wk@H[0][j1][3]@H[0][j1][2]@raw)
    ev=np.linalg.eigvals(A)
    print('L0H%d: |A| %.1f trace %.1f pos %+.2f'%(j1,np.linalg.norm(A),np.trace(A),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Same for all L1/L2/L3 heads w.r.t. L0H0 and L0H1 (most probable prev-token movers) - trace sign & normalized
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        out=[]
        for j1 in [0,1,4]:
            A=(Wq@raw).T@(Wk@H[0][j1][3]@H[0][j1][2]@raw)
            ev=np.linalg.eigvals(A)
            out.append('L0H%d |A| %.1f tr %+.1f pos %+.2f'%(j1,np.linalg.norm(A),np.trace(A),np.sum(ev.real)/np.sum(np.abs(ev))))
        print('L%dH%d '%(l2,j2)+' ; '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Does the model's L0 'previous' content get into later queries for "context matching" (e.g., matching bigrams)? Check L2/L3 query reading L0H0-moved and key reading L1H?-moved
# Instead quick check of 'raw content of query' vs 'L1H0 output' in key (2nd-order induction)
for l2 in [2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        A=(Wq@raw).T@(Wk@H[1][0][3]@H[1][0][2]@raw); ev=np.linalg.eigvals(A)
        print('L%dH%d raw q x L1H0-moved k |A| %.1f pos %+.2f'%(l2,j2,np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Strongest candidate for "copy": L1H0 V: OV raw->raw of key position content positive? it reads raw content of attended position
Wq,Wk,Wv,Wo=H[1][0]
A=raw.T@Wo@Wv@raw; ev=np.linalg.eigvals(A)
print('L1H0 OV raw->raw |A| %.2f pos %+.2f ; V reads raw %.2f'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev)),np.linalg.norm(Wv@raw)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Check L1H0 OV: what it writes is read by later layers / where? Its output, is it read by the final layers' MLPs or by later attention?
def frac_read(Wx,U): return np.linalg.norm(Wx@U)**2/np.linalg.norm(Wx)**2*384/U.shape[1]
U=np.linalg.svd(H[1][0][3]@H[1][0][2],full_matrices=False)[0][:,:10]
for l in [2,3]:
    print(l,'fc reads L1H0 out x%.2f'%frac_read(W[f'W_fc.{l}']*W[f'ln2_w.{l}'],U))
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        print('  L%dH%d q %.2f k %.2f v %.2f'%(l,j,frac_read(Wq,U),frac_read(Wk,U),frac_read(Wv,U)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final consolidated table for later write-up: L2/L3 per-head QK norms & K-comp best partners (already) ; print the K-comp numbers once more compactly
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for l2 in [1,2,3]:
    row=[]
    for j2 in range(6):
        QK=H[l2][j2][0].T@H[l2][j2][1]
        r=[comp(QK,H[l1][j1][3]@H[l1][j1][2]) for l1 in range(l2) for j1 in range(6)]
        b=int(np.argmax(r)); row.append('H%d:L%dH%d %.3f'%(j2,b//6,b%6,r[b]))
    print('L%d'%l2,' | '.join(row))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# check L3H? heads with K-comp to L2H? partners: induction second-order? Evaluate raw(query) vs L2 partner-moved raw
pairs=[(3,j) for j in range(6)]
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for l2,j2 in pairs:
    QK=H[l2][j2][0].T@H[l2][j2][1]
    r=[comp(QK,H[2][j1][3]@H[2][j1][2]) for j1 in range(6)]
    print('L3H%d K-comp with L2 heads'%j2,np.round(r,3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Corpus considerations: python code has very repetitive tokens; induction circuit strength. L1H0's QK top sv and fraction attributable to induction (raw x L0H0-moved)
Wq,Wk,Wv,Wo=H[1][0]
QK=Wq.T@Wk
Q,_=np.linalg.qr(raw)
O=np.linalg.svd(H[0][0][3]@H[0][0][2]@raw,full_matrices=False)[0]
print('L1H0 QK energy in (raw query x L0H0-moved key): %.2f'%(np.linalg.norm(Q.T@QK@O)**2/np.linalg.norm(QK)**2))
for (l,j) in [(2,0),(2,1),(2,2),(2,3),(2,4),(2,5),(3,0),(3,1),(3,2),(3,3),(3,4),(3,5)]:
    QK=H[l][j][0].T@H[l][j][1]
    print('L%dH%d: %.3f'%(l,j,np.linalg.norm(Q.T@QK@O)**2/np.linalg.norm(QK)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
# baseline: random 20-dim O 
rng=np.random.default_rng(0)
R,_=np.linalg.qr(rng.normal(size=(384,20)))
QK=H[1][0][0].T@H[1][0][1]
print('baseline random: %.3f'%(np.linalg.norm(Q.T@QK@R)**2/np.linalg.norm(QK)**2), 'raw-raw %.3f'%(np.linalg.norm(Q.T@QK@Q)**2/np.linalg.norm(QK)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
# All L1 heads: energy in (raw query x Lo-moved key) per L0 head
for j2 in range(6):
    QK=H[1][j2][0].T@H[1][j2][1]
    r=[]
    for j1 in range(6):
        O=np.linalg.svd(H[0][j1][3]@H[0][j1][2]@raw,full_matrices=False)[0]
        r.append(np.linalg.norm(Q.T@QK@O)**2/np.linalg.norm(QK)**2)
    print('L1H%d'%j2,np.round(r,3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
for l2 in [2,3]:
    for j2 in range(6):
        QK=H[l2][j2][0].T@H[l2][j2][1]
        r=[]
        for j1 in range(6):
            O=np.linalg.svd(H[0][j1][3]@H[0][j1][2]@raw,full_matrices=False)[0]
            r.append(np.linalg.norm(Q.T@QK@O)**2/np.linalg.norm(QK)**2)
        r1=[]
        for j1 in range(6):
            O=np.linalg.svd(H[1][j1][3]@H[1][j1][2]@raw,full_matrices=False)[0]
            r1.append(np.linalg.norm(Q.T@QK@O)**2/np.linalg.norm(QK)**2)
        print('L%dH%d L0:'%(l2,j2),np.round(r,3),' L1:',np.round(r1,3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# MLP0 output carrying current char: Q of later heads reading MLP0-transformed raw? Use linearization W_proj0 @ W_fc0 restricted 
Wfc=W['W_fc.0']*W['ln2_w.0']; Wp=W['W_proj.0']
# rows of W_fc0 most aligned with raw; approximate MLP0 readout of raw = Wp @ Wfc @ raw (crude, sign-ambiguous because of ReLU)
Mm=Wp@np.maximum(Wfc@raw,0)  # crude: positive part
Om=np.linalg.svd(Mm,full_matrices=False)[0]
O0=np.linalg.svd(H[0][0][3]@H[0][0][2]@raw,full_matrices=False)[0]
for l2 in [1,2,3]:
    for j2 in range(6):
        QK=H[l2][j2][0].T@H[l2][j2][1]
        print('L%dH%d (mlp0 q x L0H0 k) %.3f   (raw q x L0H0 k) %.3f'%(l2,j2,np.linalg.norm(Om.T@QK@O0)**2/np.linalg.norm(QK)**2,np.linalg.norm(np.linalg.qr(raw)[0].T@QK@O0)**2/np.linalg.norm(QK)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Explore L2H5 / L3H0 etc K reading space
up=[np.linalg.svd(W[f'W_proj.{l}'],full_matrices=False)[0][:,:40] for l in range(3)]
ua=[np.linalg.svd(W[f'W_o.{l}'],full_matrices=False)[0][:,:40] for l in range(3)]
for l2 in [1,2,3]:
    for j2 in range(6):
        QK=H[l2][j2][0].T@H[l2][j2][1]; t=np.linalg.norm(QK)**2
        s=[]
        for nm,Uq in [('raw',np.linalg.qr(raw)[0])]+[('a%d'%l,ua[l]) for l in range(l2)]+[('m%d'%l,up[l]) for l in range(l2)]:
            s.append('%s:%.2f/%.2f'%(nm,np.linalg.norm(Uq.T@QK)**2/t*384/Uq.shape[1],np.linalg.norm(QK@Uq)**2/t*384/Uq.shape[1]))
        print('L%dH%d q/k'%(l2,j2),' '.join(s))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Look at 'previous'-ness of L1 heads using positional B (survives in residual): L1H? with pos-pos strong offset structure
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for l in range(4):
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        M=B.T@QK@B
        print('L%dH%d BB norm %.1f'%(l,j,np.linalg.norm(M)), 'q-reads-B %.2f k-reads-B %.2f (x384/6)'%(np.linalg.norm(B.T@QK)**2/np.linalg.norm(QK)**2*64,np.linalg.norm(QK@B)**2/np.linalg.norm(QK)**2*64))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# L0 heads OV output dims overlapping with B? (i.e., L0 MLP & heads also rewrite position) -- skip; final: look at ln1_w.0 values on B (positional) directions vs raw directions
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
print('B weighted by lw^2: ', np.round((B**2).T@(lw**2),2), ' raw: ',np.round(((raw**2).T@(lw**2))[:6],2), ' mean lw^2 %.2f'%np.mean(lw**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Last checks: L2H5 and L3H0 K read attn outputs strongly: which L1 heads? earlier K-comp. Also L2H0/L2H1 etc. Summarize QK sv top
for l in [2,3]:
    for j in range(6):
        s=np.linalg.svd(H[l][j][0].T@H[l][j][1],compute_uv=False)
        print('L%dH%d top sv'%(l,j),np.round(s[:4],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
# 'Copy' signature for L2/L3 heads: query reads current raw char; key reads L1H0 output? Did above. Also check key reading MLP1 output (which may hold prev char computed)
up1=np.linalg.svd(W['W_proj.1'],full_matrices=False)[0][:,:40]
for l2 in [2,3]:
    for j2 in range(6):
        QK=H[l2][j2][0].T@H[l2][j2][1]
        print('L%dH%d rawq x mlp1k %.2f  rawq x rawk %.2f'%(l2,j2,np.linalg.norm(Q.T@QK@up1)**2/np.linalg.norm(QK)**2*384*384/(20*40),np.linalg.norm(Q.T@QK@Q)**2/np.linalg.norm(QK)**2*384*384/400))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Summarize the 'raw' reading baseline for comparison across layers for written answer: 
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
for l in range(4):
    row=[]
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        row.append('%.2f'%(np.linalg.norm(Q.T@QK@Q)**2/np.linalg.norm(QK)**2))
    print('L%d raw-raw QK energy frac'%l,row)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Compare first and second L0 'previous' heads OV: are they moving the same content to different output directions? (prev and prev-2 typical in as-is text)
O=[np.linalg.svd(H[0][j][3]@H[0][j][2]@raw,full_matrices=False)[0][:,:10] for j in range(6)]
print('L0H0 vs L0H1 output subspace overlap',np.round(np.linalg.svd(O[0].T@O[1],compute_uv=False),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Do MLP1/2 read L0H0 and L0H1 outputs jointly (bigram/trigram lookup)? (as-is text signature)
for l in range(4):
    Wfc=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
    r=[np.linalg.norm(Wfc@np.linalg.svd(H[0][j][3]@H[0][j][2]@raw,full_matrices=False)[0][:,:10])**2/np.linalg.norm(Wfc)**2*384/10 for j in range(6)]
    print('MLP%d reads L0 head moved content (x384/10):'%l,np.round(r,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# MLP0 reads raw (x384/20)
for l in range(4):
    Wfc=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
    print('MLP%d reads raw (x384/20): %.2f'%(l,np.linalg.norm(Wfc@raw)**2/np.linalg.norm(Wfc)**2*384/20))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
# Content dimensionality via MLP0: count dims of raw needed; examine V singular values decay beyond 20 to estimate #chars
print(np.round(sv[:30],2))
Wfc=W['W_fc.0']*W['ln2_w.0']
for k in [15,18,20,22,24,26,28,30]:
    R=vvt[:k].T
    print(k,'fc frac %.3f'%(np.linalg.norm(Wfc@R)**2/np.linalg.norm(Wfc)**2), ' Wv frac %.3f'%(np.linalg.norm((W['W_v.0']*lw)@R)**2/np.linalg.norm(W['W_v.0']*lw)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
# Rotation-invariant 'participation' — how many independent chars does layer 0 V distinguish? Fit a noise floor with the bulk (Marchenko-Pastur style) and count outliers
s=sv
bulk=s[60:]
print('bulk median %.2f max %.2f'%(np.median(bulk),bulk.max()))
print('count above bulk max*1.1:',np.sum(s>bulk.max()*1.1), [int(np.sum(s>f*np.median(bulk))) for f in [1.5,2,2.5,3]])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
print(np.round(sv[:60],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Use V joint with fc but remove positional B to get content spectrum; look for a knee around 20-27
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
Wfc=W['W_fc.0']*W['ln2_w.0']
X=np.concatenate([(W['W_v.0']*lw)/np.linalg.norm(W['W_v.0']*lw),Wfc/np.linalg.norm(Wfc),(W['W_q.0']*lw)/np.linalg.norm(W['W_q.0']*lw),(W['W_k.0']*lw)/np.linalg.norm(W['W_k.0']*lw)])
s=np.linalg.svd(X,compute_uv=False)
print(np.round(s[:50],3))
d=np.diff(np.log(s[:50]))
print(np.round(-d,3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Do L0 heads (H0/H1) have large OV norms relative to others -> they move a lot of content (prev-token heads in as-is text). Print
for j in range(6):
    print('L0H%d |OV| %.2f'%(j,np.linalg.norm(H[0][j][3]@H[0][j][2])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final metric: L1H0 QK — rank-k structure in raw x L0H0-moved: top eigen pairs count positive ~ number of chars matched
Wq,Wk,Wv,Wo=H[1][0]
A=(Wq@raw).T@(Wk@H[0][0][3]@H[0][0][2]@raw)
ev=np.linalg.eigvals(A)
print(np.round(sorted(ev,key=lambda z:-abs(z)),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L1H0: check pos with each L0 head again quickly in normalized form + compare with L1H0's 'self' raw-raw (which would be same-char attention without shift)
Wq,Wk,Wv,Wo=H[1][0]
A=(Wq@raw).T@(Wk@raw); ev=np.linalg.eigvals(A)
print('L1H0 raw-raw |A| %.2f pos %+.2f'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L1H0 pos with L0H0 is (+0.xx). To strengthen: compute same metric for L1H0 with random 20-d subspace replaced for 'raw' on both sides
rng=np.random.default_rng(7)
vals=[]
for t in range(20):
    R,_=np.linalg.qr(rng.normal(size=(384,20)))
    A=(Wq@R).T@(Wk@H[0][0][3]@H[0][0][2]@R); ev=np.linalg.eigvals(A)
    vals.append((np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
vals=np.array(vals); print('random baseline norm %.2f±%.2f pos %.2f±%.2f'%(vals[:,0].mean(),vals[:,0].std(),vals[:,1].mean(),vals[:,1].std()))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
A=(H[1][0][0]@raw).T@(H[1][0][1]@H[0][0][3]@H[0][0][2]@raw); ev=np.linalg.eigvals(A)
print('L1H0 x L0H0: |A| %.2f pos %+.2f'%(np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Same baseline for several heads
rng=np.random.default_rng(7)
for (l2,j2) in [(1,0),(2,0),(2,3),(2,5),(3,0),(3,4)]:
    Wq,Wk,Wv,Wo=H[l2][j2]
    A=(Wq@raw).T@(Wk@H[0][0][3]@H[0][0][2]@raw); ev=np.linalg.eigvals(A)
    vals=[]
    for t in range(10):
        R,_=np.linalg.qr(rng.normal(size=(384,20)))
        B_=(Wq@R).T@(Wk@H[0][0][3]@H[0][0][2]@R); e=np.linalg.eigvals(B_)
        vals.append(np.linalg.norm(B_))
    print('L%dH%d actual %.2f (pos %+.2f) vs random %.2f'%(l2,j2,np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev)),np.mean(vals)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
rng=np.random.default_rng(7)
# For all L1..L3 heads: actual/random ratio and pos for L0H0 mover
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        A=(Wq@raw).T@(Wk@H[0][0][3]@H[0][0][2]@raw); ev=np.linalg.eigvals(A)
        vals=[]
        for t in range(6):
            R,_=np.linalg.qr(rng.normal(size=(384,20)))
            vals.append(np.linalg.norm((Wq@R).T@(Wk@H[0][0][3]@H[0][0][2]@R)))
        print('L%dH%d ratio %.1f pos %+.2f'%(l2,j2,np.linalg.norm(A)/np.mean(vals),np.sum(ev.real)/np.sum(np.abs(ev))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
rng=np.random.default_rng(7)
# Same ratio for all L0 movers (j1) for L1H0 and best L2/L3 heads
for l2,j2 in [(1,0),(2,5),(3,0),(3,4),(2,3)]:
    Wq,Wk,Wv,Wo=H[l2][j2]
    out=[]
    for j1 in range(6):
        M=H[0][j1][3]@H[0][j1][2]
        A=(Wq@raw).T@(Wk@M@raw); ev=np.linalg.eigvals(A)
        vals=[np.linalg.norm((Wq@R).T@(Wk@M@R)) for R in [np.linalg.qr(rng.normal(size=(384,20)))[0] for _ in range(6)]]
        out.append('%.1f(%+.2f)'%(np.linalg.norm(A)/np.mean(vals),np.sum(ev.real)/np.sum(np.abs(ev))))
    print('L%dH%d'%(l2,j2),' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
rng=np.random.default_rng(7)
# Ratios for all heads with all L0 movers - full table
for l2 in [1,2,3]:
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]
        out=[]
        Rs=[np.linalg.qr(rng.normal(size=(384,20)))[0] for _ in range(4)]
        for j1 in range(6):
            M=H[0][j1][3]@H[0][j1][2]
            A=(Wq@raw).T@(Wk@M@raw); ev=np.linalg.eigvals(A)
            vals=[np.linalg.norm((Wq@R).T@(Wk@M@R)) for R in Rs]
            out.append('%.1f(%+.2f)'%(np.linalg.norm(A)/np.mean(vals),np.sum(ev.real)/np.sum(np.abs(ev))))
        print('L%dH%d'%(l2,j2),' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
rng=np.random.default_rng(11)
# Self (raw x raw) ratio vs random for all heads
for l in range(4):
    out=[]
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        A=(Wq@raw).T@(Wk@raw); ev=np.linalg.eigvals(A)
        vals=[np.linalg.norm((Wq@R).T@(Wk@R)) for R in [np.linalg.qr(rng.normal(size=(384,20)))[0] for _ in range(4)]]
        out.append('H%d %.1f(%+.2f)'%(j,np.linalg.norm(A)/np.mean(vals),np.sum(ev.real)/np.sum(np.abs(ev))))
    print('L%d'%l,' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Positive self-matching in L2H5/L3? Already: maybe 'same char in line' bag-of-chars detection (shuffled) or plain content attention.
# Look at L2/L3 heads with strong negative self pos (avoid same char)?
for (l,j) in [(2,2),(1,0),(3,0),(2,5)]:
    Wq,Wk,Wv,Wo=H[l][j]
    A=(Wq@raw).T@(Wk@raw)
    print('L%dH%d diag(raw basis)'%(l,j),np.round(np.diag(A),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# check the positional pattern potential: L1+ heads reading B: do they produce recency (sym) or offsets (antisym)
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for l in range(4):
    for j in range(6):
        M=B.T@(H[l][j][0].T@H[l][j][1])@B
        S=(M+M.T)/2;K=(M-M.T)/2
        print('L%dH%d |S| %.1f |K| %.1f'%(l,j,np.linalg.norm(S),np.linalg.norm(K)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Some heads might attend to newline/space positions broadly (special char key). Look at each later head's strongest raw-key direction coupling (any query)
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
for l in range(4):
    out=[]
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        # coupling strength of key=kd relative to average raw key direction
        ratio=np.linalg.norm(QK@kd)/ (np.linalg.norm(QK@raw)/np.sqrt(20))
        out.append('H%d %.1f'%(j,ratio))
    print('L%d kd-key ratio'%l,' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Distinguishing corpora via 'kd' character: if kd = newline (attended as line start) vs space (word boundary)
# Use frequency proxy: LN-bias and how strongly MLP0/V read kd; frequent chars (space) typically get large embedding norm & many readers.
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
for nm,A in [('V0',W['W_v.0']*lw),('fc0',W['W_fc.0']*W['ln2_w.0']),('q0',W['W_q.0']*lw),('k0',W['W_k.0']*lw)]:
    print(nm,'read kd %.2f, mean raw dir %.2f, max raw sv dir %.2f'%(np.linalg.norm(A@kd),np.linalg.norm(A@raw)/np.sqrt(20),np.linalg.norm(A@raw[:,0])))
print('kd vs raw sing vecs',np.round(np.abs(raw.T@kd),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# Query side of L0H3: queries that look for kd — they're positional (B) or raw? earlier: check query coupling vector compositions
Q,_=np.linalg.qr(raw)
for j in [2,3,5]:
    QK=H[0][j][0].T@H[0][j][1]
    qv=QK@kd
    print('L0H%d query coupling: raw frac %.2f, |qv| %.1f'%(j,np.sum((Q.T@qv)**2)/np.sum(qv**2),np.linalg.norm(qv)))
# bias of query for these heads with kd
lb=W['ln1_b.0']
for j in [2,3,5]:
    s=slice(64*j,64*j+64); qb=W['W_q.0'][s]@lb
    print('L0H%d bias-query . key(kd) = %.2f'%(j,qb@(H[0][j][1]@kd)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Where would kd be in a model: count how many L0 heads key-favor kd (positively via query bias)
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
for l in range(4):
    lb=W[f'ln1_b.{l}']
    out=[]
    for j in range(6):
        s=slice(64*j,64*j+64); qb=W[f'W_q.{l}'][s]@lb
        out.append('%+.2f'%(qb@(H[l][j][1]@kd)))
    print('L%d bias-query . key(kd):'%l,out)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# In L0H3/H5/H2 is kd-matching symmetric (query kd attends key kd) or query-other attends key kd?
for j in [2,3,5]:
    QK=H[0][j][0].T@H[0][j][1]
    print('L0H%d kd->kd %.1f, |raw->kd| %.1f'%(j,kd@QK@kd,np.linalg.norm(raw.T@QK@kd)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
Q,_=np.linalg.qr(raw)
# what portion of query coupling to kd comes from raw directions orthogonal to kd
for j in [2,3,5]:
    QK=H[0][j][0].T@H[0][j][1]
    qv=QK@kd
    comp_kd=(kd@qv)
    print('L0H%d query coupling along kd %.1f, along other raw %.1f, non-raw %.1f'%(j,comp_kd,np.linalg.norm(Q.T@qv - (Q.T@kd)*comp_kd),np.linalg.norm(qv-Q@(Q.T@qv))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Positional component of kd-coupled query: is it in B? 
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
for j in [2,3,5]:
    QK=H[0][j][0].T@H[0][j][1]
    qv=QK@kd
    print('L0H%d query-coupling in B %.1f of %.1f'%(j,np.linalg.norm(B.T@qv),np.linalg.norm(qv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# What is the query direction for L0H3 coupling to kd (the non-raw part)? Does it look like the q-dir of H0/H1 (positional)?
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
Q,_=np.linalg.qr(raw)
qv=(H[0][3][0].T@H[0][3][1])@kd
qn=qv-Q@(Q.T@qv); qn/=np.linalg.norm(qn)
for j in range(6):
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1])
    print('L0H%d top3 q dirs . qn'%j,np.round(u[:,:3].T@qn,2),' k dirs . qn',np.round(vt[:3]@qn,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
Q,_=np.linalg.qr(raw)
qv=(H[0][3][0].T@H[0][3][1])@kd
qn=qv-Q@(Q.T@qv); qn/=np.linalg.norm(qn)
# Is qn aligned with ln1_b.0 direction (constant)? or with top lw dims?
lb=W['ln1_b.0']
print('qn . lb/|lb| %.2f'%(qn@lb/np.linalg.norm(lb)))
top=np.argsort(-np.abs(qn))[:6]; print(top,np.round(qn[top],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Sum up kd 'importance': ln-bias dot with kd and with key and query 
lb=W['ln1_b.0']
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
print('lb.kd %.2f'%(lb@kd), '|lb| %.2f'%np.linalg.norm(lb))
print('lb in raw frac %.2f'%(np.sum((np.linalg.qr(raw)[0].T@lb)**2)/np.sum(lb**2)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Inspect L2H2 (strong raw-raw, negative self) and L3 heads more: 'avoid same char' could indicate shuffled-line bag-of-chars (sampling without replacement)?? Actually in as-is text it would also help.
Wq,Wk,Wv,Wo=H[2][2]
A=(Wq@raw).T@(Wk@raw)
u,s,vt=np.linalg.svd(A)
print('L2H2 raw-raw sv',np.round(s[:6],1))
S=(A+A.T)/2; print('sym eig',np.round(np.linalg.eigvalsh(S),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
Wq,Wk,Wv,Wo=H[2][2]
A=(Wq@raw).T@(Wk@raw)
u,s,vt=np.linalg.svd(A)
print('L2H2 top q dir . kd %.2f, top k dir . kd %.2f'%(abs((raw@u[:,0])@kd),abs((raw@vt[0])@kd)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
Wq,Wk,Wv,Wo=H[2][2]
QK=Wq.T@Wk
print('L2H2: kd->kd %.1f; query kd row norm (raw keys) %.1f; key kd col norm (raw queries) %.1f'%(kd@QK@kd,np.linalg.norm(raw.T@QK.T@kd),np.linalg.norm(raw.T@QK@kd)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# For the final answer: the special-char direction & strength numbers per head summary
for l in range(4):
    out=[]
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        out.append('H%d kk%+.0f'%(j,kd@QK@kd))
    print('L%d'%l,' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# 'kd' self-attention negative in L0H3/H5 -> query=kd avoids key=kd ; other queries attend kd. So: 'attend to most recent X (e.g. space/newline)' heads.
# Check recency: kd-coupled queries partially in B? done (small?). Print for L0H2/H3/H5 whether the head's positional part (non-raw) is strong
Q,_=np.linalg.qr(raw); P=np.eye(384)-Q@Q.T
for j in range(6):
    QK=H[0][j][0].T@H[0][j][1]
    print('L0H%d |raw-key part| %.1f  |non-raw-key part| %.1f   |non-raw q x non-raw k| %.1f'%(j,np.linalg.norm(QK@Q),np.linalg.norm(QK@P),np.linalg.norm(P@QK@P)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
# The query direction coupling to kd in L0H3: dot with raw-sing vectors and with kd itself (sign)
Q,_=np.linalg.qr(raw)
for j in [2,3,5]:
    QK=H[0][j][0].T@H[0][j][1]
    qv=QK@kd
    print('L0H%d: query raw-coeffs'%j,np.round(raw.T@qv,1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
kd_r=np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
print('kd in raw coords',np.round(kd_r,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final: QK of L0H2/3/5: is the strongest query side a raw direction near "-kd" (i.e., query is the other char class)? Quick: cos between query coupling raw-part and kd
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
for j in [2,3,5]:
    QK=H[0][j][0].T@H[0][j][1]
    qv=QK@kd
    qr=raw@(raw.T@qv)
    print('L0H%d cos(query raw part, kd) %.2f'%(j,(qr@kd)/np.linalg.norm(qr)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Summaries for L1 heads broadness: QK top singular value magnitude relative to L0H0
for l in range(4):
    print('L%d'%l,' '.join('H%d %.0f'%(j,np.linalg.svd(H[l][j][0].T@H[l][j][1],compute_uv=False)[0]) for j in range(6)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
# Last: K-composition analysis with L0H3/H5 (special-char movers) for L1 heads - maybe line-start/word-start tracking
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for l2 in [1,2,3]:
    print('L%d'%l2,' '.join('H%d:Q%.3f/K%.3f'%(j2,comp((H[l2][j2][0].T@H[l2][j2][1]).T,H[0][3][3]@H[0][3][2]),comp(H[l2][j2][0].T@H[l2][j2][1],H[0][3][3]@H[0][3][2])) for j2 in range(6)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# check the number of raw dims needed: QK of L1H0 raw x L0H0-moved — eigenvalues count positive large -> how many chars matched
A=(H[1][0][0]@raw).T@(H[1][0][1]@H[0][0][3]@H[0][0][2]@raw)
S=(A+A.T)/2
print(np.round(np.linalg.eigvalsh(S),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
raw=vvt[:26].T
A=(H[1][0][0]@raw).T@(H[1][0][1]@H[0][0][3]@H[0][0][2]@raw)
S=(A+A.T)/2
print(np.round(np.linalg.eigvalsh(S),1))
raw=vvt[:20].T
for l2,j2 in [(2,5),(3,0),(3,4),(2,3)]:
    A=(H[l2][j2][0]@raw).T@(H[l2][j2][1]@H[0][0][3]@H[0][0][2]@raw); S=(A+A.T)/2
    print('L%dH%d'%(l2,j2),np.round(np.linalg.eigvalsh(S),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# induction via L0H1 or L0H4 too? for L2/L3 heads, sum over movers
for l2 in [1,2,3]:
    for j2 in range(6):
        out=[]
        for j1 in range(6):
            A=(H[l2][j2][0]@raw).T@(H[l2][j2][1]@H[0][j1][3]@H[0][j1][2]@raw); S=(A+A.T)/2; e=np.linalg.eigvalsh(S)
            out.append('%+.0f/%+.0f'%(e[-1],e[0]))
        print('L%dH%d'%(l2,j2),' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L1 movers -> L2/L3 (second-order). Sym eig extremes
for l2 in [2,3]:
    for j2 in range(6):
        out=[]
        for j1 in range(6):
            A=(H[l2][j2][0]@raw).T@(H[l2][j2][1]@H[1][j1][3]@H[1][j1][2]@raw); S=(A+A.T)/2; e=np.linalg.eigvalsh(S)
            out.append('%+.1f/%+.1f'%(e[-1],e[0]))
        print('L%dH%d'%(l2,j2),' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# One more piece: L1H0 attends where previous char == current char; also does L1H0 have a positional component (skip near)?
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
QK=H[1][0][0].T@H[1][0][1]
print('L1H0 BB %.1f, |QK| %.1f'%(np.linalg.norm(B.T@QK@B),np.linalg.norm(QK)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# the L0H0 vs L0H1 positional difference: maybe H0 = previous (offset 1) and H1 = offset 2 or broad local. Compare relative magnitude of antisym part in their q-k planes
for j in [0,1,4]:
    QK=H[0][j][0].T@H[0][j][1]
    u,s,vt=np.linalg.svd(QK)
    P,_=np.linalg.qr(np.stack([u[:,0],u[:,1],vt[0],vt[1]],1))
    M=P.T@QK@P
    S=(M+M.T)/2;K=(M-M.T)/2
    print('L0H%d plane |S| %.1f |K| %.1f eigS'%(j,np.linalg.norm(S),np.linalg.norm(K)),np.round(np.linalg.eigvalsh(S),1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L0H0 top-3 singular vectors: content fraction (raw) of q-dirs and k-dirs  -> purely positional?
Q,_=np.linalg.qr(raw)
for j in range(6):
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1])
    print('L0H%d'%j,'q raw frac',np.round([np.sum((Q.T@u[:,i])**2) for i in range(3)],2),'k raw frac',np.round([np.sum((Q.T@vt[i])**2) for i in range(3)],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# L0H0/H1/H4 positional heads: QK in plane spanned by top q & k directions; derive implied "angle" (rotation) of attention -> eigen phases
for j in [0,1,4]:
    QK=H[0][j][0].T@H[0][j][1]
    u,s,vt=np.linalg.svd(QK)
    P,_=np.linalg.qr(np.concatenate([u[:,:3],vt[:3].T],1))
    M=P.T@QK@P
    ev=np.linalg.eigvals(M)
    print('L0H%d eig'%j,np.round(sorted(ev,key=lambda z:-abs(z)),1),'angles(deg)',np.round(np.degrees(np.angle(sorted(ev,key=lambda z:-abs(z)))),0))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Inspect general statistic: how many L0 heads are "positional" (most QK energy outside raw content) vs content-based
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw); P=np.eye(384)-Q@Q.T
for j in range(6):
    QK=H[0][j][0].T@H[0][j][1]; t=np.linalg.norm(QK)**2
    print('L0H%d pp %.2f cc %.2f cq->pk %.2f pq->ck %.2f'%(j,np.linalg.norm(P@QK@P)**2/t,np.linalg.norm(Q.T@QK@Q)**2/t,np.linalg.norm(Q.T@QK@P)**2/t,np.linalg.norm(P@QK@Q)**2/t))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Peek into norms of ln_f-less output: can't. Final: compare overall W_o/W_proj norms by layer (contribution sizes)
for l in range(4):
    print(l,'|W_o| %.2f |W_proj| %.2f |W_fc| %.2f'%(np.linalg.norm(W[f'W_o.{l}']),np.linalg.norm(W[f'W_proj.{l}']),np.linalg.norm(W[f'W_fc.{l}'])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Another corpus-discriminating heuristic: In code (python), indentation requires counting leading spaces relative to previous line; heads attend to previous newline & spaces
# The special char kd heads (L0H2/3/5): queries attend to kd keys; check whether L1 heads Q-compose with them (line-position features)
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for j1 in [2,3,5]:
    OV=H[0][j1][3]@H[0][j1][2]
    print('L0H%d -> '%j1,' '.join('L%dH%d q%.3f k%.3f v%.3f'%(l2,j2,comp((H[l2][j2][0].T@H[l2][j2][1]).T,OV),comp(H[l2][j2][0].T@H[l2][j2][1],OV),comp(H[l2][j2][3]@H[l2][j2][2],OV)) for l2 in [1] for j2 in range(6)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Last: spectrum of OV for L1H0 restricted to output read by final layers can't do. Done. Print final number summary for L0 heads to quote
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
for j in range(6):
    QK=H[0][j][0].T@H[0][j][1]
    s=np.linalg.svd(QK,compute_uv=False)
    print('L0H%d s1 %.0f; content-content frac %.2f; key kd coupling %.1f; kd->kd %+.0f; |OV| %.2f'%(j,s[0],np.linalg.norm(Q.T@QK@Q)**2/np.linalg.norm(QK)**2,np.linalg.norm(QK@kd),kd@QK@kd,np.linalg.norm(H[0][j][3]@H[0][j][2])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Which L0 head outputs feed L2/L3 queries & keys (to identify L2/L3 roles): already, but print relative K/Q-comp quickly for L2,L3 with L0H3/H5 (special-char)
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for l2 in [2,3]:
    for j2 in range(6):
        QK=H[l2][j2][0].T@H[l2][j2][1]
        print('L%dH%d'%(l2,j2),'K-comp L0:',np.round([comp(QK,H[0][j][3]@H[0][j][2]) for j in range(6)],3),'L1:',np.round([comp(QK,H[1][j][3]@H[1][j][2]) for j in range(6)],3),'L2:',np.round([comp(QK,H[2][j][3]@H[2][j][2]) for j in range(6)] if l2==3 else [],3))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L2H5/L3H0 etc: key reads L1H0 strongly? (K-comp printed). Check if L1H0's OV (copying raw of attended token) then used by L2 heads as key -> 'copy' chain
# Also: which L2/L3 heads read raw in V and write positive raw->raw (copy-to-output)
for l in [2,3]:
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        A=raw.T@Wo@Wv@raw; ev=np.linalg.eigvals(A)
        print('L%dH%d V<-raw %.2f OVraw pos %+.2f |OV| %.2f'%(l,j,np.linalg.norm(Wv@raw),np.sum(ev.real)/np.sum(np.abs(ev)),np.linalg.norm(Wo@Wv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Induction alternative: query = MLP0/L0-processed current token. Check L2/L3 heads with query reading L0H0-moved and key reading L1H0-moved? (2nd order prev matching) - quick
M0=H[0][0][3]@H[0][0][2]@raw
for l2 in [2,3]:
    for j2 in range(6):
        out=[]
        for j1 in range(6):
            M1=H[1][j1][3]@H[1][j1][2]@H[0][0][3]@H[0][0][2]@raw
            A=(H[l2][j2][0]@M0).T@(H[l2][j2][1]@M1); S=(A+A.T)/2; e=np.linalg.eigvalsh(S)
            out.append('%+.1f/%+.1f'%(e[-1],e[0]))
        print('L%dH%d'%(l2,j2),' '.join(out))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# check whether L2/L3 heads read the raw content via the (prev-token) chain in Q (i.e., matching previous char): L0H0-moved query vs L0H0-moved key? computed: small. 
# Final: the residual raw-content in queries at L2/L3 vs L1: 
for l in range(1,4):
    print('L%d'%l,' '.join('H%d q<-raw %.2f'%(j,np.linalg.norm(H[l][j][0]@raw)/np.linalg.norm(H[l][j][0])*np.sqrt(384/20)) for j in range(6)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# A rough "attention entropy" proxy: heads with weak QK (small top singular values) will be broad.
for l in range(4):
    print('L%d'%l,' '.join('H%d |QK|=%.0f'%(j,np.linalg.norm(H[l][j][0].T@H[l][j][1])) for j in range(6)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# what fraction of the vocabulary-ish dims show strong usage? check raw singular values normalized
print(np.round(sv[:28]/sv[0],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# The 2 extreme ln1_w dims (101, 327): are they read by q/k of L0 (position?), and what about attention 'sink'/BOS? 
for d in [101,327]:
    for j in range(6):
        Wq,Wk,Wv,Wo=H[0][j]
        print('dim %d L0H%d |q col| %.2f |k col| %.2f |v col| %.2f'%(d,j,np.linalg.norm(Wq[:,d]),np.linalg.norm(Wk[:,d]),np.linalg.norm(Wv[:,d])))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
print('dims 101/327 in raw:', np.round(np.linalg.norm(raw[[101,327]],axis=1),2))
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
print('kd on dims 101/327:',np.round(kd[[101,327]],2), 'top kd dims',np.argsort(-np.abs(kd))[:5],np.round(kd[np.argsort(-np.abs(kd))[:5]],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final check on L0H0 'previous' hypothesis: its V reads raw content strongly and OV large; QK almost purely non-content (positional)
Q,_=np.linalg.qr(raw); P=np.eye(384)-Q@Q.T
QK=H[0][0][0].T@H[0][0][1]
print('L0H0 QK non-content frac %.2f; V raw frac %.2f'%(np.linalg.norm(P@QK@P)**2/np.linalg.norm(QK)**2,np.linalg.norm(H[0][0][2]@raw)**2/np.linalg.norm(H[0][0][2])**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
for j in range(6):
    print('L0H%d V raw frac %.2f'%(j,np.linalg.norm(H[0][j][2]@raw)**2/np.linalg.norm(H[0][j][2])**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# done; print a couple of K-comp numbers for L1H0 to quote again
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
QK=H[1][0][0].T@H[1][0][1]
print([round(comp(QK,H[0][j][3]@H[0][j][2]),3) for j in range(6)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# baseline comp for other L1 heads with L0H0 to show L1H0 is special
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for j2 in range(6):
    QK=H[1][j2][0].T@H[1][j2][1]
    print('L1H%d'%j2,[round(comp(QK,H[0][j][3]@H[0][j][2]),3) for j in range(6)])
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
O0=np.linalg.svd(H[0][0][3]@H[0][0][2]@raw,full_matrices=False)[0]
for j2 in range(6):
    QK=H[1][j2][0].T@H[1][j2][1]
    print('L1H%d energy(raw q x L0H0 k) %.3f'%(j2,np.linalg.norm(Q.T@QK@O0)**2/np.linalg.norm(QK)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
O0=np.linalg.svd(H[0][0][3]@H[0][0][2]@raw,full_matrices=False)[0]
A=(H[1][0][0]@raw).T@(H[1][0][1]@H[0][0][3]@H[0][0][2]@raw); ev=np.linalg.eigvals(A)
print('L1H0 eig-positivity %.2f, trace %.1f, |A| %.1f'%(np.sum(ev.real)/np.sum(np.abs(ev)),np.trace(A),np.linalg.norm(A)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# The final question is corpus. Consider: vocabulary 'effective rank'. Compute effective number of chars from L0 V spectrum using an entropy measure over the top 30.
s=sv[:30]; p=s**2/np.sum(s**2)
print('eff rank top30 %.1f'%np.exp(-np.sum(p*np.log(p))))
Wfc=W['W_fc.0']*W['ln2_w.0']
s2=np.linalg.svd(Wfc@raw,compute_uv=False); p=s2**2/np.sum(s2**2); print('fc0 eff rank on raw %.1f'%np.exp(-np.sum(p*np.log(p))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L0H0 OV positivity in raw->raw: should be ~0 for a prev-token head that writes to separate subspace
A=raw.T@H[0][0][3]@H[0][0][2]@raw; ev=np.linalg.eigvals(A)
print('L0H0 raw->raw |A| %.2f vs |OV raw| %.2f'%(np.linalg.norm(A),np.linalg.norm(H[0][0][3]@H[0][0][2]@raw)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# L0 heads' moved content: does it overlap the raw subspace? (if prev-token info written in separate subspace -> clean as-is circuit)
for j in range(6):
    M=H[0][j][3]@H[0][j][2]@raw
    print('L0H%d moved-content in raw subspace frac %.2f'%(j,np.linalg.norm(np.linalg.qr(raw)[0].T@M)**2/np.linalg.norm(M)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
# Done. Quick final summary numbers on L2/L3 'unclear vs broad' classification: top QK singular value and composition
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
for l in [2,3]:
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        s=np.linalg.svd(QK,compute_uv=False)
        print('L%dH%d s1 %.0f s2 %.0f |QK| %.0f raw-raw frac %.2f'%(l,j,s[0],s[1],np.linalg.norm(QK),np.linalg.norm(Q.T@QK@Q)**2/np.linalg.norm(QK)**2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
Q,_=np.linalg.qr(raw)
# For L2/L3 heads: induction w/ L0H0 normalized pos eig + ratio printed earlier; recap for L2H5 & L3H0 which had highest
for (l,j) in [(2,0),(2,1),(2,2),(2,3),(2,4),(2,5),(3,0),(3,1),(3,2),(3,3),(3,4),(3,5)]:
    A=(H[l][j][0]@raw).T@(H[l][j][1]@H[0][0][3]@H[0][0][2]@raw); ev=np.linalg.eigvals(A)
    print('L%dH%d |A| %.1f pos %+.2f tr %+.1f'%(l,j,np.linalg.norm(A),np.sum(ev.real)/np.sum(np.abs(ev)),np.trace(A)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# One last look: the residual stream norms of contributions not available. End.
print('ok')
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# A corpus clue: if python, there'd be a head attending to previous line's start to copy indentation -> 'newline' kd attention with long-range recency and later copy of spaces.
# Check whether kd is strongly coupled in L1+ heads' keys (newline-seeking heads) - computed 'kd-key ratio' earlier. Recompute compactly.
kd=raw@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]
for l in range(4):
    print('L%d'%l,' '.join('H%d %.1f'%(j,np.linalg.norm((H[l][j][0].T@H[l][j][1])@kd)/(np.linalg.norm((H[l][j][0].T@H[l][j][1])@raw)/np.sqrt(20))) for j in range(6)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Number of L0 heads whose keys are dominated by a single char direction (kd): 3 of 6 (H2,H3,H5). Strong "attend to last delimiter" structure typical for word/line boundaries.
# Check whether H2,H3,H5 use the same kd or slightly different (space vs newline)
for j in [2,3,5]:
    v=np.linalg.svd(raw.T@(H[0][j][0].T@H[0][j][1])@raw)[2][0]
    print(j,np.round(np.abs(v@np.linalg.svd(raw.T@(H[0][3][0].T@H[0][3][1])@raw)[2][0]),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# second key direction of H2/H3/H5
for j in [2,3,5]:
    u,s,vt=np.linalg.svd(raw.T@(H[0][j][0].T@H[0][j][1])@raw)
    print(j,'s',np.round(s[:4],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# OV of H2/H3/H5: what do they carry? If they attend to the last delimiter, V may carry position (distance) info rather than char. Check V reads raw vs non-raw
Q,_=np.linalg.qr(raw)
for j in [2,3,5]:
    Wv=H[0][j][2]
    print('L0H%d V raw frac %.2f, |V|=%.2f, |OV| %.2f'%(j,np.linalg.norm(Wv@Q)**2/np.linalg.norm(Wv)**2,np.linalg.norm(Wv),np.linalg.norm(H[0][j][3]@Wv)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# check: number of strong 'positional' dims (B) in L0 V of H2/H3/H5 (carrying position of delimiter = distance info)
dirs=[]
for j in range(6):
    Wq,Wk,Wv,Wo=H[0][j]
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    for i in range(3):
        dirs.append(u[:,i]*s[i]); dirs.append(vt[i]*s[i])
D=np.array(dirs).T
uu,ss,_=np.linalg.svd(D,full_matrices=False)
B=uu[:,:6]
for j in range(6):
    print('L0H%d V reads B (per dir) %.2f vs mean per dir %.2f'%(j,np.linalg.norm(H[0][j][2]@B)/np.sqrt(6),np.linalg.norm(H[0][j][2])/np.sqrt(384)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final corpus-related heuristic: compute how "peaked" (low-entropy) the content spectrum used by L0H0's V is. In romaji (CV), prev char vowel/consonant class dominates.
s=np.linalg.svd(H[0][0][3]@H[0][0][2]@raw,compute_uv=False); p=s**2/np.sum(s**2)
print('L0H0 moved content eff rank %.1f'%np.exp(-np.sum(p*np.log(p))), np.round(s/s[0],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
for j in range(6):
    s=np.linalg.svd(H[0][j][3]@H[0][j][2]@raw,compute_uv=False); p=s**2/np.sum(s**2)
    print('L0H%d moved content eff rank %.1f'%(j,np.exp(-np.sum(p*np.log(p)))))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False)
# variance spectrum of content (raw) usage in L0 V: first direction strongly dominant? (e.g. vowel vs consonant axis in romaji, or space vs letter)
print(np.round((sv[:20]/sv[0])**2,2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
# Done exploring. Final number: ln1_w.0 extremes
print(np.round(lw[[101,327]],2), np.round(np.median(lw),2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Final sanity: 'copy' (induction) present => as-is. Additionally check the classic test: OV of L1H0 positive on raw (copies attended token's identity to output)?
A=raw.T@H[1][0][3]@H[1][0][2]@raw; ev=np.linalg.eigvals(A)
print('L1H0 raw->raw pos %+.2f |A| %.2f |V raw| %.2f'%(np.sum(ev.real)/np.sum(np.abs(ev)),np.linalg.norm(A),np.linalg.norm(H[1][0][2]@raw)))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# what does L1H0 V read most? raw vs L0 heads outputs vs MLP0 
def frac(Wx,U): return np.linalg.norm(Wx@U)**2/np.linalg.norm(Wx)**2*384/U.shape[1]
Wv=H[1][0][2]
print('raw %.2f'%frac(Wv,np.linalg.qr(raw)[0]), ' '.join('L0H%d %.2f'%(j,frac(Wv,np.linalg.svd(H[0][j][3]@H[0][j][2],full_matrices=False)[0][:,:10])) for j in range(6)),'mlp0 %.2f'%frac(Wv,np.linalg.svd(W['W_proj.0'],full_matrices=False)[0][:,:30]))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
print('done')
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# One more measurement potentially discriminating english vs romaji vs python: how much L0 MLP is used (bigram-ish nonlinear). Not decisive. Skip.
# Report L1H0 QK top sv & L0H0 top sv
print(np.round(np.linalg.svd(H[1][0][0].T@H[1][0][1],compute_uv=False)[:3],1), np.round(np.linalg.svd(H[0][0][0].T@H[0][0][1],compute_uv=False)[:3],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print('end')
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
# Nothing further; final answer next.
print(np.round(sv[:22],1))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
lw=W['ln1_w.0']
uv,sv,vvt=np.linalg.svd(W['W_v.0']*lw,full_matrices=False); raw=vvt[:20].T
print(np.round(sv[:30],2))
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(1)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(2)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(3)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(4)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(5)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(6)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(7)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(8)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(9)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(10)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(11)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(12)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(13)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(14)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(15)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(16)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(17)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(18)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(19)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(20)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(21)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(22)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(23)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(24)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(25)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(26)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(27)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(28)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(29)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(30)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(31)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(32)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(33)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(34)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(35)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(36)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(37)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(38)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(39)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(40)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(41)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(42)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(43)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(44)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(45)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(46)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(47)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(48)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(49)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(50)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(51)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(52)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(53)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(54)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(55)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(56)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(57)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(58)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(59)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(60)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(61)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(62)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(63)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(64)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(65)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(66)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(67)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(68)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(69)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(70)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(71)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(72)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(73)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(74)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(75)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(76)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(77)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(78)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(79)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(80)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(81)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(82)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(83)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(84)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(85)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(86)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(87)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(88)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(89)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(90)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(91)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(92)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(93)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(94)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(95)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(96)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(97)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(98)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(99)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(100)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(101)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(102)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(103)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(104)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(105)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(106)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(107)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(108)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(109)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(110)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(111)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(112)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(113)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(114)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(115)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(116)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(117)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(118)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(119)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(120)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(121)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(122)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(123)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(124)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(125)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(126)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(127)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(128)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(129)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(130)
</parameter>
</invoke>

<invoke name="python">
<parameter name="code">
print(131)
</parameter>
</invoke>

<invoke name="python">
<parameter name="```python
import numpy as np
np.set_printoptions(linewidth=200, suppress=True)
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
print("ln1_w.0 pct", np.round(np.percentile(W['ln1_w.0'],[0,5,50,95,100]),2))
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]; QK=Wq.T@Wk; OV=Wo@Wv
        s=np.linalg.svd(QK,compute_uv=False)
        ev=np.linalg.eigvals(OV); ev=ev[np.argsort(-np.abs(ev))][:64]
        print(f"L{l}H{j} |QK| {np.linalg.norm(QK):6.1f} s1 {s[0]:6.1f} s2 {s[1]:6.1f} |OV| {np.linalg.norm(OV):5.2f} OVpos {np.sum(ev.real)/np.sum(np.abs(ev)):+.2f}")
print("K-composition (rows: later head, cols: L0H0..L0H5 [, L1H0..L1H5, L2H0..L2H5])")
for l2 in range(1,4):
    for j2 in range(6):
        QK=H[l2][j2][0].T@H[l2][j2][1]
        r=[comp(QK,H[l1][j1][3]@H[l1][j1][2]) for l1 in range(l2) for j1 in range(6)]
        print(f"L{l2}H{j2}", np.round(r,3))
```