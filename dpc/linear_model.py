"""Identified linear model (one level lag, 3 input lags: identified integrator-delay form) of the four end levels, from the same 7000 training samples as the operator,
and economic MPC on it (same cost, tariff, observer idea and solver as MPC_TOU)."""
import numpy as np, sys, os
from scipy.optimize import minimize
from eval_closed import MPC_TOU
LAG=3; A_POOL=np.array([393544.,411067.,449160.,450449.])
def pool_dem(S):
    off=np.array([0,1,2,3,3]) if OFF is None else OFF
    L=np.array([14.2,14.1,14.2,14.1]); d=np.zeros(S.shape[:-1]+(4,))
    for i in range(5): d[...,off[i]]+=S[...,i]
    return d+6*L/L.sum()
OFF=None
def fit():
    global OFF
    import surrogate as SS, torch
    g=SS.FlowGeometry(); OFF=g.offpool.numpy(); en=g.end_nodes.numpy()
    D=[np.load(f) for f in ('data/f_a.npz','data/f_b.npz')]; c=lambda k:np.concatenate([d[k] for d in D])
    y=np.concatenate([c('h0')[:,None][:,:,en],c('H')[:,:,en]],1)-5; U=c('U'); d=pool_dem(c('S'))
    perm=torch.randperm(8000,generator=torch.Generator().manual_seed(1)).numpy(); tr,te=perm[1000:],perm[:1000]
    X=[];Y=[]
    for k in range(LAG-1,24):
        X.append(np.concatenate([y[tr,k-i] for i in range(LAG)]+[U[tr,k-i] for i in range(LAG)]+[d[tr,k-i] for i in range(LAG)]+[np.ones((len(tr),1))],1)); Y.append(y[tr,k+1]-y[tr,k])
    X=np.concatenate(X);Y=np.concatenate(Y); mu=X.mean(0);sd=X.std(0);sd[-1]=1;mu[-1]=0
    sd[sd<1e-9]=1; Z=(X-mu)/sd; Z[:,4:4*LAG]=0; W=np.linalg.solve(Z.T@Z+1e-6*len(Z)*np.eye(Z.shape[1]),Z.T@Y); th=(W.T/sd); th[:,-1]-=(W.T*(mu/sd)).sum(1)
    # open-loop test from k=2 to 24
    yh=[y[te,0],y[te,1],y[te,2]]; E=[]
    for k in range(2,24):
        x=np.concatenate([yh[k-i] for i in range(LAG)]+[U[te,k-i] for i in range(LAG)]+[d[te,k-i] for i in range(LAG)]+[np.ones((len(te),1))],1); yh.append(yh[k]+x@th.T); E.append(yh[-1]-y[te,k+1])
    E=np.array(E); print('ARX open-loop end RMSE cm',100*np.sqrt((E**2).mean()),'1-step',100*np.sqrt((E[0]**2).mean()),'last',100*np.sqrt((E[-1]**2).mean()))
    np.savez('networks/arx.npz',th=th,off=OFF)
class MPC_ARX(MPC_TOU):
    name="MPC_ARX"
    def __init__(s,**k): super().__init__(**k); z=np.load('networks/arx.npz'); s.th=z['th']; s.hy=[]; s.hu=[]; s.hd=[]
    def _build(s):
        N=s.N;L=LAG;T=s.th;Ay=[T[:,4*i:4*i+4].copy() for i in range(L)];Ay[0]=Ay[0]+np.eye(4);Bu=[T[:,4*L+5*i:4*L+5*i+5] for i in range(L)];Bd=[T[:,9*L+4*i:9*L+4*i+4] for i in range(L)]
        s.Ay,s.Bu,s.Bd,s.c0=Ay,Bu,Bd,T[:,-1]
        G=np.zeros((N,4,N,5))
        for q in range(N):
            for k in range(q,N):
                M=np.zeros((4,5))
                if k-q<L: M=M+Bu[k-q]
                for i in range(L):
                    if k-1-i>=q: M=M+Ay[i]@G[k-1-i,:,q]
                G[k,:,q]=M
        s.G=G.reshape(4*N,5*N)
    def free(s,y0,Dt,up):
        N=s.N;hy=(s.hy+[y0])[-LAG:]; hy=[hy[0]]*(LAG-len(hy))+hy; hu=[np.asarray(a) for a in s.hu[-(LAG-1):]]; hu=[up]*(LAG-1-len(hu))+hu; hd=s.hd[-(LAG-1):]; hd=[Dt[0]]*(LAG-1-len(hd))+hd
        Y=list(hy);U=hu;Dl=list(hd)+list(Dt);n=LAG-1;out=[]
        for k in range(N):
            y=s.c0.copy()
            for i in range(LAG):
                y=y+s.Ay[i]@Y[-1-i]+s.Bd[i]@Dl[n+k-i]
                if n+k-i<n: y=y+s.Bu[i]@U[n+k-i]
            Y.append(y);out.append(y)
        return np.array(out)
    def solve(s,y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev):
        if not hasattr(s,'G'): s._build()
        up=np.r_[Qp_prev,gate_prev,tail_prev]
        if s.freeze: s.hy,s.hu,s.hd=[],[],[]; return super().solve(y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev)
        if s.fix0 is not None and s.hy: s.hy.pop(); s.hd.pop()      # second solve of the same hour
        N=s.N;yr=s.yref_now();Dt=D+dhat
        F=s.free(y0-yr,Dt,up)
        def fun(x):
            U=x.reshape(N,5);e=F+(s.G@x).reshape(N,4);b=np.sign(e)*np.maximum(abs(e)-s.band,0)
            J=s.w_y*(e**2).sum()+s.w_band*(b**2).sum();g=(s.G.T@(2*s.w_y*e+2*s.w_band*b).ravel()).reshape(N,5)
            t=U[:,4]-tail_s;J+=s.w_tail*(t**2).sum();g[:,4]+=2*s.w_tail*t;ce,dc=s.energy_cost(U[:,0],Yhead);J+=ce.sum();g[:,0]+=dc
            dU=np.diff(np.vstack([up,U]),axis=0);J+=s.w_du*(dU**2).sum();h=2*s.w_du*dU
            if s.w_ramp: r=np.sign(dU[:,0])*np.maximum(abs(dU[:,0])-15.,0);J+=s.w_ramp*(r**2).sum();h[:,0]+=2*s.w_ramp*r
            g+=h;g[:-1]-=h[1:]
            return J,g.ravel()
        bd=([(0,s.Qmax)]+[(0,140)]*3+[(0,60)])*N
        if s.fix0 is not None: bd[0]=(s.fix0,s.fix0)
        R=minimize(fun,Uinit.ravel(),jac=True,method='L-BFGS-B',bounds=bd,options=dict(maxiter=300)); U=R.x.reshape(N,5)
        s.hy.append(y0-yr); s.hd.append(Dt[0]); s._e1=(F+(s.G@R.x).reshape(N,4))[0]; s._u0=U[0].copy()
        return U,R
    def act(s,info):
        o=super().act(info)
        if not s.freeze and s.hy:
            u=np.r_[o['Qp'],o['gate_Q'],o['tail_Q']]; s.y_pred=s.yref_now()+s._e1+s.Bu[0]@(u-s._u0); s.hu.append(u)
        return o
if __name__=='__main__': fit()
