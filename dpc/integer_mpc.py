"""Integer-aware MPC. Same model, cost and tariff as MPC_TOU, pump flow = 15*m, |dm|<=1, start penalty as in DPC training.
Step 1: MILP with tangent (outer) approximation of the convex quadratics (HiGHS). Step 2: pump plan fixed, gates by L-BFGS-B with exact cost."""
import numpy as np, time, scipy.sparse as sp, highspy
from scipy.optimize import milp, LinearConstraint, Bounds
from eval_closed import MPC_TOU
QU=15.
class MIMPC(MPC_TOU):
    name="MPC_int"; arx=False
    def __init__(s,w_start=100.,tl=5.,NI=12,**k): super().__init__(**k); s.w_start=w_start; s.tl=tl; s.NI=NI; s.times=[]; s.gaps=[]
    def solve(s,y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev):
        m0=int(round(Qp_prev/QU))
        if s.freeze:
            U,r=MPC_TOU.solve(s,y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev); U[0,0]=QU*np.clip(round(U[0,0]/QU),m0-1,m0+1); return U,r
        t0=time.time(); N=s.N; kdt=s.dtc/s.A; Dt=D+dhat; e0=y0-s.yref_now(); Mx=int(s.Qmax//QU)
        qs=np.arange(Mx+1)*QU; ce=np.array([MPC_TOU.energy_cost(s,np.full(N,q),Yhead)[0] for q in qs]).T; dc=np.diff(ce,axis=1)  # convex increments
        # vars per step: z[Mx] increments, g[4], e[4], ce_[4] level cost, mv[4] gate move cost, te tail cost, st start
        nz=Mx; n1=nz+4+4+4+4+1+1; n=n1*N; ix=lambda k,o:k*n1+o; O=dict(g=nz,e=nz+4,c=nz+8,v=nz+12,t=nz+16,s=nz+17)
        c=np.zeros(n);lb=np.zeros(n);ub=np.full(n,np.inf);it=np.zeros(n); r=[];cc=[];v=[];lo=[];hi=[];nr=0
        def row(T,l,h):
            nonlocal nr
            for a,b in T: r.append(nr);cc.append(a);v.append(b)
            lo.append(l);hi.append(h);nr+=1
        lev=np.array([-.3,-.25,-.2,-.17,-.15,-.135,-.12,-.1,-.08,-.06,-.045,-.03,-.015,0,.015,.03,.045,.06,.08,.1,.12,.135,.15,.17,.2,.25,.3])
        f=lambda e:s.w_y*e*e+s.w_band*np.maximum(abs(e)-s.band,0)**2; df=lambda e:2*s.w_y*e+2*s.w_band*np.sign(e)*np.maximum(abs(e)-s.band,0)
        mvp=np.array([-30,-20,-12,-7,-3,0,3,7,12,20,30.]); tlp=np.array([-10,-6,-3,-1.5,-.5,0,.5,1.5,3,6,10.]); gp=np.r_[gate_prev,tail_prev]
        for k in range(N):
            for i in range(nz): c[ix(k,i)]=s.w_energy*dc[k,i]; ub[ix(k,i)]=1; it[ix(k,i)]=1 if k<s.NI else 0
            for j in range(4):
                ub[ix(k,O['g']+j)]=140 if j<3 else 60; lb[ix(k,O['e']+j)]=-3; ub[ix(k,O['e']+j)]=3; c[ix(k,O['c']+j)]=1; c[ix(k,O['v']+j)]=1
            c[ix(k,O['t'])]=1; c[ix(k,O['s'])]=s.w_start+2*s.w_du*QU*QU     # |dm|<=1 so (15 dm)^2 = 225|dm| = 225(2 st - dm)
            for i in range(nz): c[ix(k,i)]-= s.w_du*QU*QU*(1 if k==N-1 else 0)
            Z=[(ix(k,i),1.) for i in range(nz)]; Zp=[(ix(k-1,i),-1.) for i in range(nz)] if k else []; q=0 if k else m0
            row(Z+Zp,q-1,q+1); row([(ix(k,O['s']),1.)]+[(a,-b) for a,b in Z+Zp],-q,np.inf)
            for i in range(nz-1): row([(ix(k,i),1.),(ix(k,i+1),-1.)],0,np.inf)
            for j in range(4):
                if s.arx:                          # identified integrator-delay model: e_k = sum Ay_i e_{k-1-i} + sum Bu_i u_{k-i} + F0_k
                    T=[(ix(k,O['e']+j),1.)]; b=s.F0[k,j]; W={}
                    if k: T+=[(ix(k-1,O['e']+l),-s.Ay[0][j,l]) for l in range(4)]
                    for i in range(min(3,k+1)):
                        T+=[(ix(k-i,q),-s.Bu[i][j,0]*QU) for q in range(nz)]+[(ix(k-i,O['g']+l),-s.Bu[i][j,1+l]) for l in range(4)]
                    row(T,b,b)
                else:
                  T=[(ix(k,O['e']+j),1.),(ix(k,O['g']+j),kdt[j])]; b=-kdt[j]*Dt[k,j]
                  if j==0: T+=[(ix(k,i),-kdt[j]*QU) for i in range(nz)]
                  else: T.append((ix(k,O['g']+j-1),-kdt[j]))
                  if k: T.append((ix(k-1,O['e']+j),-1.))
                  else: b+=e0[j]
                  row(T,b,b)
                for p in lev: row([(ix(k,O['c']+j),1.),(ix(k,O['e']+j),-df(p))],f(p)-df(p)*p,np.inf)
                for p in mvp:
                    T=[(ix(k,O['v']+j),1.),(ix(k,O['g']+j),-2*s.w_du*p)]; b=-s.w_du*p*p
                    if k: T.append((ix(k-1,O['g']+j),2*s.w_du*p))
                    else: b-=2*s.w_du*p*gp[j]
                    row(T,b,np.inf)
            for p in tlp: row([(ix(k,O['t']),1.),(ix(k,O['g']+3),-2*s.w_tail*p)],-s.w_tail*p*p-2*s.w_tail*p*tail_s[k],np.inf)
        A=sp.csr_matrix((v,(r,cc)),shape=(nr,n)); R=milp(c,constraints=LinearConstraint(A,lo,hi),bounds=Bounds(lb,ub),integrality=it,options=dict(time_limit=s.tl,mip_rel_gap=2e-3))
        if R.x is None: raise RuntimeError(R.message)
        X=R.x.reshape(N,n1); Qp=QU*X[:,:nz].sum(1); Qp[:s.NI]=QU*np.round(Qp[:s.NI]/QU); s.gaps.append(R.mip_gap); U0=np.c_[Qp,X[:,nz:nz+4]]
        old=MPC_TOU.energy_cost; s._fix=Qp; U,r_=s.polish(y0,Dt,tail_s,U0,gp); s.times.append(time.time()-t0); return U,r_
    def polish(s,y0,Dt,tail_s,U0,gp):
        from scipy.optimize import minimize
        N=s.N;kd=s.dtc/s.A;yr=s.yref_now();E=s.E;Qp=U0[:,0]
        def fun(x):
            G=x.reshape(N,4);U=np.c_[Qp,G];e=(s.F+(s.G@U.ravel()).reshape(N,4)) if s.arx else y0+kd*np.cumsum(U@E.T-Dt,0)-yr;b=np.sign(e)*np.maximum(abs(e)-s.band,0)
            J=s.w_y*(e**2).sum()+s.w_band*(b**2).sum();gy=2*s.w_y*e+2*s.w_band*b;g=((s.G.T@gy.ravel()).reshape(N,5) if s.arx else (kd*np.cumsum(gy[::-1],0)[::-1])@E)[:,1:]
            t=G[:,3]-tail_s;J+=s.w_tail*(t**2).sum();g[:,3]+=2*s.w_tail*t;d=np.diff(np.vstack([gp,G]),axis=0);J+=s.w_du*(d**2).sum();h=2*s.w_du*d;g+=h;g[:-1]-=h[1:]
            return J,g.ravel()
        R=minimize(fun,U0[:,1:].ravel(),jac=True,method='L-BFGS-B',bounds=([(0,140)]*3+[(0,60)])*N,options=dict(maxiter=200)); return np.c_[Qp,R.x.reshape(N,4)],R
from linear_model import MPC_ARX
class MIMPC_ARX(MIMPC,MPC_ARX):
    name="MPC_ARX_int"; arx=True
    def __init__(s,w_start=100.,tl=5.,NI=12,**k): MPC_ARX.__init__(s,**k); s.w_start=w_start; s.tl=tl; s.NI=NI; s.times=[]; s.gaps=[]
    def solve(s,y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev):
        if s.freeze: return MIMPC.solve(s,y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev)
        if not hasattr(s,'G'): s._build()
        yr=s.yref_now(); Dt=D+dhat; up=np.r_[Qp_prev,gate_prev,tail_prev]; s.F=s.free(y0-yr,Dt,up)
        F0=s.F.copy(); F0[1:]-=s.F[:-1]@s.Ay[0].T; s.F0=F0          # one-step form (Ay_1=Ay_2=0)
        U,r=MIMPC.solve(s,y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev)
        s.hy.append(y0-yr); s.hd.append(Dt[0]); s._e1=(s.F+(s.G@U.ravel()).reshape(s.N,4))[0]; s._u0=U[0].copy(); return U,r
    def act(s,info):
        o=super().act(info); return o
if __name__=='__main__':
    import sys; from canal import CanalParams; from sim import Plant,Scenario,run
    p=Plant(seed=1,cp=CanalParams(N=114)); sc=Scenario(p.canal,seed=1,doy_start=190,days=1); c=MIMPC(tl=float(sys.argv[1]),NI=int(sys.argv[2])); t=time.time(); rec,_=run(p,sc,c,days=1); print(len(c.times),np.mean(c.times),np.max(c.times),np.round(c.gaps,4),time.time()-t); print([x['Qp'] for x in rec]); print(100*np.sqrt(np.mean((np.array([x['h_end'] for x in rec])-5)**2)))
