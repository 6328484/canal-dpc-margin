"""Reference controller: economic MPC that optimises on the neural operator itself and is GIVEN the full simulated state
(all depths and flows), which no real canal measures. Same cost, tariff and observer as MPC_TOU."""
import numpy as np, torch, surrogate as S, dpc
from scipy.optimize import minimize
from eval_closed import MPC_TOU
class MPC_OP(MPC_TOU):
    name="MPC_OP"
    def __init__(s,wt='networks/fnet_data16.pt',maxiter=60,**k):
        super().__init__(**k); s.g=S.FlowGeometry(); s.sur=S.FlowOperator(s.g); sd=torch.load(wt); s.sur.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in sd.items()}); s.sur.eval(); [p.requires_grad_(False) for p in s.sur.parameters()]; s.phi=s.sur.basis(); s.maxiter=maxiter
        op=s.g.offpool.numpy(); s.first=[int(np.where(op==j)[0][0]) if (op==j).any() else None for j in range(4)]
    def reset(s,plant,scen): super().reset(plant,scen); s.pl=plant
    def act(s,info):
        s.info=info; o=super().act(info)
        if not s.freeze:
            u=np.r_[o['Qp'],o['gate_Q'],o['tail_Q']].astype(np.float32)[None]
            with torch.no_grad(): h,_=s.sur.decode(s.sur.step(s.z0,torch.tensor(u),s.Sx[:1],s.th),s.h0,s.Q0,s.phi)
            s.y_pred=s.yref_now()+(h[0,s.g.end_nodes].numpy()-5.0)+s.nu
        return o
    def solve(s,y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev):
        if s.freeze: return super().solve(y0,D,tail_s,Yhead,Uinit,dhat,Qp_prev,gate_prev,tail_prev)
        T=lambda a: torch.tensor(np.asarray(a,np.float32)); c=s.pl.canal; N=s.N; t=s.info['t']; sc=s.info['scen']
        s.h0=T(c.h)[None]; s.Q0=T(c.Q)[None]; a0=T(np.r_[c.gate_a,c.tail_a])[None]; s.th=T([[c.par.n0,c.par.seep,c.par.mu_plant]]); s.nu=np.zeros(4)
        X=np.array([sc.scheduled(t+k*s.dtc) for k in range(N)],float)
        for j in range(4):
            if s.first[j] is not None: X[:,s.first[j]]+=dhat[j]
        s.Sx=T(X); s.z0=s.sur.init_state(s.h0,s.Q0,a0,s.th); up=T(np.r_[Qp_prev,gate_prev,tail_prev]); ts=T(tail_s)
        # seepage and pools without an offtake: dhat of such pools is subtracted from the pool inflow in the level error directly
        miss=[j for j in range(4) if s.first[j] is None]; corr=torch.zeros(N,4)
        for j in miss: corr[:,j]=-torch.arange(1,N+1)*float(dhat[j]*s.dtc/s.A[j])
        def fun(x):
            U=torch.tensor(x.reshape(N,5),dtype=torch.float32,requires_grad=True); z=s.z0; E=[]
            for k in range(N): z=s.sur.step(z,U[k:k+1],s.Sx[k:k+1],s.th); h,_=s.sur.decode(z,s.h0,s.Q0,s.phi); E.append(h[0,s.g.end_nodes]-5.0)
            e=torch.stack(E)+corr; J=s.w_y*(e**2).sum()+s.w_band*(torch.relu(e.abs()-s.band)**2).sum()+s.w_tail*((U[:,4]-ts)**2).sum()+s.w_du*(torch.diff(torch.cat([up[None],U]),dim=0)**2).sum()
            J.backward(); ce,dc=s.energy_cost(x.reshape(N,5)[:,0],Yhead); g=U.grad.numpy().astype(float).copy(); g[:,0]+=dc; return float(J.detach())+ce.sum(),g.ravel()
        R=minimize(fun,Uinit.ravel(),jac=True,method='L-BFGS-B',bounds=([(0,s.Qmax)]+[(0,140)]*3+[(0,60)])*N,options=dict(maxiter=s.maxiter,ftol=1e-6)); return R.x.reshape(N,5),R
if __name__=='__main__':
    import time; from canal import CanalParams; from sim import Plant,Scenario,run
    torch.set_num_threads(1); p=Plant(seed=1,cp=CanalParams(N=114)); sc=Scenario(p.canal,seed=1,doy_start=190,days=1); c=MPC_OP(); t=time.time(); rec,_=run(p,sc,c,days=1); print(time.time()-t,100*np.sqrt(np.mean((np.array([x['h_end'] for x in rec])-5)**2)))
    print(np.round([r['Qp'] for r in rec],1), c.first, c.dhat)
