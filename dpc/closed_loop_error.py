"""Closed-loop error of the training model for the final policies: the same policy runs once on its own training model and once on the
Saint-Venant plant, from the same initial state (300 held-out states), with the same actual and planned offtakes and the same measurement
noise. Each loop chooses its own commands. The error is |level on the model - level on the plant| over 24 h and four pools.
python3 dpc/closed_loop_error.py -> results/closed_loop_error.json"""
import sys,json,numpy as np,torch,dpc
from multiprocessing import Pool
from scipy.stats import beta
from on_policy_error import model
from canal import CanalParams
from sim import Plant,_apply
def main(a,N=300,K=24):
    n,kind,wt,m=a; torch.set_num_threads(1); g,sur=model(kind,wt); units='_u' in n
    pol=dpc.Policy(units=units); pol.load_state_dict(torch.load(f'networks/pol_{n}.pt'))
    D=[np.load(f) for f in ('data/f_a.npz','data/f_b.npz')]; perm=torch.randperm(8000,generator=torch.Generator().manual_seed(1))[:N].numpy()
    B={k:torch.tensor(np.concatenate([d[k] for d in D])[perm]) for k in ('h0','Q0','a0','U','S','th')}
    torch.manual_seed(5); hour0=torch.randint(0,24,(N,)).float(); Dp=dpc.pool_demand(g,dpc.forecast_noise(B['S'])); n0=.02*torch.randn(N,4); nk=.02*torch.randn(N,K,4)
    def loop(end0,advance):
        y=end0; ep=y+n0; up=B['U'][:,0]; dh=torch.zeros(N,4); yp=None; Y=[]
        for k in range(K):
            e=y+nk[:,k]
            if yp is not None: dh=dpc.observer_update(dh,e,yp)
            u=pol(e,e-ep,dh,up,Dp[:,k],Dp[:,min(k+6,K-1)],hour0+k); yp=e+(3600./dpc.A_POOL)*(u@dpc.E_MAT.T-Dp[:,k,:4]-dh); ep=e; y=advance(k,u); up=u; Y.append(y)
        return torch.stack(Y,1).numpy()
    phi=sur.basis(); st=dict(z=sur.init_state(B['h0'],B['Q0'],B['a0'],B['th']))
    def adv_m(k,u):
        st['z']=sur.step(st['z'],u,B['S'][:,k],B['th']); return sur.decode(st['z'],B['h0'],B['Q0'],phi)[0][:,g.end_nodes]-5
    P=[]
    for i in range(N):
        th=B['th'][i].numpy().astype(float); p=Plant(seed=0,cp=CanalParams(N=114,n0=th[0],seep=th[1],mu_plant=th[2]),sediment_on=False); c=p.canal; c.h[:]=B['h0'][i].numpy(); c.Q[:]=B['Q0'][i].numpy(); x=B['a0'][i].numpy().astype(float); c.gate_a=x[:3].copy(); c.tail_a=float(x[3]); P.append(p)
    bad=set()
    def adv_p(k,u):
        U=u.numpy().astype(float); o=np.zeros((N,4))
        for i,p in enumerate(P):
            if i in bad: continue
            try: _apply(p,dict(Qp=U[i,0],gate_Q=U[i,1:4],tail_Q=U[i,4]),k*3600.,3600.,2,B['S'][i,k].numpy().astype(float),sediment=False,c_total=0.); o[i]=p.canal.pool_end_depth()-5
            except RuntimeError: bad.add(i)
        return torch.tensor(o,dtype=torch.float32)
    with torch.no_grad(): y0=B['h0'][:,g.end_nodes]-5; E=loop(y0,adv_m); T=loop(y0,adv_p)
    ok=np.array([i not in bad for i in range(N)]); E,T=E[ok],T[ok]; d=abs(E-T); mx=d.max((1,2)); M=len(mx); cm=lambda x:round(100*float(x),2)
    r=dict(policy=n,margin_cm=m,trajectories=M,rms=cm(np.sqrt((d**2).mean())),rms_h6=cm(np.sqrt((d[:,5]**2).mean())),rms_h24=cm(np.sqrt((d[:,-1]**2).mean())),q95_h6=cm(np.quantile(d[:,5],.95)),max_median=cm(np.median(mx)),max_q90=cm(np.quantile(mx,.9)),max_q95=cm(np.quantile(mx,.95)),max_max=cm(mx.max()),
        within_margin=int((mx<=m/100+1e-9).sum()),within_b=int((mx<=.12).sum()),out_model_tight=int((abs(E)>.12-m/100).any((1,2)).sum()),out_model=int((abs(E)>.12).any((1,2)).sum()),out_plant=int((abs(T)>.12).any((1,2)).sum()),
        out_plant_given_within=int(((abs(T)>.12).any((1,2))&(mx<=m/100+1e-9)).sum()),max_by_pool=[cm(np.quantile(d[:,:,j].max(1),.95)) for j in range(4)])
    x=r['within_margin']; r['share_within_margin']=round(x/M,3); r['share_low95']=round(float(beta.ppf(.05,x,M-x+1)),3) if x else 0.
    print(r,flush=True); return r
if __name__=='__main__':
    O='networks/fnet_data16.pt'; L=[('op_c0','op',O,0),('arx06_c0','arx','-',6),('arx03_c0','arx','-',9),('arx_c0','arx','-',0),('int03_c0','int','-',9),('int_c0','int','-',0),('op_u0','op',O,0),('arx06_u0','arx','-',6)]
    with Pool(2) as p: json.dump(p.map(main,L,chunksize=1),open('results/closed_loop_error.json','w'),indent=1)
