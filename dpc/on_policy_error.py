"""On-policy model error: roll a policy out on its own training model (300 held-out initial states), then replay the same
commands in the Saint-Venant model from the same initial state. Gives |predicted - true| end levels on the commands the policy chooses."""
import sys,json,numpy as np,torch,re
src=open('dpc/train_policy.py').read().split("D=[np.load")[0]
def model(kind,wt):
    sys.argv=['x',kind,'0','0','0','0.12',wt,'t']; ns={}; exec(src,ns); return ns['g'],ns['sur']
import dpc,surrogate as S
from canal import CanalParams
from sim import Plant,_apply
def main(n,kind,wt,N=300):
    g,sur=model(kind,wt); torch.manual_seed(5); units='_u' in n; pol=dpc.Policy(units=units); pol.load_state_dict(torch.load(f'networks/pol_{n}.pt')); D=[np.load(f) for f in ('data/f_a.npz','data/f_b.npz')]
    perm=torch.randperm(8000,generator=torch.Generator().manual_seed(1))[:N].numpy(); B={k:torch.tensor(np.concatenate([d[k] for d in D])[perm]) for k in ('h0','Q0','a0','U','S','th')}
    hist=[]
    class W:                                   # records commands and predicted levels
        def basis(s): return sur.basis()
        def init_state(s,*a): return sur.init_state(*a)
        def step(s,z,u,d,th): hist.append([u.clone(),None]); return sur.step(z,u,d,th)
        def decode(s,z,h0,Q0,phi): r=sur.decode(z,h0,Q0,phi); hist[-1][1]=r[0][:,g.end_nodes].clone(); return r
    with torch.no_grad(): dpc.rollout(g,W(),pol,B,torch.randint(0,24,(N,)).float())
    U=torch.stack([a for a,_ in hist],1).numpy().astype(float); E=torch.stack([b for _,b in hist],1).numpy()-5; T=np.full(E.shape,np.nan)
    for i in range(N):
        th=B['th'][i].numpy().astype(float); p=Plant(seed=0,cp=CanalParams(N=114,n0=th[0],seep=th[1],mu_plant=th[2]),sediment_on=False); c=p.canal; c.h[:]=B['h0'][i].numpy(); c.Q[:]=B['Q0'][i].numpy(); a=B['a0'][i].numpy().astype(float); c.gate_a=a[:3].copy(); c.tail_a=float(a[3])
        try:
            for k in range(24): _apply(p,dict(Qp=U[i,k,0],gate_Q=U[i,k,1:4],tail_Q=U[i,k,4]),k*3600.,3600.,2,B['S'][i,k].numpy().astype(float),sediment=False,c_total=0.); T[i,k]=c.pool_end_depth()-5
        except RuntimeError: pass
    ok=np.isfinite(T).all((1,2)); E,T=E[ok],T[ok]; d=E-T; Jl=lambda e:(5000*(e**2).sum((1,2))+2e5*(np.maximum(abs(e)-.12,0)**2).sum((1,2))).mean()/1000
    r=dict(n=n,hr=[float(x) for x in 100*np.sqrt((d**2).mean((0,2)))],thm=float(np.mean([[np.maximum(abs(T[i,:,j])-.12,0).max()<=np.maximum(abs(E[i,:,j])+abs(d[i,:,j]).max()-.12,0).max()+1e-12 for j in range(4)] for i in range(len(T))])),ok=int(ok.sum()),rmse=float(100*np.sqrt((d**2).mean())),h6=float(100*np.sqrt((d[:,5]**2).mean())),h24=float(100*np.sqrt((d[:,-1]**2).mean())),p95=float(100*np.quantile(abs(d),.95)),q50_6=float(100*np.quantile(abs(d[:,5]),.5)),q90_6=float(100*np.quantile(abs(d[:,5]),.9)),q95_6=float(100*np.quantile(abs(d[:,5]),.95)),q99_6=float(100*np.quantile(abs(d[:,5]),.99)),pred=float(100*np.sqrt((E**2).mean())),true=float(100*np.sqrt((T**2).mean())),Jpred=float(Jl(E)),Jtrue=float(Jl(T))); print({k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items() if k!='hr'},flush=True); return r
if __name__=='__main__':
    L=[('int03_u0','int','-'),('arx_u0','arx','-'),('op_c0','op','networks/fnet_data16.pt'),('op300_c0','op','networks/fnet_n300.pt'),('op1500_c0','op','networks/fnet_n1500.pt'),('arx_c0','arx','-'),('arx06_c0','arx','-'),('int_c0','int','-'),('int03_c0','int','-'),('op_u0','op','networks/fnet_data16.pt'),('arx06_u0','arx','-'),('int_u0','int','-')]
    json.dump([main(*a) for a in L],open('results/replay.json','w'))
