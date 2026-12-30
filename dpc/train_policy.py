"""Train a policy through one of the three models.
python3 dpc/train_policy.py <op|arx|int> <units 0|1> <seed> 1000 <band = 0.12 - margin> <operator weights or -> <tag>
NOMINAL=1 switches the unplanned demand off in training (ablation of Section 5.4)."""
import os,sys,time,numpy as np,torch,surrogate as S,dpc
kind,units,seed,iters=sys.argv[1],sys.argv[2]=='1',int(sys.argv[3]),int(sys.argv[4]); band=float(sys.argv[5]); wt=sys.argv[6]; tag=sys.argv[7]; dpc.W['band']=band; torch.set_num_threads(1); torch.manual_seed(seed)
g=S.FlowGeometry()
class Integ:
    def basis(s): return None
    def init_state(s,h0,Q0,a0,th): return torch.zeros(h0.shape[0],4)
    def step(s,z,u,d,th): return z+(3600./dpc.A_POOL)*(u@dpc.E_MAT.T-dpc.pool_demand(g,d)[:,:4])
    def decode(s,z,h0,Q0,phi): return torch.clamp(h0+z[:,g.pool],0.3,7.5),Q0
class Arx:
    def __init__(s):
        T=torch.tensor(np.load('networks/arx.npz')['th'],dtype=torch.float32); L=3; s.Ay=[T[:,4*i:4*i+4] for i in range(L)]; s.Ay[0]=s.Ay[0]+torch.eye(4); s.Bu=[T[:,12+5*i:17+5*i] for i in range(L)]; s.Bd=[T[:,27+4*i:31+4*i] for i in range(L)]; s.c0=T[:,-1]
    def basis(s): return None
    def init_state(s,h0,Q0,a0,th): s.y0=h0[:,g.end_nodes]-5; return dict(y=[s.y0]*3,u=[],d=[])
    def step(s,z,u,d,th):
        dd=dpc.pool_demand(g,d)[:,:4]; U=[u]+z['u']; U=(U+[U[-1]]*2)[:3]; D=[dd]+z['d']; D=(D+[D[-1]]*2)[:3]
        y=s.c0+sum(z['y'][i]@s.Ay[i].T+U[i]@s.Bu[i].T+D[i]@s.Bd[i].T for i in range(3)); return dict(y=[y]+z['y'][:2],u=U[:2],d=D[:2])
    def decode(s,z,h0,Q0,phi): return torch.clamp(h0+(z['y'][0]-s.y0)[:,g.pool],0.3,7.5),Q0
if kind=='arx': sur=Arx()
elif kind=='op':
    sur=S.FlowOperator(g); sd=torch.load(wt); sd={k:v.float() if v.is_floating_point() else v for k,v in sd.items()}; sur.load_state_dict(sd); sur.eval(); [p.requires_grad_(False) for p in sur.parameters()]
else: sur=Integ()
if os.environ.get('NOMINAL'): dpc.forecast_noise=lambda S,gen=None: S   # plan = actual offtakes; level noise kept
D=[np.load(f) for f in ('data/f_a.npz','data/f_b.npz')]; data={k:torch.tensor(np.concatenate([d[k] for d in D])) for k in ('h0','Q0','a0','U','S','th','H')}
perm=torch.randperm(8000,generator=torch.Generator().manual_seed(1)); tr=perm[1000:]; te=perm[:1000]
with torch.no_grad():
    B={k:v[te] for k,v in data.items()}; phi=sur.basis(); z=sur.init_state(B['h0'],B['Q0'],B['a0'],B['th']); E=[]
    for k in range(24): z=sur.step(z,B['U'][:,k],B['S'][:,k],B['th']); h,_=sur.decode(z,B['h0'],B['Q0'],phi); E.append(h[:,g.end_nodes]-B['H'][:,k][:,g.end_nodes])
    E=torch.stack(E,1); print(tag,wt,'open-loop end-level RMSE cm',100*E.pow(2).mean().sqrt().item(),'h1',100*E[:,0].pow(2).mean().sqrt().item(),'h24',100*E[:,-1].pow(2).mean().sqrt().item(),flush=True)
def fit(pol,n):
    opt=torch.optim.Adam(pol.parameters(),lr=1e-3); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n); t=time.time()
    for it in range(n):
        ix=tr[torch.randint(len(tr),(128,))]; J,C,_=dpc.rollout(g,sur,pol,{k:v[ix] for k,v in data.items()},torch.randint(0,24,(128,)).float()); L=(J/1e4).mean()
        opt.zero_grad();L.backward();torch.nn.utils.clip_grad_norm_(pol.parameters(),1.);opt.step();sch.step()
        if it%200==0 or it==n-1: print(kind,units,seed,it,round(L.item(),3),round(time.time()-t),flush=True)
pol=dpc.Policy(); fit(pol,iters); torch.save(pol.state_dict(),f'networks/pol_{tag}_c{seed}.pt')
if units:
    dpc.W['w_start']=100.; p2=dpc.Policy(units=True); p2.load_state_dict(pol.state_dict()); fit(p2,iters); torch.save(p2.state_dict(),f'networks/pol_{tag}_u{seed}.pt')
