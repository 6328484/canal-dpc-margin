import sys,json,time,numpy as np,torch,dpc,os
from multiprocessing import Pool
from canal import CanalParams
from sim import Plant,Scenario,run
from controllers import FFP
from mpc import MPC
from eval_closed import MPC_TOU,DPC,mult
from eval_units import rounded,DPCU
from integer_mpc import MIMPC,MIMPC_ARX
from linear_model import MPC_ARX
from operator_mpc import MPC_OP
import water_balance
QU=15.
def mk(n):
    if n.startswith('WB'): return water_balance.make(n)      # water balance without a network
    if n.startswith('MPC2'):              # pump ramp limit inside the optimisation; _r rounded, _rg rounded and gates optimised again; name@band@L
        q=n.split('@'); k=q[0].split('_'); kw=dict(band=float(q[1]),L_obs=float(q[2])) if len(q)>1 else {}
        c=(MPC_ARX if 'ARX' in k else MPC_TOU if 'TOU' in k else MPC)(**kw); c.w_ramp=1000.
        if k[-1] in ('r','rg'): c.unit=QU; c.reopt=k[-1]=='rg'
        return c
    if '@' in n:                      # name@band[@L] : controller plans with its own band and observer gain
        q=n.split('@'); kw=dict(band=float(q[1])); kw.update(tl=15.) if '_int' in q[0] else None
        if len(q)>2: kw['L_obs']=float(q[2])
        c={'MPC_TOU':MPC_TOU,'MPC_r':rounded(MPC_TOU),'MPC_int':MIMPC,'MPC_ARX':MPC_ARX,'MPC_OP':MPC_OP,'MPC_ARX_int':MIMPC_ARX,'MPC_ARX_r':rounded(MPC_ARX)}[q[0]](**kw); return c
    if n=='P': return FFP()
    if n=='MPC': return MPC()
    if n=='MPC_TOU': return MPC_TOU()
    if n=='P_r': return rounded(FFP)()
    if n=='MPC_r': return rounded(MPC_TOU)()
    if n=='MPC_int': return MIMPC(tl=5.)
    return (DPCU if '_u' in n else DPC)(n)
def one(a):
    f='res/%s_%s_%s_%s.json'%a
    if os.path.exists(f): return json.load(open(f))
    d=one_raw(a); json.dump(d,open(f,'w')); return d
def one_raw(a):
    n,seed,doy,n0=a; torch.set_num_threads(1); c=mk(n); p=Plant(seed=seed,cp=CanalParams(N=114,n0=n0)); sc=Scenario(p.canal,seed=seed,doy_start=doy,days=7); t0=time.time(); log=[]; act=c.act
    def wrap(i):
        o=act(i); log.append(np.r_[o['Qp'],o['gate_Q'],o['tail_Q']]); return o
    c.act=wrap; rec,tot=run(p,sc,c,days=7); w=time.time()-t0
    P=np.array([r['power'] for r in rec]);m=np.array([mult(r['t']) for r in rec]);e=np.array([r['h_end'] for r in rec])-5; Q=np.array([r['Qp'] for r in rec]); u=np.round(Q/QU)
    Uc=np.array(log)[-169:]; dU=np.diff(Uc,axis=0); Uc=Uc[1:]; tl=np.array([sc.actual(r['t'])[-1] for r in rec]); Jl=5000*(e**2).sum()+2e5*(np.maximum(abs(e)-.12,0)**2).sum(); Jt=300*((Uc[:,4]-tl)**2).sum(); Jm=4*(dU**2).sum()+(100*np.maximum(np.diff(u),0).sum() if ('_u' in n or '_r' in n or 'int' in n and 'MPC' in n) else 0); Je=.03*(P*m).sum()
    d=dict(J=float((Jl+Jt+Jm+Je)/7000),Jlev=float(Jl/7000),Jtail=float(Jt/7000),Jmove=float(Jm/7000),n=n,seed=seed,doy=doy,n0=n0,cost=float(.03*(P*m).sum()/1000),MWh=float(P.sum()/1000),short=100*tot['short']/tot['intended'],spill=100*tot['spill']/tot['intended'],rmse=float(100*np.sqrt((e**2).mean())),band=float(100*(abs(e)>.12).mean()),safe=float(100*(abs(e).max(1)>.15).mean()),mx=float(100*abs(e).max()),starts=float(np.maximum(np.diff(u),0).sum()/7),dQ=float(abs(np.diff(Q)).mean()),wall=w,dec=float(np.mean(c.times)) if getattr(c,'times',None) else None,decmax=float(np.max(c.times)) if getattr(c,'times',None) else None,gapmax=float(np.max(c.gaps)) if getattr(c,'gaps',None) else None,
      rmse24=float(100*np.sqrt((e[24:]**2).mean())))
    return d
if __name__=='__main__':
    os.makedirs('res',exist_ok=True); names=sys.argv[2].split(','); n0=float(sys.argv[3]); a0=sys.argv[1].split(':'); seeds=range(int(a0[0]),int(a0[0])+int(a0[1])); doys=[int(x) for x in sys.argv[4].split(',')] if len(sys.argv)>4 else [120,190,240]
    with Pool(2) as p:
        for n in names:
            r=p.map(one,[(n,s,d,n0) for s in seeds for d in doys],chunksize=1)
            print(n,{k:round(float(np.mean([x[k] for x in r])),3) for k in ('J','Jlev','Jtail','Jmove','cost','short','spill','rmse','band','safe','mx','starts','dQ','wall')},flush=True)
