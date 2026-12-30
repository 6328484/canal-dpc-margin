"""Three numerical checks on the hydraulic model -> results/numerical_checks.json
1. levels: end-of-pool levels of closed-loop weeks (seeds 11, 12) on all grids against the finest one (456 segments, 450 s);
2. mass: water balance of the scheme over the same weeks;
3. sediment: cost of the main controllers on the 60 test weeks with sediment deposition switched off."""
import os,json,numpy as np,torch,closed_loop as cl
from multiprocessing import Pool
from canal import CanalParams,PumpedCanal as Canal
from sim import Plant,Scenario,run
from convergence import GR
import statistics_tables as S
CT=['op_c0','arx06_c0',S.TOU,'op_u0']; SED=['op_c0','arx06_c0',S.TOU,S.ARX,'op_u0','arx06_u0',S.ARXR]
def level(a):
    n,s,d,N,dt=a; torch.set_num_threads(1); m=dict(err=0.,inflow=0.); old=Canal._advance
    def adv(c,h0,Q0,dt_,Qin,ag,at,qo):
        c.h,c.Q=h0,Q0; V=c.volume(); q0,qe=Q0[0],Q0[-1]; ok=old(c,h0,Q0,dt_,Qin,ag,at,qo)
        if ok:
            th=c.par.theta; f=th*(c.Q[0]-c.Q[-1])+(1-th)*(q0-qe)-c.last_seep_flow-float(np.sum(qo)); m['err']+=c.volume()-V-dt_*f; m['inflow']+=dt_*c.Q[0]
        return ok
    Canal._advance=adv
    try: p=Plant(seed=s,cp=CanalParams(N=N,n0=.03,dt=float(dt))); rec,_=run(p,Scenario(p.canal,seed=s,doy_start=d,days=7),cl.mk(n),days=7)
    finally: Canal._advance=old
    return np.array([r['h_end'] for r in rec]),m['err']/m['inflow']
def sed(a):
    P=cl.Plant; cl.Plant=lambda **k: P(**k,sediment_on=False)
    try: return cl.one_raw(a)['J']
    finally: cl.Plant=P
if __name__=='__main__':
    W=[(s,d) for s in (11,12) for d in (120,190,240)]; J=[(n,s,d,N,dt) for n in CT for N,dt in GR for s,d in W]
    with Pool(2) as p: R=dict(zip(J,p.map(level,J,chunksize=1))); T=[(n,s,d,.03) for n in SED for s in S.SEEDS for d in S.DAYS]; Q=np.array(p.map(sed,T,chunksize=2)).reshape(len(SED),20,3)
    o=dict(levels=[],mass_max_relative=max(abs(r[1]) for r in R.values()),sediment=[])
    for n in CT:
        for N,dt in GR[:-1]:
            e=100*np.array([R[(n,s,d,N,dt)][0]-R[(n,s,d,456,450)][0] for s,d in W]); o['levels'].append(dict(controller=n,segments=N,dt_s=dt,rms_cm=round(float(np.sqrt((e**2).mean())),3),max_cm=round(float(abs(e).max()),2)))
    for n,q in zip(SED,Q): b=S.arr([n],'cost_J_1000_per_day')[0]; o['sediment'].append(dict(controller=n,J_with=round(b.mean(),3),J_without=round(q.mean(),3)))
    json.dump(o,open('results/numerical_checks.json','w'),indent=1); print(json.dumps(o))
