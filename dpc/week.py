"""One test week for Fig. 3: writes results/week.npz."""

import numpy as np,torch,closed_loop as cl
from canal import CanalParams
from sim import Plant,Scenario,run
torch.set_num_threads(1); out={}
for n in ('op_c0','arx_c0','arx06_c0','MPC_TOU@0.09@0.05','op_u0','MPC2_ARX_rg@0.09@0.05'):
    p=Plant(seed=12,cp=CanalParams(N=114,n0=0.03)); sc=Scenario(p.canal,seed=12,doy_start=190,days=7); rec,_=run(p,sc,cl.mk(n),days=7); out[n+'|e']=np.array([r['h_end'] for r in rec])-5; out[n+'|Q']=np.array([r['Qp'] for r in rec])
np.savez('results/week.npz',**out)
