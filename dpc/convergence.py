"""Convergence of the hydraulic discretisation: the same closed-loop weeks on other grids and time steps.  python3 conv.py  -> conv/*.json"""
import sys,os,json,numpy as np,torch,closed_loop as cl
from multiprocessing import Pool
from canal import CanalParams
_CP=CanalParams
GR=[(57,1800),(114,1800),(228,1800),(456,1800),(114,900),(228,900),(456,450)]
CT=['op_c0','arx06_c0','arx_c0','MPC_TOU@0.12@0.25','MPC_ARX@0.12@0.1','op_u0','MPC_ARX_r@0.09@0.1']
def go(a):
    N,dt,n,s,d=a; f=f'conv/{n}_{s}_{d}_{N}_{dt}.json'
    if os.path.exists(f): return
    cl.CanalParams=lambda **k: _CP(**{**k,'N':N,'dt':float(dt)})
    cwd=os.getcwd(); r=cl.one_raw((n,s,d,.03)); json.dump(r,open(f,'w'))
if __name__=='__main__':
    os.makedirs('conv',exist_ok=True)
    with Pool(2) as p: p.map(go,[(N,dt,n,s,d) for N,dt in GR for n in CT for s in (11,12) for d in (120,190,240)],chunksize=1)
