"""Simple baseline without a network: water-balance feedforward, disturbance observer and a proportional level correction.
WB@tau@L (continuous flow), WB_u@tau@L (whole units): level errors are returned with time constant tau in hours; tau = inf switches the correction off."""
import torch,dpc
from controllers import FFP
from eval_closed import DPC
from eval_units import DPCU
class WBPolicy:
    def __init__(s,tau,units): s.tau,s.units=tau,units
    def __call__(s,e,de,dhat,up,dn,dx,hour):
        d=dn[:,:4]+dhat-dpc.A_POOL*e/(3600.*s.tau)                 # a low level (e < 0) asks for more net inflow
        u=dpc.Policy.feedforward(d,dn[:,4]); Q=torch.clamp(u[:,0],0.,105.); Q=torch.minimum(torch.maximum(Q,up[:,0]-15.),up[:,0]+15.)
        if s.units: Q=torch.round(Q/dpc.Q_UNIT)*dpc.Q_UNIT
        return torch.cat([Q[:,None],torch.clamp(u[:,1:4],0.,140.),torch.clamp(u[:,4:5],0.,60.)],1)
def make(name):
    q=name.split('@'); units=q[0]=='WB_u'; base=DPCU if units else DPC
    class WB(base):
        def __init__(s):
            FFP.__init__(s); s.pol=WBPolicy(float(q[1]),units); s.t_dec=0.; s.e_prev=None; s.dhat=torch.zeros(1,4); s.y_pred=None; s.L=float(q[2])
        def act(s,info):
            old=dpc.L_OBS; dpc.L_OBS=s.L
            try: return super().act(info)
            finally: dpc.L_OBS=old
    return WB()
