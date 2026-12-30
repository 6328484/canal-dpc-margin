"""Controllers used in the closed loop: tariff-aware MPC on the integrator model and the trained policy (continuous pump flow)."""
import sys, json, time, numpy as np, torch
import dpc
from canal import CanalParams
from sim import Plant, Scenario, run
from controllers import FFP
from mpc import MPC

torch.set_num_threads(1)


def mult(t_s):
    h = (6.0 + t_s / 3600.0) % 24          # time zero is 06:00
    return 0.6 if (h >= 22 or h < 6) else (1.6 if h >= 18 else 1.0)


class MPC_TOU(MPC):
    """Economic MPC with the time-of-use tariff; tail weight 300 as in the policy training."""
    name = "MPC_TOU"

    def __init__(self, **kw):
        kw.setdefault("w_tail", 300.0)
        super().__init__(**kw)

    def act(self, info):
        self.t_now = info["t"]
        return super().act(info)

    def energy_cost(self, Qp, Yhead):
        ce, dce = super().energy_cost(Qp, Yhead)
        m = np.array([mult(self.t_now + k * self.dtc) for k in range(len(np.atleast_1d(Qp)))])
        return ce * m, dce * m


class DPC(FFP):
    name = "DPC"

    def __init__(self, pname):
        super().__init__()
        self.pol = dpc.Policy(); self.pol.load_state_dict(torch.load(f"networks/pol_{pname}.pt")); self.pol.eval()
        self.t_dec = 0.0
        self.e_prev = None
        self.dhat = torch.zeros(1, 4); self.y_pred = None

    def act(self, info):
        t, scen = info["t"], info["scen"]
        e = info["y"] - self.y_ref
        de = np.zeros(4) if self.e_prev is None else e - self.e_prev
        self.e_prev = e
        s_now, s_next = scen.scheduled(t), scen.scheduled(t + 6 * 3600.0)
        dn = np.r_[self.demand_by_pool(s_now) + self.seep_pool, s_now[-1]]
        dx = np.r_[self.demand_by_pool(s_next) + self.seep_pool, s_next[-1]]
        up = np.r_[self.Qp_prev, info["gate_q"], info["tail"]]
        T = lambda a: torch.tensor(np.asarray(a, np.float32))[None]
        t0 = time.time()
        with torch.no_grad():
            if self.y_pred is not None and not self.freeze:
                self.dhat = dpc.observer_update(self.dhat, T(e), self.y_pred)
            u = self.pol(T(e), T(de), self.dhat, T(up), T(dn), T(dx), torch.tensor([(6.0 + t / 3600.0) % 24]))[0].numpy().astype(float)
            self.y_pred = T(e) + (3600.0 / dpc.A_POOL) * (torch.tensor(u, dtype=torch.float32)[None] @ dpc.E_MAT.T - T(dn[:4]) - self.dhat)
        self.t_dec += time.time() - t0
        return dict(Qp=float(u[0]), gate_Q=u[1:4], tail_Q=float(u[4]))


