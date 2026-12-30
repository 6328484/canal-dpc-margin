"""Whole pump units: Q_p = 15 m, at most one unit switched per hour."""
import sys, json, time, numpy as np, torch
import dpc
from canal import CanalParams
from sim import Plant, Scenario, run
from controllers import FFP
from eval_closed import MPC_TOU, DPC, mult
QU = dpc.Q_UNIT


def rounded(cls):
    class R(cls):
        name = cls.name + "_agr"
        def act(self, info):
            cmd = super().act(info)
            m_prev = round(info["Qp_prev"] / QU)
            m = int(np.clip(round(cmd["Qp"] / QU), m_prev - 1, m_prev + 1))
            cmd["Qp"] = float(np.clip(m, 0, 7) * QU)
            return cmd
    return R


class DPCU(DPC):
    name = "DPC_agr"
    def __init__(self, pname):
        FFP.__init__(self)
        self.pol = dpc.Policy(units=True); self.pol.load_state_dict(torch.load(f"networks/pol_{pname}.pt")); self.pol.eval()
        self.t_dec = 0.0; self.e_prev = None; self.dhat = torch.zeros(1, 4); self.y_pred = None
    def act(self, info):
        cmd = super().act(info)
        m_prev = round(info["Qp_prev"] / QU)
        cmd["Qp"] = float(np.clip(int(np.clip(round(cmd["Qp"] / QU), m_prev - 1, m_prev + 1)), 0, 7) * QU)
        return cmd


