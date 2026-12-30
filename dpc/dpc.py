"""Differentiable predictive control: policy, stage cost, observer and the 24-hour closed-loop rollout on a differentiable model.
Commands are hourly flows u = (pump, gate 1, gate 2, gate 3, tail gate) in m3/s."""
import math, numpy as np, torch, torch.nn as nn
import surrogate as S

RHO_G = 9810.0
SEEP = 6.0
PRICE = 0.03                      # USD/kWh


def tou(hour):
    """Time-of-use price factor (assumed): night 22-06 h 0.6, evening peak 18-22 h 1.6, otherwise 1."""
    h = hour % 24
    return torch.where((h >= 22) | (h < 6), torch.full_like(h, 0.6), torch.where(h >= 18, torch.full_like(h, 1.6), torch.ones_like(h)))


Q_UNIT = 15.0                     # flow of one pump unit (assumed): 7 units x 15 = 105 m3/s


class Policy(nn.Module):
    SC = torch.tensor([15.0, 10.0, 10.0, 10.0, 3.0])

    def __init__(self, hid=128, units=False):
        super().__init__()
        self.units = units
        self.net = nn.Sequential(nn.Linear(4 + 4 + 4 + 5 + 5 + 5 + 4, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 5))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)     # training starts from the pure water balance

    @staticmethod
    def feedforward(dpool, tail):
        """Water-balance feedforward: dpool (B,4) offtakes + seepage per pool, tail (B,)."""
        Qp = dpool.sum(1) + tail
        gates = Qp[:, None] - torch.cumsum(dpool, 1)[:, :3]
        return torch.cat([Qp[:, None], gates, tail[:, None]], 1)

    def forward(self, e, de, dhat, u_prev, dnow, dnext, hour):
        price_now = tou(hour); price_next = (tou(hour + 1) + tou(hour + 2) + tou(hour + 3)) / 3
        o = torch.cat([e / 0.2, de / 0.05, dhat / 5.0, u_prev / 100.0, dnow / 50.0, dnext / 50.0,
                       torch.stack([torch.sin(2 * math.pi * hour / 24), torch.cos(2 * math.pi * hour / 24), price_now, price_next], 1)], 1)
        u_ff = self.feedforward(dnow[:, :4] + dhat, dnow[:, 4])        # water balance with the observer estimate
        u = u_ff + self.SC * torch.tanh(self.net(o))
        Qp = torch.clamp(u[:, 0], min=0.0, max=105.0)
        Qp = torch.minimum(torch.maximum(Qp, u_prev[:, 0] - 15.0), u_prev[:, 0] + 15.0)
        if self.units:   # whole units: rounding in the forward pass, straight-through gradient
            Qp = Qp + (torch.round(Qp / Q_UNIT) * Q_UNIT - Qp).detach()
        return torch.cat([Qp[:, None], torch.clamp(u[:, 1:4], 0.0, 140.0), torch.clamp(u[:, 4:5], 0.0, 60.0)], 1)


def pool_demand(g, D):
    """D (...,6) offtakes -> per pool (...,4) including seepage, and tail (...)."""
    dp = torch.zeros(*D.shape[:-1], 4).index_add(-1, g.offpool, D[..., :5])
    L = torch.tensor([14.2, 14.1, 14.2, 14.1]); dp = dp + SEEP * L / L.sum()
    return torch.cat([dp, D[..., 5:6]], -1)


W = dict(w_y=5000.0, w_band=2.0e5, band=0.12, w_tail=300.0, w_du=4.0, w_E=1.0, w_s=1000.0, w_start=0.0)


def stage_cost(g, h, Q, u, u_prev, d_act, hour, pp):
    d_tail = d_act[:, 5]
    e = h[:, g.end_nodes] - 5.0
    J = W["w_y"] * e.pow(2).sum(1) + W["w_band"] * (torch.relu(e.abs() - W["band"])).pow(2).sum(1)
    J = J + W["w_tail"] * (u[:, 4] - d_tail).pow(2)                # tail flow command (as in the MPC)
    Yh = h[:, 0]                                                    # z_b(0) = 0
    P = RHO_G * u[:, 0] * (pp["Hs"] + (Yh - pp["Yref"]) + pp["kf"] * u[:, 0] ** 2) / (1000.0 * pp["eta0"])
    cost = PRICE * tou(hour) * P                                    # USD per hour
    J = J + W["w_E"] * cost + W["w_du"] * (u - u_prev).pow(2).sum(1)
    # undelivered offtake flow (depends on the head over the offtake sill)
    head = torch.clamp(h[:, g.off_node] - (g.sill - g.zb[g.off_node]), min=0.05)
    q = d_act[:, :5] * torch.clamp(torch.sqrt(head / g.off_hmin), max=1.0)
    short = torch.relu(d_act[:, :5] - q).pow(2).sum(1)
    J = J + W["w_s"] * short
    if W["w_start"] > 0:   # start penalty (relaxed: positive increase of the pump flow)
        J = J + W["w_start"] * torch.relu(u[:, 0] - u_prev[:, 0]) / Q_UNIT
    return J, cost, P


def forecast_noise(S, gen=None):
    """Unplanned demand in training: plan seen by the policy = actual / F; per offtake and day with probability 0.3, up to +-20 %, from a random hour."""
    Bn, K, n = S.shape
    on = (torch.rand(Bn, 1, n) < 0.3).float()
    f = 1 + on * (torch.rand(Bn, 1, n) * 0.4 - 0.2)
    start = torch.randint(0, K, (Bn, 1, n))
    k = torch.arange(K)[None, :, None]
    F = torch.where(k >= start, f, torch.ones_like(f))
    return S / F


A_POOL = torch.tensor([393544.0, 411067.0, 449160.0, 450449.0])    # storage areas from steady backwater profiles, m2
E_MAT = torch.tensor([[1., -1, 0, 0, 0], [0, 1, -1, 0, 0], [0, 0, 1, -1, 0], [0, 0, 0, 1, -1]])
L_OBS = 0.25


def observer_update(dhat, y_new, y_pred):
    """Disturbance observer (paper, Eq. (4)): from the measured level minus the level predicted by the integrator."""
    return torch.clamp(dhat - L_OBS * (A_POOL / 3600.0) * (y_new - y_pred), -8.0, 8.0)


def rollout(g, sur, pol, B, hour0, K=24, noisy=True):
    """Closed loop of the policy and the training model over K hours."""
    pp = dict(Hs=71.0, Yref=5.0, kf=6e-4, eta0=0.88)
    phi = sur.basis(); z = sur.init_state(B["h0"], B["Q0"], B["a0"], B["th"])
    h, Q = B["h0"], B["Q0"]
    u_prev = B["U"][:, 0]
    Dp = pool_demand(g, forecast_noise(B["S"]) if noisy else B["S"])
    Jt, Ct, Et = 0.0, 0.0, 0.0
    sig = 0.02 if noisy else 0.0                                  # level measurement error, 2 cm
    e_prev = h[:, g.end_nodes] - 5.0 + sig * torch.randn(h.shape[0], 4)
    dhat = torch.zeros(h.shape[0], 4); y_pred = None
    for k in range(K):
        hour = hour0 + k
        e = h[:, g.end_nodes] - 5.0 + sig * torch.randn(h.shape[0], 4)
        if y_pred is not None:
            dhat = observer_update(dhat, e, y_pred)
        u = pol(e, e - e_prev, dhat, u_prev, Dp[:, k], Dp[:, min(k + 6, K - 1)], hour)
        y_pred = e + (3600.0 / A_POOL) * (u @ E_MAT.T - Dp[:, k, :4] - dhat)
        e_prev = e
        z = sur.step(z, u, B["S"][:, k], B["th"])
        h, Q = sur.decode(z, B["h0"], B["Q0"], phi)
        J, cost, P = stage_cost(g, h, Q, u, u_prev, B["S"][:, k], hour, pp)
        Jt = Jt + J; Ct = Ct + cost; Et = Et + P
        u_prev = u
    return Jt, Ct, Et
