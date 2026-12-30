"""Causal neural operator (paper, Eq. (13)): maps the initial depth and flow profiles, the parameters and the hourly commands and offtakes to the profiles at every later hour."""
import numpy as np, torch, torch.nn as nn
from canal import PumpedCanal, CanalParams

G = 9.81
torch.set_default_dtype(torch.float32)


class Geometry:
    """Grid and structure indices taken from the Saint-Venant model."""
    def __init__(self, N=114):
        c = PumpedCanal(CanalParams(N=N))
        self.M = c.M; self.dx = c.dx; self.b, self.m = c.par.b, c.par.m
        self.theta = c.par.theta; self.dt = c.par.dt
        T = lambda a, dt=torch.long: torch.tensor(np.asarray(a), dtype=dt)
        self.p, self.q = T(c.seg[:, 0]), T(c.seg[:, 1])
        self.su, self.sd = T(c.struct[:, 0]), T(c.struct[:, 1])
        self.off_seg, self.off_node = T(c.off_seg), T(c.off_node)
        self.zb = T(c.zb, torch.float32); self.sill = T(c.sill, torch.float32)
        self.x = T(c.x / c.par.L, torch.float32)
        self.pool = T(c.pool)
        self.gate_W, self.tail_W = c.par.gate_W, c.par.tail_W
        self.off_hmin = c.par.off_head_min
        self.end_nodes = T(list(c.struct[:, 0]) + [c.M - 1])    # pool ends


class Norm:
    """Input scaling."""
    TH_LO = torch.tensor([0.025, 1.5e-6, 0.62]); TH_HI = torch.tensor([0.035, 4.5e-6, 0.72])
    U_SC = torch.tensor([100.0, 5.0, 5.0, 5.0, 4.0])

    def inputs(self, h0, Q0, U, S, th):
        thn = 2 * (th - self.TH_LO) / (self.TH_HI - self.TH_LO) - 1
        return torch.cat([h0 - 5.0, Q0 / 100.0, (U / self.U_SC).flatten(1), (S / 50.0).flatten(1), thn], 1)


class CausalDeepONet(nn.Module):
    """Branch-trunk network with a recurrent branch: the GRU reads the commands step by step, so the output at t_k depends only on
    u_0..u_{k-1}. The trunk gives the spatial basis phi_l(x):
    h(x, t_k) = h0(x) + sum_l c_l(z_k) phi_l(x),  z_{k+1} = GRU([u_k, s_k, theta], z_k),  z_0 = E(h0, Q0, theta)."""
    def __init__(self, g, K=48, p=128, hid=384):
        super().__init__()
        self.g, self.K, self.p = g, K, p
        self.enc = nn.Sequential(nn.Linear(2 * g.M + 3, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, hid))
        self.cell = nn.GRUCell(5 + 5 + 3, hid)
        self.head = nn.Sequential(nn.Linear(hid, 512), nn.GELU(), nn.Linear(512, 2 * p))
        pool = torch.nn.functional.one_hot(g.pool, 4).float()
        self.register_buffer("tfeat", torch.cat([g.x[:, None], pool, (g.x[:, None] * 4) % 1], 1))
        self.trunk = nn.Sequential(nn.Linear(6, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2 * p))
        self.norm = Norm()

    def basis(self):
        return self.trunk(self.tfeat)                                    # (M, 2p)

    def forward(self, h0, Q0, U, S, th, phi=None):
        n = self.norm
        thn = 2 * (th - n.TH_LO) / (n.TH_HI - n.TH_LO) - 1
        z = self.enc(torch.cat([h0 - 5.0, Q0 / 100.0, thn], 1))
        phi = self.basis() if phi is None else phi
        Un, Sn = U / n.U_SC, S / 50.0
        cs = []
        for k in range(U.shape[1]):
            z = self.cell(torch.cat([Un[:, k], Sn[:, k], thn], 1), z)
            cs.append(self.head(z))
        c = torch.stack(cs, 1)                                           # (B, K, 2p)
        dh = c[..., :self.p] @ phi[:, :self.p].T / self.p ** 0.5
        dq = c[..., self.p:] @ phi[:, self.p:].T / self.p ** 0.5
        return h0[:, None] + dh, Q0[:, None] + 100.0 * dq


class FlowGeometry(Geometry):
    """Extra indices for pool totals."""
    def __init__(self, N=114):
        super().__init__(N)
        c = PumpedCanal(CanalParams(N=N))
        self.pool_start = torch.tensor(np.r_[0, c.struct[:, 1]]); self.pool_end = torch.tensor(np.r_[c.struct[:, 0], c.M - 1])
        segpool = c.pool[c.seg[:, 1]]
        self.segpool = torch.tensor(segpool)
        self.offpool = torch.tensor(c.off_pool)


class FlowOperator(CausalDeepONet):
    """The operator used in the paper (hourly flow commands). Inputs: commands u_k (5), offtakes d_k (6), parameters theta (3),
    initial state (h0, Q0) and gate openings a0 (4)."""
    def __init__(self, g, K=24, p=128, hid=384):
        super().__init__(g, K, p, hid)
        self.enc = nn.Sequential(nn.Linear(2 * g.M + 4 + 3, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, hid))
        self.cell = nn.GRUCell(5 + 6 + 3, hid)
        self.register_buffer("A_SC", torch.tensor([5.0, 5.0, 5.0, 4.0]))
        self.register_buffer("UQ_SC", torch.tensor([100.0, 100.0, 100.0, 100.0, 20.0]))

    def thn(self, th):
        n = self.norm
        return 2 * (th - n.TH_LO) / (n.TH_HI - n.TH_LO) - 1

    def init_state(self, h0, Q0, a0, th):
        return self.enc(torch.cat([h0 - 5.0, Q0 / 100.0, a0 / self.A_SC, self.thn(th)], 1))

    def step(self, z, u, d, th):
        return self.cell(torch.cat([u / self.UQ_SC, d / 50.0, self.thn(th)], 1), z)

    def decode(self, z, h0, Q0, phi):
        c = self.head(z)
        dh = c[..., :self.p] @ phi[:, :self.p].T / self.p ** 0.5
        dq = c[..., self.p:] @ phi[:, self.p:].T / self.p ** 0.5
        return h0 + dh, Q0 + 100.0 * dq

    def forward(self, h0, Q0, a0, U, D, th):
        phi = self.basis(); z = self.init_state(h0, Q0, a0, th)
        Hs, Qs = [], []
        for k in range(U.shape[1]):
            z = self.step(z, U[:, k], D[:, k], th)
            h, q = self.decode(z, h0, Q0, phi); Hs.append(h); Qs.append(q)
        return torch.stack(Hs, 1), torch.stack(Qs, 1)
