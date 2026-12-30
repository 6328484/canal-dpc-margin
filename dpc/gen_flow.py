"""Training data for the operator and the identified linear model: 24-hour trajectories of the Saint-Venant model.
python3 dpc/gen_flow.py 1 4000 data/f_a.npz ; python3 dpc/gen_flow.py 2 4000 data/f_b.npz   (about 20 min each)"""
import sys, numpy as np
from canal import CanalParams
from sim import Plant, Scenario, _apply
from controllers import FFP

K = 24


def one(rng, ood=False):
    if ood:
        th = np.array([rng.uniform(0.036, 0.040), rng.uniform(4.5e-6, 6.0e-6), rng.uniform(0.58, 0.62)])
    else:
        th = np.array([rng.uniform(0.025, 0.035), rng.uniform(1.5e-6, 4.5e-6), rng.uniform(0.62, 0.72)])
    cp = CanalParams(N=114, n0=th[0], seep=th[1], mu_plant=th[2])
    plant = Plant(seed=int(rng.integers(1e6)), cp=cp, sediment_on=False)
    c = plant.canal
    scen = Scenario(c, seed=int(rng.integers(1e6)))
    d0 = int(rng.integers(0, scen.days - 3))
    ctl = FFP(); ctl.reset(plant, scen)
    t0 = d0 * 86400.0
    c.h[:] = c.par.h_ref; c.Q[:] = scen.sched[d0].sum() + 6.0
    for k in range(72):
        cmd = ctl.act(ctl.observe(plant, scen, t_override=t0))
        _apply(plant, cmd, t0, 3600.0, 2, scen.actual(t0), sediment=False, c_total=0.0)
        ctl.post_step(plant, scen, None, cmd, None)
    ctl.after_warmup(plant, scen)
    t = t0
    for k in range(int(rng.integers(6, 30))):          # unsteady initial state
        cmd = ctl.act(ctl.observe(plant, scen, t_override=t))
        _apply(plant, cmd, t, 3600.0, 2, scen.actual(t), sediment=False, c_total=0.0)
        ctl.post_step(plant, scen, None, cmd, None); t += 3600.0
    h0, Q0, a0 = c.h.copy(), c.Q.copy(), np.concatenate([c.gate_a, [c.tail_a]])
    U = np.zeros((K, 5)); Dd = np.zeros((K, 6)); H = np.zeros((K, c.M)); Qs = np.zeros((K, c.M))
    mode = rng.integers(0, 3)        # 0: local control, 1: local control + random steps, 2: constant commands + random steps
    off = np.zeros(5); fix = None
    for k in range(K):
        cmd = ctl.act(ctl.observe(plant, scen, t_override=t))
        if mode == 2:
            fix = fix or cmd; cmd = dict(Qp=fix["Qp"], gate_Q=fix["gate_Q"].copy(), tail_Q=fix["tail_Q"])
        if mode >= 1 and rng.random() < 0.2:
            off = rng.uniform(-1, 1, 5) * np.array([12, 10, 10, 8, 3])
        u = np.concatenate([[cmd["Qp"]], cmd["gate_Q"], [cmd["tail_Q"]]]) + off
        u = np.clip(u, 0.0, [105, 105, 105, 105, 30])
        cmd = dict(Qp=float(u[0]), gate_Q=u[1:4], tail_Q=float(u[4]))
        act = scen.actual(t)
        _apply(plant, cmd, t, 3600.0, 2, act, sediment=False, c_total=0.0)
        ctl.post_step(plant, scen, None, cmd, None); t += 3600.0
        U[k] = u; Dd[k] = act; H[k] = c.h; Qs[k] = c.Q
    if not (np.all(np.isfinite(H)) and H.min() > 0.3 and H.max() < 7.5):
        return None
    return th, h0, Q0, a0, U, Dd, H, Qs


if __name__ == "__main__":
    seed, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    ood = len(sys.argv) > 4 and sys.argv[4] == "ood"
    rng = np.random.default_rng(seed)
    keys = ("th", "h0", "Q0", "a0", "U", "S", "H", "Q")
    R = {k: [] for k in keys}; bad = 0
    while len(R["th"]) < n:
        try:
            r = one(rng, ood)
        except RuntimeError:
            r = None
        if r is None:
            bad += 1; continue
        for k, v in zip(keys, r):
            R[k].append(v)
        if len(R["th"]) % 250 == 0:
            print(seed, len(R["th"]), bad, flush=True)
    np.savez_compressed(out, **{k: np.array(v, np.float32) for k, v in R.items()}, bad=bad)
    print("done", out, bad)
