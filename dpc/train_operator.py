"""Train the causal neural operator.  SEED=0 python3 dpc/train_operator.py <name> <n_samples> 0 60  -> networks/fnet_<name>.pt"""
import sys, time, json, numpy as np, torch
import surrogate as S
torch.manual_seed(int(__import__('os').environ.get('SEED','0'))); torch.set_num_threads(int(__import__("os").environ.get("NT", "1")))
name, n_lab, lam, epochs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
g = S.FlowGeometry()
files = [f for f in ("data/f_a.npz", "data/f_b.npz") if __import__("os").path.exists(f)]
D = [np.load(f) for f in files]
keys = ("h0", "Q0", "a0", "U", "S", "th", "H", "Q")
data = {k: torch.tensor(np.concatenate([d[k] for d in D])) for k in keys}
N = data["h0"].shape[0]
perm = torch.randperm(N, generator=torch.Generator().manual_seed(1))
test_idx, pool_idx = perm[:1000], perm[1000:]
lab_idx = pool_idx[:n_lab]
take = lambda idx: {k: v[idx] for k, v in data.items()}
TR, RS = take(lab_idx), take(pool_idx)
net = S.FlowOperator(g)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
bs = 64; spe = len(pool_idx) // bs
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * spe)
SC_B = 0.4
fw = lambda B: net(B["h0"], B["Q0"], B["a0"], B["U"], B["S"], B["th"])
t0 = time.time()
for ep in range(epochs):
    pl = torch.randperm(len(lab_idx)); pr = torch.randperm(len(pool_idx)); tot = [0.0, 0.0]
    for s in range(spe):
        il = pl[(s * bs) % len(lab_idx):][:bs]
        if len(il) < bs: il = pl[:bs]
        B = {k: v[il] for k, v in TR.items()}
        H, Q = fw(B)
        L = (H - B["H"]).pow(2).mean() / 0.01 ** 2 + (Q - B["Q"]).pow(2).mean(); tot[0] += L.item()
        opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    if ep % 10 == 0 or ep == epochs - 1:
        print(f"{name} ep {ep} data {tot[0]/spe:.3f} bal {tot[1]/spe:.3f} t {time.time()-t0:.0f}s", flush=True)
torch.save(net.state_dict(), f"networks/fnet_{name}.pt")
json.dump(dict(name=name, n_lab=n_lab, lam=lam, epochs=epochs, train_s=time.time() - t0), open(f"networks/fmeta_{name}.json", "w"))
print("done", name)
