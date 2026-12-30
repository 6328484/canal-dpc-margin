Training trajectories (two files of 80 MB) are not stored. They are reproduced by

    python3 dpc/gen_flow.py 1 4000 data/f_a.npz
    python3 dpc/gen_flow.py 2 4000 data/f_b.npz

The generator is deterministic for a given seed. The files are needed only to train again (operator, linear model, policies) and for `dpc/on_policy_error.py`; the closed-loop tests use the stored networks.
