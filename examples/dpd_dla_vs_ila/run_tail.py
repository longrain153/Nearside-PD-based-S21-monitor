"""Hardware architecture (pre-EQ before DPD, DPD at 1.125 x baud) with a driver whose
compression grows with frequency (TailPlant with a rising response on the 3rd-order term). Does the ILA/DLA gap
(i) vanish at 140 GBd / 7 taps, (ii) open gradually towards 155 GBd, (iii) close gradually
as taps are added at 155 GBd?

Run:  python run_tail.py [a] [n] [beta]     compression term x (1 + a*(f/80 GHz)^n)
"""
import os, sys
from functools import partial
from multiprocessing import Pool
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v_, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dpdsim as D

SPS = 1.125
D.U = 6
A_RISE = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0      # compression x(1+A) at 80 GHz
N_RISE = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
BETA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05


def run(args, rms=0.3, seed=1):
    b, M = args
    D.FS = SPS * b * 1e9
    rng = np.random.default_rng(seed)
    u, a, N, s = D.make_signal(b * 1e9, 12000, rng, rms=rms)
    ut, at, _, _ = D.make_signal(b * 1e9, 12000, rng, rms=rms)
    P = D.TailPlant(N, beta=BETA, hc=D.rising(A_RISE, 80e9, N_RISE), snr_db=40)
    bas = partial(D.gmp_basis, M=M)
    c0 = D.identity_coefs(M=M)
    ci = D.train_ila(P, u, c0, rng=rng, iters=8, mu=0.5, basis=bas)
    cd = D.train_dla(P, u, c0, rng=rng, iters=15, mu=0.7, basis=bas)
    ev = lambda c: D.evaluate(P, c, ut, at, b * 1e9, s, basis=bas)
    return args, (ev(c0), ev(ci), ev(cd))


if __name__ == "__main__":
    grid = [(b, 7) for b in (140, 145, 150, 155)] + [(155, M) for M in (9, 11, 15, 21)] + [(140, 5)]
    print(f"Extra compression beta={BETA} x (1 + {A_RISE}*(f/80G)^{N_RISE:g}): nonlinearity grows with frequency;"
          f" pre-EQ before DPD, DPD at {SPS} x baud")
    print(f"{'baud':>5s} {'taps':>4s} {'span ps':>8s} {'none':>6s} {'ILA':>6s} {'DLA':>6s} {'gap':>6s}")
    with Pool(min(4, os.cpu_count() or 1)) as p:
        for (b, M), (n, i, d) in p.imap(run, grid):
            print(f"{b:4d}G {M:4d} {M / (SPS * b * 1e9) * 1e12:8.1f} {n:6.1f} {i:6.1f} {d:6.1f} {d - i:+6.1f}", flush=True)
