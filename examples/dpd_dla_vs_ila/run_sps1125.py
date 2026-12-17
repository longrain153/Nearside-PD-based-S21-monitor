"""Same DLA/ILA comparison with the DPD (and DAC/ADC) running at 1.125 x baud,
as in the hardware: the 7 taps then span 7/(1.125*baud) seconds, shrinking with baud,
while the transmitter's band-edge phase is fixed in GHz.

Run:  python run_sps1125.py        (4 cores, a few minutes)
"""
import itertools, os, sys
from functools import partial
from multiprocessing import Pool
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dpdsim as D

SPS = 1.125
D.U = 6


def total(dpd_db, floor_db=20.0):
    return -10 * np.log10(10 ** (-dpd_db / 10) + 10 ** (-floor_db / 10))


def run(b, M, kind, rms=0.3, seed=1, ila_it=8, dla_it=15):
    D.FS = SPS * b * 1e9
    rng = np.random.default_rng(seed)
    ns = 12000                       # multiple of 8 -> N = 1.125*ns integer
    u, a, N, s = D.make_signal(b * 1e9, ns, rng, rms=rms)
    ut, at, _, _ = D.make_signal(b * 1e9, ns, rng, rms=rms)
    P = plant(kind, N)
    bas = partial(D.gmp_basis, M=M)
    c0 = D.identity_coefs(M=M)
    ci = D.train_ila(P, u, c0, rng=rng, iters=ila_it, mu=0.5, basis=bas)
    cd = D.train_dla(P, u, c0, rng=rng, iters=dla_it, mu=0.7, basis=bas)
    ev = lambda c: D.evaluate(P, c, ut, at, b * 1e9, s, basis=bas)
    return ev(c0), ev(ci), ev(cd)


def plant(kind, N):
    sp = lambda p, fr=80e9, n=8: (lambda f: D.steep_phase(f, p, fr, n))
    if kind == "memoryless":
        return D.PhasePlant(N, snr_db=40)
    if kind == "band-edge phase, no pre-EQ":
        return D.PhasePlant(N, pre=sp(0.175), post=sp(0.175), snr_db=40)
    if kind == "band-edge phase + linear pre-EQ":
        return D.PhasePlant(N, pre=sp(0.5), post=sp(0.5), snr_db=40, lin_eq=True)
    raise ValueError(kind)


def job(args):
    kind, b, M = args
    return args, run(b, M, kind)


if __name__ == "__main__":
    kinds = ["memoryless", "band-edge phase, no pre-EQ", "band-edge phase + linear pre-EQ"]
    grid = [(k, b, 7) for k in kinds for b in (140, 145, 150, 155)] + \
           [(k, b, 21) for k in kinds[1:] for b in (140, 155)]
    print(f"DPD rate = {SPS} x baud.  7 taps span {7/(SPS*140e9)*1e12:.1f} ps at 140 GBd, "
          f"{7/(SPS*155e9)*1e12:.1f} ps at 155 GBd")
    print(f"{'plant':34s} {'baud':>5s} {'taps':>4s} {'none':>6s} {'ILA':>6s} {'DLA':>6s} {'gap':>6s}  20dB-floor ILA/DLA")
    with Pool(min(4, os.cpu_count() or 1)) as p:
        for (kind, b, M), (n, i, d) in p.imap(job, grid):
            print(f"{kind:34s} {b:4d}G {M:4d} {n:6.1f} {i:6.1f} {d:6.1f} {d - i:+6.1f}  {total(i):.2f}/{total(d):.2f}", flush=True)
