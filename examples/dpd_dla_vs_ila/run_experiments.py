"""DLA vs ILA for a 7-tap real GMP DPD on a coherent-TX branch (one quadrature).

Plant (dpdsim.PhasePlant): DPD -> [optional long linear pre-EQ] -> Hpre -> driver tanh
-> MZM sin -> Hpost -> ideal ADC at the DAC rate (200 GS/s, fixed hardware).
Hpre/Hpost: flat magnitude, phase -phi0*(f/fref)^n (steep slope near the band edge).
Signal: PAM4, RRC 0.05, 140 or 155 GBd. Metric: matched-filter symbol SNR of the
noise-free output (DPD-limited); "20 dB floor" combines it with a 20 dB system floor.

ILA: postdistorter fitted on the noisy feedback y -> x, copied to the front, damped.
DLA: Gauss-Newton on the output error with the exact linearized-plant Jacobian
     (the best a DLA with an accurate forward model can do).

Run:  python run_experiments.py            (4 cores ~5 min)
"""
import itertools
import sys
from functools import partial
from multiprocessing import Pool
from fractions import Fraction
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dpdsim as D


def nsym_for(baud_g, target=12000):
    q = Fraction(200, baud_g).denominator
    return max(q, (target // q) * q)


def total(dpd_db, floor_db=20.0):
    return -10 * np.log10(10 ** (-dpd_db / 10) + 10 ** (-floor_db / 10))


def run(b, rms, M, mk, seed=1, ila_it=8, dla_it=15):
    rng = np.random.default_rng(seed)
    ns = nsym_for(b)
    u, a, N, s = D.make_signal(b * 1e9, ns, rng, rms=rms)
    ut, at, _, _ = D.make_signal(b * 1e9, ns, rng, rms=rms)
    P = mk(N)
    bas = partial(D.gmp_basis, M=M)
    c0 = D.identity_coefs(M=M)
    ci = D.train_ila(P, u, c0, rng=rng, iters=ila_it, mu=0.5, basis=bas)
    cd = D.train_dla(P, u, c0, rng=rng, iters=dla_it, mu=0.7, basis=bas)
    ev = lambda c: D.evaluate(P, c, ut, at, b * 1e9, s, basis=bas)
    return ev(c0), ev(ci), ev(cd)


def plant(kind, N):
    sp = lambda p, fr=80e9, n=8: (lambda f: D.steep_phase(f, p, fr, n))
    if kind == "memoryless, fb 40dB":
        return D.PhasePlant(N, snr_db=40)
    if kind == "band-edge phase (no pre-EQ), fb 40dB":
        return D.PhasePlant(N, pre=sp(0.175), post=sp(0.175), snr_db=40)
    if kind == "band-edge phase (no pre-EQ), fb 20dB":
        return D.PhasePlant(N, pre=sp(0.25), post=sp(0.25), snr_db=20)
    if kind == "phase corner 88.5 GHz + linear pre-EQ, fb 40dB":
        return D.PhasePlant(N, post=sp(1.5, 88.5e9, 16), snr_db=40, lin_eq=True)
    raise ValueError(kind)


KINDS = ["memoryless, fb 40dB",
         "band-edge phase (no pre-EQ), fb 40dB",
         "band-edge phase (no pre-EQ), fb 20dB",
         "phase corner 88.5 GHz + linear pre-EQ, fb 40dB"]


def job(args):
    kind, b, M = args
    return args, run(b, 0.3, M, partial(plant, kind))


if __name__ == "__main__":
    grid = list(itertools.product(KINDS, (140, 155), (7, 21)))
    print(f"{'plant':48s} {'baud':>5s} {'taps':>4s} {'none':>6s} {'ILA':>6s} {'DLA':>6s} {'gap':>6s}  20dB-floor ILA/DLA")
    with Pool(min(4, os.cpu_count() or 1)) as p:
        for (kind, b, M), (n, i, d) in p.imap(job, grid):
            print(f"{kind:48s} {b:4d}G {M:4d} {n:6.1f} {i:6.1f} {d:6.1f} {d - i:+6.1f}  {total(i):.2f}/{total(d):.2f}", flush=True)

    print("\nBaud sweep, 7 taps (does the ILA/DLA gap open gradually?)")
    grid2 = list(itertools.product(["memoryless, fb 40dB", "phase corner 88.5 GHz + linear pre-EQ, fb 40dB",
                                    "band-edge phase (no pre-EQ), fb 40dB"], (140, 145, 150, 155), (7,)))
    with Pool(min(4, os.cpu_count() or 1)) as p:
        for (kind, b, M), (n, i, d) in p.imap(job, grid2):
            print(f"{kind:48s} {b:4d}G {M:4d} {n:6.1f} {i:6.1f} {d:6.1f} {d - i:+6.1f}", flush=True)
