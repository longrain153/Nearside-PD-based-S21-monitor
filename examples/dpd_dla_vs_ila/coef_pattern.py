"""Which GMP terms does ILA over-size relative to DLA, in the cases where it loses?"""
import os, sys
from functools import partial
from multiprocessing import Pool
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v_, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dpdsim as D

K, LAGS, KC = 5, (-1, 1), (2, 3)
NAMES = []
for m in range(-3, 4):
    NAMES += [f"m{m:+d} |x|^{k-1}x" for k in range(1, K + 1)]
    NAMES += [f"m{m:+d} x|x(l{l:+d})|^{k-1}" for l in LAGS for k in KC]


def case(args):
    label, snr, b = args
    D.FS = 200e9
    from fractions import Fraction
    q = Fraction(200, b).denominator
    ns = (12000 // q) * q
    rng = np.random.default_rng(1)
    u, a, N, s = D.make_signal(b * 1e9, ns, rng, rms=0.3)
    ut, at, _, _ = D.make_signal(b * 1e9, ns, rng, rms=0.3)
    sp = lambda p: (lambda f: D.steep_phase(f, p))
    P = D.PhasePlant(N, pre=sp(0.175), post=sp(0.175), snr_db=snr)
    c0 = D.identity_coefs()
    ci = D.train_ila(P, u, c0, rng=rng, iters=8, mu=0.5)
    cd = D.train_dla(P, u, c0, rng=rng, iters=15, mu=0.7)
    ev = lambda c: D.evaluate(P, c, ut, at, b * 1e9, s)
    # contribution of each term to the DPD output (coefficient x basis rms) -> scale-free comparison
    rmsb = np.std(D.gmp_basis(u), axis=0)
    return label, ev(ci), ev(cd), ci * rmsb, cd * rmsb


if __name__ == "__main__":
    cases = [("truncation (fb 40 dB)", 40, 140), ("feedback noise (fb 20 dB)", 20, 140)]
    with Pool(2) as p:
        for label, si, sd, wi, wd in p.map(case, cases):
            print(f"\n{label}: ILA {si:.1f} dB, DLA {sd:.1f} dB")
            nl = np.array([not n.endswith("|^0x") for n in NAMES])
            ratio_nl = np.linalg.norm(wi[nl]) / np.linalg.norm(wd[nl])
            print(f"  total nonlinear-term weight ILA/DLA = {ratio_nl:.2f}")
            order = np.argsort(-np.abs(wi - wd))[:8]
            print("  largest differences (term contribution, ILA vs DLA):")
            for j in order:
                print(f"    {NAMES[j]:22s}  ILA {wi[j]:+.4f}  DLA {wd[j]:+.4f}  |ILA|/|DLA| {abs(wi[j]) / max(abs(wd[j]), 1e-9):5.2f}")
