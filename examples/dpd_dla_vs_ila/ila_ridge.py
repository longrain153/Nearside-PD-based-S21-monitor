"""If ILA loses because its LS fit inflates correlated high-order terms, ridge-regularizing
the ILA fit should close most of the gap to DLA."""
import os, sys
from multiprocessing import Pool
from fractions import Fraction
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v_, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dpdsim as D


K, LAGS, KC = 5, (-1, 1), (2, 3)
NONLIN = np.array(sum(([k > 1 for k in range(1, K + 1)] + [True] * (len(LAGS) * len(KC)) for _ in range(7)), []), float)


def train_ila_ridge(P, u, c0, rng, lam, iters=8, mu=0.5):
    c = c0.copy(); Pu = D.gmp_basis(u)
    for _ in range(iters):
        x = Pu @ c
        Phi = D.gmp_basis(P.run(x, rng=rng) / P.G)
        sc = np.linalg.norm(Phi, axis=0)                  # column-normalized ridge
        A = Phi / sc
        R = np.diag(NONLIN) * lam * len(x)              # penalize nonlinear terms only
        cp = np.linalg.solve(A.T @ A + R, A.T @ x) / sc
        c = (1 - mu) * c + mu * cp
    return c


def case(args):
    label, snr, b, lam = args
    D.FS = 200e9
    q = Fraction(200, b).denominator
    rng = np.random.default_rng(1)
    u, a, N, s = D.make_signal(b * 1e9, (12000 // q) * q, rng, rms=0.3)
    ut, at, _, _ = D.make_signal(b * 1e9, (12000 // q) * q, rng, rms=0.3)
    sp = lambda p: (lambda f: D.steep_phase(f, p))
    P = D.PhasePlant(N, pre=sp(0.175), post=sp(0.175), snr_db=snr)
    c0 = D.identity_coefs()
    ev = lambda c: D.evaluate(P, c, ut, at, b * 1e9, s)
    if lam is None:
        return args, ev(D.train_dla(P, u, c0, rng=rng, iters=15, mu=0.7))
    return args, ev(train_ila_ridge(P, u, c0, rng, lam))


if __name__ == "__main__":
    grid = [(lbl, snr, 140, lam) for lbl, snr in (("truncation, fb 40 dB", 40), ("feedback noise, fb 20 dB", 20))
            for lam in (None, 0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4)]
    with Pool(4) as p:
        for (lbl, snr, b, lam), v in p.imap(case, grid):
            tag = "DLA" if lam is None else f"ILA ridge {lam:g}"
            print(f"{lbl:26s} {b}G  {tag:18s} {v:5.1f} dB", flush=True)
