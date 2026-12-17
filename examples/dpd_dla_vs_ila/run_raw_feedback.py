"""Hardware ILA: the captured y is only delay-aligned, NOT S21-equalized, while the main
path has a linear pre-EQ (S21 magnitude+phase) BEFORE the DPD. DPD at 1.125 x baud.

  u -> pre-EQ S21^-1 -> v -> DPD -> x -> TX (band-edge phase around the NL) -> y,  goal y = G u
  ILA : postdistorter fitted on raw y/G -> x, copied in front
  DLA : Gauss-Newton on e = u - y/G
Two GMP variants: linear terms trained ("lin free") or fixed to identity ("lin fixed",
only the nonlinear terms are calibrated, the pre-EQ owns the linear response).

Run:  python run_raw_feedback.py [phi0_rad] [frac_before_NL] [fref_GHz] [n]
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
PHI0 = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
FREF = float(sys.argv[3]) * 1e9 if len(sys.argv) > 3 else 80e9
NEXP = float(sys.argv[4]) if len(sys.argv) > 4 else 8
K, LAGS, KC = 5, (-1, 1), (2, 3)
RX_EQ = bool(int(os.environ.get("RX_EQ", "0")))
EQ_FB = bool(int(os.environ.get("EQ_FB", "0")))   # fix: equalize ILA feedback with S21^-1


def linear_mask(M):
    per = [k == 1 for k in range(1, K + 1)] + [False] * (len(LAGS) * len(KC))
    return np.array(per * M, bool)


def lin(sig, H):
    return np.fft.irfft(np.fft.rfft(sig) * H, len(sig))


def train_ila(P, v, c0, bas, rng, fix_lin, iters=8, mu=0.5, Sinv=None):
    c = c0.copy(); Pv = bas(v); nl = ~linear_mask(len(c) // 9)
    for _ in range(iters):
        x = Pv @ c
        y = P.run(x, rng=rng) / P.G                  # raw feedback, delay already aligned
        if Sinv is not None:
            y = lin(y, Sinv)
        Phi = bas(y)
        if fix_lin:
            cp = c0.copy()
            cp[nl], *_ = np.linalg.lstsq(Phi[:, nl], x - Phi[:, ~nl] @ c0[~nl], rcond=None)
        else:
            cp, *_ = np.linalg.lstsq(Phi, x, rcond=None)
        c = (1 - mu) * c + mu * cp
    return c


def train_dla(P, u, v, c0, bas, rng, fix_lin, iters=15, mu=0.7, lam=1e-6):
    c = c0.copy(); Pv = bas(v)
    free = ~linear_mask(len(c) // 9) if fix_lin else np.ones(len(c), bool)
    for _ in range(iters):
        x = Pv @ c
        e = u - P.run(x, rng=rng) / P.G
        J = P.jac_cols(x, Pv[:, free]) / P.G
        JtJ = J.T @ J
        c[free] += mu * np.linalg.solve(JtJ + lam * np.trace(JtJ) / free.sum() * np.eye(free.sum()), J.T @ e)
    return c


def run(args, rms=0.3, seed=1):
    b, M, fix_lin = args
    D.FS = SPS * b * 1e9
    rng = np.random.default_rng(seed)
    u, a, N, s = D.make_signal(b * 1e9, 12000, rng, rms=rms)
    ut, at, _, _ = D.make_signal(b * 1e9, 12000, rng, rms=rms)
    sp = lambda p: (lambda f: D.steep_phase(f, p, FREF, NEXP))
    P = D.PhasePlant(N, pre=sp(PHI0 * FRAC), post=sp(PHI0 * (1 - FRAC)), snr_db=40)
    Sinv = 1 / (P.A * P.H2[:len(P.A)])
    v, vt = lin(u, Sinv), lin(ut, Sinv)
    bas = partial(D.gmp_basis, M=M)
    c0 = D.identity_coefs(M=M)
    ci = train_ila(P, v, c0, bas, rng, fix_lin, Sinv=Sinv if EQ_FB else None)
    cd = train_dla(P, u, v, c0, bas, rng, fix_lin)
    if RX_EQ:   # receiver adaptive linear equalizer (ROSNR is measured after RX DSP)
        ev = lambda c: D.rx_eq_snr(P.run(bas(vt) @ c, noise=False), ut, at, b * 1e9)
    else:
        ev = lambda c: D.symbol_snr(P.run(bas(vt) @ c, noise=False), at, b * 1e9, s)
    return args, (ev(c0), ev(ci), ev(cd))


if __name__ == "__main__":
    grid = [(b, 7, fx) for fx in (True, False) for b in (140, 145, 150, 155)] + \
           [(155, M, fx) for fx in (True, False) for M in (11, 21)]
    print(f"raw ILA feedback, pre-EQ before DPD, DPD at {SPS} x baud, "
          f"S21 phase -{PHI0}*(f/{FREF/1e9:.0f}G)^{NEXP:g} ({FRAC*100:.0f}% before the NL)")
    print(f"{'GMP linear':>10s} {'baud':>5s} {'taps':>4s} {'none':>6s} {'ILA':>6s} {'DLA':>6s} {'gap':>6s}")
    with Pool(min(4, os.cpu_count() or 1)) as p:
        for (b, M, fx), (n, i, d) in p.imap(run, grid):
            print(f"{'fixed' if fx else 'free':>10s} {b:4d}G {M:4d} {n:6.1f} {i:6.1f} {d:6.1f} {d - i:+6.1f}", flush=True)
