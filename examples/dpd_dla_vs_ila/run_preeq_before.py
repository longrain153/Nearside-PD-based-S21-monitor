"""Hardware architecture: linear pre-EQ (S21 magnitude AND phase) BEFORE the DPD,
DPD / DAC / ADC at 1.125 x baud, 7- or 21-tap real GMP.

  target u  ->  pre-EQ S21^-1  ->  v  ->  DPD  ->  x  ->  Hpre -> tanh -> sin -> Hpost  ->  y
  goal:  y = G*u           (S21 = small-signal Hpre*Hpost)

DLA: Gauss-Newton on e = u - y/G (exact linearized-plant Jacobian).
ILA: postdistorter fitted on z = S21^-1 (y/G) -> x, copied in front (damped).
The DPD must model Hpre^-1 * NL^-1 * Hpre: its memory comes only from the part of
the band-edge phase that sits BEFORE the nonlinearity.

Run:  python run_preeq_before.py      (4 cores, a few minutes)
"""
import itertools, os, sys
from functools import partial
from multiprocessing import Pool
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v_, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dpdsim as D

SPS = 1.125
D.U = 6
PHI0, FREF, NEXP = 1.0, 80e9, 8      # end-to-end S21 phase -PHI0*(f/80 GHz)^8, flat magnitude


def total(dpd_db, floor_db=20.0):
    return -10 * np.log10(10 ** (-dpd_db / 10) + 10 ** (-floor_db / 10))


def rosnr_penalty(dpd_db, floor_db=20.0, snr_req_db=15.0):
    """ROSNR penalty (dB) from the transceiver SNR at a threshold needing snr_req_db."""
    r = 10 ** ((snr_req_db - total(dpd_db, floor_db)) / 10)
    return -10 * np.log10(1 - r) if r < 1 else np.inf


def make_plant(N, frac_pre, phi0=None):
    phi0 = PHI0 if phi0 is None else phi0
    sp = lambda p: (lambda f: D.steep_phase(f, p, FREF, NEXP))
    return D.PhasePlant(N, pre=sp(phi0 * frac_pre), post=sp(phi0 * (1 - frac_pre)), snr_db=40)


def lin(sig, H):
    return np.fft.irfft(np.fft.rfft(sig) * H, len(sig))


def train_ila(P, v, Sinv, c0, bas, rng, iters=8, mu=0.5):
    c = c0.copy(); Pv = bas(v)
    for _ in range(iters):
        x = Pv @ c
        z = lin(P.run(x, rng=rng) / P.G, Sinv)
        cp, *_ = np.linalg.lstsq(bas(z), x, rcond=None)
        c = (1 - mu) * c + mu * cp
    return c


def train_dla(P, u, v, c0, bas, rng, iters=15, mu=0.7, lam=1e-6):
    c = c0.copy(); Pv = bas(v)
    for _ in range(iters):
        x = Pv @ c
        e = u - P.run(x, rng=rng) / P.G
        J = P.jac_cols(x, Pv) / P.G
        JtJ = J.T @ J
        c = c + mu * np.linalg.solve(JtJ + lam * np.trace(JtJ) / len(c) * np.eye(len(c)), J.T @ e)
    return c


def run(b, M, frac_pre, rms=0.25, seed=1, phi0=None):
    D.FS = SPS * b * 1e9
    rng = np.random.default_rng(seed)
    u, a, N, s = D.make_signal(b * 1e9, 12000, rng, rms=rms)
    ut, at, _, _ = D.make_signal(b * 1e9, 12000, rng, rms=rms)
    P = make_plant(N, frac_pre, phi0)
    S21 = P.A * P.H2[:len(P.A)]                 # small-signal end-to-end phase (|S21| = 1)
    Sinv = 1 / S21
    v, vt = lin(u, Sinv), lin(ut, Sinv)
    bas = partial(D.gmp_basis, M=M)
    c0 = D.identity_coefs(M=M)
    ci = train_ila(P, v, Sinv, c0, bas, rng)
    cd = train_dla(P, u, v, c0, bas, rng)
    ev = lambda c: D.symbol_snr(P.run(bas(vt) @ c, noise=False), at, b * 1e9, s)
    return ev(c0), ev(ci), ev(cd)


def job(args):
    frac, b, M, phi0 = args
    return args, run(b, M, frac, phi0=phi0)


if __name__ == "__main__":
    phis = [float(x) for x in sys.argv[1:]] or [PHI0]
    FRAC = float(os.environ.get("FRAC_PRE", "1.0"))
    grid = [(FRAC, b, 7, ph) for ph in phis for b in (140, 145, 150, 155)] + \
           [(FRAC, b, 21, ph) for ph in phis for b in (140, 155)]
    print(f"pre-EQ before DPD, DPD at {SPS} x baud, {FRAC*100:.0f}% of the band-edge phase before the NL")
    print("ROSNR penalty assumes a 20 dB transceiver floor and 15 dB required SNR")
    print(f"{'phi0 @80G':>9s} {'baud':>5s} {'taps':>4s} {'none':>6s} {'ILA':>6s} {'DLA':>6s} {'gap':>6s}  ROSNR penalty ILA/DLA (diff)")
    with Pool(min(4, os.cpu_count() or 1)) as p:
        for (fr, b, M, ph), (n, i, d) in p.imap(job, grid):
            pi, pd = rosnr_penalty(i), rosnr_penalty(d)
            print(f"{ph:7.1f}rad {b:4d}G {M:4d} {n:6.1f} {i:6.1f} {d:6.1f} {d - i:+6.1f}  {pi:.2f}/{pd:.2f} ({pi - pd:+.2f})", flush=True)
