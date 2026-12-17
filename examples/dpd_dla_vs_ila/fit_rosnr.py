"""Scan the residual band-edge phase (strength phi0, sharpness n) and drive level so that the
raw-feedback ILA vs DLA ROSNR gap is ~0 at 140 GBd and ~0.5 dB at 155 GBd (7 taps).

ROSNR conversion as in plot_rosnr.py: 64QAM, BER 2.8e-2, other impairments 20.3 dB, 0.1 nm.
Run:  python fit_rosnr.py
"""
import itertools, os, sys
from math import erfc, sqrt
from multiprocessing import Pool
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v_, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

BER_TH, OTHER = 2.8e-2, 20.3


def ber_64qam(snr_db):
    s_ = 10 ** (snr_db / 10)
    return 4 / 6 * (1 - 1 / 8) * 0.5 * erfc(sqrt(3 * s_ / 63) / sqrt(2))


def required_snr(ber):
    lo, hi = 5.0, 35.0
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if ber_64qam(m) > ber else (lo, m)
    return m


SNR_REQ = required_snr(BER_TH)


def rosnr(dpd_db, baud_g):
    impl = 1 / (10 ** (-dpd_db / 10) + 10 ** (-OTHER / 10))
    return 10 * np.log10(1 / (10 ** (-SNR_REQ / 10) - 1 / impl) * baud_g / 12.5)


def job(args):
    phi0, n, rms, b, M = args
    import run_raw_feedback as R
    R.PHI0, R.FRAC, R.FREF, R.NEXP = phi0, 0.5, 85e9, n
    _, (none, ila, dla) = R.run((b, M, False), rms=rms)
    return args, none, ila, dla


if __name__ == "__main__":
    grid = list(itertools.product((1.0, 2.0, 3.0), (16, 24), (0.3, 0.35), (140, 155), (7,)))
    res = {}
    with Pool(min(4, os.cpu_count() or 1)) as p:
        for (phi0, n, rms, b, M), none, ila, dla in p.imap(job, grid):
            res[(phi0, n, rms, b)] = (none, ila, dla)
    print(f"64QAM BER {BER_TH:g} -> SNR_req {SNR_REQ:.2f} dB, other impairments {OTHER} dB")
    print(f"{'phi0':>5s} {'n':>3s} {'rms':>5s} | {'phase@73.5':>10s} {'@81.4 GHz':>9s} | "
          f"{'DPD gap 140':>11s} {'155':>5s} | {'ROSNR gap 140':>13s} {'155':>5s}")
    for phi0, n, rms in itertools.product((1.0, 2.0, 3.0), (16, 24), (0.3, 0.35)):
        g = []
        for b in (140, 155):
            none, ila, dla = res[(phi0, n, rms, b)]
            g.append((dla - ila, rosnr(ila, b) - rosnr(dla, b)))
        print(f"{phi0:5.1f} {n:3d} {rms:5.2f} | {phi0 * (73.5 / 85) ** n:10.3f} {phi0 * (81.4 / 85) ** n:9.3f} | "
              f"{g[0][0]:+11.2f} {g[1][0]:+5.2f} | {g[0][1]:+13.2f} {g[1][1]:+5.2f}", flush=True)
