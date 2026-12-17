"""Full baud sweep (7 taps) and 155 GBd tap sweep at the fitted residual phase."""
import os, sys
from multiprocessing import Pool
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v_, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_rosnr import rosnr

PHI0, NEXP, RMS = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])


def job(args):
    b, M = args
    import run_raw_feedback as R
    R.PHI0, R.FRAC, R.FREF, R.NEXP = PHI0, 0.5, 85e9, NEXP
    R.RX_EQ = bool(int(os.environ.get("RX_EQ", "0")))
    R.EQ_FB = bool(int(os.environ.get("EQ_FB", "0")))
    _, (none, ila, dla) = R.run((b, M, False), rms=RMS)
    return args, none, ila, dla


if __name__ == "__main__":
    grid = [(b, 7) for b in (140, 145, 150, 155)] + [(155, 11), (155, 21)]
    print(f"phi0={PHI0} n={NEXP:g} fref=85G rms={RMS}  RX adaptive EQ: {os.environ.get('RX_EQ', '0') == '1'}  ILA feedback S21-equalized: {os.environ.get('EQ_FB', '0') == '1'}")
    print(f"{'baud':>5s} {'taps':>4s} {'none':>6s} {'ILA':>6s} {'DLA':>6s} | ROSNR none/ILA/DLA  gap")
    with Pool(4) as p:
        for (b, M), n, i, d in p.imap(job, grid):
            print(f"{b:4d}G {M:4d} {n:6.2f} {i:6.2f} {d:6.2f} | {rosnr(n, b):.2f}/{rosnr(i, b):.2f}/{rosnr(d, b):.2f}  {rosnr(i, b) - rosnr(d, b):+.2f}", flush=True)
