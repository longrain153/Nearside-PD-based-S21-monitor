"""ROSNR vs baud for no DPD / ILA / DLA, from the raw-feedback simulation (7 taps).

Assumptions (edit below):
  64QAM (Gray, nearest-neighbour BER), FEC threshold BER_TH -> required SNR solved below
  other transceiver impairments: fixed 20.3 dB (DLA total implementation SNR ~ 20 dB)
  SNR_ASE = OSNR(0.1 nm) * 12.5 GHz / baud
"""
import os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["axes.unicode_minus"] = False
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
from math import erfc, sqrt
BER_TH = 2.8e-2
OTHER = 20.3


def ber_64qam(snr_db):
    s_ = 10 ** (snr_db / 10)
    return 4 / 6 * (1 - 1 / 8) * 0.5 * erfc(sqrt(3 * s_ / 63) / sqrt(2))


def required_snr(ber):
    lo, hi = 5.0, 35.0
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if ber_64qam(m) > ber else (lo, m)
    return m


SNR_REQ = round(required_snr(BER_TH), 2)

# DPD-limited SNR from `python fit_sweep.py 2.5 24 0.3`: raw ILA feedback, residual S21 phase
# -2.5*(f/85 GHz)^24 split around the NL (0.08 rad at 73.5 GHz, 0.89 rad at 81.4 GHz), 7 taps
FIT_NOTE = "残留相位 -2.5(f/85GHz)^24（73.5 GHz 0.08 rad，81.4 GHz 0.89 rad），驱动 rms 0.3"
BAUD = np.array([140, 145, 150, 155])
NONE = np.array([27.87, 27.87, 27.87, 27.85])
ILA = np.array([31.82, 31.87, 31.82, 29.31])
DLA = np.array([31.97, 32.11, 32.70, 33.78])


def comb(*db):
    return -10 * np.log10(sum(10 ** (-np.asarray(d) / 10) for d in db))


def rosnr(dpd_db, baud_g):
    impl = 10 ** (comb(dpd_db, OTHER) / 10)
    req = 10 ** (SNR_REQ / 10)
    snr_ase = 1 / (1 / req - 1 / impl)
    return 10 * np.log10(snr_ase * baud_g / 12.5)


ideal = 10 * np.log10(10 ** (SNR_REQ / 10) * BAUD / 12.5)
R = {k: rosnr(v, BAUD) for k, v in (("none", NONE), ("ILA", ILA), ("DLA", DLA))}

fp = None
for cand in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
    if os.path.exists(cand):
        fp = font_manager.FontProperties(fname=cand)
        break
kw = dict(fontproperties=fp) if fp else {}

C = {"none": "#8a8984", "ILA": "#eb6834", "DLA": "#2a78d6"}
LBL = {"none": "不补偿", "ILA": "ILA", "DLA": "DLA"}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="#fcfcfb", gridspec_kw=dict(width_ratios=[1.4, 1]))
for a in ax:
    a.set_facecolor("#fcfcfb")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.grid(True, color="#e6e5e0", lw=0.8)
    a.set_xticks(BAUD)

for k in ("none", "ILA", "DLA"):
    ax[0].plot(BAUD, R[k], "-o", color=C[k], lw=2, ms=8, mec="#fcfcfb", mew=2, label=LBL[k])
    dy = {"none": 0, "ILA": 7, "DLA": -7}[k]
    ax[0].annotate(f"{R[k][-1]:.2f}", (BAUD[-1], R[k][-1]), xytext=(9, dy), textcoords="offset points",
                   va="center", fontsize=10, color="#0b0b0b")
ax[0].set_xlabel("波特率 (GBd)", **kw); ax[0].set_ylabel("ROSNR (dB, 0.1 nm)", **kw)
ax[0].set_title("ROSNR：不补偿 / ILA / DLA（7 tap，拟合到实测 0.5 dB）", **kw)
ax[0].set_xlim(138, 158)
ax[0].set_ylim(min(R["DLA"].min(), R["ILA"].min()) - 0.4, R["none"].max() + 0.4)
ax[0].legend(prop=fp, frameon=False, loc="upper left")

d = R["ILA"] - R["DLA"]
ax[1].bar(BAUD, d, width=3, color=C["ILA"])
for b, v in zip(BAUD, d):
    ax[1].annotate(f"{v:.2f} dB", (b, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10)
ax[1].set_xlabel("波特率 (GBd)", **kw); ax[1].set_ylabel("ROSNR 差 ILA - DLA (dB)", **kw)
ax[1].set_title("ILA 相对 DLA 的 ROSNR 代价", **kw)
MEASURED_155 = 0.5                      # hardware ROSNR gap at 155 GBd
ax[1].axhline(MEASURED_155, color="#52514e", ls="--", lw=1.2)
ax[1].annotate(f"实测 {MEASURED_155} dB @155 GBd", (BAUD[0] - 1.5, MEASURED_155), xytext=(0, 5),
               textcoords="offset points", fontsize=10, color="#52514e", **kw)
ax[1].set_ylim(0, max(0.6, d.max() * 1.3))

fig.text(0.01, 0.005, f"假设：64QAM，BER 门限 {BER_TH:g}（需 SNR {SNR_REQ} dB）；其它收发损伤固定 {OTHER} dB；"
         "OSNR 按 12.5 GHz 参考带宽。\nILA 用未补偿 S21 的反馈 y；" + FIT_NOTE + "。",
         fontsize=8.5, color="#52514e", **kw)
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = os.path.join(REPO, "docs", "figures", "dpd_rosnr_vs_baud.png")
fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
print("saved", out, f"(BER {BER_TH:g} -> required SNR {SNR_REQ} dB)")
for k in ("none", "ILA", "DLA"):
    print(k, " ".join(f"{v:.2f}" for v in R[k]))
print("ILA-DLA", " ".join(f"{v:.2f}" for v in d))
