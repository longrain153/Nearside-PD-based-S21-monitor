"""ROSNR figure for the fitted model (raw ILA feedback, receiver adaptive EQ).

Data: `RX_EQ=1 python fit_sweep.py 4 24 0.3` and `RX_EQ=1 EQ_FB=1 python fit_sweep.py 4 24 0.3`
(DPD-limited SNR after a converged 51-tap receiver equalizer). Residual S21 phase in the ILA
feedback: -4*(f/85 GHz)^24, i.e. 0.12 rad at 73.5 GHz and 1.42 rad at 81.4 GHz.
Assumptions: 64QAM, BER threshold BER_TH, other impairments OTHER dB, OSNR in 0.1 nm.
"""
import os
from math import erfc, sqrt
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
BER_TH = 2.8e-2
OTHER = 20.3
MEASURED_155 = 0.5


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


def rosnr(dpd_db, baud_g):
    impl = 1 / (10 ** (-np.asarray(dpd_db) / 10) + 10 ** (-OTHER / 10))
    return 10 * np.log10(1 / (10 ** (-SNR_REQ / 10) - 1 / impl) * np.asarray(baud_g) / 12.5)


BAUD = np.array([140, 145, 150, 155])
NONE = np.array([27.93, 27.93, 27.92, 27.87])
ILA = np.array([31.89, 32.14, 31.88, 29.32])          # raw feedback (hardware ILA)
DLA = np.array([32.06, 32.39, 33.44, 33.56])
ILA_EQ = np.array([31.91, 32.26, 33.33, 33.45])       # feedback equalized by S21^-1 (proposed fix)
TAPS = np.array([7, 11, 21])
ILA_T = np.array([29.32, 30.34, 32.85])               # 155 GBd
DLA_T = np.array([33.56, 33.61, 33.69])

fp = None
for cand in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
    if os.path.exists(cand):
        fp = font_manager.FontProperties(fname=cand)
        break
kw = dict(fontproperties=fp) if fp else {}
C = {"none": "#8a8984", "ILA": "#eb6834", "DLA": "#2a78d6", "fix": "#1baf7a"}

R = {"none": rosnr(NONE, BAUD), "ILA": rosnr(ILA, BAUD), "DLA": rosnr(DLA, BAUD), "fix": rosnr(ILA_EQ, BAUD)}
gap_b = R["ILA"] - R["DLA"]
gap_t = rosnr(ILA_T, 155) - rosnr(DLA_T, 155)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), facecolor="#fcfcfb", gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
for a in ax:
    a.set_facecolor("#fcfcfb")
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
    a.grid(True, color="#e6e5e0", lw=0.8)

lbl = {"none": "不补偿", "ILA": "ILA（反馈只做时延对齐）", "DLA": "DLA", "fix": "ILA（反馈先做 S21 补偿）"}
for k in ("none", "ILA", "DLA", "fix"):
    ls = "--" if k == "fix" else "-"
    ax[0].plot(BAUD, R[k], ls, marker="o", color=C[k], lw=2, ms=7, mec="#fcfcfb", mew=1.5, label=lbl[k])
for k, dy in (("none", 0), ("ILA", 8), ("DLA", -8)):
    ax[0].annotate(f"{R[k][-1]:.2f}", (BAUD[-1], R[k][-1]), xytext=(9, dy), textcoords="offset points",
                   va="center", fontsize=10)
ax[0].set_xticks(BAUD)
ax[0].set_xlim(138, 158)
ax[0].set_xlabel("波特率 (GBd)", **kw); ax[0].set_ylabel("ROSNR (dB, 0.1 nm)", **kw)
ax[0].set_title("ROSNR，7 tap", **kw)
ax[0].legend(prop=fp, frameon=False, loc="upper left", fontsize=9)

ax[1].bar(BAUD, gap_b, width=3, color=C["ILA"])
for b, v in zip(BAUD, gap_b):
    ax[1].annotate(f"{v:.2f}", (b, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10)
ax[1].set_xticks(BAUD)
ax[1].set_xlabel("波特率 (GBd)", **kw); ax[1].set_ylabel("ROSNR 差 ILA - DLA (dB)", **kw)
ax[1].set_title("随波特率：7 tap", **kw)

ax[2].bar(np.arange(len(TAPS)), gap_t, width=0.6, color=C["ILA"])
for i, v in enumerate(gap_t):
    ax[2].annotate(f"{v:.2f}", (i, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10)
ax[2].set_xticks(np.arange(len(TAPS)), [f"{t} tap" for t in TAPS])
ax[2].set_ylabel("ROSNR 差 ILA - DLA (dB)", **kw)
ax[2].set_title("随 tap 数：155 GBd", **kw)

ymax = max(0.6, gap_b.max() * 1.3, gap_t.max() * 1.3)
for a in ax[1:]:
    a.axhline(MEASURED_155, color="#52514e", ls="--", lw=1.1)
    a.set_ylim(0, ymax)
ax[1].annotate(f"实测 {MEASURED_155} dB @155 GBd", (BAUD[0] - 1.5, MEASURED_155), xytext=(0, 5),
               textcoords="offset points", fontsize=9.5, color="#52514e", **kw)

fig.text(0.01, 0.005,
         f"假设：64QAM，BER 门限 {BER_TH:g}（需 SNR {SNR_REQ} dB）；其它收发损伤固定 {OTHER} dB；OSNR 按 12.5 GHz 参考带宽；接收端有收敛的自适应线性均衡。\n"
         "拟合参数：ILA 反馈中未补偿的 S21 残留相位 -4(f/85GHz)^24（73.5 GHz 0.12 rad，81.4 GHz 1.42 rad），驱动 rms 0.3；"
         "预均衡在 DPD 前，DPD 1.125 倍波特率。",
         fontsize=8.5, color="#52514e", **kw)
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = os.path.join(REPO, "docs", "figures", "dpd_rosnr_vs_baud.png")
fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
print("saved", out, f"(BER {BER_TH:g} -> SNR_req {SNR_REQ} dB)")
for k in ("none", "ILA", "DLA", "fix"):
    print(f"{k:5s}", " ".join(f"{v:.2f}" for v in R[k]))
print("gap vs baud", " ".join(f"{v:.2f}" for v in gap_b), "| gap vs taps", " ".join(f"{v:.2f}" for v in gap_t))
