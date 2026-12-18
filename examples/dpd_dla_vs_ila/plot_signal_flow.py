"""Signal-flow sketch: what u, target, x, y are in the ILA calibration, current vs fixed."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "docs", "figures", "dpd_ila_signal_flow.png")
fp = None
for c in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
    if os.path.exists(c):
        fp = font_manager.FontProperties(fname=c)
        break
plt.rcParams["mathtext.fontset"] = "dejavusans"

INK, MUTED = "#0b0b0b", "#52514e"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
PRE_BG, RAW_BG = "#e8f0fb", "#f6efe6"

fig, ax = plt.subplots(figsize=(15, 8.6), facecolor="#fcfcfb")
ax.set_xlim(0, 150); ax.set_ylim(0, 86); ax.axis("off")


def box(x, y, w, h, text, ec=INK, fc="#ffffff", fs=11, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                ec=ec, fc=fc, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontproperties=fp)


def arrow(x0, y0, x1, y1, color=INK, ls="-", lw=1.6):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                                        shrinkA=0, shrinkB=0, mutation_scale=14))


def tag(x, y, text, color=INK, fs=11.5, ha="center", weight="bold"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color, fontproperties=fp, fontweight=weight)


# ---------------- domains ----------------
ax.add_patch(FancyBboxPatch((25.5, 60), 62, 22, boxstyle="round,pad=0.3,rounding_size=2", ec="none", fc=PRE_BG))
tag(56.5, 80.5, "预补偿域（已乘 $S_{21}^{-1}$）", BLUE, 11)
ax.add_patch(FancyBboxPatch((0.5, 60), 22.5, 22, boxstyle="round,pad=0.3,rounding_size=2", ec="none", fc=RAW_BG))
ax.add_patch(FancyBboxPatch((112, 60), 37.5, 22, boxstyle="round,pad=0.3,rounding_size=2", ec="none", fc=RAW_BG))
tag(11.8, 80.5, "未补偿域", ORANGE, 11)
tag(130.7, 80.5, "未补偿域（发端 $S_{21}$ 已把预补偿抵消）", ORANGE, 10)

# ---------------- main path ----------------
Y0, H = 64, 10
box(2, Y0, 15, H, "原始符号\n$u$")
arrow(17.3, Y0 + H / 2, 27, Y0 + H / 2)
box(27, Y0, 16, H, "S21 预补偿\n$S_{21}^{-1}$（长 FIR）")
arrow(43.3, Y0 + H / 2, 55, Y0 + H / 2)
tag(49, Y0 + H / 2 + 3.2, "target", BLUE)
tag(49, Y0 + H / 2 - 3.2, "$S_{21}^{-1}u$", BLUE, 10.5, weight="normal")
box(55, Y0, 15, H, "DPD\n7 tap GMP", ec=BLUE, lw=2)
arrow(70.3, Y0 + H / 2, 92, Y0 + H / 2)
tag(80, Y0 + H / 2 + 3.2, "x", BLUE)
tag(80, Y0 + H / 2 - 3.2, "DSP 输出符号", BLUE, 10, weight="normal")
box(92, Y0, 18, H, "DAC / 驱动 / MZM\n$S_{21}$ + 非线性", fc="#f3f3f1")
arrow(110.3, Y0 + H / 2, 122, Y0 + H / 2)
box(122, Y0, 16, H, "光输出\n$\\approx u$")
arrow(130, Y0 - 0.3, 130, 54)
box(122, 44, 16, 10, "反馈接收\nADC")
ax.plot([130, 130], [43.7, 33], color=INK, lw=1.6)
tag(131.5, 38.5, "y", ORANGE, ha="left")
tag(128.5, 38.5, "y ≈ u，带着 $S_{21}$ 的带边相位", ORANGE, 10, ha="right", weight="normal")

# ---------------- ILA: current ----------------
ax.plot([2, 148], [31.5, 31.5], color="#d0cfc9", lw=0.8)
tag(2, 29.3, "现在的 ILA（对应图中橙色实线）", ORANGE, 12, ha="left")
YC = 16.5
ax.plot([130, 130], [33, 29.5], color=ORANGE, lw=1.6)
ax.plot([130, 117], [29.5, 29.5], color=ORANGE, lw=1.6)
arrow(117, 29.5, 117, YC + 10.4, ORANGE)
box(106, YC, 22, 10, "时延对齐", ec=ORANGE)
arrow(105.7, YC + 5, 84, YC + 5, ORANGE)
box(52, YC, 32, 10, "拟合后逆 P：P(y) ≈ x\ny 未补偿，x 已补偿 → 域不一致", ec=ORANGE, fs=10.5)
arrow(68, YC + 10.3, 68, Y0 - 0.3, ORANGE, ls="--")
tag(69.5, 41, "复制 P 作为 DPD", ORANGE, 10, ha="left", weight="normal")
box(4, YC, 40, 10, "P 被迫把 $S_{21}^{-1}$ 一起学进去\n7 tap 学不完带边色散 → 非线性误差", ec="#d0cfc9", fc="#fbf6f0", fs=10)

# ---------------- ILA: fixed ----------------
tag(2, 11.6, "修正后的 ILA（对应图中绿色虚线）", GREEN, 12, ha="left")
YF = 1.0
box(106, YF, 22, 7.2, "y 先过同一个 $S_{21}^{-1}$\n再做时延对齐", ec=GREEN, fs=10)
box(52, YF, 32, 7.2, "拟合后逆 P：P(y') ≈ x\ny'、x、target 同在预补偿域", ec=GREEN, fs=10)
arrow(105.7, YF + 3.6, 84.3, YF + 3.6, GREEN)
box(4, YF, 40, 7.2, "P 只需学非线性的逆，7 tap 足够\n仿真：与 DLA 差 0.01 dB", ec="#d0cfc9", fc="#f0f8f4", fs=10)
ax.plot([130, 141], [33, 33], color=GREEN, lw=1.6)
ax.plot([141, 141], [33, YF + 3.6], color=GREEN, lw=1.6)
arrow(141, YF + 3.6, 128.6, YF + 3.6, GREEN)
tag(142, 20, "同一个 y", GREEN, 9.5, ha="left", weight="normal")

fig.tight_layout()
fig.savefig(OUT, dpi=150, facecolor=fig.get_facecolor())
print("saved", os.path.abspath(OUT))
