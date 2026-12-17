# DLA vs ILA simulation results (not yet matching the measured trend)

Produced by `python run_experiments.py` (DPD at fixed 200 GS/s, real 7/21-tap GMP, PAM4 RRC 0.05, SNR = DPD-limited matched-filter symbol SNR).

```
plant                                             baud taps   none    ILA    DLA    gap  20dB-floor ILA/DLA
memoryless, fb 40dB                               140G    7   27.9   37.2   38.2   +1.0  19.92/19.93
memoryless, fb 40dB                               140G   21   27.9   37.4   38.3   +0.9  19.92/19.94
memoryless, fb 40dB                               155G    7   27.9   34.8   35.4   +0.5  19.86/19.88
memoryless, fb 40dB                               155G   21   27.9   35.1   35.4   +0.3  19.87/19.88
band-edge phase (no pre-EQ), fb 40dB              140G    7   26.6   37.0   39.2   +2.2  19.92/19.95
band-edge phase (no pre-EQ), fb 40dB              140G   21   26.6   41.3   41.4   +0.0  19.97/19.97
band-edge phase (no pre-EQ), fb 40dB              155G    7   23.5   32.4   32.9   +0.5  19.75/19.78
band-edge phase (no pre-EQ), fb 40dB              155G   21   23.5   37.6   37.8   +0.1  19.93/19.93
band-edge phase (no pre-EQ), fb 20dB              140G    7   25.6   29.8   38.3   +8.5  19.57/19.94
band-edge phase (no pre-EQ), fb 20dB              140G   21   25.6   35.5   41.0   +5.5  19.88/19.97
band-edge phase (no pre-EQ), fb 20dB              155G    7   21.2   28.5   30.7   +2.3  19.42/19.65
band-edge phase (no pre-EQ), fb 20dB              155G   21   21.2   34.0   37.9   +3.9  19.83/19.93
phase corner 88.5 GHz + linear pre-EQ, fb 40dB    140G    7   27.9   34.2   37.0   +2.8  19.84/19.91
phase corner 88.5 GHz + linear pre-EQ, fb 40dB    140G   21   27.9   38.6   37.8   -0.8  19.94/19.93
phase corner 88.5 GHz + linear pre-EQ, fb 40dB    155G    7   27.8   33.9   34.5   +0.7  19.83/19.85
phase corner 88.5 GHz + linear pre-EQ, fb 40dB    155G   21   27.8   34.8   34.9   +0.0  19.86/19.86

Baud sweep, 7 taps (does the ILA/DLA gap open gradually?)
memoryless, fb 40dB                               140G    7   27.9   37.2   38.2   +1.0
memoryless, fb 40dB                               145G    7   27.9   36.4   37.3   +0.9
memoryless, fb 40dB                               150G    7   27.9   35.8   36.3   +0.5
memoryless, fb 40dB                               155G    7   27.9   34.8   35.4   +0.5
phase corner 88.5 GHz + linear pre-EQ, fb 40dB    140G    7   27.9   34.2   37.0   +2.8
phase corner 88.5 GHz + linear pre-EQ, fb 40dB    145G    7   27.9   34.3   36.4   +2.1
phase corner 88.5 GHz + linear pre-EQ, fb 40dB    150G    7   27.9   34.2   35.4   +1.2
phase corner 88.5 GHz + linear pre-EQ, fb 40dB    155G    7   27.8   33.9   34.5   +0.7
band-edge phase (no pre-EQ), fb 40dB              140G    7   26.6   37.0   39.2   +2.2
band-edge phase (no pre-EQ), fb 40dB              145G    7   25.8   35.9   37.3   +1.4
band-edge phase (no pre-EQ), fb 40dB              150G    7   24.8   34.2   35.1   +1.0
band-edge phase (no pre-EQ), fb 40dB              155G    7   23.5   32.4   32.9   +0.5
```

Measured on hardware: gap 0 at 140 GBd, opening gradually to 155 GBd with 7 taps, 0 again with 20 taps.
Simulated: the 7-tap gap closes with 21 taps (matches), but shrinks from 140 to 155 GBd (opposite).
Suspected cause of the mismatch: the fixed 200 GS/s DPD rate caps both methods equally at 155 GBd (see the memoryless rows); the hardware DPD sample rate, GMP structure, pre-EQ placement and ILA averaging are still unknown.

## DPD rate = 1.125 x baud (hardware value)

```
DPD rate = 1.125 x baud.  7 taps span 44.4 ps at 140 GBd, 40.1 ps at 155 GBd
plant                               baud taps   none    ILA    DLA    gap  20dB-floor ILA/DLA
memoryless                          140G    7   27.9   31.8   31.9   +0.1  19.72/19.73
memoryless                          145G    7   27.9   31.8   31.9   +0.1  19.72/19.73
memoryless                          150G    7   27.9   31.8   31.9   +0.1  19.72/19.73
memoryless                          155G    7   27.9   31.8   31.9   +0.1  19.72/19.73
band-edge phase, no pre-EQ          140G    7   26.6   30.9   31.1   +0.1  19.66/19.67
band-edge phase, no pre-EQ          145G    7   25.8   30.4   30.5   +0.1  19.62/19.63
band-edge phase, no pre-EQ          150G    7   24.8   29.6   29.6   +0.1  19.54/19.55
band-edge phase, no pre-EQ          155G    7   23.5   28.5   28.5   +0.1  19.42/19.43
band-edge phase + linear pre-EQ     140G    7   27.8   31.7   31.8   +0.2  19.71/19.72
band-edge phase + linear pre-EQ     145G    7   27.8   31.6   31.7   +0.2  19.71/19.72
band-edge phase + linear pre-EQ     150G    7   27.8   31.4   31.6   +0.2  19.70/19.71
band-edge phase + linear pre-EQ     155G    7   27.7   31.2   31.4   +0.2  19.68/19.69
band-edge phase, no pre-EQ          140G   21   26.6   31.7   31.9   +0.2  19.71/19.73
band-edge phase, no pre-EQ          155G   21   23.5   31.7   32.0   +0.2  19.72/19.73
band-edge phase + linear pre-EQ     140G   21   27.8   31.5   31.7   +0.2  19.70/19.72
band-edge phase + linear pre-EQ     155G   21   27.7   31.1   31.3   +0.3  19.67/19.69
```

All plants cap near 32 dB, the same for ILA and DLA: at 1.125 sps the DPD's own nonlinear products alias inside its sampling grid. 7 vs 21 taps matters (3 dB at 155 GBd without pre-EQ) but ILA = DLA there, because that loss is linear-phase truncation, where both methods reach the same filter. No ILA deficit that grows with baud yet.

## Hardware architecture: linear pre-EQ (S21 magnitude + phase) BEFORE the DPD, DPD at 1.125 x baud

Band-edge phase 1 rad at 80 GHz, split before/after the nonlinearity (`python run_preeq_before.py`):
```
pre-EQ before DPD, DPD at 1.125 x baud, S21 phase -1.0*(f/80G)^8
 phase before NL  baud taps   none    ILA    DLA    gap  20dB-floor ILA/DLA
            100%  140G    7   30.5   35.4   35.4   +0.1  19.88/19.88
            100%  145G    7   30.5   35.4   35.5   +0.1  19.88/19.88
            100%  150G    7   30.5   35.6   35.7   +0.1  19.88/19.88
            100%  155G    7   30.5   35.9   35.9   +0.1  19.89/19.89
             50%  140G    7   30.5   35.6   35.7   +0.1  19.88/19.88
             50%  145G    7   30.5   35.9   35.9   +0.1  19.89/19.89
             50%  150G    7   30.5   36.3   36.3   +0.1  19.90/19.90
             50%  155G    7   30.4   36.9   36.9   +0.1  19.91/19.91
              0%  140G    7   30.4   35.7   35.7   +0.1  19.88/19.89
              0%  145G    7   30.4   35.9   36.0   +0.1  19.89/19.89
              0%  150G    7   30.2   36.4   36.4   +0.1  19.90/19.90
              0%  155G    7   30.0   37.0   37.1   +0.1  19.91/19.92
            100%  140G   21   30.5   35.3   35.4   +0.1  19.87/19.88
            100%  155G   21   30.5   35.9   36.0   +0.1  19.89/19.89
             50%  140G   21   30.5   35.5   35.6   +0.1  19.88/19.88
             50%  155G   21   30.4   36.8   36.9   +0.1  19.91/19.91
```
Stronger phase, all before the NL (`python run_preeq_before.py 3 6`):
```
pre-EQ before DPD, DPD at 1.125 x baud, all band-edge phase before the NL
ROSNR penalty assumes a 20 dB transceiver floor and 15 dB required SNR
phi0 @80G  baud taps   none    ILA    DLA    gap  ROSNR penalty ILA/DLA (diff)
    3.0rad  140G    7   30.5   36.3   36.4   +0.1  1.70/1.70 (+0.00)
    3.0rad  145G    7   30.5   37.0   37.0   +0.1  1.69/1.69 (+0.00)
    3.0rad  150G    7   30.5   37.2   37.3   +0.1  1.69/1.69 (+0.00)
    3.0rad  155G    7   30.5   36.6   36.6   +0.1  1.70/1.69 (+0.00)
    6.0rad  140G    7   30.5   36.9   37.0   +0.1  1.69/1.69 (+0.00)
    6.0rad  145G    7   30.5   36.0   36.1   +0.1  1.70/1.70 (+0.00)
    6.0rad  150G    7   30.5   36.3   36.4   +0.1  1.70/1.70 (+0.00)
    6.0rad  155G    7   30.5   36.8   36.8   +0.1  1.69/1.69 (+0.00)
    3.0rad  140G   21   30.5   36.4   36.6   +0.1  1.70/1.70 (+0.00)
    3.0rad  155G   21   30.5   36.6   36.7   +0.1  1.69/1.69 (+0.00)
    6.0rad  140G   21   30.5   37.0   37.1   +0.1  1.69/1.69 (+0.00)
    6.0rad  155G   21   30.5   36.7   36.8   +0.1  1.69/1.69 (+0.00)
```
Stronger phase, all after the NL (`FRAC_PRE=0 python run_preeq_before.py 3 6`):
```
pre-EQ before DPD, DPD at 1.125 x baud, 0% of the band-edge phase before the NL
ROSNR penalty assumes a 20 dB transceiver floor and 15 dB required SNR
phi0 @80G  baud taps   none    ILA    DLA    gap  ROSNR penalty ILA/DLA (diff)
    3.0rad  140G    7   29.7   38.1   38.1   +0.1  1.68/1.68 (+0.00)
    3.0rad  145G    7   29.3   39.3   39.3   +0.1  1.67/1.67 (+0.00)
    3.0rad  150G    7   28.7   40.0   40.1   +0.0  1.67/1.67 (+0.00)
    3.0rad  155G    7   28.2   39.7   39.8   +0.0  1.67/1.67 (+0.00)
    6.0rad  140G    7   28.4   40.0   40.0   +0.0  1.67/1.67 (+0.00)
    6.0rad  145G    7   27.8   39.4   39.4   +0.0  1.67/1.67 (+0.00)
    6.0rad  150G    7   27.2   40.0   40.1   +0.1  1.67/1.67 (+0.00)
    6.0rad  155G    7   26.7   40.7   40.8   +0.1  1.67/1.67 (+0.00)
    3.0rad  140G   21   29.7   38.0   38.1   +0.1  1.68/1.68 (+0.00)
    3.0rad  155G   21   28.2   39.7   39.8   +0.1  1.67/1.67 (+0.00)
    6.0rad  140G   21   28.4   39.9   40.0   +0.1  1.67/1.67 (+0.00)
    6.0rad  155G   21   26.7   40.7   40.8   +0.1  1.67/1.67 (+0.00)
```

No ILA/DLA gap and no 7-vs-21-tap difference in this architecture: the pre-EQ removes the linear memory, and a phase that is steep only near the band edge leaves too little nonlinear memory to exhaust 7 taps. The measured 155 GBd gap therefore needs a nonlinear memory effect that the small-signal S21 does not show.

`coef_pattern.py`: where ILA loses (200 GS/s cases), its centre-tap high-order terms are inflated 3-180x vs DLA. `ila_ridge.py`: ridge on the nonlinear terms does not recover the gap, so it is a bias of the ILA objective, not fit variance.

## Driver compression rising with frequency (`python run_tail.py 2 4 0.05`)
```
Extra compression beta=0.05 x (1 + 2.0*(f/80G)^4): nonlinearity grows with frequency; pre-EQ before DPD, DPD at 1.125 x baud
 baud taps  span ps   none    ILA    DLA    gap
 140G    7     44.4   27.4   30.9   31.2   +0.3
 145G    7     42.9   27.3   30.8   31.2   +0.3
 150G    7     41.5   27.3   30.7   31.1   +0.4
 155G    7     40.1   27.3   30.7   31.1   +0.4
 155G    9     51.6   27.3   30.6   31.1   +0.5
 155G   11     63.1   27.3   30.6   31.1   +0.5
 155G   15     86.0   27.3   30.5   31.0   +0.5
 155G   21    120.4   27.3   30.4   31.0   +0.6
 140G    5     31.7   27.4   30.9   31.1   +0.3
```
DPD stays near 31 dB for both methods and all tap counts: the same level as the memoryless plant at 1.125 sps (31.9 dB), i.e. the DPD's own in-grid aliasing ceiling dominates. Not reproduced.

## ILA on raw, delay-aligned feedback (no S21 equalization), as in hardware

`python run_raw_feedback.py 1.0 0.5` (0.5 rad of S21 phase left at the 140 GBd band edge):
```
raw ILA feedback, pre-EQ before DPD, DPD at 1.125 x baud, S21 phase -1.0*(f/80G)^8 (50% before the NL)
GMP linear  baud taps   none    ILA    DLA    gap
     fixed  140G    7   27.8   23.1   32.2   +9.1
     fixed  145G    7   27.8   20.9   32.4  +11.5
     fixed  150G    7   27.8   18.7   32.8  +14.0
     fixed  155G    7   27.7   16.5   33.2  +16.7
      free  140G    7   27.8   23.1   32.3   +9.2
      free  145G    7   27.8   20.9   32.5  +11.6
      free  150G    7   27.8   18.7   32.9  +14.2
      free  155G    7   27.7   16.5   33.6  +17.1
     fixed  155G   11   27.7   15.4   33.2  +17.8
     fixed  155G   21   27.7   15.6   33.2  +17.6
      free  155G   11   27.7   15.4   33.6  +18.2
      free  155G   21   27.7   15.6   33.5  +17.9
```
`python run_raw_feedback.py 0.5 0.5 85 16` (sharper corner: 0.05 rad at 73.5 GHz, 0.25 rad at 81.4 GHz):
```
raw ILA feedback, pre-EQ before DPD, DPD at 1.125 x baud, S21 phase -0.5*(f/85G)^16 (50% before the NL)
GMP linear  baud taps   none    ILA    DLA    gap
     fixed  140G    7   27.9   31.7   31.9   +0.2
     fixed  145G    7   27.9   31.7   31.9   +0.2
     fixed  150G    7   27.9   31.5   31.9   +0.4
     fixed  155G    7   27.9   31.0   32.0   +1.0
      free  140G    7   27.9   31.8   31.9   +0.2
      free  145G    7   27.9   31.7   32.0   +0.2
      free  150G    7   27.9   31.5   32.0   +0.4
      free  155G    7   27.9   31.1   32.1   +1.0
     fixed  155G   11   27.9   30.5   32.0   +1.5
     fixed  155G   21   27.9   30.6   31.9   +1.4
      free  155G   11   27.9   30.5   32.1   +1.6
      free  155G   21   27.9   30.6   32.0   +1.4
```
Reproduces: equal at 140 GBd, gap opening gradually to ~1 dB DPD-limited SNR at 155 GBd, DLA flat in taps. Does not reproduce: ILA improving with taps (simulated ILA gets slightly worse). With the feedback equalized by S21^-1 (run_preeq_before.py) the gap is ~0.1 dB everywhere.

## Fit to the measured 0.5 dB ROSNR gap (64QAM, BER 2.8e-2)

`python fit_rosnr.py`:
```
64QAM BER 0.028 -> SNR_req 17.65 dB, other impairments 20.3 dB
 phi0   n   rms | phase@73.5 @81.4 GHz | DPD gap 140   155 | ROSNR gap 140   155
  1.0  16  0.30 |      0.098     0.500 |       +0.27 +3.29 |         +0.02 +0.39
  1.0  16  0.35 |      0.098     0.500 |       +0.40 +2.13 |         +0.08 +0.49
  1.0  24  0.30 |      0.031     0.354 |       +0.14 +0.68 |         +0.01 +0.06
  1.0  24  0.35 |      0.031     0.354 |       +0.35 +0.63 |         +0.07 +0.11
  2.0  16  0.30 |      0.195     1.001 |       +0.69 +9.02 |         +0.06 +2.23
  2.0  16  0.35 |      0.195     1.001 |       +0.59 +7.24 |         +0.12 +3.18
  2.0  24  0.30 |      0.061     0.708 |       +0.15 +3.08 |         +0.01 +0.28
  2.0  24  0.35 |      0.061     0.708 |       +0.35 +2.49 |         +0.07 +0.45
  3.0  16  0.30 |      0.293     1.501 |       +1.35 +13.50 |         +0.14  +nan
  3.0  16  0.35 |      0.293     1.501 |       +0.94 +11.69 |         +0.20  +nan
  3.0  24  0.30 |      0.092     1.062 |       +0.16 +5.46 |         +0.01 +0.66
  3.0  24  0.35 |      0.092     1.062 |       +0.35 +4.26 |         +0.07 +0.96
```
`python fit_sweep.py 2.5 24 0.3`:
```
phi0=2.5 n=24 fref=85G rms=0.3
 baud taps   none    ILA    DLA | ROSNR none/ILA/DLA  gap
 140G    7  27.87  31.82  31.97 | 32.55/31.92/31.91  +0.01
 145G    7  27.87  31.87  32.11 | 32.71/32.07/32.05  +0.02
 150G    7  27.87  31.82  32.70 | 32.85/32.22/32.15  +0.07
 155G    7  27.85  29.31  33.78 | 33.00/32.69/32.22  +0.46
 155G   11  27.85  27.78  33.78 | 33.00/33.02/32.22  +0.80
 155G   21  27.85  28.72  33.77 | 33.00/32.80/32.22  +0.58
```
Fit needs ~0.1 rad of un-equalized S21 phase in the ILA feedback at 73.5 GHz and ~0.9 rad at 81.4 GHz. Baud trend matches; tap trend still does not (simulated ILA gets worse with taps).

## With a receiver adaptive linear equalizer (ROSNR is measured after RX DSP): all four observations reproduced

`RX_EQ=1 python fit_sweep.py 2.5 24 0.3`:
```
phi0=2.5 n=24 fref=85G rms=0.3  RX adaptive EQ: True
 baud taps   none    ILA    DLA | ROSNR none/ILA/DLA  gap
 140G    7  27.93  31.85  32.00 | 32.54/31.92/31.90  +0.01
 145G    7  27.93  31.97  32.14 | 32.69/32.06/32.05  +0.02
 150G    7  27.92  32.29  32.73 | 32.84/32.18/32.15  +0.03
 155G    7  27.91  30.77  33.80 | 32.99/32.47/32.22  +0.25
 155G   11  27.91  31.17  33.81 | 32.99/32.43/32.22  +0.21
 155G   21  27.91  33.06  33.81 | 32.99/32.27/32.22  +0.05
```
`RX_EQ=1 python fit_sweep.py 4 24 0.3` (fitted to the measured 0.5 dB):
```
phi0=4.0 n=24 fref=85G rms=0.3  RX adaptive EQ: True
 baud taps   none    ILA    DLA | ROSNR none/ILA/DLA  gap
 140G    7  27.93  31.89  32.06 | 32.54/31.91/31.90  +0.01
 145G    7  27.93  32.14  32.39 | 32.69/32.05/32.03  +0.02
 150G    7  27.92  31.88  33.44 | 32.84/32.22/32.10  +0.12
 155G    7  27.87  29.32  33.56 | 33.00/32.68/32.23  +0.45
 155G   11  27.87  30.34  33.61 | 33.00/32.53/32.23  +0.30
 155G   21  27.87  32.85  33.69 | 33.00/32.28/32.23  +0.05
```
Fix, ILA feedback equalized by S21^-1 (`RX_EQ=1 EQ_FB=1 python fit_sweep.py 4 24 0.3`):
```
phi0=4.0 n=24 fref=85G rms=0.3  RX adaptive EQ: True  ILA feedback S21-equalized: True
 baud taps   none    ILA    DLA | ROSNR none/ILA/DLA  gap
 140G    7  27.93  31.91  32.06 | 32.54/31.91/31.90  +0.01
 145G    7  27.93  32.26  32.39 | 32.69/32.04/32.03  +0.01
 150G    7  27.92  33.33  33.44 | 32.84/32.11/32.10  +0.01
 155G    7  27.87  33.45  33.56 | 33.00/32.24/32.23  +0.01
 155G   11  27.87  33.51  33.61 | 33.00/32.24/32.23  +0.01
 155G   21  27.87  33.57  33.69 | 33.00/32.23/32.23  +0.01
```

Why the tap trend flipped: without the RX equalizer, the linear part of ILA's error (S21 compensated twice) dominated and grew with taps. The receiver removes it, leaving the nonlinear part: ILA's postdistorter sees y dispersed by the residual band-edge phase, so its nonlinear terms need long memory; more taps fix that. DLA's predistorter sees the clean pre-equalized signal and is already optimal at 7 taps.
