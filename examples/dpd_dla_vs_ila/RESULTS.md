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
