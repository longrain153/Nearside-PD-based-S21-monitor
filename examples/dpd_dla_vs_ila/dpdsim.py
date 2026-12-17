"""DLA vs ILA for a 7-tap GMP DPD on a Wiener-Hammerstein coherent-TX branch."""
import numpy as np

FS = 200e9            # DAC / DSP / ADC rate, fixed hardware
U = 4                 # analog oversampling for the nonlinear stage
ROLL = 0.05
LEVELS = np.array([-3., -1., 1., 3.]) / np.sqrt(5)


def butter(f, fc, n):
    k = np.arange(1, n + 1)
    poles = np.exp(1j * np.pi * (2 * k + n - 1) / (2 * n))
    s = 1j * f / fc
    H = np.ones_like(s, complex)
    for p in poles:
        H *= (-p) / (s - p)
    return H


def rrc(f, baud, roll=ROLL):
    x = np.abs(f) / baud
    H = np.zeros_like(x)
    H[x <= (1 - roll) / 2] = 1
    m = (x > (1 - roll) / 2) & (x <= (1 + roll) / 2)
    H[m] = np.sqrt(0.5 * (1 + np.cos(np.pi / roll * (x[m] - (1 - roll) / 2))))
    return H


class Plant:
    """preEQ -> DAC(sinc) -> H1 -> driver tanh -> MZM sin -> H2 -> ideal ADC."""

    def __init__(self, N, f1=50e9, n1=3, f2=55e9, n2=2, g=0.9, vs=0.9,
                 preeq_max_db=14.0, snr_db=30.0, preeq=True,
                 obs_fc=None, obs_n=8, obs_eq_db=20.0):
        self.N = N
        self.f = np.fft.rfftfreq(N, 1 / FS)
        self.fa = np.fft.rfftfreq(N * U, 1 / (FS * U))
        self.g, self.vs = g, vs
        self.Hlin1 = np.sinc(self.f / FS) * butter(self.f, f1, n1)
        self.H2 = butter(self.fa, f2, n2)
        H2n = self.H2[:len(self.f)]
        Hss = self.Hlin1 * H2n
        if preeq:
            d = 10 ** (-preeq_max_db / 10)
            self.PEQ = np.conj(Hss) / (np.abs(Hss) ** 2 + d)
            self.PEQ /= np.abs(self.PEQ[0])
        else:
            self.PEQ = np.ones_like(Hss)
        self.A = self.PEQ * self.Hlin1          # linear part before the NL, at FS
        # observation receiver (feedback path): band-limited, then equalized in-band
        if obs_fc is None:
            self.OBS = np.ones(len(self.f), complex)
        else:
            Ho = butter(self.f, obs_fc, obs_n)
            d = 10 ** (-obs_eq_db / 10)
            self.OBS = Ho * np.conj(Ho) / (np.abs(Ho) ** 2 + d) * (1 + d)

        self.snr_db = snr_db
        rng = np.random.default_rng(0)
        u0 = rng.standard_normal(N) * 1e-4
        y0 = self.run(u0, noise=False)
        self.G = np.dot(y0, u0) / np.dot(u0, u0)   # small-signal gain

    def _w(self, x):
        X = np.fft.rfft(x, axis=-1) * self.A
        Xa = np.zeros(x.shape[:-1] + (len(self.fa),), complex)
        Xa[..., :len(self.f)] = X * U
        return np.fft.irfft(Xa, self.N * U, axis=-1)

    def _out(self, v):
        V = np.fft.rfft(v, axis=-1) * self.H2
        return np.fft.irfft(V[..., :len(self.f)] / U * self.OBS, self.N, axis=-1)

    def nl(self, w):
        d = self.vs * np.tanh(self.g * w / self.vs)
        return np.sin(np.pi / 2 * d)

    def dnl(self, w):
        t = np.tanh(self.g * w / self.vs)
        d = self.vs * t
        return np.cos(np.pi / 2 * d) * np.pi / 2 * self.g * (1 - t ** 2)

    def run(self, x, noise=True, rng=None):
        y = self._out(self.nl(self._w(x)))
        if noise:
            rng = rng or np.random.default_rng()
            y = y + np.std(y) * 10 ** (-self.snr_db / 20) * rng.standard_normal(len(y))
        return y

    def jac_cols(self, x, V):
        """Linearized plant at x applied to columns of V (N x P) -> (N x P)."""
        gp = self.dnl(self._w(x))
        return self._out(gp[None, :] * self._w(V.T)).T


def gmp_basis(x, M=7, K=5, lags=(-1, 1), Kc=(2, 3)):
    a = np.abs(x)
    cols = []
    h = M // 2
    for m in range(-h, h + 1):
        sm = np.roll(x, m)
        am = np.roll(a, m)
        for k in range(1, K + 1):
            cols.append(sm * am ** (k - 1))
        for l in lags:
            al = np.roll(a, m + l)
            for k in Kc:
                cols.append(sm * al ** (k - 1))
    return np.stack(cols, 1)


def identity_coefs(M=7, K=5, lags=(-1, 1), Kc=(2, 3)):
    per_tap = K + len(lags) * len(Kc)
    c = np.zeros(M * per_tap)
    c[(M // 2) * per_tap] = 1.0
    return c


def make_signal(baud, n_sym, rng, rms=1.0):
    """RRC PAM4 at FS, periodic; returns (x, symbols, N)."""
    N = int(round(n_sym * FS / baud))
    assert abs(N - n_sym * FS / baud) < 1e-6, "choose n_sym so N is integer"
    a = rng.choice(LEVELS, n_sym)
    A = np.fft.fft(a)
    k = np.fft.fftfreq(N, 1 / N).astype(int)
    f = k * FS / N
    S = A[k % n_sym] * rrc(f, baud)
    x = np.real(np.fft.ifft(S)) * N / n_sym
    s = rms / np.std(x)
    return x * s, a, N, s


def symbol_snr(y, a, baud, scale):
    """Matched RRC filter + symbol-rate sampling, LS gain, return SNR dB."""
    N = len(y)
    n_sym = len(a)
    Y = np.fft.fft(y)
    k = np.fft.fftfreq(N, 1 / N).astype(int)
    f = k * FS / N
    Z = np.zeros(n_sym, complex)
    np.add.at(Z, k % n_sym, Y * rrc(f, baud))
    z = np.real(np.fft.ifft(Z))
    g = np.dot(z, a) / np.dot(a, a)
    e = z - g * a
    return 10 * np.log10(np.dot(g * a, g * a) / np.dot(e, e))


def train_ila(plant, u, c0, iters=8, mu=0.7, rng=None, basis=gmp_basis, navg=1):
    c = c0.copy()
    Pu = basis(u)
    for _ in range(iters):
        x = Pu @ c
        y = np.mean([plant.run(x, rng=rng) for _ in range(navg)], 0)
        yn = y / plant.G
        cp, *_ = np.linalg.lstsq(basis(yn), x, rcond=None)
        c = (1 - mu) * c + mu * cp
    return c


def train_dla(plant, u, c0, iters=8, mu=1.0, rng=None, basis=gmp_basis, lam=1e-6):
    c = c0.copy()
    Pu = basis(u)
    for _ in range(iters):
        x = Pu @ c
        y = plant.run(x, rng=rng)
        e = u - y / plant.G
        J = plant.jac_cols(x, Pu) / plant.G
        JtJ = J.T @ J
        dc = np.linalg.solve(JtJ + lam * np.trace(JtJ) / len(c) * np.eye(len(c)), J.T @ e)
        c = c + mu * dc
    return c


def evaluate(plant, c, u, a, baud, scale, basis=gmp_basis):
    y = plant.run(basis(u) @ c, noise=False)
    return symbol_snr(y, a, baud, scale)


def allpass2(f, f0, Q):
    """2nd-order all-pass: |H|=1, group delay peaks near f0 (steep phase slope)."""
    s = 1j * f / f0
    return (s ** 2 - s / Q + 1) / (s ** 2 + s / Q + 1)


class PhasePlant(Plant):
    """Flat-magnitude TX: DAC(sinc, pre-emphasized flat) -> Hpre -> driver tanh -> MZM sin -> Hpost."""

    def __init__(self, N, pre=None, post=None, g=0.9, vs=0.9, snr_db=30.0, lin_eq=False):
        self.N = N
        self.f = np.fft.rfftfreq(N, 1 / FS)
        self.fa = np.fft.rfftfreq(N * U, 1 / (FS * U))
        self.g, self.vs = g, vs
        self.A = np.ones(len(self.f), complex) if pre is None else pre(self.f)
        self.H2 = np.ones(len(self.fa), complex) if post is None else post(self.fa)
        if lin_eq:   # long linear pre-EQ in DSP (after DPD) cancels the end-to-end S21 phase
            self.A = self.A * np.conj(self.A * self.H2[:len(self.f)]) / np.abs(self.A * self.H2[:len(self.f)])
        self.OBS = np.ones(len(self.f), complex)
        self.snr_db = snr_db
        rng = np.random.default_rng(0)
        u0 = rng.standard_normal(N) * 1e-4
        y0 = self.run(u0, noise=False)
        self.G = np.dot(y0, u0) / np.dot(u0, u0)


def steep_phase(f, phi0, fref=80e9, n=8):
    """Flat magnitude, phase -phi0*(f/fref)^n: negligible at low f, steep slope near the band edge."""
    return np.exp(-1j * phi0 * (np.abs(f) / fref) ** n)


class TailPlant(PhasePlant):
    """Driver with frequency-dependent compression: the 3rd-order compression term passes
    through an exponential memory h(t) = exp(-t/tau)/tau (first-order low-pass), so the
    nonlinearity has a decaying tail that the small-signal S21 cannot show.

        d = vs*tanh(g*w/vs) - beta * LP_tau[(g*w)^3],   y = Hpost[ sin(pi/2 * d) ]
    """

    def __init__(self, N, beta=0.1, tau=8e-12, hc=None, **kw):
        """hc: optional callable f -> response of the compression term (overrides the low-pass)."""
        self.beta, self.tau = beta, tau
        self._fa_tmp = np.fft.rfftfreq(N * U, 1 / (FS * U))
        self.LP = hc(self._fa_tmp) if hc is not None else 1 / (1 + 2j * np.pi * self._fa_tmp * tau)
        super().__init__(N, **kw)

    def _lp(self, s):
        return np.fft.irfft(np.fft.rfft(s, axis=-1) * self.LP, s.shape[-1], axis=-1)

    def _d(self, w):
        z = self.g * w
        return self.vs * np.tanh(z / self.vs) - self.beta * self._lp(z ** 3)

    def run(self, x, noise=True, rng=None):
        y = self._out(np.sin(np.pi / 2 * self._d(self._w(x))))
        if noise:
            rng = rng or np.random.default_rng()
            y = y + np.std(y) * 10 ** (-self.snr_db / 20) * rng.standard_normal(len(y))
        return y

    def jac_cols(self, x, V):
        w = self._w(x)
        z = self.g * w
        c = np.cos(np.pi / 2 * self._d(w)) * np.pi / 2
        t = np.tanh(z / self.vs)
        dw = self._w(V.T)                                  # (P, Na)
        dd = self.g * (1 - t ** 2)[None, :] * dw - self.beta * self._lp(3 * z[None, :] ** 2 * self.g * dw)
        return self._out(c[None, :] * dd).T


def rising(a, fr=80e9, n=4, fmax=None):
    """Compression-term response 1 + a*(f/fr)^n (zero phase): nonlinearity grows with frequency.
    Capped at fmax (default 1.5*fr) so it stays finite for the out-of-band products."""
    fmax = 1.5 * fr if fmax is None else fmax
    return lambda f: 1 + a * (np.minimum(np.abs(f), fmax) / fr) ** n


def rx_eq_snr(y, ref, a, baud, n_taps=51):
    """Receiver with a converged adaptive linear equalizer: fit an n_taps fractionally spaced
    FIR (data-aided LS, like a converged LMS FFE) from y to the ideal waveform ref, then
    matched filter + symbol sampling. Residual LINEAR distortion is removed; only nonlinear
    distortion and noise remain, as in a real ROSNR measurement."""
    h = n_taps // 2
    Y = np.stack([np.roll(y, k) for k in range(-h, h + 1)], 1)
    w, *_ = np.linalg.lstsq(Y, ref, rcond=None)
    return symbol_snr(Y @ w, a, baud, None)
