"""
Partitioned-block frequency-domain adaptive filter (PBFDAF) echo canceller,
with an optional two-filter (foreground/background) structure for double-talk.

Why frequency domain:
  A 1024-tap time-domain NLMS costs ~2*1024 multiplies per sample. PBFDAF does the
  same filtering with FFTs on blocks, which is much cheaper, and it normalises the
  step size per frequency bin, so it converges faster on coloured signals like speech.

Overlap-save, block size B, FFT size 2B, P partitions -> filter length L = P*B taps.

Two-filter structure (no explicit double-talk detector):
  - the background filter always adapts (fast, but gets disturbed by near-end speech)
  - the foreground filter produces the output and does not adapt
  - after each block, if the background filter cancels echo clearly better than the
    foreground, its coefficients are copied into the foreground
  - if the background filter's error becomes larger than both the mic signal and twice
    the foreground error, it has diverged (usually from double-talk), so it is reset
    to the foreground
  During double-talk the background error grows, so nothing is copied and the
  foreground keeps its good echo-path estimate.
"""
import numpy as np


class PBFDAF:
    def __init__(self, block=256, partitions=4, mu=0.5, beta=0.9, delta=None):
        self.B = block
        self.P = partitions
        self.N = 2 * block
        self.mu = mu
        self.beta = beta                      # smoothing of the per-bin power estimate
        self.delta = delta                    # regularisation (set from data if None)
        bins = self.N // 2 + 1
        self.W = np.zeros((self.P, bins), complex)   # filter partitions (freq domain)
        self.X = np.zeros((self.P, bins), complex)   # last P input spectra (newest first)
        self.power = np.zeros(bins)
        self.x_prev = np.zeros(block)

    def push_input(self, x_block):
        """Shift in a new far-end block and return the echo estimate for it."""
        Xk = np.fft.rfft(np.concatenate([self.x_prev, x_block]))
        self.x_prev = x_block.copy()
        self.X = np.roll(self.X, 1, axis=0)
        self.X[0] = Xk
        self.power = self.beta * self.power + (1 - self.beta) * np.abs(Xk) ** 2
        return self.estimate(self.W)

    def estimate(self, W):
        Y = np.sum(W * self.X, axis=0)
        return np.fft.irfft(Y, self.N)[self.B:]

    def gradient(self, e_block):
        """Constrained NLMS gradient for all partitions, from one block of error."""
        E = np.fft.rfft(np.concatenate([np.zeros(self.B), e_block]))
        delta = self.delta if self.delta is not None else 1e-6
        # each of the P partitions gets the same normalised update, so the step is divided
        # by P to keep the total change comparable to a single-block filter (stable for mu < 1)
        G = (self.mu / self.P) * np.conj(self.X) * E / (self.power + delta)
        g = np.fft.irfft(G, self.N, axis=1)
        g[:, self.B:] = 0                      # gradient constraint (keeps it a linear convolution)
        return np.fft.rfft(g, axis=1)


def run_pbfdaf(far, mic, block=256, partitions=4, mu=0.5, two_filter=False,
               copy_ratio=0.8, smooth=0.9):
    """
    Process whole signals block by block. Returns (e, y): output and echo estimate.
    With two_filter=True the output comes from the foreground filter.
    """
    f = PBFDAF(block, partitions, mu)
    f.delta = 0.01 * np.mean(far ** 2) * 2 * block   # ~1% of a typical bin power
    W_fg = f.W.copy()
    n_blocks = len(mic) // block
    e = np.zeros(n_blocks * block)
    y = np.zeros(n_blocks * block)
    eb_pow = ef_pow = d_pow = 1e-12
    for k in range(n_blocks):
        s = slice(k * block, (k + 1) * block)
        d = mic[s]
        y_bg = f.push_input(far[s])
        e_bg = d - y_bg
        f.W += f.gradient(e_bg)                       # background always adapts
        if not two_filter:
            e[s], y[s] = e_bg, y_bg
            continue
        y_fg = f.estimate(W_fg)
        e_fg = d - y_fg
        eb_pow = smooth * eb_pow + (1 - smooth) * np.mean(e_bg ** 2)
        ef_pow = smooth * ef_pow + (1 - smooth) * np.mean(e_fg ** 2)
        d_pow = smooth * d_pow + (1 - smooth) * np.mean(d ** 2)
        if eb_pow < copy_ratio * ef_pow:               # background clearly better: copy
            W_fg = f.W.copy()
            ef_pow = eb_pow
        elif eb_pow > d_pow and eb_pow > 2 * ef_pow:   # background diverged: reset it
            f.W = W_fg.copy()
            eb_pow = ef_pow
        e[s], y[s] = e_fg, y_fg
    return e, y
