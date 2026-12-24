import numpy as np
SR = 16000
VOWELS = {"a (father)": (730, 1090, 2440), "i (see)": (270, 2290, 3010), "u (boot)": (300, 870, 2240)}   # Peterson and Barney, adult male
BW = (90, 110, 170)                                                                                     # formant bandwidths, Hz
def envelope(f, formants, bw=BW):
    a = np.ones_like(f, dtype=float)
    for F_, B in zip(formants, bw):
        a = a / np.sqrt((1 - (f / F_) ** 2) ** 2 + (f * B / F_ ** 2) ** 2)
    return a
def vowel(formants, f0=120, secs=0.5, sr=SR):
    t = np.arange(int(secs * sr)) / sr; k = np.arange(1, int((sr / 2) // f0) + 1)
    amp = envelope(k * f0, formants) / k                                     # glottal buzz falls off with frequency
    x = (amp[:, None] * np.sin(2 * np.pi * f0 * k[:, None] * t)).sum(0)
    return x / np.abs(x).max()
def stft(x, win=400, hop=160, nfft=512):
    w = np.hanning(win); n = 1 + (len(x) - win) // hop
    return np.fft.rfft(np.stack([x[i * hop:i * hop + win] * w for i in range(n)]), nfft)
def istft(S, win=400, hop=160, nfft=512, length=None):
    w = np.hanning(win); frames = np.fft.irfft(S, nfft)[:, :win]
    n = (S.shape[0] - 1) * hop + win; x = np.zeros(n); norm = np.zeros(n)
    for i, fr in enumerate(frames):
        x[i * hop:i * hop + win] += fr * w; norm[i * hop:i * hop + win] += w ** 2
    x = x / np.maximum(norm, 1e-8)
    return x[:length] if length else x
def griffin_lim(mag, iters, seed=0, length=None):
    rng = np.random.default_rng(seed); phase = np.exp(2j * np.pi * rng.random(mag.shape))
    for _ in range(iters):
        x = istft(mag * phase, length=length); phase = np.exp(1j * np.angle(stft(x)[:mag.shape[0]]))
    x = istft(mag * phase, length=length)
    err = np.linalg.norm(np.abs(stft(x)[:mag.shape[0]]) - mag) / np.linalg.norm(mag)
    return x, err
def frame_energy_db(x, win=160):
    n = len(x) // win
    return 10 * np.log10((x[:n * win].reshape(n, win) ** 2).mean(1) + 1e-10)
def vad(x, threshold_db=-35, hang_frames=30, win=160):
    """Speech where a 10 ms frame is louder than the threshold; keep 'speech' on for hang_frames after it stops."""
    e = frame_energy_db(x, win); on = np.zeros(len(e), bool); count = 0
    for i, v in enumerate(e):
        count = hang_frames if v > threshold_db else count - 1
        on[i] = count > 0
    return e, on
