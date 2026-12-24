import os, glob, io, zipfile, urllib.request, numpy as np
from scipy.io import wavfile
URL = "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/tags/v1.0.10"
def fetch_fsdd(folder="fsdd"):
    rec = os.path.join(folder, "free-spoken-digit-dataset-1.0.10", "recordings")
    if not os.path.isdir(rec):                      # only the first run needs the internet
        print("Downloading the Free Spoken Digit Dataset once (about 16 MB) ...")
        data = urllib.request.urlopen(URL, timeout=120).read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(folder)
    return rec
SR, WIN, HOP, NFFT, NMEL, FRAMES = 8000, 200, 80, 256, 40, 80
def mel_filters(n_mel=NMEL, n_fft=NFFT, sr=SR):
    mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(0), mel(sr / 2), n_mel + 2)); bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mel, n_fft // 2 + 1))
    for m in range(1, n_mel + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c): fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r): fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb
FB = mel_filters()
def log_mel(x):
    x = x.astype(np.float32); x = x / (np.abs(x).max() + 1e-9)               # loudness does not matter
    n = 1 + max(0, (len(x) - WIN) // HOP)
    frames = np.stack([x[i * HOP:i * HOP + WIN] for i in range(n)]) * np.hanning(WIN)
    power = np.abs(np.fft.rfft(frames, NFFT)) ** 2
    return np.log(power @ FB.T + 1e-6).T                                      # (40 mel bands, frames)
def fix_len(m, frames=FRAMES):
    if m.shape[1] >= frames: return m[:, :frames]
    return np.pad(m, ((0, 0), (0, frames - m.shape[1])), constant_values=np.log(1e-6))
def load_all(rec):
    X, y, spk, idx, raw = [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(rec, "*.wav"))):
        d, s, i = os.path.basename(f)[:-4].split("_")
        sr, x = wavfile.read(f)
        X.append(fix_len(log_mel(x))); y.append(int(d)); spk.append(s); idx.append(int(i)); raw.append(len(x))
    return np.array(X, np.float32), np.array(y), np.array(spk), np.array(idx), np.array(raw)
import torch, torch.nn as nn, torch.nn.functional as F, copy
def norm(X):
    m = X.mean(axis=(1, 2), keepdims=True); s = X.std(axis=(1, 2), keepdims=True)
    return torch.tensor((X - m) / (s + 1e-6)).unsqueeze(1)
def kws_net():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 5 * 10, 10))
def acc(m, X, y):
    m.eval()
    with torch.no_grad(): return (m(X).argmax(1) == y).float().mean().item()
def train_kws(Xtr, ytr, Xva, yva, epochs=20, seed=0):
    torch.manual_seed(seed); m = kws_net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    best = -1
    for epoch in range(1, epochs + 1):
        m.train()
        for xb, yb in loader:
            loss = F.cross_entropy(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
        va = acc(m, Xva, yva)
        if va > best: best, state, be = va, copy.deepcopy(m.state_dict()), epoch
    m.load_state_dict(state); m.eval(); return m, best, be
