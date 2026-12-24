"""Lesson 29: spoken-digit CNN on the Free Spoken Digit Dataset (v1.0.10, CC BY-SA 4.0) and data for the page's lab.
Features and model in l29_core.py, also in the notebook. Run with the dataset folder as argument: python3 l29_make_data.py /path/to/fsdd"""
import json, os, sys, time, numpy as np, torch
HERE = os.path.dirname(__file__)
exec(open(os.path.join(HERE, "l29_core.py")).read())
torch.set_num_threads(4)
rec = fetch_fsdd(sys.argv[1] if len(sys.argv) > 1 else "fsdd")
X, y, spk, idx, raw = load_all(rec); XT = norm(X); yT = torch.tensor(y)
te, va, tr = idx < 5, (idx >= 5) & (idx < 10), idx >= 10
m, best, ep = train_kws(XT[tr], yT[tr], XT[va], yT[va])
with torch.no_grad(): P = torch.softmax(m(XT), 1).numpy()
clips = []
for s in ("jackson", "lucas"):
    for d in range(10):
        k = int(np.where((spk == s) & (y == d) & (idx == 0))[0][0])
        _, x = wavfile.read(os.path.join(rec, f"{d}_{s}_0.wav")); x = x.astype(float) / (np.abs(x).max() + 1e-9)
        env = [round(float(np.abs(x[i:i + 40]).max()), 2) for i in range(0, min(len(x), 6400), 40)]
        lm = X[k]; lo, hi = lm.min(), lm.max(); q = np.clip(((lm - lo) / (hi - lo + 1e-9) * 35).round(), 0, 35).astype(int)
        code = "".join("0123456789abcdefghijklmnopqrstuvwxyz"[v] for v in q.flatten())
        clips.append(dict(spk=s, d=d, secs=round(len(x) / SR, 2), env=env, mel=code, p=[round(float(v), 3) for v in P[k]]))
out = dict(clips=clips, test=round(acc(m, XT[te], yT[te]), 4), val=round(best, 4), epoch=ep, params=sum(p.numel() for p in m.parameters()))
json.dump(out, open(os.path.join(HERE, "l29_data.json"), "w"))
print({k: v for k, v in out.items() if k != "clips"}, "json bytes", os.path.getsize(os.path.join(HERE, "l29_data.json")))
