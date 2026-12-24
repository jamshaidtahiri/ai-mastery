"""Lesson 25: synthetic digit scenes, a tiny grid detector, and data for the page's lab.
Scenes: 32 x 32, 1 to 3 scikit-learn digits at 8 x 8 or 16 x 16, never overlapping. Digits for training scenes come from
1,200 of the 1,797 pictures, digits for test scenes from the other 597. Train 6,000 scenes (seed 1), validation 600 (seed 2), test 600 (seed 3).
Detector: 4 conv layers + 1 x 1 head on a 4 x 4 grid, 15 numbers per cell (objectness, x, y, w, h, 10 digit scores). Adam 1e-3, batch 64, 25 epochs, seed 0.
The same code is in the notebook."""
import json, os, sys, numpy as np, torch
HERE = os.path.dirname(__file__)
CODE = open(os.path.join(HERE, "l25_core.py")).read()
exec(CODE)
torch.manual_seed(0)
model, log = train_detector()
model.eval()
with torch.no_grad():
    P = decode(model(Xte))
table = []
for conf in [round(0.05 * i, 2) for i in range(1, 20)]:
    for use_nms in (0, 1):
        tp, fp, fn = count(P, Bte, conf, 0.5 if use_nms else None)
        table.append([conf, use_nms, tp, fp, fn])
scenes = []
for k in [0, 3, 5, 8, 12, 17]:
    scenes.append(dict(px=(Xte[k, 0].numpy() * 255).round().astype(int).tolist(),
                       gt=[list(b) for b in Bte[k]],
                       pred=[[round(v, 2) for v in t[:4]] + [t[4], round(t[5], 3)] for t in P[k]]))
out = dict(table=table, scenes=scenes, log=log, ap=mean_ap(P, Bte), params=sum(p.numel() for p in model.parameters()))
json.dump(out, open(os.path.join(HERE, "l25_data.json"), "w"))
print(log); print("mAP", out["ap"]); print([r for r in table if r[0] == 0.5])
