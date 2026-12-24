"""Lesson 26: synthetic shape scenes, three segmentation models, and data for the page's lab. Code in l26_core.py, also in the notebook.
Scenes 32 x 32: 2 to 4 shapes (disc, square, triangle), radius 4 to 8, each its own brightness, on a noisy background; later shapes cover earlier ones.
Train 3,000 scenes (seed 1), test 300 (seed 3). Adam 2e-3, batch 32, 15 epochs, seed 0 for each model."""
import json, os, time, numpy as np, torch
HERE = os.path.dirname(__file__)
exec(open(os.path.join(HERE, "l26_core.py")).read())
Xtr, Mtr = make_set(3000, 1); Xte, Mte = make_set(300, 3)
def edge_band(M):
    e = torch.zeros_like(M, dtype=torch.bool)
    e[:, 1:, :] |= M[:, 1:, :] != M[:, :-1, :]; e[:, :-1, :] |= M[:, 1:, :] != M[:, :-1, :]
    e[:, :, 1:] |= M[:, :, 1:] != M[:, :, :-1]; e[:, :, :-1] |= M[:, :, 1:] != M[:, :, :-1]
    return e
band = edge_band(Mte)
res, preds = {}, {}
for name, make in [("local", Local), ("encdec", lambda: EncDec(False)), ("unet", lambda: EncDec(True))]:
    torch.manual_seed(0); m = make(); t = time.time(); train_seg(m, Xtr, Mtr); m.eval()
    pa, ious, mi = evaluate(m, Xte, Mte)
    with torch.no_grad(): p = m(Xte).argmax(1)
    res[name] = dict(params=sum(q.numel() for q in m.parameters()), pixel=round(pa, 4), iou=[round(v, 3) for v in ious], miou=round(mi, 4),
                     edge=round((p[band] == Mte[band]).float().mean().item(), 4), inside=round((p[~band] == Mte[~band]).float().mean().item(), 4), secs=round(time.time() - t))
    preds[name] = p
picks = [0, 2, 4, 7, 9, 11]
scenes = [dict(px=(Xte[k, 0].numpy() * 255).round().astype(int).tolist(), mask=Mte[k].tolist(),
               pred={n: preds[n][k].tolist() for n in preds}, iou={n: [None if v != v else round(v, 3) for v in class_iou(preds[n][k], Mte[k])] for n in preds}) for k in picks]
share = [round((Mte == c).float().mean().item(), 3) for c in range(4)]
json.dump(dict(results=res, scenes=scenes, share=share, band=round(band.float().mean().item(), 3)), open(os.path.join(HERE, "l26_data.json"), "w"))
print(json.dumps(res, indent=0)); print("share", share, "band", band.float().mean().item())
