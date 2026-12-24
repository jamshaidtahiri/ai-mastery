"""Judge the generated digits: a CNN classifier trained on real digits (Lesson 24's) reads them, and each sample's nearest
training digit shows whether the model copies."""
import sys, json, time, torch, numpy as np, torch.nn as nn, torch.nn.functional as F
sys.argv = ["x", "0"]; from ddpm import Denoiser, sample, Xtr, Xte, ytr, yte, T
torch.set_num_threads(4)
# judge: Lesson 24's CNN, trained on the same training digits
def cnn(): return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 10))
torch.manual_seed(0); J = cnn(); opt = torch.optim.Adam(J.parameters(), 3e-3)
Xa = torch.tensor(Xtr).view(-1, 1, 8, 8); Ya = torch.tensor(ytr)
for ep in range(200):
    perm = torch.randperm(len(Xa))
    for i in range(0, len(Xa), 64): b = perm[i:i + 64]; l = F.cross_entropy(J(Xa[b]), Ya[b]); opt.zero_grad(); l.backward(); opt.step()
J.eval()
with torch.no_grad(): jacc = (J(torch.tensor(Xte).view(-1, 1, 8, 8)).argmax(1) == torch.tensor(yte)).float().mean().item()
m = Denoiser(); m.load_state_dict(torch.load("ddpm.pt")["state"]); m.eval()
g = torch.Generator().manual_seed(1); c = torch.arange(10).repeat_interleave(50)
t0 = time.time(); xs, snaps = sample(m, c, g, keep=(999, 750, 500, 250, 100, 50, 0)); dt = time.time() - t0
with torch.no_grad(): p = F.softmax(J(xs.view(-1, 1, 8, 8)), 1)
agree = (p.argmax(1) == c).float().mean().item(); conf = p.max(1).values
per = [(p.argmax(1)[c == k] == k).float().mean().item() for k in range(10)]
# copying check: nearest training digit for each sample, against how near test digits sit to training digits
D = torch.cdist(xs, torch.tensor(Xtr)); nn_gen = D.min(1).values
Dt = torch.cdist(torch.tensor(Xte), torch.tensor(Xtr)); nn_test = Dt.min(1).values
res = dict(judge_test_acc=round(jacc, 4), agree=round(agree, 4), per_class=[round(v, 3) for v in per], mean_conf=round(conf.mean().item(), 4),
           nn_gen_median=round(nn_gen.median().item(), 3), nn_test_median=round(nn_test.median().item(), 3),
           exact_copies=int((nn_gen < 0.5).sum()), sample_seconds_500=round(dt, 1), log=torch.load("ddpm.pt")["log"])
print(json.dumps(res, indent=1)); json.dump(res, open("eval.json", "w"), indent=1)
np.save("samples.npy", xs.numpy()); np.save("snaps.npy", np.stack([snaps[t].numpy() for t in (999, 750, 500, 250, 100, 50, 0)]))
