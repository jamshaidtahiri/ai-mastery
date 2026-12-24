import sys, json, torch, numpy as np, random
sys.argv = ["x"]; from vlm import VLM, evaluate, read, cer
from data import make, NEW_FONT, TRAIN_FONTS, WORDS
res = {}
def load(path):
    ck = torch.load(path); m = VLM(enc=ck.get("enc", "patch")); m.load_state_dict(ck["state"]); m.eval(); return m, ck["log"]
m, log = load(sys.argv[1] if len(sys.argv) > 1 else "vlm_cnn.pt")
res["log"] = log
Xte, Tte = make(1000, 2); r, P = evaluate(m, Xte, Tte); res["same_fonts"] = r
kind = [t.split(" ")[0].split("-")[0] in WORDS for t in Tte]
lab = [i for i, k in enumerate(kind) if k]; code = [i for i, k in enumerate(kind) if not k]
res["labels"] = dict(cer=round(cer([P[i] for i in lab], [Tte[i] for i in lab]), 4), exact=round(float(np.mean([P[i] == Tte[i] for i in lab])), 4), n=len(lab))
res["codes"] = dict(cer=round(cer([P[i] for i in code], [Tte[i] for i in code]), 4), exact=round(float(np.mean([P[i] == Tte[i] for i in code])), 4), n=len(code))
Xn, Tn = make(1000, 3, fonts=[NEW_FONT]); res["new_font"], Pn = evaluate(m, Xn, Tn)
for s in (0.1, 0.2, 0.3):
    Xs, Ts = make(1000, 2, noise=s); res[f"noise_{s}"], _ = evaluate(m, Xs, Ts)
blank = read(m, torch.zeros(50, 32, 128)); res["blank_outputs"] = sorted(set(blank))[:10]; res["blank_count"] = len(blank)
noise_only = read(m, torch.tensor(np.clip(np.random.default_rng(0).normal(0.2, 0.25, (50, 32, 128)), 0, 1), dtype=torch.float32))
res["noise_only_outputs"] = noise_only[:10]
res["examples"] = [(Tte[i], P[i]) for i in range(12)]
res["examples_new_font"] = [(Tn[i], Pn[i]) for i in range(8)]
res["weights"] = sum(p.numel() for p in m.parameters())
print(json.dumps(res, indent=1)); json.dump(res, open("eval_" + (sys.argv[1] if len(sys.argv) > 1 else "vlm_cnn.pt").replace(".pt", ".json"), "w"), indent=1)
