# The judge: a small CNN trained on the real training digits reads each generated digit.
J = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 10))
torch.manual_seed(0); opt = torch.optim.Adam(J.parameters(), 3e-3); Xa = torch.tensor(Xtr).view(-1, 1, 8, 8); Ya = torch.tensor(ytr)
for ep in range(200):
    perm = torch.randperm(len(Xa))
    for i in range(0, len(Xa), 64): b = perm[i:i + 64]; l = F.cross_entropy(J(Xa[b]), Ya[b]); opt.zero_grad(); l.backward(); opt.step()
J.eval()
def report(name, xs):
    with torch.no_grad(): ok = (J(xs.view(-1, 1, 8, 8)).argmax(1) == c).float().mean().item()
    near = torch.cdist(xs, torch.tensor(Xtr)).min(1).values
    spread = np.mean([torch.pdist(xs[c == k]).mean().item() for k in range(10)])
    print(f"{name:>18}: judge agrees {ok:.1%} | spread within a digit {spread:.2f} | nearest training digit, median {near.median():.2f} | near-copies {int((near < 1).sum())} of {len(xs)}")
with torch.no_grad(): print(f"the judge reads {(J(torch.tensor(Xte).view(-1, 1, 8, 8)).argmax(1) == torch.tensor(yte)).float().mean():.1%} of real test digits right")
Xte_t = torch.tensor(Xte); near_te = torch.cdist(Xte_t, torch.tensor(Xtr)).min(1).values
print(f"{'real test digits':>18}: spread within a digit {np.mean([torch.pdist(Xte_t[torch.tensor(yte) == k]).mean().item() for k in range(10)]):.2f} | nearest training digit, median {near_te.median():.2f} | near-copies {int((near_te < 1).sum())} of {len(Xte)}")
report("predict the noise", xs_eps)
