YT = [
(3, "count the parameters of any model",
 "Complete `count_params` for any PyTorch module, then check it against Lesson 19's formula: 64·64 + 64 + 64·10 + 10.",
'''def count_params(module):
    return sum(... for p in module.parameters())    # the number of numbers in p

print(count_params(model))''',
'''try:
    a = int(count_params(model)); bigger = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)); c = int(count_params(bigger))
    if a == 64 * 64 + 64 + 64 * 10 + 10 and c == 64 * 128 + 128 + 128 * 10 + 10:
        print(f"Right: {a:,} numbers, {a * 4 / 1000:.1f} kB in float32. Doubling the hidden layer to 128 gives {c:,}.")
    else:
        print(f"Not yet: got {a}, expected {64 * 64 + 64 + 64 * 10 + 10}. Use p.numel().")
except (TypeError, ValueError, AttributeError):
    print("Not yet: run the cell above first, and replace the ... with p.numel().")''',
'''def count_params(module):
    return sum(p.numel() for p in module.parameters())'''),
(5, "accuracy on a batch",
 "Complete `batch_accuracy`: the share of rows where the biggest score is at the right digit.",
'''def batch_accuracy(logits, targets):
    guesses = ...                    # index of the biggest score in each row
    return (guesses == targets).float().mean().item()

print(batch_accuracy(torch.tensor([[2.0, 0.1], [0.3, 0.9], [1.0, 0.0]]), torch.tensor([0, 1, 1])))''',
'''try:
    a = batch_accuracy(torch.tensor([[2.0, 0.1], [0.3, 0.9], [1.0, 0.0]]), torch.tensor([0, 1, 1]))
    with torch.no_grad(): c = batch_accuracy(model(xb), yb)
    if abs(a - 2 / 3) < 1e-6 and 0 <= c <= 1:
        print(f"Right: 2 of 3 in the small test. After one step the model gets {c:.0%} of this batch right; section 4 trains it properly.")
    else:
        print(f"Not yet: got {a}, expected 0.667. guesses = logits.argmax(1).")
except (TypeError, ValueError, AttributeError, RuntimeError):
    print("Not yet: run the cell above first, and replace the ... with logits.argmax(1).")''',
'''def batch_accuracy(logits, targets):
    guesses = logits.argmax(1)
    return (guesses == targets).float().mean().item()'''),
]
