YT = [
(1, "reshape without copying",
 "A camera gives a batch of RGB pictures shaped (batch, height, width, 3); PyTorch layers want (batch, 3, height, width). Complete `to_channels_first` with `permute`.",
'''def to_channels_first(x):
    return ...                       # move the last axis to position 1

pics = torch.randn(8, 32, 32, 3)
print(tuple(to_channels_first(pics).shape))''',
'''try:
    pics = torch.randn(8, 32, 32, 3); out = to_channels_first(pics)
    if tuple(out.shape) == (8, 3, 32, 32) and torch.equal(out[2, 1], pics[2, :, :, 1]):
        print("Right: (8, 3, 32, 32), and channel 1 of picture 2 holds the same numbers. permute only changes how the memory is read; call .contiguous() if a later step needs a fresh copy.")
    else:
        print(f"Not yet: got shape {getattr(out, 'shape', out)}. Return x.permute(0, 3, 1, 2).")
except (TypeError, ValueError, AttributeError, RuntimeError):
    print("Not yet: run the cell above first, and replace the ... with x.permute(0, 3, 1, 2).")''',
'''def to_channels_first(x):
    return x.permute(0, 3, 1, 2)'''),
(5, "a training step with autograd",
 "Write one gradient-descent step on the single neuron: run backward, move w and b against their slopes, and clear the slopes. Do the update inside `torch.no_grad()` so it is not recorded.",
'''def autograd_step(w, b, x, lr=1.0):
    loss = (torch.sigmoid(w * x + b) - 1) ** 2
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= ...                     # the same for b
    w.grad = None; b.grad = None
    return loss.item()

w0 = torch.tensor(0.8, requires_grad=True); b0 = torch.tensor(-0.2, requires_grad=True)
print(autograd_step(w0, b0, torch.tensor(1.5)), w0.item(), b0.item())''',
'''try:
    w0 = torch.tensor(0.8, requires_grad=True); b0 = torch.tensor(-0.2, requires_grad=True)
    autograd_step(w0, b0, torch.tensor(1.5))
    if abs(w0.item() - (0.8 + 0.1586313)) < 1e-5 and abs(b0.item() - (-0.2 + 0.1057542)) < 1e-5 and w0.grad is None:
        print(f"Right: w = {w0.item():.4f}, b = {b0.item():.4f}, the same step as Lesson 20 by hand. Forgetting to clear the slopes would add them up, as section 3 showed.")
    else:
        print(f"Not yet: got w = {w0.item():.4f}, b = {b0.item():.4f}. b -= lr * b.grad.")
except (TypeError, ValueError, AttributeError, RuntimeError):
    print("Not yet: run the cell above first, and replace the ... with lr * b.grad.")''',
'''def autograd_step(w, b, x, lr=1.0):
    loss = (torch.sigmoid(w * x + b) - 1) ** 2
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad = None; b.grad = None
    return loss.item()'''),
]
