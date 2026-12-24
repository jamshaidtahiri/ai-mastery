"""Stage 4 project · A digit reader on a tight budget. Reference run on the course machine (Intel Xeon 2.10 GHz,
PyTorch 2.16 CPU, 2 threads), Dec 24 2026: scikit-learn digits 60/20/20 split (seed 0); 64-64-10 MLP, SGD lr 0.5,
batch 32; early stopping (patience 5) stopped after epoch 18, best epoch 13, validation 98.1%, test 96.4%; 4,810
parameters = 19,240 bytes in float32; per-row int8: largest rounding error 0.0038, under half a step everywhere;
int8 test accuracy 96.4%, same answer as float on 100% of test digits; .npz files 20,206 bytes float32 against
6,766 int8 (2.99 times smaller); NumPy, one digit: float32 0.0045 ms, int8 weights 0.0073 ms; PyTorch float32 0.016 ms."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

L22, L23 = "../../lessons/22-training-loop/", "../../lessons/23-number-formats/"

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>A handwritten-digit reader that fits a tight budget. You train a small network in PyTorch with early stopping, then store its weights as 8-bit integers with one scale per row, run it from those integers in plain NumPy, and measure what you gained and what you paid: file size, speed and accuracy, against the float version.</p>
  <p>Every model that runs on a small board goes through these steps, from a digit reader to the language model of Stage 6. The habit that matters is the last step, a short model card with the measured numbers and the machine they came from, so that nobody has to guess.</p>
  <ul>
   <li><b>Time:</b> about an hour. Optional, with no marks.</li>
   <li><b>Uses:</b> the training loop and early stopping (<a href="{L22}">Lesson 22</a>), number formats and per-row scales (<a href="{L23}">Lesson 23</a>).</li>
   <li><b>Runs:</b> in Colab or on your own computer, because training needs PyTorch. The digits ship with scikit-learn, a copy of part of the UCI handwritten-digits dataset, which is released under <a href="https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits">CC BY 4.0</a>, so nothing is downloaded. The finished int8 reader needs only NumPy.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>Train, and stop in time:</b> keep the weights from the epoch with the best validation accuracy, and stop after five epochs without a new best.</li>
   <li><b>Count the budget:</b> parameters and bytes in float32.</li>
   <li><b>Round to int8:</b> one scale per row, so a row of small weights keeps its detail.</li>
   <li><b>Run from integers:</b> a NumPy forward pass that reads the int8 weights and their scales.</li>
   <li><b>Measure the files:</b> save both versions and compare their sizes.</li>
   <li><b>Time it and write the card:</b> median time per digit for both, and a model card saved as JSON.</li>
  </ol>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>The int8 reader gives the same answer as the float one on at least 99% of the test digits.</li>
   <li>You have a <code>model_card.json</code> with sizes, accuracies, times and the machine.</li>
   <li>You can say, from your own numbers, what int8 bought you and what it did not.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>On the course machine (an Intel Xeon at 2.10 GHz, PyTorch on the processor), training took half a second and early stopping kept epoch 13 of 18: 98.1% on validation, 96.4% on the test digits. Per-row int8 changed no answer at all: 96.4% again, the same digit as float every time. The file shrank from 20,206 to 6,766 bytes, 2.99 times smaller.</p>
  <p>Speed is the surprise. One digit took 0.0045 ms in float32 NumPy and 0.0073 ms from the int8 weights, slower, because NumPy turns the integers back into floats before multiplying. Int8 pays off in speed only with kernels that multiply integers directly, which is what llama.cpp does in Lesson 35. On your machine and on a small board the times will differ; the sizes will not.</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body='''
  <ul>
   <li>Try 4 bits (levels −7 to 7) and 2 bits. Where does accuracy fall off, and does one scale per row still save it?</li>
   <li>Make the hidden layer 256 wide. Does the file still shrink by the same factor, and does the int8 answer still match?</li>
   <li>Copy <code>model_card.json</code> and the int8 file to a Raspberry Pi or an old laptop, run the NumPy reader there, and add that machine’s times to the card.</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

SETUPCELL = '''import copy, json, os, platform, tempfile, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(2)                      # the reference times used 2 threads
d = load_digits()
X, y = (d.data / 16).astype(np.float32), d.target
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)
T = torch.tensor

def accuracy(model, X_, y_):
    with torch.no_grad():
        return float((model(T(X_)).argmax(1).numpy() == y_).mean())

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.5)
loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(T(Xtr), T(ytr)), batch_size=32, shuffle=True,
                                     generator=torch.Generator().manual_seed(0))
print(len(Xtr), "to train,", len(Xva), "to validate,", len(Xte), "to test | PyTorch", torch.__version__)'''

STEPS = [
("train, and stop in time",
 "Train for up to 40 epochs. After each one, measure validation accuracy; when it is a new best, remember it, its epoch and a copy of the weights. Stop after 5 epochs without a new best, then load the best weights.",
'''best, best_epoch, best_state = -1.0, 0, None
for epoch in range(40):
    model.train()
    for xb, yb in loader:
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    va = accuracy(model, Xva, yva)
    if va > best:
        ...                          # set best, best_epoch and best_state (copy.deepcopy(model.state_dict()))
    if epoch - best_epoch >= 5:
        break

model.load_state_dict(best_state); model.eval()
print(f"stopped after epoch {epoch}, best epoch {best_epoch}: validation {best:.1%}, test {accuracy(model, Xte, yte):.1%}")''',
'''try:
    if best_state is not None and best >= 0.95 and best_epoch < epoch and accuracy(model, Xva, yva) == best:
        print(f"Right: epoch {best_epoch} kept, validation {best:.1%}. The last epochs were thrown away because they did not help on data the model never trains on.")
    else:
        print("Not yet: inside the if, set best, best_epoch, best_state = va, epoch, copy.deepcopy(model.state_dict()).")
except (TypeError, ValueError, AttributeError):
    print("Not yet: run the cell above first. Inside the if: best, best_epoch, best_state = va, epoch, copy.deepcopy(model.state_dict()).")''',
'''best, best_epoch, best_state = -1.0, 0, None
for epoch in range(40):
    model.train()
    for xb, yb in loader:
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    va = accuracy(model, Xva, yva)
    if va > best:
        best, best_epoch, best_state = va, epoch, copy.deepcopy(model.state_dict())
    if epoch - best_epoch >= 5:
        break
model.load_state_dict(best_state); model.eval()'''),
("count the budget",
 "Take the weights out as NumPy arrays, then count parameters and float32 bytes (4 bytes each).",
'''P = {k: v.numpy() for k, v in model.state_dict().items()}
W1, b1, W2, b2 = P["0.weight"], P["0.bias"], P["2.weight"], P["2.bias"]

n_params = ...                       # the total number of numbers in P
float_bytes = 4 * n_params
print(n_params, "parameters,", float_bytes, "bytes in float32")''',
'''try:
    if n_params == 64 * 64 + 64 + 64 * 10 + 10 and float_bytes == 19240:
        print("Right: 4,810 parameters, 19,240 bytes. Small enough for any board; a language model is a million times bigger, so the same sums decide whether it fits.")
    else:
        print(f"Not yet: got {n_params}. n_params = sum(v.size for v in P.values()).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with sum(v.size for v in P.values()).")''',
'''n_params = sum(v.size for v in P.values())
float_bytes = 4 * n_params'''),
("round to int8",
 "Per-row int8: each row gets its own scale, its largest absolute weight divided by 127; the weights become whole numbers from −127 to 127.",
'''def to_int8(W):
    s = np.abs(W).max(axis=1, keepdims=True) / 127    # one scale per row
    q = ...                          # round W / s, keep it between -127 and 127, as np.int8
    return q, s.astype(np.float32)

q1, s1 = to_int8(W1)
q2, s2 = to_int8(W2)
print(q1.dtype, q1.shape, "| largest rounding error", float(np.abs(q1 * s1 - W1).max()))''',
'''try:
    err = np.abs(q1 * s1 - W1)
    if q1.dtype == np.int8 and q2.dtype == np.int8 and np.all(err <= s1 / 2 + 1e-7) and np.abs(q1).max() == 127:
        print(f"Right: every weight is within half a step of its own row's scale; the largest error is {err.max():.4f}.")
    else:
        print("Not yet: q = np.round(W / s).clip(-127, 127).astype(np.int8).")
except (TypeError, ValueError, AttributeError):
    print("Not yet: run the cell above first, and replace the ... with np.round(W / s).clip(-127, 127).astype(np.int8).")''',
'''def to_int8(W):
    s = np.abs(W).max(axis=1, keepdims=True) / 127
    q = np.round(W / s).clip(-127, 127).astype(np.int8)
    return q, s.astype(np.float32)

q1, s1 = to_int8(W1)
q2, s2 = to_int8(W2)'''),
("run from integers",
 "A forward pass in NumPy that reads only the int8 weights, their scales and the biases. Multiply by the integers first, then by each row's scale.",
'''def read_float(x):
    return np.maximum(x @ W1.T + b1, 0) @ W2.T + b2

def read_int8(x):
    h = np.maximum((x @ q1.T.astype(np.float32)) * s1.T + b1, 0)
    return ...                       # the same for the second layer, with q2 and s2

same = float((read_float(Xte).argmax(1) == read_int8(Xte).argmax(1)).mean())
print(f"float {np.mean(read_float(Xte).argmax(1) == yte):.1%} | int8 {np.mean(read_int8(Xte).argmax(1) == yte):.1%} | same answer {same:.1%}")''',
'''try:
    out = read_int8(Xte)
    if out.shape == (len(Xte), 10) and same >= 0.99:
        print(f"Right: the int8 reader agrees with float on {same:.1%} of the test digits. Rounding moved every weight a little, but no digit changed its winner.")
    else:
        print(f"Not yet: agreement {same}. Return (h @ q2.T.astype(np.float32)) * s2.T + b2.")
except (TypeError, ValueError, AttributeError):
    print("Not yet: run the cell above first, and replace the ... with (h @ q2.T.astype(np.float32)) * s2.T + b2.")''',
'''def read_int8(x):
    h = np.maximum((x @ q1.T.astype(np.float32)) * s1.T + b1, 0)
    return (h @ q2.T.astype(np.float32)) * s2.T + b2

same = float((read_float(Xte).argmax(1) == read_int8(Xte).argmax(1)).mean())'''),
("measure the files",
 "Save both versions with `np.savez` and compare the sizes on disk.",
'''folder = tempfile.gettempdir()
float_file, int8_file = os.path.join(folder, "reader-float32.npz"), os.path.join(folder, "reader-int8.npz")
np.savez(float_file, W1=W1, b1=b1, W2=W2, b2=b2)
np.savez(int8_file, q1=q1, s1=s1, b1=b1, q2=q2, s2=s2, b2=b2)

float_size, int8_size = os.path.getsize(float_file), os.path.getsize(int8_file)
smaller = ...                        # how many times smaller the int8 file is
print(float_size, "bytes against", int8_size, "| smaller by", round(smaller, 2))''',
'''try:
    if abs(smaller - float_size / int8_size) < 1e-9 and 2.5 < smaller < 3.5:
        print(f"Right: {smaller:.2f} times smaller, not 4: the scales and biases stay in float32, and the file has a small header.")
    else:
        print(f"Not yet: got {smaller}. smaller = float_size / int8_size.")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first, and replace the ... with float_size / int8_size.")''',
'''smaller = float_size / int8_size'''),
("time it and write the card",
 "Time one digit through each reader (the median of many runs, as in the edge corners), then fill in the model card and save it. Leave nothing to guess: name the machine.",
'''def median_ms(f, n=2000):
    times = []
    for _ in range(n):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return 1000 * float(np.median(times))

def make_card():
    one = Xte[:1]
    return {
        "model": "64-64-10 MLP, scikit-learn digits",
        "machine": f"{platform.processor() or platform.machine()}, {platform.system()}, NumPy {np.__version__}",
        "test_accuracy": {"float32": float(np.mean(read_float(Xte).argmax(1) == yte)), "int8": float(np.mean(read_int8(Xte).argmax(1) == yte))},
        "file_bytes": {"float32": float_size, "int8": int8_size},
        "ms_per_digit": ...,         # {"float32": median_ms(lambda: read_float(one)), "int8": ... the same for read_int8}
    }

card = make_card()
assert isinstance(card["ms_per_digit"], dict), "fill in ms_per_digit"
json.dump(card, open("model_card.json", "w"), indent=1)
print(json.dumps(card, indent=1))''',
'''try:
    c = json.load(open("model_card.json"))
    if set(c["ms_per_digit"]) == {"float32", "int8"} and all(v > 0 for v in c["ms_per_digit"].values()):
        print("Right: the card is saved. Compare the two times: on most machines the int8 reader is not faster in NumPy, because the integers are turned back into floats. Real speed needs integer kernels.")
    else:
        print('Not yet: set "ms_per_digit": {"float32": median_ms(lambda: read_float(one)), "int8": median_ms(lambda: read_int8(one))}.')
except (TypeError, ValueError, KeyError, FileNotFoundError, AttributeError):
    print('Not yet: run the cell above first, with "ms_per_digit": {"float32": median_ms(lambda: read_float(one)), "int8": median_ms(lambda: read_int8(one))}.')''',
'''def make_card():
    one = Xte[:1]
    return {
        "model": "64-64-10 MLP, scikit-learn digits",
        "machine": f"{platform.processor() or platform.machine()}, {platform.system()}, NumPy {np.__version__}",
        "test_accuracy": {"float32": float(np.mean(read_float(Xte).argmax(1) == yte)), "int8": float(np.mean(read_int8(Xte).argmax(1) == yte))},
        "file_bytes": {"float32": float_size, "int8": int8_size},
        "ms_per_digit": {"float32": median_ms(lambda: read_float(one)), "int8": median_ms(lambda: read_int8(one))},
    }

card = make_card()
json.dump(card, open("model_card.json", "w"), indent=1)'''),
]

NB_TOP = ("An optional project for the end of Stage 4, with no marks. It needs PyTorch for training, so it runs in Colab or on your own computer, "
          "not in the in-browser lab. The digits ship with scikit-learn, so nothing is downloaded; the whole notebook runs in under a minute.")

NOTEBOOK = [("md", "## The data and the model\n\nscikit-learn's 8 x 8 digits, split 60/20/20 with a fixed seed, and the 64-64-10 network of Lessons 22 and 23."),
            ("code", SETUPCELL)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nYour model card. Copy the int8 file and `read_int8` to another machine, run it there, and add that machine's times."),
    ("code", '''try:
    print(open("model_card.json").read())
except FileNotFoundError:
    print("Not finished yet: step 6 writes model_card.json.")'''),
]

LESSON = dict(
    num=4, slug="stage-4-digit-reader-budget", stage=4, stage_name="Neural networks and PyTorch", concept="numfmt",
    title="A digit reader on a tight budget", short="A digit reader on a tight budget",
    lede="Train a small network with early stopping, store it in int8 with one scale per row, run it from integers in NumPy, and measure its size, speed and accuracy against the float version.",
    minutes=60, needs="after Stage 4 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-4-digit-reader-budget.ipynb", browser=False,
    nb_note="This notebook needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab. The digits ship with scikit-learn, so nothing is downloaded.",
    pip="torch numpy scikit-learn jupyterlab",
    nb_intro="Six steps from training to a model card with measured numbers. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("early-stopping", "early stopping"), ("quantisation", "quantisation")],
    prev=("Lesson 23 · Number formats", "The last lesson of Stage 4.", "../../lessons/23-number-formats/"),
    next=("Lesson 24 · Convolutional networks", "Stage 5 starts here.", "../../lessons/24-cnn/"),
    next_text="On to Stage 5, where networks learn to see, listen and follow sequences.",
    read='<a href="../../lessons/22-training-loop/">Lesson 22</a> and <a href="../../lessons/23-number-formats/">Lesson 23</a>.',
)
