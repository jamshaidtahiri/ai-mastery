"""Stage 5 project · An offline voice command box. Reference run on the course machine (Intel Xeon 2.10 GHz,
PyTorch 2.16 CPU, 2 threads), Dec 24 2026, Free Spoken Digit Dataset v1.0.10 (CC BY-SA 4.0): digits 1-5 are commands,
0 and 6-9 are 'not a command' (1,500 clips). Lesson 29's CNN with 6 outputs, 15 epochs, about 31 s: validation 97.3%,
test 98.3% (6-way). With the confidence rule at 0.5, 96.7% of test commands acted on, no wrong action, no false accept;
at 0.9: 84.7%. Speaker george held out: 6-way 55%, commands acted on 10.7% (0 wrong actions, 0.7% false accepts) on
his recordings 0-29; with 20 of his recordings per digit (30-49) added to training: 95.3%, 92.0%, 0.7% wrong, 1.3%.
Stream of four clips (theo, recording 2: one, three, seven, five) with 0.4 s of quiet noise between: energy rule finds 4
segments. eSpeak NG 1.51 (GPL-3.0-or-later) installed from Ubuntu's package archive speaks the replies."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = open(os.path.join(HERE, "l29_core.py")).read().strip()
L29, L30 = "../../lessons/29-speech-recognition/", "../../lessons/30-text-to-speech/"

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>A small box that listens for five spoken commands and answers each one out loud, with no internet: “one” turns the lights on, “two” off, “three” asks the time, “four” the battery level and “five” stops. Every other word must be ignored, which turns out to be the hard part.</p>
  <p>You reuse Lesson 29’s keyword spotter, add a sixth answer for “not a command” and a confidence rule, find the words in a stream with an energy rule like <a href="{L30}">Lesson 30</a>’s voice-activity detector, and speak the reply with eSpeak NG, an open speech synthesiser that runs on a Raspberry Pi. Then you test it the honest way, on a voice it has never heard, and fix it by enrolling that voice.</p>
  <ul>
   <li><b>Time:</b> about two hours. Optional, with no marks.</li>
   <li><b>Uses:</b> spectrogram features and the CNN spotter (<a href="{L29}">Lesson 29</a>), voice-activity detection and text-to-speech (<a href="{L30}">Lesson 30</a>).</li>
   <li><b>Runs:</b> in Colab or on your own computer, because training needs PyTorch. The first run downloads the Free Spoken Digit Dataset (about 16 MB, CC BY-SA 4.0); after that it works offline. Speaking needs eSpeak NG (GPL-3.0-or-later): <code>apt install espeak-ng</code> on Linux and Colab; without it the replies are printed.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>Commands:</b> map the ten digits to six answers: five commands and “not a command”.</li>
   <li><b>Train and test:</b> the dataset’s own split, recordings 0 to 4 of every speaker for testing.</li>
   <li><b>Only act when sure:</b> a confidence rule that turns a doubtful command into “not a command”, measured at several thresholds.</li>
   <li><b>A new voice:</b> train without one speaker and test on him, then add 20 of his recordings per word and test again.</li>
   <li><b>Find the words:</b> an energy rule that cuts a stream of sound into the stretches where someone speaks.</li>
   <li><b>Answer out loud:</b> a reply for each command, spoken offline, and the time from the end of a word to the start of the answer.</li>
  </ol>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>The box acts on the commands in the test set and ignores the other words, and you know its numbers at your chosen threshold.</li>
   <li>You have measured it on a voice it never trained on, before and after enrolling that voice.</li>
   <li>A stream with four words in it gives four answers, spoken or printed, with the time each one took.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>On the dataset’s test recordings the six-way spotter was right 98.3% of the time. With the confidence rule at 0.5 it acted on 96.7% of the commands, never did the wrong thing and never acted on another word; raising the threshold to 0.9 made it more careful and cost commands (84.7%).</p>
  <p>Then the honest test. Trained without the speaker george, it acted on only 10.7% of his commands, though it still almost never did the wrong thing: it heard a voice it did not know and stayed quiet. After adding 20 of his recordings per word to training, it acted on 92.0% of his other commands, with 0.7% wrong actions. That is why voice assistants ask you to say a few phrases when you set them up. In a stream of four words with quiet gaps, the energy rule found all four.</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body='''
  <ul>
   <li>Record yourself saying the five digits ten times each (8,000 samples per second, mono), enrol your voice, and use your microphone.</li>
   <li>Add a wake word: only listen for commands after “zero”. How much does that cut false accepts in a long stream?</li>
   <li>Copy the model to a Raspberry Pi and time it there; add the times to a model card like the Stage 4 project’s.</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

SETUPCELL = CORE + '''

import shutil, subprocess, time
from scipy.io import wavfile
torch.set_num_threads(2)

rec = fetch_fsdd("fsdd")                       # downloads once, about 16 MB
X, digit, spk, idx, raw = load_all(rec)
XT = norm(X)
print(len(X), "clips from", len(set(spk)), "speakers:", sorted(set(spk)))

def command_net():
    m = kws_net()
    m[-1] = nn.Linear(32 * 5 * 10, 6)          # five commands and "not a command"
    return m

def train_commands(Xtr, ytr, Xva, yva, epochs=15, seed=0):
    torch.manual_seed(seed); m = command_net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    best = -1
    for epoch in range(epochs):
        m.train()
        for xb, yb in loader:
            loss = F.cross_entropy(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
        a = acc(m, Xva, yva)
        if a > best:
            best, state = a, copy.deepcopy(m.state_dict())
    m.load_state_dict(state); m.eval()
    return m

def probabilities(m, Xn):
    with torch.no_grad():
        return torch.softmax(m(Xn), 1).numpy()'''

STEPS = [
("commands",
 "Digits 1 to 5 are the commands; give them answers 0 to 4. Every other digit is answer 5, “not a command”.",
'''COMMANDS = ["lights on", "lights off", "what time is it", "battery level", "stop", "not a command"]

def to_answer(d):
    return ...                       # d - 1 for the digits 1 to 5, otherwise 5

answer = np.array([to_answer(int(d)) for d in digit])
print("clips per answer:", np.bincount(answer))''',
'''try:
    got = [to_answer(d) for d in range(10)]
    if got == [5, 0, 1, 2, 3, 4, 5, 5, 5, 5]:
        print("Right: 300 clips for each command and 1,500 for 'not a command'. Half the words the box hears must be ignored.")
    else:
        print(f"Not yet: digits 0 to 9 gave {got}. Return d - 1 if 1 <= d <= 5 else 5.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with d - 1 if 1 <= d <= 5 else 5.")''',
'''def to_answer(d):
    return d - 1 if 1 <= d <= 5 else 5

answer = np.array([to_answer(int(d)) for d in digit])'''),
("train and test",
 "The dataset’s own split: recordings 0 to 4 of every speaker are for testing, 5 to 9 for validation, 10 to 49 for training. Training takes about half a minute.",
'''test_mask = ...                      # recordings 0 to 4: idx < 5
val_mask = (idx >= 5) & (idx < 10)
train_mask = idx >= 10

yA = torch.tensor(answer)
model = train_commands(XT[train_mask], yA[train_mask], XT[val_mask], yA[val_mask])
P_test = probabilities(model, XT[test_mask])
print(f"six-way test accuracy: {(P_test.argmax(1) == answer[test_mask]).mean():.1%}")''',
'''try:
    ok = int(np.sum(test_mask)) == 300 and not np.any(test_mask & train_mask)
    a6 = (P_test.argmax(1) == answer[test_mask]).mean()
    if ok and a6 > 0.93:
        print(f"Right: {a6:.1%} on 300 test clips. These speakers were also in training, though; step 4 asks the harder question.")
    else:
        print("Not yet: test_mask = idx < 5.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with idx < 5.")''',
'''test_mask = idx < 5
val_mask = (idx >= 5) & (idx < 10)
train_mask = idx >= 10

yA = torch.tensor(answer)
model = train_commands(XT[train_mask], yA[train_mask], XT[val_mask], yA[val_mask])
P_test = probabilities(model, XT[test_mask])'''),
("only act when sure",
 "Act only if the best answer is a command and its probability reaches the threshold; otherwise do nothing. Then measure three things at several thresholds: commands acted on correctly, wrong actions, and other words acted on (false accepts).",
'''def decide(p, threshold):
    best = int(p.argmax())
    return ...                       # best if it is a command (below 5) and p[best] >= threshold, else 5

def scores(P, truth, threshold):
    d = np.array([decide(p, threshold) for p in P]); cmd = truth < 5
    return (round(float((d[cmd] == truth[cmd]).mean()), 3), round(float(((d[cmd] != truth[cmd]) & (d[cmd] < 5)).mean()), 3),
            round(float((d[~cmd] < 5).mean()), 3))

print("\\n".join(f"threshold {t}: right {r}, wrong action {w}, false accepts {f}" for t in (0.5, 0.8, 0.9) for r, w, f in [scores(P_test, answer[test_mask], t)]))''',
'''try:
    p = np.array([0.1, 0.6, 0.1, 0.1, 0.05, 0.05])
    if decide(p, 0.5) == 1 and decide(p, 0.7) == 5 and decide(np.array([0, 0, 0, 0, 0.1, 0.9]), 0.5) == 5:
        r5, w5, f5 = scores(P_test, answer[test_mask], 0.5)
        print(f"Right: at 0.5 it acts on {r5:.1%} of commands with {w5:.1%} wrong actions and {f5:.1%} false accepts. A higher threshold trades missed commands for safety.")
    else:
        print("Not yet: return best if best < 5 and p[best] >= threshold else 5.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with best if best < 5 and p[best] >= threshold else 5.")''',
'''def decide(p, threshold):
    best = int(p.argmax())
    return best if best < 5 and p[best] >= threshold else 5'''),
("a new voice",
 "Train without the speaker george and test on his recordings 0 to 29. Then enrol him: add his recordings 30 to 49, twenty per word, to training, and test on the same 0 to 29 again. Two trainings, about a minute.",
'''new = spk == "george"
his_test = new & (idx < 30)
others_train, others_val = ~new & train_mask, ~new & val_mask
enrol = ...                          # his recordings 30 to 49

before = train_commands(XT[others_train], yA[others_train], XT[others_val], yA[others_val])
after = train_commands(XT[others_train | enrol], yA[others_train | enrol], XT[others_val], yA[others_val])
print("right, wrong action, false accepts at 0.5 | before enrolling:", scores(probabilities(before, XT[his_test]), answer[his_test], 0.5), "| after:", scores(probabilities(after, XT[his_test]), answer[his_test], 0.5))''',
'''try:
    rb = scores(probabilities(before, XT[his_test]), answer[his_test], 0.5); ra = scores(probabilities(after, XT[his_test]), answer[his_test], 0.5)
    if int(np.sum(enrol)) == 200 and not np.any(enrol & his_test) and ra[0] > rb[0] + 0.3:
        print(f"Right: {rb[0]:.0%} of his commands before, {ra[0]:.0%} after twenty recordings per word. The box learned five voices, not the words; a few recordings of a new voice fix that.")
    else:
        print(f"Not yet: {int(np.sum(enrol))} enrolment clips, expected 200. enrol = new & (idx >= 30).")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with new & (idx >= 30).")''',
'''new = spk == "george"
his_test = new & (idx < 30)
others_train, others_val = ~new & train_mask, ~new & val_mask
enrol = new & (idx >= 30)

before = train_commands(XT[others_train], yA[others_train], XT[others_val], yA[others_val])
after = train_commands(XT[others_train | enrol], yA[others_train | enrol], XT[others_val], yA[others_val])'''),
("find the words",
 "A stream of four words (one, three, seven, five) with quiet noise between. Mark the 10 ms frames whose energy is within 35 dB of the loudest, then complete `stretches`: the runs of marked frames, joining runs less than 15 frames apart and dropping runs shorter than 10.",
'''def clip(d, s, i):
    return wavfile.read(os.path.join(rec, f"{d}_{s}_{i}.wav"))[1].astype(np.float32)

rng = np.random.default_rng(0)
parts = []
for d in (1, 3, 7, 5):
    x = clip(d, "theo", 2)
    parts += [0.003 * rng.standard_normal(int(0.4 * SR)), 0.5 * x / np.abs(x).max()]
stream = np.concatenate(parts + [0.003 * rng.standard_normal(int(0.4 * SR))])

def energy_db(x, win=80):
    n = len(x) // win
    return 10 * np.log10((x[:n * win].reshape(n, win) ** 2).mean(1) + 1e-10)

def stretches(mask, min_len=10, gap=15):
    found, start, last = [], None, None
    for i, on in enumerate(mask):
        if not on:
            continue
        if start is None:
            start = i
        elif i - last > gap:         # a long silence: close the stretch before it
            ...                      # keep (start, last + 1) if it is at least min_len frames, then start again at i
        last = i
    if start is not None and last - start + 1 >= min_len:
        found.append((start, last + 1))
    return found

e = energy_db(stream)
words = stretches(e > e.max() - 35)
print(len(words), "stretches, in seconds:", [(round(a * 0.01, 2), round(b * 0.01, 2)) for a, b in words])''',
'''try:
    t = stretches(np.array([0, 1] * 3 + [0] * 20 + [1] * 12 + [0] * 30 + [1] * 3, bool), min_len=4, gap=15)
    if len(words) == 4 and t == [(1, 6), (26, 38)]:
        print("Right: four stretches, one per word. A gap of under 15 frames (0.15 s) is a pause inside a word, not the end of it; that is Lesson 30's hold time.")
    else:
        print(f"Not yet: found {len(words)} stretches. In the elif: if last - start + 1 >= min_len: found.append((start, last + 1)), then start = i.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first. In the elif: if last - start + 1 >= min_len: found.append((start, last + 1)), then start = i.")''',
'''def stretches(mask, min_len=10, gap=15):
    found, start, last = [], None, None
    for i, on in enumerate(mask):
        if not on:
            continue
        if start is None:
            start = i
        elif i - last > gap:
            if last - start + 1 >= min_len:
                found.append((start, last + 1))
            start = i
        last = i
    if start is not None and last - start + 1 >= min_len:
        found.append((start, last + 1))
    return found

words = stretches(e > e.max() - 35)'''),
("answer out loud",
 "For each stretch: features, the command net, the confidence rule, then a reply, spoken with eSpeak NG if it is installed. Complete `reply` so “what time is it” gives the real time, and look at how long each answer took to start.",
'''def reply(k):
    if k == 2:
        return ...                   # "It is " and the time now, for example time.strftime("%H:%M")
    return ["Lights on.", "Lights off.", "", "Battery at eighty percent.", "Stopping.", ""][k]

def speak(text):
    if text and shutil.which("espeak-ng"):
        subprocess.run(["espeak-ng", "-w", "reply.wav", text], check=True)   # the reply as a sound file, offline
        return "reply.wav"
    return None

def answer_stretch(a, b):
    t0 = time.perf_counter()
    piece = stream[max(0, a * 80 - 400): b * 80 + 400]
    k = decide(probabilities(model, norm(fix_len(log_mel(piece))[None].astype(np.float32)))[0], 0.5)
    text = reply(k); wav = speak(text)
    return COMMANDS[k], text, wav, 1000 * (time.perf_counter() - t0)

print("\\n".join(f"heard: {h:<16} said: {t!r:<28} {'(spoken to ' + w + ')' if w else '(printed only)'} {ms:.0f} ms" for h, t, w, ms in (answer_stretch(a, b) for a, b in words)))''',
'''try:
    r = reply(2); heard = [answer_stretch(a, b)[0] for a, b in words]
    if isinstance(r, str) and r.startswith("It is ") and heard == ["lights on", "what time is it", "not a command", "stop"]:
        print(f"Right: '{r}', and the box heard lights on, the time, nothing for 'seven', then stop. Listen to reply.wav if eSpeak NG is installed.")
    else:
        print(f"Not yet: reply(2) gave {r!r}, and the box heard {heard}. return 'It is ' + time.strftime('%H:%M').")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with 'It is ' + time.strftime('%H:%M').")''',
'''def reply(k):
    if k == 2:
        return "It is " + time.strftime("%H:%M")
    return ["Lights on.", "Lights off.", "", "Battery at eighty percent.", "Stopping.", ""][k]'''),
]

NB_TOP = ("An optional project for the end of Stage 5, with no marks. It needs PyTorch, NumPy and SciPy, so it runs in Colab or on your own computer, not in the in-browser lab. "
          "The first run downloads the Free Spoken Digit Dataset (about 16 MB, CC BY-SA 4.0) into a folder named `fsdd`; after that it works offline. "
          "Three short trainings take about two minutes in all. To hear the replies, install eSpeak NG first (`apt install espeak-ng`, or `!apt-get install -y espeak-ng` in Colab).")

NOTEBOOK = [("md", "## The data, the features and the spotter\n\nLesson 29's code: the dataset, log-mel features and the small CNN, now with six outputs."),
            ("code", SETUPCELL)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nPlay the last reply if eSpeak NG made one. Then record your own voice, enrol it as in step 4, and try a stream of your own."),
    ("code", '''try:
    from IPython.display import Audio, display
    if os.path.exists("reply.wav"):
        display(Audio("reply.wav"))
    else:
        print("No reply.wav: install eSpeak NG to hear the answers.")
except ImportError:
    print("Open reply.wav in any audio player.")'''),
]

LESSON = dict(
    num=5, slug="stage-5-voice-command-box", stage=5, stage_name="Vision, sequences and speech", concept="speech",
    title="An offline voice command box", short="An offline voice command box",
    lede="Recognise five spoken commands, ignore every other word, and answer each command out loud, with no internet. Then test it on a voice it has never heard, and fix it by enrolling that voice.",
    minutes=120, needs="after Stage 5 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-5-voice-command-box.ipynb", browser=False,
    nb_note="This notebook needs PyTorch, NumPy and SciPy, so it runs in Colab or on your own computer, not in the in-browser lab. Its first run downloads the Free Spoken Digit Dataset, about 16 MB, released under CC BY-SA 4.0.",
    pip="torch numpy scipy jupyterlab",
    nb_intro="Six steps from a keyword spotter to a box that answers out loud. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("keyword-spotting", "keyword spotting"), ("voice-activity-detection", "voice activity detection"), ("text-to-speech", "text-to-speech")],
    prev=("Lesson 30 · Text-to-speech", "The last lesson of Stage 5.", "../../lessons/30-text-to-speech/"),
    next=("Lesson 31 · The transformer block", "Stage 6 starts here.", "../../lessons/31-transformer/"),
    next_text="On to Stage 6, where one architecture, the transformer, reads text, pictures and sound.",
    read='<a href="../../lessons/29-speech-recognition/">Lesson 29</a> and <a href="../../lessons/30-text-to-speech/">Lesson 30</a>. eSpeak NG: <a href="https://github.com/espeak-ng/espeak-ng">github.com/espeak-ng/espeak-ng</a>.',
)
