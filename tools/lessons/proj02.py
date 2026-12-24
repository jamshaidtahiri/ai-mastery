"""Stage 2 project · Sort your own messages. Reference run on the course machine (NumPy), Dec 24 2026, with the
60 made-up starter messages: 42 train / 18 test, stratified, seed 0; 194 words from the training messages only, and
69 of the 101 test words are not among them; logistic regression by gradient descent (lr 0.5, 2,000 steps, L2 0.01)
ends at log loss 0.129; at threshold 0.5 on the test set: precision 0.80, recall 0.44 (4 of 9 urgent); scikit-learn's
LogisticRegression gives the same counts. Leave-one-out on the training set picks threshold 0.40 for recall at least 0.8
(0.81 there), but on the test set it gives recall 0.44 and precision 0.67. Strongest 'urgent' words: before, today, now."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

L8, L9 = "../../lessons/08-logistic-regression/", "../../lessons/09-evaluation/"

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>A sorter for short messages: “needs action today” or “can wait”. You label the messages, train a <a href="{L8}">logistic-regression</a> classifier on most of them in NumPy, and measure its <a href="{L9}">precision and recall</a> on the ones it never saw.</p>
  <p>The notebook starts with 60 made-up messages so every step works at once. The real project is to add 40 or more of your own, from your phone or inbox, and see how the numbers move. Sorting what comes in is the first job of any assistant, and in agentRAG the same kind of small, checkable classifier decides which questions need a search at all.</p>
  <ul>
   <li><b>Time:</b> an hour or two, plus the time to label your own messages. Optional, with no marks.</li>
   <li><b>Uses:</b> word vectors (the Stage 1 project), logistic regression (Lesson 8), precision, recall and choosing a threshold (Lesson 9).</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. NumPy, and scikit-learn for one comparison.</li>
   <li><b>Privacy:</b> your messages stay in your notebook. In the browser version nothing leaves your computer; in Colab they are on Google’s machines, so use the browser or your own Jupyter for anything private.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>Split:</b> keep 30% of each label aside as the test set, chosen at random with a fixed seed.</li>
   <li><b>Features:</b> a 0/1 vector of which words a message has, with the vocabulary taken from the training messages only.</li>
   <li><b>Train:</b> logistic regression by gradient descent, the update of Lesson 8, with a small penalty on large weights.</li>
   <li><b>Measure:</b> precision and recall on the test set at threshold 0.5.</li>
   <li><b>Choose a threshold honestly:</b> leave-one-out on the training messages picks it; the test set is used once, at the end.</li>
   <li><b>Read the model:</b> the words that push towards “urgent”, and the test messages it got wrong.</li>
  </ol>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>Your classifier reports precision and recall on messages it never trained on.</li>
   <li>The threshold was chosen without looking at the test set.</li>
   <li>You can name the words it relies on, and say why it missed the messages it missed.</li>
   <li>You added messages of your own and ran it again.</li>
  </ul>
  <h3>What the reference solution got, on the 60 starter messages</h3>
  <p>At threshold 0.5 it caught 4 of the 9 urgent test messages (recall 0.44), and 4 of the 5 it flagged were urgent (precision 0.80). scikit-learn’s logistic regression gave the same counts. Leave-one-out picked a threshold of 0.40, which looked fine on the training messages (recall 0.81) and did not help on the test set (recall still 0.44, precision 0.67).</p>
  <p>The reason is in step 2: 69 of the 101 words in the test messages never appear in the 42 training messages, so the model has nothing to go on. It leans on <i>before</i>, <i>today</i> and <i>now</i>, and it missed “Gas smell in the workshop, everyone out”, which has none of them. That is the honest lesson of the project: a word-count classifier needs many more examples than this, and a message about safety should never depend on one. More labelled messages, yours, are the first fix; Stage 9’s embeddings are the second.</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body='''
  <ul>
   <li>Label 100 of your own and plot recall against the number of training messages: 20, 40, 60, 80.</li>
   <li>Count words instead of 0/1, or add word pairs. Measure; don’t guess.</li>
   <li>Add a third label, “spam”, with softmax (Lesson 8’s last section) in place of the sigmoid.</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build, and keeping your messages private", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

DATA = '''import re
import numpy as np

# 60 made-up messages: 1 = needs action today, 0 = can wait. Add your own at the end of the list.
DATA_HERE
print(len(MESSAGES), "messages,", sum(l for _, l in MESSAGES), "need action today")'''.replace("DATA_HERE", 'MESSAGES = [\n ("Exam room changed to hall B, starts at 9 tomorrow", 1),\n ("Your parcel is out for delivery today, someone must sign", 1),\n ("Please send the lab report before 5 pm today", 1),\n ("Battery charger is sparking, unplug it now", 1),\n ("Meeting moved to 2 pm today, please confirm", 1),\n ("Your card was used abroad, call the bank if this was not you", 1),\n ("Water leak under the kitchen sink, plumber needs access this morning", 1),\n ("Flight boarding gate changed to 14, boarding now", 1),\n ("Submit the project form by tonight or lose the slot", 1),\n ("Can you pick up the medicine before the pharmacy closes at 8", 1),\n ("Server is down, customers cannot log in", 1),\n ("Deadline for fee payment is today", 1),\n ("Supervisor wants the draft chapter by noon", 1),\n ("Car service done, collect it before 6 or pay storage", 1),\n ("Gas smell in the workshop, everyone out", 1),\n ("Interview call in 30 minutes, join the link", 1),\n ("Library book overdue, return it today to avoid a fine", 1),\n ("Drone test flight cancelled because of wind, tell the team now", 1),\n ("Reply today if you want the hostel room", 1),\n ("Power cut at 3 pm, save your work before then", 1),\n ("Your appointment is in one hour, please arrive early", 1),\n ("Sign the attendance sheet before the class ends", 1),\n ("Urgent: printer needed for the thesis copies by evening", 1),\n ("The 3D print failed overnight, restart it before the demo", 1),\n ("Customer is waiting at the gate for the order", 1),\n ("Confirm the venue booking today or it will be released", 1),\n ("Tyre is flat, need a lift to the station now", 1),\n ("Parents arriving at the airport at 7, please collect them", 1),\n ("Code review needed before the release tonight", 1),\n ("Your password expires today, change it now", 1),\n ("Newsletter: ten tips for better sleep", 0),\n ("Photos from last week\'s trip are in the shared folder", 0),\n ("New episode of the podcast is out", 0),\n ("Thanks for the help yesterday", 0),\n ("Weekend sale on shoes, up to 40 percent off", 0),\n ("Here is the article about drones I mentioned", 0),\n ("Your monthly statement is ready to view", 0),\n ("Happy birthday, hope you have a great year", 0),\n ("Reminder: club meeting next month", 0),\n ("The recipe you asked for is attached", 0),\n ("Your order has shipped and will arrive next week", 0),\n ("Course notes for chapter four are uploaded", 0),\n ("Someone liked your post", 0),\n ("Seminar recording is now available", 0),\n ("Holiday plans for summer, let me know when you are free", 0),\n ("Weather looks nice for the weekend", 0),\n ("A new version of the app is available", 0),\n ("Book club pick for next month is out", 0),\n ("Your subscription renews in three weeks", 0),\n ("Interesting video on battery chemistry", 0),\n ("Team lunch photos are up", 0),\n ("Survey: tell us about your shopping experience", 0),\n ("Old slides from the workshop, in case you need them", 0),\n ("Cricket match highlights", 0),\n ("Your friend joined the app", 0),\n ("Draft agenda for the meeting in two weeks, comments welcome", 0),\n ("Invoice for last month, paid automatically", 0),\n ("Free webinar on 3D printing next Thursday", 0),\n ("Some reading for the holidays", 0),\n ("Notes from today\'s lecture, no action needed", 0),\n]')

STEPS = [
("split",
 "Keep 30% of each label aside for testing. Shuffle the indices of each label with a seeded generator, take the first 70% for training, and complete the two lines.",
'''def split(labels, seed=0, train_share=0.7):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in (1, 0):
        idx = np.nonzero(labels == label)[0]
        rng.shuffle(idx)
        cut = int(train_share * len(idx))
        train += ...                 # the first cut indices, as a list
        test += ...                  # the rest
    return np.sort(train), np.sort(test)

texts = [t for t, _ in MESSAGES]
y = np.array([l for _, l in MESSAGES])
train, test = split(y)
print(len(train), "to train on,", len(test), "to test,", y[test].sum(), "urgent in the test set")''',
'''try:
    tr, te = split(y)
    if len(tr) + len(te) == len(y) and not set(tr) & set(te) and y[te].sum() == len(np.nonzero(y == 1)[0]) - int(0.7 * len(np.nonzero(y == 1)[0])):
        print(f"Right: {len(tr)} and {len(te)}, with the same share of urgent messages in both. Never let a test message into training.")
    else:
        print(f"Not yet: got {len(tr)} and {len(te)}. train += list(idx[:cut]); test += list(idx[cut:]).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. train += list(idx[:cut]) and test += list(idx[cut:]).")''',
'''def split(labels, seed=0, train_share=0.7):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in (1, 0):
        idx = np.nonzero(labels == label)[0]
        rng.shuffle(idx)
        cut = int(train_share * len(idx))
        train += list(idx[:cut])
        test += list(idx[cut:])
    return np.sort(train), np.sort(test)

train, test = split(y)'''),
("features",
 "Build the vocabulary from the training messages only, then a 0/1 vector per message: 1 where the message has that word. Words that only the test messages use are left out, as they would be for a new message tomorrow.",
'''STOP = set("a an and the to of in on it is be or for your you are at by i if this that with".split())
def words(text):
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]

def has_words(text):
    v = np.zeros(len(VOCAB))
    for w in words(text):
        if w in POS:
            v[POS[w]] = 1
    return v

VOCAB = sorted({w for i in train for w in ...})   # every word of every training message
POS = {w: k for k, w in enumerate(VOCAB)}
X = np.array([has_words(t) for t in texts])
unseen = sum(w not in POS for i in test for w in words(texts[i]))
print(len(VOCAB), "words;", unseen, "of", sum(len(words(texts[i])) for i in test), "test words were never seen in training")''',
'''try:
    ok = set(VOCAB) == {w for i in train for w in words(texts[i])} and X.shape == (len(texts), len(VOCAB)) and X.max() == 1
    if ok:
        print(f"Right: {len(VOCAB)} words, all from training. Look at the unseen count: that is how little the model knows about the test messages.")
    else:
        print("Not yet: the vocabulary must hold exactly the words of the training messages. Use words(texts[i]).")
except (TypeError, ValueError, NameError):
    print("Not yet: run the cell above first, and replace the ... with words(texts[i]).")''',
'''VOCAB = sorted({w for i in train for w in words(texts[i])})
POS = {w: k for k, w in enumerate(VOCAB)}
X = np.array([has_words(t) for t in texts])'''),
("train",
 "Logistic regression by gradient descent: p = sigmoid(Xw + b); the gradient for w is Xᵀ(p − y) / n, plus a small penalty l2 × w that keeps the weights from growing without end on so few messages.",
'''sigmoid = lambda z: 1 / (1 + np.exp(-z))

def fit(X, y, lr=0.5, steps=2000, l2=0.01):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        w -= lr * (...)              # X.T @ (p - y) / len(y), plus l2 * w
        b -= lr * (p - y).mean()
    return w, b

def log_loss(p, y):
    return float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))

w, b = fit(X[train], y[train])
print("training log loss:", round(log_loss(sigmoid(X[train] @ w + b), y[train]), 3))''',
'''try:
    w_, b_ = fit(X[train], y[train]); L_ = log_loss(sigmoid(X[train] @ w_ + b_), y[train])
    if L_ < 0.2 and abs(np.linalg.norm(w_)) < 20:
        print(f"Right: log loss {L_:.3f} on the training messages, down from 0.693 (a coin toss). A low training loss says nothing yet about new messages.")
    else:
        print(f"Not yet: log loss {L_:.3f}. w -= lr * (X.T @ (p - y) / len(y) + l2 * w).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with X.T @ (p - y) / len(y) + l2 * w.")''',
'''def fit(X, y, lr=0.5, steps=2000, l2=0.01):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
        b -= lr * (p - y).mean()
    return w, b

w, b = fit(X[train], y[train])'''),
("measure",
 "Precision and recall on the test set at a threshold. Complete the two counts.",
'''def precision_recall(p, y_true, threshold=0.5):
    flag = p >= threshold
    TP = (flag & (y_true == 1)).sum()
    FP = ...                         # flagged, but can wait
    FN = ...                         # urgent, but not flagged
    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0
    return round(float(precision), 3), round(float(recall), 3)

p_test = sigmoid(X[test] @ w + b)
print("test precision and recall at 0.5:", precision_recall(p_test, y[test]))''',
'''try:
    a = precision_recall(np.array([0.9, 0.8, 0.2, 0.6]), np.array([1, 0, 1, 1]))
    if a == (0.667, 0.667):
        print(f"Right. On the starter messages: {precision_recall(sigmoid(X[test] @ w + b), y[test])}. Low recall means urgent messages slipped through; that is the number to worry about here.")
    else:
        print(f"Not yet: the small test gave {a}, expected (0.667, 0.667). FP = (flag & (y_true == 0)).sum(); FN = (~flag & (y_true == 1)).sum().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. FP = (flag & (y_true == 0)).sum() and FN = (~flag & (y_true == 1)).sum().")''',
'''def precision_recall(p, y_true, threshold=0.5):
    flag = p >= threshold
    TP = (flag & (y_true == 1)).sum()
    FP = (flag & (y_true == 0)).sum()
    FN = (~flag & (y_true == 1)).sum()
    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0
    return round(float(precision), 3), round(float(recall), 3)

p_test = sigmoid(X[test] @ w + b)'''),
("threshold",
 "Choose the threshold without touching the test set. Leave-one-out: train on all training messages but one, score the one left out, repeat for each. Then take the highest threshold whose recall on these held-out scores is at least 0.8, and only then look at the test set.",
'''def held_out_scores(X, y):
    scores = np.zeros(len(y))
    for k in range(len(y)):
        keep = np.arange(len(y)) != k
        wk, bk = fit(X[keep], y[keep])
        scores[k] = ...              # the score of message k from the model that never saw it
    return scores

held = held_out_scores(X[train], y[train])
chosen = max((t for t in np.round(np.arange(0.05, 0.96, 0.05), 2) if precision_recall(held, y[train], t)[1] >= 0.8), default=0.5)
print("chosen threshold:", chosen, "| held-out:", precision_recall(held, y[train], chosen), "| test, used once:", precision_recall(p_test, y[test], chosen))''',
'''try:
    h_ = held_out_scores(X[train][:6], y[train][:6])
    if h_.shape == (6,) and np.all((h_ > 0) & (h_ < 1)) and 0.05 <= chosen <= 0.95:
        print(f"Right: threshold {chosen}. If the test numbers are much worse than the held-out ones, the training messages were too few or too unlike the test ones; adding your own is the fix.")
    else:
        print("Not yet: scores[k] = sigmoid(X[k] @ wk + bk).")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with sigmoid(X[k] @ wk + bk).")''',
'''def held_out_scores(X, y):
    scores = np.zeros(len(y))
    for k in range(len(y)):
        keep = np.arange(len(y)) != k
        wk, bk = fit(X[keep], y[keep])
        scores[k] = sigmoid(X[k] @ wk + bk)
    return scores

held = held_out_scores(X[train], y[train])
chosen = max((t for t in np.round(np.arange(0.05, 0.96, 0.05), 2) if precision_recall(held, y[train], t)[1] >= 0.8), default=0.5)
print("chosen threshold:", chosen, "| held-out:", precision_recall(held, y[train], chosen), "| test, used once:", precision_recall(p_test, y[test], chosen))'''),
("read",
 "A model you can read is a model you can fix. Complete `strongest`: the k words with the largest weights, then print the test messages it got wrong at your chosen threshold.",
'''def strongest(w, k=8, towards_urgent=True):
    order = np.argsort(-w if towards_urgent else w)[:k]
    return [(VOCAB[i], round(float(w[i]), 2)) for i in order]

def show_mistakes(threshold):
    for i, p in zip(test, p_test):
        if (p >= threshold) != y[i]:
            print(f"wrong ({p:.2f}, label {y[i]}): {texts[i]}")

print("towards 'today':", strongest(w))
print("towards 'can wait':", strongest(w, 6, towards_urgent=False))
show_mistakes(chosen)
check_words = ...                    # which of these words is in VOCAB? ["today", "gas", "xylophone"]''',
'''try:
    if list(check_words) == ["today"] or list(check_words) == [True, False, False]:
        print("Right: 'today' is a word the model knows; 'gas' never appeared in training, so the gas-leak message had nothing to go on. Labelled examples of the messages that matter most come first.")
    else:
        print(f"Not yet: got {check_words}. check_words = [w for w in ['today', 'gas', 'xylophone'] if w in POS].")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and set check_words = [w for w in ['today', 'gas', 'xylophone'] if w in POS].")''',
'''check_words = [w for w in ["today", "gas", "xylophone"] if w in POS]'''),
]

NB_TOP = ("An optional project for the end of Stage 2, with no marks. It starts with 60 made-up messages so that every step works; "
          "then add your own and run it again. In the browser version your messages never leave your computer.")

NOTEBOOK = [("md", "## The messages\n\nSixty made-up messages, labelled 1 (needs action today) or 0 (can wait). Add your own as `(\"text\", label)` lines at the end of the list, then run everything again."),
            ("code", DATA)] + project_steps(STEPS) + [
    ("md", "## Compare with scikit-learn, and finish\n\nThe same model from a library, as a check on your own code. Then add 40 messages of your own above and run the notebook from the top."),
    ("code", '''try:
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression().fit(X[train], y[train])
    print("scikit-learn at 0.5:", precision_recall(m.predict_proba(X[test])[:, 1], y[test]), "| yours:", precision_recall(p_test, y[test]))
except NameError as e:
    print("Not finished yet:", e)'''),
]

LESSON = dict(
    num=2, slug="stage-2-sort-messages", stage=2, stage_name="Classical ML and probabilistic models", concept="linreg",
    title="Sort your own messages", short="Sort your own messages",
    lede="Label short messages as “needs action today” or “can wait”, train a logistic-regression classifier in NumPy, and report precision and recall on messages it never saw.",
    minutes=120, needs="after Stage 2 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-2-sort-messages.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed, and your messages stay on your computer; the first start downloads Python, so give it a minute.",
    pip="jupyterlab numpy scikit-learn",
    nb_intro="Six steps from labelled messages to an honest test result. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("logistic-regression", "logistic regression"), ("precision", "precision"), ("recall", "recall"), ("cross-validation", "cross-validation")],
    prev=("Lesson 13 · Hidden Markov models", "The last lesson of Stage 2.", "../../lessons/13-hmm/"),
    next=("Lesson 14 · State-space search", "Stage 3 starts here.", "../../lessons/14-state-space-search/"),
    next_text="On to Stage 3, where the machine plans a sequence of actions instead of labelling one message.",
    read='<a href="../../lessons/08-logistic-regression/">Lesson 8</a> and <a href="../../lessons/09-evaluation/">Lesson 9</a>, and the <a href="../stage-1-search/">Stage 1 project</a> for word vectors.',
)
