"""Stage 7 project · Teach a model with a reward you can check. Reference run on the course machine (NumPy), Dec 25 2026:
landing field 9 columns x 7 heights, pad at column 4 only, wind pushes sideways with chance 0.4 each step, -0.1 per step, +10 on the pad, -10 off it.
1,000 test flights (seed 123): random 10.0%; Q-learning after 3,000 episodes (seed 0) 56.1%; steer-to-the-pad rule 59.1%;
Q-learning averaged over 3 seeds: 300 episodes 47.2%, 1,000 58.0%, 3,000 57.1%, 10,000 58.1%.
Arithmetic: a table of chances over answers 0-18 for each of the 100 sums a + b with a, b in 0..9; reward 1 only if right; group advantages as in GRPO;
4,000 answers in all, 3 seeds: G 2 -> 86, 84, 86% right, 13-15% of groups useful; G 4 -> 88, 87, 85%, 23-26%; G 8 -> 86, 80, 83%, 37-43%; G 16 -> 78, 78, 74%, 60-65%."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

L39, L40, L43 = "../../lessons/39-mdp/", "../../lessons/40-q-learning/", "../../lessons/43-reasoning-models/"

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>Two learners that improve only from a reward a program can check. The first is a drone that learns to land on a one-cell pad in a gusty wind with <a href="{L40}">Q-learning</a>; you will compare it with a rule you write yourself, and find out how much of the remaining failure is the wind and how much is the learner. The second learns sums from a checker that only says right or wrong, with <a href="{L43}">GRPO</a>’s group advantage, and you will measure what the group size buys.</p>
  <p>Both are what Stage 7 is about: no labelled answers, only a reward, and the habit of comparing a learner with the best you could do by hand.</p>
  <ul>
   <li><b>Time:</b> an hour or two. Optional, with no marks.</li>
   <li><b>Uses:</b> states, rewards and returns (Lesson 39), Q-learning and ε-greedy exploration (Lesson 40), group advantages (Lesson 43).</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. NumPy only.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>The field:</b> one step of a flight: steer, a gust that may push the drone sideways, drop one cell, and the reward on landing.</li>
   <li><b>Q-learning:</b> the update that moves each value towards the reward plus the discounted best value of the next state.</li>
   <li><b>Compare:</b> random flying, the learned policy, and your own rule (steer towards the pad), each over the same 1,000 windy flights.</li>
   <li><b>The checker:</b> a function that says whether an answer to a + b is right.</li>
   <li><b>Learn from the checker:</b> group advantages, (reward − group average) ÷ group spread, used to update a table of chances.</li>
   <li><b>Price the group:</b> the same budget of 4,000 answers with groups of 2, 4, 8 and 16.</li>
  </ol>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>Your Q-learning drone lands far more often than random flying, and close to your own rule.</li>
   <li>Your learner gets most of the 100 sums right from the checker alone.</li>
   <li>You can say why larger groups find more useful groups but do not learn faster on a fixed budget.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>Over 1,000 windy flights, random flying hit the pad 10.0% of the time, the Q-learning drone 56.1%, and the rule “steer towards the pad” 59.1%. The rule is about the best anyone can do here, since a gust in the last step can push any drone off a one-cell pad, so the learner got close to the limit the wind sets, without being told where the pad was. With 4,000 checked answers, groups of 2 or 4 got 84 to 88% of the sums right and groups of 16 only 74 to 78%: a larger group is more often useful (60 to 65% of groups held a right and a wrong answer, against 13 to 15% for pairs), but it spends the budget on fewer problems.</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body='''
  <ul>
   <li>Widen the pad to three cells. How close do the learner and the rule get to 100% now?</li>
   <li>Give the drone a battery: each move left or right costs 0.5. Does the learned policy steer less?</li>
   <li>Make the sums two-digit. Why does a table of chances stop working, and what did Lesson 43 use instead?</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

SETUP = '''import numpy as np
W, H = 9, 7                                  # columns 0..8, heights 0..6
PAD = 4                                      # the pad is the one cell at column 4 on the ground
ACTIONS = [-1, 0, 1]                         # steer left, hold, steer right; every step the drone also drops one cell
GUST = 0.4                                   # each step the wind pushes the drone one column left or right with this chance'''

STEPS = [
("the field",
 "Complete the reward in `step`: when the drone reaches the ground (h == 0) it gets +10 on the pad and −10 anywhere else; in the air every step costs 0.1.",
'''def step(col, h, a, rng):
    col = col + ACTIONS[a]
    if rng.random() < GUST:
        col += rng.choice([-1, 1])           # a gust
    col = min(max(col, 0), W - 1)
    h -= 1
    if h == 0:
        reward = ...                         # 10.0 if col == PAD, else -10.0
        return col, h, reward, True
    return col, h, -0.1, False

print(step(4, 1, 1, np.random.default_rng(1)))''',
'''try:
    rng = np.random.default_rng(0); hits = [step(4, 1, 1, rng) for _ in range(2000)]
    land = [r for c, h, r, d in hits if c == PAD]; off = [r for c, h, r, d in hits if c != PAD]; air = step(4, 3, 1, rng)
    if set(land) == {10.0} and set(off) == {-10.0} and air[2] == -0.1 and air[3] is False:
        print(f"Right: +10 on the pad, -10 off it, -0.1 in the air. Holding one cell above the pad landed on it {len(land) / 20:.0f}% of the time; gusts pushed it off the rest.")
    else:
        print("Not yet: reward = 10.0 if col == PAD else -10.0.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. reward = 10.0 if col == PAD else -10.0.")''',
'''def step(col, h, a, rng):
    col = col + ACTIONS[a]
    if rng.random() < GUST:
        col += rng.choice([-1, 1])
    col = min(max(col, 0), W - 1)
    h -= 1
    if h == 0:
        reward = 10.0 if col == PAD else -10.0
        return col, h, reward, True
    return col, h, -0.1, False'''),
("Q-learning",
 "Complete the update: the target is the reward alone when the flight ended, otherwise the reward plus γ times the best value of the next state.",
'''def q_learning(episodes=3000, alpha=0.2, gamma=0.95, seed=0):
    rng = np.random.default_rng(seed); Q = np.zeros((W, H, 3))
    for e in range(episodes):
        eps = max(0.05, 1 - e / (0.7 * episodes))
        col, h, done = int(rng.integers(W)), H - 1, False
        while not done:
            a = int(rng.integers(3)) if rng.random() < eps else int(Q[col, h].argmax())
            c2, h2, r, done = step(col, h, a, rng)
            target = r if done else ...      # r + gamma * the best value in Q[c2, h2]
            Q[col, h, a] += alpha * (target - Q[col, h, a])
            col, h = c2, h2
    return Q

Q = q_learning()
print("learned values above the pad at height 1 (left, hold, right):", Q[PAD, 1].round(2))''',
'''try:
    Q = q_learning()
    if Q[PAD, 1].argmax() == 1 and Q[PAD - 1, 1].argmax() == 2 and Q[PAD + 1, 1].argmax() == 0:
        print(f"Right: one cell above the pad it holds, one cell to its left it steers right, one cell to its right it steers left. Holding above the pad is worth {Q[PAD, 1, 1]:.1f}: less than 10, because a gust can still push it off.")
    else:
        print("Not yet: target = r if done else r + gamma * Q[c2, h2].max().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. target = r if done else r + gamma * Q[c2, h2].max().")''',
'''def q_learning(episodes=3000, alpha=0.2, gamma=0.95, seed=0):
    rng = np.random.default_rng(seed); Q = np.zeros((W, H, 3))
    for e in range(episodes):
        eps = max(0.05, 1 - e / (0.7 * episodes))
        col, h, done = int(rng.integers(W)), H - 1, False
        while not done:
            a = int(rng.integers(3)) if rng.random() < eps else int(Q[col, h].argmax())
            c2, h2, r, done = step(col, h, a, rng)
            target = r if done else r + gamma * Q[c2, h2].max()
            Q[col, h, a] += alpha * (target - Q[col, h, a])
            col, h = c2, h2
    return Q

Q = q_learning()'''),
("compare",
 "Write your own rule: steer right (action 2) when left of the pad, left (action 0) when right of it, and hold (action 1) above it. Then compare all three over the same 1,000 flights.",
'''def evaluate(policy, flights=1000, seed=123):
    rng = np.random.default_rng(seed); hits = 0
    for _ in range(flights):
        col, h, done = int(rng.integers(W)), H - 1, False
        while not done:
            col, h, r, done = step(col, h, policy(col, h, rng), rng)
        hits += r > 0
    return hits / flights

def my_rule(col, h, rng):
    return ...                               # 2 if col < PAD, 0 if col > PAD, else 1

print(f"random {evaluate(lambda c, h, rng: int(rng.integers(3))):.1%} | learned {evaluate(lambda c, h, rng: int(Q[c, h].argmax())):.1%} | my rule {evaluate(my_rule):.1%}")''',
'''try:
    rnd, lrn, rule = evaluate(lambda c, h, rng: int(rng.integers(3))), evaluate(lambda c, h, rng: int(Q[c, h].argmax())), evaluate(my_rule)
    if rule > 0.5 and lrn > 0.45 and rnd < 0.2:
        print(f"Right: random {rnd:.1%}, learned {lrn:.1%}, your rule {rule:.1%}. The wind sets the limit: a gust in the last step pushes any drone off a one-cell pad. The learner got close without being told where the pad was.")
    else:
        print(f"Not yet: your rule gives {rule:.1%}. Return 2 if col < PAD else (0 if col > PAD else 1).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. Return 2 if col < PAD else (0 if col > PAD else 1).")''',
'''def evaluate(policy, flights=1000, seed=123):
    rng = np.random.default_rng(seed); hits = 0
    for _ in range(flights):
        col, h, done = int(rng.integers(W)), H - 1, False
        while not done:
            col, h, r, done = step(col, h, policy(col, h, rng), rng)
        hits += r > 0
    return hits / flights

def my_rule(col, h, rng):
    return 2 if col < PAD else (0 if col > PAD else 1)'''),
("the checker",
 "Part 2. Complete `check`, the program that gives the reward: 1.0 if the answer equals a + b, else 0.0. Nothing else is ever shown to the learner.",
'''PROBS = [(a, b) for a in range(10) for b in range(10)]     # all 100 single-digit sums; answers run from 0 to 18

def check(answer, a, b):
    return ...                               # 1.0 if answer == a + b, else 0.0

print(check(7, 3, 4), check(8, 3, 4))''',
'''try:
    if check(7, 3, 4) == 1.0 and check(8, 3, 4) == 0.0 and sum(check(a + b, a, b) for a, b in PROBS) == 100:
        print("Right: the reward is one bit per answer. The learner below never sees the right answer, only this verdict.")
    else:
        print("Not yet: return 1.0 if answer == a + b else 0.0.")
except (TypeError, ValueError):
    print("Not yet: finish the steps before this one and run the cell above. Return 1.0 if answer == a + b else 0.0.")''',
'''PROBS = [(a, b) for a in range(10) for b in range(10)]

def check(answer, a, b):
    return 1.0 if answer == a + b else 0.0'''),
("learn from the checker",
 "Complete the group advantages: for each answer in the group, (reward − group average) ÷ group standard deviation. The table of chances then moves each answer up or down by its advantage.",
'''def learn_sums(G=4, answers=4000, lr=0.5, seed=0):
    rng = np.random.default_rng(seed); logits = np.zeros((100, 19)); useful = 0; groups = answers // G
    for _ in range(groups):
        i = int(rng.integers(100)); a, b = PROBS[i]
        p = np.exp(logits[i] - logits[i].max()); p /= p.sum()
        tries = rng.choice(19, size=G, p=p)
        r = np.array([check(int(x), a, b) for x in tries])
        if r.std() == 0:
            continue                         # all right or all wrong: nothing to learn
        useful += 1
        adv = ...                            # (r - r.mean()) / r.std()
        for x, A in zip(tries, adv):
            logits[i] += lr * A * (np.eye(19)[x] - p) / G
    right = np.mean([logits[i].argmax() == a + b for i, (a, b) in enumerate(PROBS)])
    return float(right), useful / groups

print(learn_sums())''',
'''try:
    right, useful = learn_sums(G=4, seed=0)
    if right > 0.75 and 0.15 < useful < 0.4:
        print(f"Right: {right:.0%} of the 100 sums right after 4,000 checked answers, from right-or-wrong alone. Only {useful:.0%} of groups held both a right and a wrong answer; the rest taught nothing.")
    else:
        print(f"Not yet: got {right:.0%}. adv = (r - r.mean()) / r.std().")
except (TypeError, ValueError):
    print("Not yet: finish the steps before this one and run the cell above. adv = (r - r.mean()) / r.std().")''',
'''def learn_sums(G=4, answers=4000, lr=0.5, seed=0):
    rng = np.random.default_rng(seed); logits = np.zeros((100, 19)); useful = 0; groups = answers // G
    for _ in range(groups):
        i = int(rng.integers(100)); a, b = PROBS[i]
        p = np.exp(logits[i] - logits[i].max()); p /= p.sum()
        tries = rng.choice(19, size=G, p=p)
        r = np.array([check(int(x), a, b) for x in tries])
        if r.std() == 0:
            continue
        useful += 1
        adv = (r - r.mean()) / r.std()
        for x, A in zip(tries, adv):
            logits[i] += lr * A * (np.eye(19)[x] - p) / G
    right = np.mean([logits[i].argmax() == a + b for i, (a, b) in enumerate(PROBS)])
    return float(right), useful / groups'''),
("price the group",
 "Same budget of 4,000 answers, four group sizes, three runs each. Complete `summarize`, which averages the runs for one group size.",
'''def summarize(runs):
    return ...                               # (mean of the first numbers, mean of the second numbers) over the runs

results = {G: summarize([learn_sums(G=G, seed=s) for s in range(3)]) for G in (2, 4, 8, 16)}
print("\\n".join(f"groups of {G:>2}: {r:.0%} right, {u:.0%} of groups useful" for G, (r, u) in results.items()))''',
'''try:
    ok = all(len(results[G]) == 2 for G in (2, 4, 8, 16))
    if ok and results[16][1] > results[2][1] and results[16][0] < results[4][0]:
        print("Right: bigger groups are useful more often, but on a fixed budget they cover fewer problems, so they learn less. GRPO's group size is a trade, not a free gain.")
    else:
        print("Not yet: return float(np.mean([r for r, u in runs])), float(np.mean([u for r, u in runs])).")
except (TypeError, ValueError, KeyError):
    print("Not yet: finish the steps before this one and run the cell above. Return float(np.mean([r for r, u in runs])), float(np.mean([u for r, u in runs])).")''',
'''def summarize(runs):
    return float(np.mean([r for r, u in runs])), float(np.mean([u for r, u in runs]))

results = {G: summarize([learn_sums(G=G, seed=s) for s in range(3)]) for G in (2, 4, 8, 16)}'''),
]

NB_TOP = ("An optional project for the end of Stage 7, with no marks. Six steps, each with a check that explains what went wrong and a folded answer. "
          "NumPy only, so it runs in your browser, in Colab or offline.")

NOTEBOOK = [("md", "## The field\n\nA drone drops one cell each step from height 6, steering left, holding or steering right, while gusts push it sideways. The pad is one cell wide."),
            ("code", SETUP)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nA summary of what you built. Then try the ideas on the project page: a wider pad, a battery, or two-digit sums."),
    ("code", '''try:
    print(f"landing: random {evaluate(lambda c, h, rng: int(rng.integers(3))):.1%}, learned {evaluate(lambda c, h, rng: int(Q[c, h].argmax())):.1%}, your rule {evaluate(my_rule):.1%}")
    for G, (right, useful) in results.items():
        print(f"sums, groups of {G}: {right:.0%} right")
except (NameError, TypeError, ValueError, AttributeError) as e:
    print("Not finished yet: finish all six steps first.", type(e).__name__)'''),
]

LESSON = dict(
    num=7, slug="stage-7-checkable-reward", stage=7, stage_name="Reinforcement learning", concept="qlearn",
    title="Teach a model with a reward you can check", short="Teach with a reward you can check",
    lede="A drone that learns to land on a one-cell pad in a gusty wind with Q-learning, compared with a rule you write yourself; then a learner that masters 100 sums from a checker that only says right or wrong, and what GRPO’s group size buys.",
    minutes=120, needs="after Stage 7 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-7-checkable-reward.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed; the first start downloads Python, so give it a minute. NumPy only.",
    pip="numpy jupyterlab",
    nb_intro="Six steps from one step of a windy flight to a learner trained by a checker. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("q-learning", "Q-learning"), ("epsilon-greedy", "ε-greedy"), ("grpo", "GRPO"), ("group-advantage", "group advantage")],
    prev=("Lesson 44 · Multi-agent reinforcement learning", "The last lesson of Stage 7.", "../../lessons/44-multi-agent-rl/"),
    next=("Lesson 45 · Frames, rotations and kinematics", "Stage 8 starts here.", "../../lessons/45-frames-kinematics/"),
    next_text="On to Stage 8, robotics and control, where the drone leaves the grid: positions and rotations in three dimensions, then control loops that hold it steady.",
    read='<a href="../../lessons/39-mdp/">Lesson 39</a>, <a href="../../lessons/40-q-learning/">Lesson 40</a> and <a href="../../lessons/43-reasoning-models/">Lesson 43</a>.',
)
