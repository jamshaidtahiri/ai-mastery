"""Lesson 10 · Decision trees, random forests and boosting. Every number recomputed in the notebook.
Data: 200 drone flights (tools/lessons/l10_data.json, made by l10_make_data.py): wind km/h, temperature °C, 1 = flight went fine.
120 for training, 80 for validation. Boosting example: the Lesson 7 deliveries."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

DATA = json.load(open(os.path.join(os.path.dirname(__file__), "l10_data.json")))
G = "../../glossary/#"
S = []
S.append(dict(id="questions", toc="Twenty questions", h2="A model made of yes-or-no questions", body=f'''
  <p>Before every drone flight a pilot asks: is the wind under about 20 km/h? Is it warm enough for the battery, and not so hot the motors cook? Each answer sends the decision one way or the other. Written down, the questions form a tree:</p>
  <div class="eq">wind ≤ 21.5 km/h? → yes: is it between 2.5 and 33.5 °C? → yes: fly · no: stay down &nbsp;|&nbsp; no: stay down</div>
  <p>These are the exact questions a computer will learn from the flight log in section 3.</p>
  <p>A <a href="{G}decision-tree">decision tree</a> is exactly that: questions about the features at the branch points, and an answer at each leaf. Unlike Lessons 7 and 8 there is no weighted sum. The model is a set of if-else rules, learned from data.</p>
  <p>Our data: 200 past flights with the wind speed, the temperature, and whether the flight went fine (1) or had a problem (0). About one flight in eight was decided by something not in the data, a loose propeller or a bird, so no rule can be perfect. We train on 120 flights and validate on 80, as in Lesson 9.</p>'''))

STEP = stepper_html("ensteps", "Worked example: scoring the first question",
    "120 training flights: 41 went fine, 79 had a problem. Is “wind ≤ 21.5 km/h?” a good first question? Press Play, or use Back and Next.", "Step-through of the entropy before and after the first split", "0 0 440 220")
S.append(dict(id="split", toc="Choosing a question", h2="Which question to ask first? Information gain", body=f'''
  <p>A good question makes each side purer: mostly fine on one side, mostly problems on the other. Lesson 6 gave us the measure of “how mixed”: the <a href="../06-information/#entropy">entropy</a>. One kind only: 0 bits. A 50–50 mix: 1 bit. The tree tries every feature and every cut-off, and keeps the one that lowers the entropy the most. That drop is the <a href="{G}information-gain">information gain</a>.</p>
  {STEP}
  <h3>Now the same thing as a formula</h3>
  <div class="eq">gain = H(parent) − [ n<sub>left</sub>/n × H(left) + n<sub>right</sub>/n × H(right) ]</div>
  <p>The weights n/n make a big side count more than a small one. Then the tree does the same thing again inside each side, and again, until the leaves are pure or a limit is reached. Many libraries use a cousin of entropy called Gini impurity by default; it picks almost the same questions.</p>
  {quizbox("q1")}'''))

S.append(dict(id="grow", toc="Growing the tree", h2="Try it: grow the tree deeper", body=f'''
  <p>Each question cuts the map with a straight line, across or up and down, so the leaves are rectangles. Filled dots are training flights, hollow dots are validation flights; red means a problem. Slide the depth, the number of questions in a row:</p>
  <div class="lab2">
   <svg id="tm" class="fig2" viewBox="0 0 380 320" role="img" aria-label="Map of wind against temperature split into rectangles by the tree"></svg>
   <div>
    <div class="ctl"><label for="td">Depth (questions in a row)</label><input id="td" type="range" min="1" max="10" step="1" value="1"><output id="tdo">1</output></div>
    <div class="res" id="tdres" aria-live="polite"></div>
    <p class="small" id="tdnote"></p>
   </div>
  </div>
  <p>Depth 1 is one cut at 21.5 km/h of wind: 79% right on validation. Depth 3 adds the temperature limits and reaches 92.5%. Deeper trees keep carving tiny boxes around single odd flights: training accuracy climbs to 99%, validation falls back to 85%. Lesson 9’s U-curve again. Limiting the depth, or the smallest number of flights a leaf may hold, is how a tree is kept from <a href="../09-evaluation/#ucurve">overfitting</a>.</p>
  {quizbox("q2")}'''))

S.append(dict(id="forest", toc="Forests", h2="Many trees vote: random forests", body=f'''
  <p>One deep tree is jumpy: change a few training flights and its boxes move a lot. But its mistakes are fairly random. Average many such trees and the random mistakes cancel, the way averaging many noisy sensor readings gives a steady one.</p>
  <p>A <a href="{G}random-forest">random forest</a> grows, say, 200 deep trees, each on a different random sample of the training flights (drawn with replacement, so some repeat) and each choosing among a random part of the features at every split. Then the trees vote. This trick of combining many models is an <a href="{G}ensemble">ensemble</a>.</p>
  <p>On our flights a single full-depth tree gets 85% on validation; a forest of 200 full-depth trees gets 87.5% with no depth tuning at all. The carefully tuned depth-3 tree scored 92.5%, but with only 80 validation flights a difference of two or three flights is within luck. The forest’s real strength is that it rarely needs tuning to do well.</p>'''))

STEP2 = stepper_html("bsteps", "Worked example: boosting on the deliveries",
    "Lesson 7’s five deliveries again, with tiny one-question trees (stumps) and a learning rate of 0.5. Press Play, or use Back and Next.", "Step-through of three rounds of boosting on the delivery charges", "0 0 440 220")
S.append(dict(id="boost", toc="Boosting", h2="Trees that fix each other’s mistakes: boosting", body=f'''
  <p>A forest grows its trees side by side. <a href="{G}gradient-boosting">Gradient boosting</a> grows them one after another: each small tree is trained on what the model so far still gets wrong, its residuals from <a href="../07-linear-regression/#residual">Lesson 7</a>, and its answer is added in, scaled by a learning rate.</p>
  {STEP2}
  <p>Each round fixes part of what is left. After many rounds the sum of small trees can follow almost any shape. For classification it works the same way on the gradient of the cross-entropy, which is where the name comes from. Boosted trees (in libraries such as XGBoost and LightGBM, both open source) win a large share of contests on table-shaped data. On the flights, 100 rounds of depth-2 trees score 88.75% on validation.</p>
  {quizbox("q3")}'''))

S.append(dict(id="features", toc="Features matter", h2="What trees are good at, and what they need", body=f'''
  <div class="ex">
   <div><h3>No scaling needed</h3><p>A tree only asks “is wind ≤ 21.5?”, so it does not care whether wind is in km/h or m/s. Lesson 7’s feature scaling is not needed.</p></div>
   <div><h3>Mixed data</h3><p>Numbers, yes/no flags and categories (aircraft type, weekday) can sit side by side.</p></div>
   <div><h3>Feature importance</h3><p>Adding up the information gain each feature produced across the forest shows what the model relies on. Here wind and temperature share it almost equally, 0.48 and 0.52.</p></div>
   <div><h3>Good features beat clever models</h3><p>A tree cannot invent “wind gusts” if only average wind was logged. Choosing and preparing what to measure, feature engineering, often matters more than the model.</p></div>
   <div><h3>Weakness: no smooth trends</h3><p>A tree’s answer is flat inside each box, so it cannot extend a trend past the data the way a line can. Ask it about 60 km/h of wind and it answers like it does at 40.</p></div>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where trees work every day", body=f'''
  <div class="ex">
   <div><h3>On a microcontroller</h3><p>A depth-3 tree is at most three comparisons. It compiles to a few lines of if-else and runs in microseconds on the smallest chip, with no maths library. That makes trees a favourite for on-device decisions.</p></div>
   <div><h3>Table data in industry</h3><p>Fraud checks, credit scores, demand forecasts and failure prediction from logged sensor tables are very often boosted trees.</p></div>
   <div><h3>Medicine and rules people can read</h3><p>A shallow tree can be printed and checked by an expert: “if pressure above X and age above Y, then refer”.</p></div>
   <div><h3>A strong baseline</h3><p>Before trying a neural network on table-shaped data, fit a forest or boosted trees. If the network cannot beat them, keep the trees.</p></div>
   <div><h3>Choosing the next question</h3><p>An agent or a support bot that narrows a problem down question by question is following the same idea: ask what removes the most uncertainty.</p></div>
  </div>'''))

S.append(dict(id="gini", toc="Gini impurity", num=False, fold=True, h2="Gini impurity, entropy’s cousin", body='''
  <p>Gini impurity is 1 − Σ pₖ²: the chance that two flights picked at random from the node belong to different classes. For the 120 training flights (41 fine, 79 problems) it is 1 − (0.342² + 0.658²) = 0.45. A pure node has 0; a 50–50 node has 0.5.</p>
  <p>It needs no logarithm, so it is a little faster, and it ranks splits almost exactly like entropy does. scikit-learn uses Gini by default; this lesson uses entropy so you can see Lesson 6 at work.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · questions, and how to choose them", ["questions", "split"]),
         ("Grow it", "Section 3 · the depth lab and overfitting", ["grow"]),
         ("Many trees", "Sections 4–6 · forests, boosting, features", ["forest", "boost", "features"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A node holds 10 flights: 5 fine and 5 with problems. Its entropy is…", ["0 bits", "0.5 bits", "1 bit", "10 bits"], 2, "A 50–50 mix is the most uncertain two classes can be: 1 bit.",
   ["0 bits is a pure node.", "Entropy of a 50–50 split is 1, not 0.5.", None, "Entropy does not grow with the number of flights."]],
  ["Entropy before a split is 0.93; the weighted entropy of the two sides is 0.72. The information gain is…", ["1.65", "0.21", "0.72", "0.77"], 1, "Gain = 0.93 − 0.72 ≈ 0.21 bits.",
   ["That adds them.", None, "That is the entropy after the split.", "That divides them."]],
 ],
 "q2": [
  ["A depth-10 tree gets 99% on training flights and 85% on validation. A depth-3 tree gets 91% and 92.5%. Which do you keep?", ["Depth 10, it scores higher in training", "Depth 3", "Neither", "Average them"], 1, "Validation accuracy decides; the deep tree is overfitting.",
   ["Training accuracy rewards memorising.", None, "Depth 3 does well on unseen flights.", "Averaging two trees is not how you choose depth."]],
  ["Why are a tree’s regions rectangles on the wind-temperature map?", ["Each question tests one feature", "The sigmoid bends them into boxes", "The data itself is square", "Scaling forces straight edges"], 0, "Each question compares one feature with a cut-off: “wind ≤ 21.5” is a vertical line, “temperature > 2” a horizontal one.",
   [None, "Trees use no sigmoid.", "The data’s shape does not set the boxes.", "Trees need no scaling."]],
 ],
 "q3": [
  ["How does a random forest differ from boosting?", ["Forest trees vote; boosted trees fix errors in turn", "They are the same method with two names", "A forest has one big tree, boosting many", "Boosting uses no trees, only weights"], 0, "Forest trees are grown side by side and vote; boosted trees are grown one after another, each fixing what the last ones still get wrong.",
   [None, "They combine trees in opposite ways.", "A forest has many trees.", "Boosting usually adds small trees."]],
  ["In boosting, each new tree is trained on…", ["the original labels, again", "what is still wrong", "random noise added to the labels", "the test set, to check itself"], 1, "Each round fits the residuals the model so far still gets wrong, then adds a scaled-down answer.",
   ["That is what a single tree does.", None, "Noise would teach nothing.", "The test set is never used for training."]],
 ],
 "final": [
  ["A decision tree predicts by…", ["a weighted sum and a sigmoid", "yes-or-no questions down to a leaf", "finding the nearest stored example", "fitting a straight line through the data"], 1, "Each branch point asks one question about one feature; the leaf gives the answer.",
   ["That is logistic regression.", None, "That is nearest neighbours, Lesson 11.", "That is linear regression."]],
  ["At each branch, a tree picks the question that…", ["has the largest cut-off value", "lowers the impurity the most", "uses the first feature in the table", "makes the two sides equal in size"], 1, "It picks the biggest information gain: the largest drop in entropy (or Gini impurity), so the sides are purest.",
   ["The size of the number does not matter.", None, "Every feature and cut-off is tried.", "Equal sizes are not the goal; purity is."]],
  ["Making a tree deeper usually…", ["fits training data better, then overfits", "raises training error at every level", "always lowers validation error too", "changes nothing once it is grown"], 0, "Deeper trees lower training error and, past some depth, raise validation error: Lesson 9’s U-curve.",
   [None, "More questions can only fit the training data better.", "Too deep starts to overfit.", "Each extra level carves more boxes."]],
  ["Why do trees not need feature scaling?", ["Each question uses one feature’s own units", "They only ever use a single feature", "Scaling is done for them automatically", "They are trained with gradient descent"], 0, "“wind ≤ 21.5 km/h” and “wind ≤ 5.97 m/s” split the flights the same way, so units do not matter.",
   [None, "They use many features, one per question.", "No scaling happens at all.", "Trees are grown by search, not gradient descent."]],
  ["A random forest trains each tree on…", ["the full data, every tree identical", "a random sample, with random features", "only the errors of the tree before it", "the validation set, to stay honest"], 1, "Each tree gets a random sample of the data and chooses among a random part of the features at each split, so the trees differ and their mistakes cancel when they vote.",
   ["Identical trees would make identical mistakes.", None, "That describes boosting.", "The validation set stays held out."]],
  ["Boosting with learning rate 0.5: the residual of a group is −61. The prediction for that group changes by…", ["−61", "−30.5", "+30.5", "−122"], 1, "0.5 × (−61) = −30.5: each round fixes only part of the error.",
   ["That uses learning rate 1.", None, "Check the sign: the model predicted too high, so it moves down.", "That doubles it."]],
  ["A forest reports feature importances 0.48 for wind and 0.52 for temperature. This means…", ["the trees used both about equally", "temperature causes the problems", "wind is useless and can be dropped", "the model is overfitting on wind"], 0, "Importance sums how much each feature lowered impurity; it shows use, not cause.",
   [None, "Importance shows use, not cause.", "0.48 is far from useless.", "Importance says nothing about overfitting."]],
  ["Why are trees popular on small devices?", ["They need a GPU to run quickly", "A few if-else tests: fast, tiny", "They are always the most accurate", "They need no training data at all"], 1, "A shallow tree is a few if-else comparisons: a depth-3 tree is at most three per decision.",
   ["They need no GPU at all.", None, "Not always; neural networks win on images and text.", "They learn from data like any model."]],
 ],
}

D_JS = json.dumps(DATA, separators=(",", ":"))
JS_MAP = r'''
const D=__DATA__,$=id=>document.getElementById(id),f=AM.fmt;
const X=w=>40+w*8.2,Y=t=>290-(t+5)*6;
function draw(){
 const d=+$('td').value;$('tdo').textContent=d;const L=D.depth[d];
 let h='';
 L.leaves.forEach(b=>{const x0=X(b[0]),x1=X(b[1]),y0=Y(b[3]),y1=Y(b[2]);h+=`<rect x="${x0}" y="${y0}" width="${x1-x0}" height="${y1-y0}" style="fill:${b[4]?'var(--acc)':'var(--hot)'};opacity:.14;stroke:var(--line2)"/>`});
 [0,10,20,30,40].forEach(v=>h+=`<text x="${X(v)}" y="308" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`);
 [-5,10,25,40].forEach(v=>h+=`<text x="34" y="${Y(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 h+=`<text x="368" y="318" text-anchor="end" class="mut" style="font-size:12px">wind km/h</text><text x="44" y="12" class="mut" style="font-size:12px">temperature °C</text>`;
 D.wind.forEach((w,i)=>{const tr=i<D.ntr,col=D.y[i]?'var(--acc)':'var(--hot)';h+=tr?`<circle cx="${X(w)}" cy="${Y(D.temp[i])}" r="3.6" style="fill:${col}"/>`:`<circle cx="${X(w)}" cy="${Y(D.temp[i])}" r="3.6" style="fill:var(--bg);stroke:${col};stroke-width:1.6"/>`});
 $('tm').innerHTML=h;
 $('tdres').innerHTML=`<div><span>Leaves (boxes)</span><b class="big">${L.leaves.length}</b></div><div><span>Training accuracy</span><b class="num">${f(L.tr*100,1)}%</b></div><div><span>Validation accuracy</span><b class="num">${f(L.va*100,1)}%</b></div>`;
 $('tdnote').textContent=d===1?'Too few questions: wind only, no temperature limits yet.':d===2?'Better: wind and the cold limit. The hot limit is still missing.':d<=3?'About right: wind and both temperature limits.':'Extra boxes chase single odd flights; validation accuracy drops.';
}
$('td').addEventListener('input',draw);draw();
'''.replace("__DATA__", D_JS)

JS_STEP = r'''
const S=[
 ['The parent','41 flights went fine, 79 had a problem.','H = −(0.342 log₂ 0.342 + 0.658 log₂ 0.658) = <mark>0.926</mark> bits'],
 ['The question','Split at wind ≤ 21.5 km/h.','left: 63 flights · right: 57 flights'],
 ['Left side','Calm wind: 36 fine, 27 problems. Still mixed.','H(left) = <mark>0.985</mark> bits'],
 ['Right side','Strong wind: 5 fine, 52 problems. Nearly pure.','H(right) = <mark>0.429</mark> bits'],
 ['Weighted','Each side counts by its share of flights.','(63 × 0.985 + 57 × 0.429) ÷ 120 = <mark>0.721</mark>'],
 ['Gain','How much uncertainty the question removed.','0.926 − 0.721 = <mark>0.205</mark> bits, the best of every cut-off on either feature'],
];
const bar=(x,y,w,fine,bad,lab,on)=>{const tot=fine+bad,wf=w*fine/tot;return `<g opacity="${on?1:0.35}"><rect x="${x}" y="${y}" width="${wf}" height="26" style="fill:var(--acc)"/><rect x="${x+wf}" y="${y}" width="${w-wf}" height="26" style="fill:var(--hot)"/><text x="${x+w/2}" y="${y+44}" text-anchor="middle" class="mut" style="font-size:12px">${lab}</text></g>`};
function draw(st){
 let h=bar(120,14,200,41,79,'all 120: 41 fine · 79 problem',true);
 if(st>=1)h+=`<line x1="220" y1="62" x2="110" y2="104" class="gr" stroke-width="2"/><line x1="220" y1="62" x2="330" y2="104" class="gr" stroke-width="2"/><text x="220" y="84" text-anchor="middle" style="font:700 13px var(--f-mono);fill:var(--ink)">wind ≤ 21.5?</text>`;
 if(st>=1)h+=bar(10,110,200,36,27,'yes: 63 · 36 fine',st===2||st>=4)+bar(230,110,200,5,52,'no: 57 · 5 fine',st===3||st>=4);
 if(st>=5)h+=`<text x="220" y="206" text-anchor="middle" class="hot" style="font:700 15px var(--f-mono)">gain 0.205 bits</text>`;
 return h;
}
AM.stepper('ensteps',{steps:S,draw});
'''

JS_BOOST = r'''
const x=[1,2,3,4,5],y=[110,140,200,220,260];
const P=[[186,186,186,186,186],[155.5,155.5,206.33,206.33,206.33],[144.28,144.28,195.11,223.17,223.17],[139.67,139.67,190.51,218.56,241.58]];
const S=[
 ['Start','Predict the average charge for every trip.','prediction 186 · residuals −76, −46, 14, 34, 74 · MSE <mark>2,944</mark>'],
 ['Round 1','A stump on the residuals: is km ≤ 2.5? Left residuals average −61, right +40.67. Add half of each.','left 186 − 30.5 = 155.5 · right 186 + 20.33 = 206.33 · MSE <mark>1,083.5</mark>'],
 ['Round 2','A new stump on what is left: km ≤ 3.5.','predictions 144.28, 144.28, 195.11, 223.17, 223.17 · MSE <mark>516.8</mark>'],
 ['Round 3','Another stump: km ≤ 4.5.','predictions 139.67, 139.67, 190.51, 218.56, 241.58 · MSE <mark>262.4</mark>'],
];
const X=v=>50+v*62,Yv=v=>200-(v-80)*0.85;
function draw(st){
 let h='';[100,150,200,250].forEach(v=>h+=`<line x1="45" y1="${Yv(v)}" x2="420" y2="${Yv(v)}" class="gr"/><text x="40" y="${Yv(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 x.forEach(v=>h+=`<text x="${X(v)}" y="216" text-anchor="middle" class="mut" style="font-size:12px">${v} km</text>`);
 const p=P[st];
 x.forEach((v,i)=>{h+=`<line x1="${X(v)}" y1="${Yv(y[i])}" x2="${X(v)}" y2="${Yv(p[i])}" class="hot" stroke-width="2"/>`;h+=`<line x1="${X(v)-22}" y1="${Yv(p[i])}" x2="${X(v)+22}" y2="${Yv(p[i])}" class="acc" stroke-width="4"/>`;h+=`<circle cx="${X(v)}" cy="${Yv(y[i])}" r="5" class="fink"/>`});
 h+=`<text x="50" y="18" class="mut" style="font-size:12px">dots: real charges · bars: model after ${st} round${st===1?'':'s'} · red: residuals</text>`;
 return h;
}
AM.stepper('bsteps',{steps:S,draw});
'''

LESSON = dict(
    num=10, slug="10-trees", stage=2, stage_name="Classical machine learning and probabilistic models", concept="trees",
    title="Decision trees, random forests and boosting", short="Trees and ensembles",
    lede="Should the drone fly today? You will score yes-or-no questions with entropy, grow a tree on 200 flights and watch it overfit, let a forest of trees vote, and see boosting fix its own mistakes one small tree at a time.",
    minutes=50, needs="needs Lesson 9",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_MAP, JS_STEP, JS_BOOST],
    notebook="lesson-10-trees.ipynb",
    nb_intro="Now type it yourself. The notebook computes the information gain of the first question by hand, grows trees of every depth with scikit-learn and prints one as if-else rules, compares a forest and boosting, shows feature importances, and runs three rounds of boosting by hand.",
    keyterms=[("decision-tree", "decision tree"), ("information-gain", "information gain"), ("ensemble", "ensemble"), ("random-forest", "random forest"), ("gradient-boosting", "gradient boosting")],
    prev=("Lesson 9 · Evaluation", "The validation habits this lesson leans on.", "../09-evaluation/"),
    next=("Lesson 11 · Clustering, PCA and nearest neighbours", "Learning from data without labels.", "../11-clustering-pca-knn/"),
    next_text="Next, Lesson 11: data with no labels at all. Grouping it into clusters, squeezing it with PCA, and predicting from the nearest neighbours.",
    read='<a href="../../sources/#src-dmls">Huyen, Designing Machine Learning Systems</a>, chapter 5, Feature Engineering, and chapter 6, Model Development and Offline Evaluation (baselines, ensembles). Read them after the lesson.',
    nb_setup='''import sys
if sys.platform == "emscripten":          # JupyterLite: Python compiled to WebAssembly
    import piplite
    await piplite.install(["ipywidgets", "scikit-learn"])

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
import sklearn
print("NumPy", np.__version__, "| scikit-learn", sklearn.__version__, "| ipywidgets", widgets.__version__)''',
)

CHEAT = dict(
    lede="Decision trees, entropy and information gain, depth and overfitting, random forests, boosting and feature importance on one page. Prints on one sheet.",
    key_aria="gain equals entropy of the parent minus the weighted entropy of the children",
    key=[(None, "gain", "Information gain", "what a question removes"), ("=", "H(parent)", "Before", "mixed node"), ("−", "Σ nᵢ/n H(childᵢ)", "After", "weighted sides")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#decision-tree">decision tree</a> asks yes-or-no questions about features, choosing at each step the question with the biggest <a href="../../../glossary/#information-gain">information gain</a>. Deep trees overfit; a <a href="../../../glossary/#random-forest">random forest</a> averages many, and <a href="../../../glossary/#gradient-boosting">gradient boosting</a> adds small trees that fix the remaining errors.</p>'),
     dict(h="Formulas", body='<table><tr><td>Entropy</td><td class="eq">H = −Σ pₖ log₂ pₖ</td></tr><tr><td>Gini</td><td class="eq">1 − Σ pₖ²</td></tr><tr><td>Gain</td><td class="eq">H(parent) − Σ (nᵢ/n) H(childᵢ)</td></tr><tr><td>Boosting</td><td class="eq">F ← F + η × tree(residuals)</td></tr></table>'),
     dict(h="Flight example", body='<table><tr><td>Root</td><td class="eq">41 fine / 79 problem, H 0.926</td></tr><tr><td>wind ≤ 21.5</td><td class="eq">gain 0.205 bits</td></tr><tr><td>Depth 1 · 3 · 10</td><td class="eq">val 79% · 92.5% · 85%</td></tr><tr><td>Forest (200)</td><td class="eq">val 87.5%, no tuning</td></tr><tr><td>Boosting (100)</td><td class="eq">val 88.75%</td></tr><tr><td>Deliveries</td><td class="eq">MSE 2,944 → 1,083.5 → 516.8 → 262.4</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>A tree is a pre-flight checklist learned from data.</li><li>Each question is a straight cut on the feature map.</li><li>A forest is many opinions averaged; boosting is a team where each fixes the last one’s mistakes.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Limit depth or leaf size, judged on validation data.</li><li>Trees cannot extend a trend past the data.</li><li>Importance shows use, not cause.</li><li>No scaling needed, but good features matter most.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>from sklearn.tree import DecisionTreeClassifier, export_text\nfrom sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\ntree = DecisionTreeClassifier(max_depth=3, criterion="entropy").fit(X_tr, y_tr)\nprint(export_text(tree, feature_names=["wind", "temp"]))\nRandomForestClassifier(200).fit(X_tr, y_tr).score(X_va, y_va)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the flight data, information gain by hand, "
          "trees of every depth, a forest, boosting, feature importance and boosting by hand. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The flights\n\n200 past flights: wind (km/h), temperature (°C), and 1 if the flight went fine. The first 120 are for training, the last 80 for validation."),
 ("code", f"wind = np.array({DATA['wind']})\ntemp = np.array({DATA['temp']})\ny = np.array({DATA['y']})\nX = np.c_[wind, temp]\ntr, va = np.arange(120), np.arange(120, 200)\nprint(\"training: fine\", y[tr].sum(), \"problems\", (1 - y[tr]).sum())\nplt.figure(figsize=(5, 3.4)); plt.scatter(wind[tr], temp[tr], c=y[tr], cmap=\"coolwarm_r\", s=18)\nplt.xlabel(\"wind km/h\"); plt.ylabel(\"temperature °C\"); plt.title(\"blue = went fine\"); plt.show()"),
 ("md", "## 2. Information gain of the first question, by hand"),
 ("code", "def H(labels):\n    p = np.bincount(labels, minlength=2) / len(labels)\n    p = p[p > 0]\n    return -(p * np.log2(p)).sum()\n\nyt, wt = y[tr], wind[tr]\nleft, right = yt[wt <= 21.5], yt[wt > 21.5]\nprint(f\"parent: {len(yt)} flights, H = {H(yt):.3f}\")\nprint(f\"left (wind <= 21.5): {len(left)}, {left.sum()} fine, H = {H(left):.3f}\")\nprint(f\"right: {len(right)}, {right.sum()} fine, H = {H(right):.3f}\")\nafter = (len(left) * H(left) + len(right) * H(right)) / len(yt)\nprint(f\"weighted after: {after:.3f} | gain: {H(yt) - after:.3f} bits\")\n\n# try every cut-off on both features\nbest = max(((H(yt) - (np.sum(c) * H(yt[c]) + np.sum(~c) * H(yt[~c])) / len(yt), name, t)\n            for name, col in [(\"wind\", wind[tr]), (\"temp\", temp[tr])]\n            for t in np.unique(col)[:-1] + 0.5 for c in [col <= t]))\nprint(\"best first question:\", best[1], \"<=\", best[2], \"gain\", round(best[0], 3))"),
 ("md", "## 3. Trees of every depth"),
 ("code", "from sklearn.tree import DecisionTreeClassifier, export_text\nfor d in range(1, 11):\n    m = DecisionTreeClassifier(max_depth=d, criterion=\"entropy\", random_state=0).fit(X[tr], y[tr])\n    print(f\"depth {d:>2}: {m.get_n_leaves():>2} leaves | training {m.score(X[tr], y[tr]):.3f} | validation {m.score(X[va], y[va]):.3f}\")\nfull = DecisionTreeClassifier(criterion=\"entropy\", random_state=0).fit(X[tr], y[tr])\nprint(f\"no limit: depth {full.get_depth()}, {full.get_n_leaves()} leaves, validation {full.score(X[va], y[va]):.3f}\")\n\nt3 = DecisionTreeClassifier(max_depth=3, criterion=\"entropy\", random_state=0).fit(X[tr], y[tr])\nprint(export_text(t3, feature_names=[\"wind\", \"temp\"]))"),
 ("md", "## 4. A forest and boosting"),
 ("code", "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\nrf = RandomForestClassifier(200, criterion=\"entropy\", random_state=0).fit(X[tr], y[tr])\ngb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[tr], y[tr])\nprint(\"forest of 200 full trees, validation:\", rf.score(X[va], y[va]))\nprint(\"boosting, 100 depth-2 trees, validation:\", gb.score(X[va], y[va]))\nprint(\"feature importances (wind, temp):\", rf.feature_importances_.round(2))\n# with only 80 validation flights, one flight is 1.25 percentage points: small gaps are luck"),
 ("md", "## 5. Boosting by hand on Lesson 7's deliveries"),
 ("code", "x = np.array([1, 2, 3, 4, 5.0]); yd = np.array([110, 140, 200, 220, 260.0])\npred = np.full(5, yd.mean())\nprint(\"start: MSE\", np.mean((yd - pred) ** 2))\nfor r in range(1, 4):\n    res = yd - pred\n    # best stump: try every cut between deliveries\n    cuts = [1.5, 2.5, 3.5, 4.5]\n    def sse(c):\n        L = x <= c\n        return ((res[L] - res[L].mean()) ** 2).sum() + ((res[~L] - res[~L].mean()) ** 2).sum()\n    c = min(cuts, key=sse)\n    L = x <= c\n    step = np.where(L, res[L].mean(), res[~L].mean())\n    pred = pred + 0.5 * step\n    print(f\"round {r}: split km <= {c} | predictions {pred.round(2)} | MSE {np.mean((yd - pred) ** 2):.1f}\")"),
 ("md", "## Try changing this\n\n- In section 3, use `criterion=\"gini\"`. Does the first question change?\n- Set `min_samples_leaf=10` on the full tree. What happens to validation accuracy?\n- In section 5, use a learning rate of 1.0. Is it better after three rounds? After ten?"),
]

F = "../lessons/10-trees/"
TERMS = [
 dict(id="decision-tree", name="Decision tree", also="classification tree, regression tree, CART", defn="A model that predicts by asking a chain of yes-or-no questions about the features, each comparing one feature with a cut-off, until it reaches a leaf with an answer.",
      phys="A pre-flight checklist learned from 120 past flights: wind ≤ 21.5 km/h, then temperature limits.", first=(F + "#questions", "Lesson 10 · 1 Twenty questions"), rel=["information-gain", "random-forest"]),
 dict(id="information-gain", name="Information gain", also="entropy reduction, mutual information", defn="How much a question lowers the entropy of the labels: H(parent) minus the size-weighted entropy of the two sides.",
      phys="Asking “wind ≤ 21.5?” cuts the uncertainty about a flight by 0.205 bits.", first=(F + "#split", "Lesson 10 · 2 Choosing a question"), rel=["entropy", "decision-tree"]),
 dict(id="ensemble", name="Ensemble", also="model averaging, committee", defn="A model made by combining the predictions of many models, by voting, averaging or adding.",
      phys="Asking 200 pilots and going with the majority.", first=(F + "#forest", "Lesson 10 · 4 Forests"), rel=["random-forest", "gradient-boosting"]),
 dict(id="random-forest", name="Random forest", also="bagged trees", defn="An ensemble of deep decision trees, each trained on a random resample of the data and using random subsets of features at each split, whose votes are combined.",
      phys="200 different checklists, each written from a different random handful of past flights, voting on today’s.", first=(F + "#forest", "Lesson 10 · 4 Forests"), rel=["decision-tree", "ensemble"]),
 dict(id="gradient-boosting", name="Gradient boosting", also="boosted trees, GBM, XGBoost, LightGBM", defn="An ensemble built one small tree at a time, each trained on what the model so far still gets wrong and added in, scaled by a learning rate.",
      phys="Five delivery charges: start at the average, then three one-question trees cut the error from 2,944 to 262.", first=(F + "#boost", "Lesson 10 · 5 Boosting"), rel=["ensemble", "residual", "learning-rate"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l10_yt.py"))
