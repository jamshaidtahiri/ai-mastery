"""Lesson 9 · Train, validate, test and the metrics that matter. Every number recomputed in the notebook.
Data: 20 temperature readings through a day (tools/lessons/l09_data.json, made by l09_make_data.py with seed 7),
13 for training and 7 for validation; the Lesson 5 factory (1,000 boards); the Lesson 8 motors."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

DATA = json.load(open(os.path.join(os.path.dirname(__file__), "l09_data.json")))
G = "../../glossary/#"
S = []
S.append(dict(id="exam", toc="The exam problem", h2="Past papers are not the exam", body=f'''
  <p>A student who memorises the answers to last year’s papers can score 100% on them and still fail the real exam, because the questions are new. A model is the same. In Lesson 7 the wiggly curve had zero error on its five receipts and predicted a 510-rupee trip. Its training error told us nothing about how good it was.</p>
  <p>What we really care about is <a href="{G}generalisation">generalisation</a>: how well the model does on examples it has never seen. The only honest way to measure that is to hide some examples while training, and test on them afterwards.</p>'''))

S.append(dict(id="split", toc="Three piles", h2="Three piles: train, validate, test", body=f'''
  <div class="ex">
   <div><h3><a href="{G}training-set">Training set</a></h3><p>The model learns its weights from these. Often about 60–80% of the data.</p></div>
   <div><h3><a href="{G}validation-set">Validation set</a></h3><p>You use these to choose between models and settings: which degree, which learning rate, when to stop. Often 10–20%.</p></div>
   <div><h3><a href="{G}test-set">Test set</a></h3><p>Locked away until the very end, then used once to report how good the final model is. Often 10–20%.</p></div>
  </div>
  <p>Why two held-out piles and not one? Every time you look at a score and change something, you tune a little to that pile. After trying fifty settings against the validation set, its score is a bit flattering. The test set, touched once, stays honest.</p>
  <div class="note"><p><b>Physical picture:</b> the training set is homework, the validation set is mock exams you use to decide how to study, and the test set is the real exam in a sealed envelope.</p></div>'''))

S.append(dict(id="ucurve", toc="Too simple, too wiggly", h2="Too simple, just right, too wiggly", body=f'''
  <p>A weather station logged the temperature 20 times through one day. We keep 13 readings for training and hide 7 for validation, then fit curves of rising flexibility (polynomials of degree 0 to 9, as in Lesson 7). Move the slider:</p>
  <div class="lab2">
   <svg id="u1" class="fig2" viewBox="0 0 380 300" role="img" aria-label="Temperature readings through a day with a fitted curve; training points filled, validation points hollow"></svg>
   <div>
    <div class="ctl"><label for="ud">Flexibility (polynomial degree)</label><input id="ud" type="range" min="0" max="9" step="1" value="1"><output id="udo">1</output></div>
    <svg id="u2" class="fig2" viewBox="0 0 300 170" role="img" aria-label="Training and validation error for each degree"></svg>
    <div class="res" id="ures" aria-live="polite"></div>
   </div>
  </div>
  <p>The training error only ever falls: 15.9 at degree 0, down to 0.2 at degree 9. The validation error falls, bottoms out at degree 4 or 5 (about 0.35 °C²), then shoots up to 13.3 at degree 9. That U shape is the whole story of this lesson:</p>
  <div class="ex">
   <div><h3>Left of the U: <a href="{G}underfitting">underfitting</a></h3><p>A flat line or a straight line cannot follow a day that warms up and cools down. Both errors are high.</p></div>
   <div><h3>Bottom of the U: just right</h3><p>Degree 4 or 5 follows the daily rise and fall and ignores the jitter. Both errors are low.</p></div>
   <div><h3>Right of the U: <a href="{G}overfitting">overfitting</a></h3><p>Degree 8 or 9 bends through the training points and swings wildly between them. Training error near zero, validation error large.</p></div>
  </div>
  {quizbox("q1")}'''))

S.append(dict(id="fight", toc="Fighting overfitting", h2="Three ways to fight overfitting", body=f'''
  <div class="ex">
   <div><h3>More data</h3><p>Twenty readings cannot pin down nine bends. Two hundred could. More examples is the surest cure.</p></div>
   <div><h3>A penalty on big weights</h3><p>Add a cost for large weights to the loss: loss + λ × (sum of squared weights). Wild wiggles need huge weights, so the penalty calms them. This is <a href="{G}regularisation">regularisation</a>; it is why scikit-learn’s logistic regression in Lesson 8 gave smaller weights by default. On the temperature data, a small penalty (λ = 0.001) brings degree 9’s validation error down from 13.2 to 0.41.</p></div>
   <div><h3>Stop early</h3><p>During gradient descent, watch the validation error after each epoch and keep the weights from the epoch where it was lowest. That is early stopping, the answer to Lesson 4’s “when should training stop?”.</p></div>
  </div>
  <h3>When data is scarce: cross-validation</h3>
  <p>Seven validation readings give a noisy score. <a href="{G}cross-validation">Cross-validation</a> uses every reading for validation once: split the 20 into 5 folds of 4, train on 4 folds and validate on the fifth, five times, and average.</p>
  <p>On this data it also picks degree 4 (average error 4.98; degree 3 gives 9.44 and degree 6 gives 428). One fold has to predict the very start of the day from later readings, and the flexible curves fly off there, which is exactly the kind of weakness a single split can hide.</p>'''))

S.append(dict(id="accuracy", toc="Accuracy can lie", h2="Accuracy can lie", body=f'''
  <p>Back to the factory of <a href="../05-probability/#bayes">Lesson 5</a>: 1,000 boards, 20 of them faulty. A lazy “model” that always says <i>fine</i> is right about 980 boards: <a href="{G}accuracy">accuracy</a> 98%. It never catches a single fault.</p>
  <p>When one class is rare, accuracy hides what matters. We need to count the four kinds of answer separately. Put them in a 2×2 table, the <a href="{G}confusion-matrix">confusion matrix</a>:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:520px"><thead><tr><th></th><th>really faulty</th><th>really fine</th></tr></thead><tbody>
   <tr><th>alarm</th><td><b>true positive</b> (TP)</td><td>false positive (FP), a false alarm</td></tr>
   <tr><th>no alarm</th><td>false negative (FN), a miss</td><td><b>true negative</b> (TN)</td></tr></tbody></table></div>
  <p>“Positive” just means “the model said yes”, here “faulty”. It is not good or bad news.</p>'''))

STEP = stepper_html("prsteps", "Worked example: the factory tester",
    "The tester from Lesson 5: catches 95% of faulty boards, false alarm on 5% of good ones. Press Play, or use Back and Next.", "Step-through of the confusion matrix, precision and recall for the factory tester", "0 0 440 220")
S.append(dict(id="pr", toc="Precision and recall", h2="Precision and recall", body=f'''
  <p>Two questions, two numbers:</p>
  <div class="ex">
   <div><h3><a href="{G}precision">Precision</a></h3><p>Of the boards the tester flagged, how many were really faulty? TP ÷ (TP + FP). Low precision means many false alarms.</p></div>
   <div><h3><a href="{G}recall">Recall</a></h3><p>Of the boards that were really faulty, how many did it flag? TP ÷ (TP + FN). Low recall means faults slip through.</p></div>
  </div>
  {STEP}
  <h3>Now the same thing as formulas</h3>
  <div class="eq">precision = TP ÷ (TP + FP) &nbsp;&nbsp; recall = TP ÷ (TP + FN) &nbsp;&nbsp; F1 = 2PR ÷ (P + R)</div>
  <p>The <a href="{G}f1-score">F1 score</a> combines both into one number. It is a kind of average that stays low if either one is low: the tester’s F1 is only 0.43, despite 95% accuracy.</p>
  {quizbox("q2")}'''))

S.append(dict(id="threshold", toc="The threshold lab", h2="Try it: move the threshold", body=f'''
  <p>The motor model from <a href="../08-logistic-regression/#boundary">Lesson 8</a> gives each of the ten motors a chance of failure. Choose the threshold above which you replace a motor, and watch the four counts trade places.</p>
  <div class="lab2">
   <svg id="th" class="fig2" viewBox="0 0 380 200" role="img" aria-label="Ten motors placed by their chance of failure, with the threshold line"></svg>
   <div>
    <div class="ctl"><label for="tt">Threshold</label><input id="tt" type="range" min="0.05" max="0.95" step="0.05" value="0.5"><output id="tto">0.50</output></div>
    <div class="res" id="tres" aria-live="polite"></div>
   </div>
  </div>
  <p>At 0.5: precision 0.8, recall 0.8. At 0.2: recall 1.0 (every failure caught), precision 0.71. At 0.9: precision 1.0 (no false alarms), recall only 0.4. You cannot push both up by moving the threshold; you choose the balance by what each mistake costs. A better model is what lifts both.</p>
  {quizbox("q3")}'''))

S.append(dict(id="leak", toc="Honest testing", h2="Keep the test honest: leakage", body=f'''
  <p><a href="{G}data-leakage">Data leakage</a> is any way information from the test set sneaks into training. The model then looks better than it is, and the shock comes when it meets real data. The common leaks:</p>
  <div class="ex">
   <div><h3>Duplicates</h3><p>The same board photographed twice, one copy in training and one in testing. The model only has to remember it.</p></div>
   <div><h3>Time travel</h3><p>For anything that changes over time, train on the past and test on the future. Shuffling January to June together lets the model peek at June while predicting March.</p></div>
   <div><h3>Preparing with all the data</h3><p>Working out the average for feature scaling (Lesson 7) from all rows, test rows included. Compute it from the training rows only.</p></div>
   <div><h3>Too many looks</h3><p>Checking the test score after every change turns it into a second validation set. Use it once.</p></div>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where these habits matter every day", body=f'''
  <div class="ex">
   <div><h3>Medical tests</h3><p>Doctors call recall “sensitivity”: a screening test should miss few sick people, and a follow-up test then raises precision.</p></div>
   <div><h3>Search and retrieval</h3><p>Recall@k (did the right passage appear in the top k?) is the first number you check in Stage 9 when building retrieval for agentRAG.</p></div>
   <div><h3>Spam and alarms</h3><p>A spam filter wants high precision (never bin a real message); an intruder alarm wants high recall. Same maths, different threshold.</p></div>
   <div><h3>Evaluating AI systems</h3><p>Stage 13 evaluates a whole agent with held-out question sets, never with the questions it was tuned on. The habits here are the base of that.</p></div>
   <div><h3>On an edge board</h3><p>When a model is shrunk to fit a small device (Stage 4 onwards), you check the same validation metrics before and after, to see what the shrinking cost.</p></div>
  </div>'''))

S.append(dict(id="roc", toc="ROC and AUC", num=False, fold=True, h2="One picture of every threshold: ROC and AUC", body='''
  <p>Instead of picking one threshold, try them all. For each, plot recall (the true positive rate) against the false positive rate, FP ÷ (FP + TN). The curve that results is the ROC curve. A model that guesses at random gives the diagonal; a perfect one hugs the top-left corner.</p>
  <p>The area under it, AUC, is one number from 0.5 (random) to 1 (perfect). It has a neat meaning: the chance that the model gives a randomly chosen failing motor a higher score than a randomly chosen healthy one. For the ten motors it is 0.88: of the 25 failing-healthy pairs, 22 are ranked the right way round. The notebook draws the curve.</p>'''))

ROUTE = [("The idea", "Sections 1–3 · past papers, three piles, the U-curve", ["exam", "split", "ucurve"]),
         ("Fight overfitting", "Section 4 · more data, penalties, early stopping, cross-validation", ["fight"]),
         ("Measure it", "Sections 5–7 · accuracy, precision, recall, the threshold", ["accuracy", "pr", "threshold"]),
         ("Use it and prove it", "Sections 8–9, the quiz, then the notebook", ["leak", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Training error 0.2, validation error 13.3. The model is…", ["underfitting", "overfitting", "just right", "untrained"], 1, "Tiny training error with a large validation error is the mark of overfitting.",
   ["Underfitting has high training error too.", None, "Just right has both errors low.", "A training error of 0.2 shows it was trained."]],
  ["Which pile should decide between degree 4 and degree 5?", ["the training set", "the validation set", "the test set", "whichever gives the best number"], 1, "Choosing between models is the validation set’s job; the test set is kept for the final report.",
   ["Training error always prefers the most flexible model.", None, "Using the test set to choose makes its score flattering.", "Picking whichever looks best is how leakage starts."]],
 ],
 "q2": [
  ["The tester flags 68 boards; 19 are really faulty. Its precision is…", ["0.95", "0.28", "0.68", "0.019"], 1, "Precision = TP ÷ (TP + FP) = 19 ÷ 68 ≈ 0.28.",
   ["That is the recall, 19 ÷ 20.", None, "That is the share of boards flagged per 100.", "That divides by all 1,000 boards."]],
  ["A model that always says “fine” on boards that are 2% faulty has recall…", ["0.98", "0", "1", "0.02"], 1, "It flags nothing, so it catches 0 of the 20 faults: recall 0.",
   ["That is its accuracy.", None, "Recall 1 would mean every fault caught.", "That is the share of faulty boards."]],
 ],
 "q3": [
  ["Raising the threshold from 0.5 to 0.9 usually…", ["raises precision, lowers recall", "raises precision and recall together", "lowers precision and recall together", "changes nothing in the counts"], 0, "Fewer, surer flags: fewer false alarms but more misses.",
   [None, "Moving the threshold trades one for the other; a better model lifts both.", "Precision usually goes up.", "The counts in the confusion matrix move."]],
  ["A smoke alarm in a server room should favour…", ["precision", "recall", "accuracy", "a threshold of exactly 0.5"], 1, "Missing a real fire costs far more than a false alarm, so catch every positive.",
   ["High precision would accept missed fires to avoid false alarms.", None, "Fires are rare, so accuracy hides misses.", "The threshold should follow the costs, not a default."]],
 ],
 "final": [
  ["Why is training error a poor guide to how good a model is?", ["It is always exactly zero", "The model has seen those examples", "It is computed with the wrong formula", "It is measured on the test set"], 1, "The model has already seen those examples and can memorise them; only unseen examples show generalisation.",
   ["It is often small, not always zero.", None, "The calculation is fine; the examples are the problem.", "Training error uses only training examples."]],
  ["The test set should be used…", ["after every change, to check it", "once, at the end", "to choose the learning rate", "as extra training data near the end"], 1, "Use it once, at the end, to report the final model: each look tunes you to it a little.",
   ["That turns it into a second validation set.", None, "Choosing settings is the validation set’s job.", "Then it would no longer be unseen."]],
  ["On the temperature data, degree 0 has training error 15.9 and validation error 11.9. It is…", ["overfitting", "underfitting", "just right", "leaking"], 1, "A flat line cannot follow the day: both errors are high.",
   ["Overfitting has low training error.", None, "Degree 4 or 5 is the bottom of the U.", "Leakage is about information from the test set, not model shape."]],
  ["Regularisation fights overfitting by…", ["adding a cost for large weights", "deleting the noisiest training data", "raising the learning rate a lot", "checking the test set more often"], 0, "Wild wiggles need big weights, so adding their cost to the loss smooths the model.",
   [None, "Less data makes overfitting worse.", "The learning rate sets step size, not flexibility.", "That would be leakage."]],
  ["5-fold cross-validation means…", ["training 5 different kinds of model", "validating on each of 5 parts once", "keeping 5 separate test sets", "training for 5 full passes, or epochs"], 1, "Split the data into 5 parts; every example is used for validation exactly once, and the five scores are averaged.",
   ["It is one kind of model trained five times on different splits.", None, "The test set is still separate.", "Epochs are passes through the training data."]],
  ["Precision answers…", ["Of the flagged, how many were real?", "Of all real positives, how many were flagged?", "How many of all answers were right?", "How confident is the model in each answer?"], 0, "TP ÷ (TP + FP).",
   [None, "That is recall.", "That is accuracy.", "That is the model’s chance, not a metric."]],
  ["Precision 0.28 and recall 0.95. The F1 score is about…", ["0.62", "0.43", "0.95", "0.28"], 1, "2 × 0.28 × 0.95 ÷ (0.28 + 0.95) ≈ 0.43: F1 stays near the weaker of the two.",
   ["That is the plain average; F1 is pulled down by the low one.", None, "That is the recall alone.", "That is the precision alone."]],
  ["Which is data leakage?", ["Scaling with an average over all rows", "Using more training data than test data", "Choosing k with a validation set", "Stopping early when validation error rises"], 0, "The average included the test rows, so they influenced training.",
   [None, "More training data is fine if it stays out of the test set.", "A validation set is the honest way to choose.", "Early stopping uses the validation set, not the test set."]],
 ],
}

D_JS = json.dumps(DATA, separators=(",", ":"))
JS_U = r'''
const D=__DATA__,$=id=>document.getElementById(id),f=AM.fmt;
const X=h=>34+h*14,Y=t=>270-t*10.5,trs=new Set(D.tr);
function draw(){
 const d=+$('ud').value;$('udo').textContent=d;
 let h=`<defs><clipPath id="u1c"><rect x="34" y="10" width="336" height="260"/></clipPath></defs>`;
 [0,5,10,15,20,25].forEach(t=>h+=`<line x1="34" y1="${Y(t)}" x2="370" y2="${Y(t)}" class="gr"/><text x="30" y="${Y(t)+4}" text-anchor="end" class="mut" style="font-size:12px">${t}</text>`);
 [0,6,12,18,24].forEach(v=>h+=`<text x="${X(v)}" y="288" text-anchor="middle" class="mut" style="font-size:12px">${v}:00</text>`);
 h+=`<text x="38" y="20" class="mut" style="font-size:12px">°C</text>`;
 const c=D.curves[d];let p='';c.forEach((t,i)=>p+=(i?'L':'M')+X(i*0.5).toFixed(1)+' '+Y(t).toFixed(1));
 h+=`<g clip-path="url(#u1c)"><path d="${p}" fill="none" class="acc" stroke-width="3"/></g>`;
 D.h.forEach((v,i)=>h+=trs.has(i)?`<circle cx="${X(v)}" cy="${Y(D.T[i])}" r="5" class="fink"/>`:`<circle cx="${X(v)}" cy="${Y(D.T[i])}" r="5" style="fill:var(--bg);stroke:var(--hot);stroke-width:2.5"/>`);
 $('u1').innerHTML=h;
 // error chart
 const E=D.mse,ex=k=>30+k*28,ey=v=>140-Math.min(Math.log10(v+0.1)+1,2.4)*50;
 let g='';[0.1,1,10].forEach(v=>g+=`<line x1="26" y1="${ey(v)}" x2="290" y2="${ey(v)}" class="gr"/><text x="22" y="${ey(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 for(let k=0;k<10;k++)g+=`<text x="${ex(k)}" y="158" text-anchor="middle" class="mut" style="font-size:12px">${k}</text>`;
 const line=(j,cls,dash)=>{let q='';for(let k=0;k<10;k++)q+=(k?'L':'M')+ex(k)+' '+ey(E[k][j]).toFixed(1);return `<path d="${q}" fill="none" class="${cls}" stroke-width="2.5" ${dash?'stroke-dasharray="5 4"':''}/>`};
 g+=line(0,'acc',false)+line(1,'hot',true)+`<line x1="${ex(d)}" y1="10" x2="${ex(d)}" y2="145" style="stroke:var(--ink)" stroke-width="1"/>`;
 g+=`<text x="290" y="14" text-anchor="end" style="font-size:12px" class="acc">training</text><text x="290" y="28" text-anchor="end" style="font-size:12px" class="hot">validation (dashed)</text><text x="30" y="14" class="mut" style="font-size:12px">error, log scale</text>`;
 $('u2').innerHTML=g;
 const [tr,va]=E[d];
 $('ures').innerHTML=`<div><span>Training error</span><b class="num">${f(tr,2)}</b></div><div><span>Validation error</span><b class="num">${f(va,2)}</b></div><div><span>Verdict</span><b class="num">${d<=2?'underfitting':d<=6?'about right':'overfitting'}</b></div>`;
}
$('ud').addEventListener('input',draw);draw();
'''.replace("__DATA__", D_JS)

JS_STEP = r'''
const S=[
 ['The boards','1,000 boards, 20 of them faulty, as in Lesson 5.','faulty 20 · fine 980'],
 ['True positives','The tester catches 95% of the faulty boards.','TP = 20 × 0.95 = <mark>19</mark> &nbsp; FN = <mark>1</mark>'],
 ['False positives','It also beeps at 5% of the fine boards.','FP = 980 × 0.05 = <mark>49</mark> &nbsp; TN = <mark>931</mark>'],
 ['Accuracy','Right answers over all boards: looks great.','(19 + 931) ÷ 1,000 = <mark>0.95</mark>'],
 ['Precision','Of the 68 alarms, how many were real?','19 ÷ (19 + 49) = <mark>0.28</mark>'],
 ['Recall','Of the 20 faults, how many were caught?','19 ÷ (19 + 1) = <mark>0.95</mark>'],
 ['F1','One number that stays low if either is low.','2 × 0.28 × 0.95 ÷ (0.28 + 0.95) = <mark>0.43</mark>'],
];
function draw(st){
 const cell=(x,y,lab,val,on,col)=>`<rect x="${x}" y="${y}" width="120" height="64" rx="10" style="fill:${on?col:'var(--bg2)'};opacity:${on?0.9:1};stroke:var(--line2)"/><text x="${x+60}" y="${y+26}" text-anchor="middle" class="mut" style="font-size:12px">${lab}</text><text x="${x+60}" y="${y+50}" text-anchor="middle" style="font:700 18px var(--f-mono);fill:var(--ink)">${val}</text>`;
 let h=`<text x="190" y="18" text-anchor="middle" class="mut" style="font-size:12px">really faulty</text><text x="320" y="18" text-anchor="middle" class="mut" style="font-size:12px">really fine</text><text x="60" y="66" text-anchor="middle" class="mut" style="font-size:12px">alarm</text><text x="60" y="140" text-anchor="middle" class="mut" style="font-size:12px">no alarm</text>`;
 const hiP=st===4,hiR=st===5,hiA=st===3;
 h+=cell(130,30,'TP',st>=1?'19':'?',hiP||hiR||hiA||st===1,'var(--acc-soft)')+cell(260,30,'FP',st>=2?'49':'?',hiP||st===2,'var(--hot-soft, rgba(200,40,60,.18))');
 h+=cell(130,104,'FN',st>=1?'1':'?',hiR||st===1,'var(--hot-soft, rgba(200,40,60,.18))')+cell(260,104,'TN',st>=2?'931':'?',hiA||st===2,'var(--acc-soft)');
 const r=[null,null,null,'accuracy 0.95','precision 0.28','recall 0.95','F1 0.43'][st];
 if(r)h+=`<text x="225" y="200" text-anchor="middle" style="font:700 16px var(--f-mono)" class="hot">${r}</text>`;
 return h;
}
AM.stepper('prsteps',{steps:S,draw});
'''

JS_TH = r'''
const $=id=>document.getElementById(id),svg=$('th'),f=AM.fmt;
const p=[0.045,0.086,0.156,0.266,0.416,0.584,0.734,0.844,0.914,0.955],y=[0,0,0,1,0,1,0,1,1,1],x=[1,1.5,2,2.5,3,3.5,4,4.5,5,5.5];
const X=v=>30+v*330;
function draw(){
 const t=+$('tt').value;$('tto').textContent=f(t,2);
 let h=`<line x1="30" y1="110" x2="360" y2="110" class="gr"/>`;
 [0,0.25,0.5,0.75,1].forEach(v=>h+=`<text x="${X(v)}" y="130" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`);
 h+=`<text x="360" y="146" text-anchor="end" class="mut" style="font-size:12px">model’s chance of failure</text><rect x="${X(t)}" y="20" width="${X(1)-X(t)}" height="96" style="fill:var(--hot);opacity:.08"/><line x1="${X(t)}" y1="20" x2="${X(t)}" y2="116" class="hot" stroke-width="2.5"/><text x="${X(t)+5}" y="34" class="hot" style="font-size:12px">replace</text>`;
 p.forEach((v,i)=>{const yy=y[i]?62:92;h+=`<circle cx="${X(v)}" cy="${yy}" r="8" style="fill:${y[i]?'var(--hot)':'var(--bg)'};stroke:var(--ink);stroke-width:1.5"/><text x="${X(v)}" y="${yy-12}" text-anchor="middle" class="mut" style="font-size:9px">${x[i]}</text>`});
 h+=`<text x="30" y="16" class="mut" style="font-size:12px">● failed · ○ kept running · label = mm/s</text>`;
 h+=`<text x="34" y="66" class="mut" style="font-size:12px">failed</text><text x="34" y="96" class="mut" style="font-size:12px">fine</text>`;
 svg.innerHTML=h;
 let tp=0,fp=0,fn=0,tn=0;p.forEach((v,i)=>{const fl=v>=t;if(fl&&y[i])tp++;else if(fl)fp++;else if(y[i])fn++;else tn++});
 const P=tp+fp?tp/(tp+fp):NaN,R=tp/(tp+fn),F=P+R&&!isNaN(P)?2*P*R/(P+R):0;
 $('tres').innerHTML=`<div><span>TP · FP · FN · TN</span><b class="num">${tp} · ${fp} · ${fn} · ${tn}</b></div><div><span>Precision</span><b class="big">${isNaN(P)?'—':f(P,2)}</b></div><div><span>Recall</span><b class="big">${f(R,2)}</b></div><div><span>F1 · accuracy</span><b class="num">${f(F,2)} · ${f((tp+tn)/10,1)}</b></div>`;
}
$('tt').addEventListener('input',draw);draw();
'''

LESSON = dict(
    num=9, slug="09-evaluation", stage=2, stage_name="Classical machine learning and probabilistic models", concept="eval",
    title="Train, validate, test and the metrics that matter", short="Evaluation",
    lede="How do you know a model is really good? You will hide data from it, watch training error lie while validation error tells the truth, catch a 98%-accurate model that finds nothing, and trade precision against recall with one slider.",
    minutes=50, needs="needs Lesson 8",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_U, JS_STEP, JS_TH],
    notebook="lesson-09-evaluation.ipynb",
    nb_intro="Now type it yourself. The notebook splits the temperature readings, fits curves of rising degree to draw the U-curve, runs 5-fold cross-validation, tries a penalty on big weights, builds the factory’s confusion matrix, sweeps the threshold for the motors and draws their ROC curve.",
    keyterms=[("generalisation", "generalisation"), ("training-set", "training set"), ("validation-set", "validation set"), ("test-set", "test set"), ("underfitting", "underfitting"), ("regularisation", "regularisation"), ("cross-validation", "cross-validation"), ("accuracy", "accuracy"), ("confusion-matrix", "confusion matrix"), ("precision", "precision"), ("recall", "recall"), ("f1-score", "F1 score"), ("data-leakage", "data leakage")],
    prev=("Lesson 8 · Logistic regression", "The classifier whose threshold you now tune.", "../08-logistic-regression/"),
    next=("Lesson 10 · Trees and ensembles", "Decision trees, random forests and boosting.", "../10-trees/"),
    next_text="Next, Lesson 10: decision trees, which ask yes-or-no questions about the features, and forests of them that vote.",
    read='<a href="../../sources/#src-slp3">Jurafsky &amp; Martin, Speech and Language Processing</a>, chapter 4, the evaluation sections (precision, recall, F-measure, test sets and cross-validation), and <a href="../../sources/#src-dmls">Huyen, Designing Machine Learning Systems</a>, chapter 6, Model Development and Offline Evaluation. Read them after the lesson.',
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
    lede="Train, validation and test sets, the U-curve, regularisation, cross-validation, the confusion matrix, precision, recall, F1 and leakage on one page. Prints on one sheet.",
    key_aria="F1 equals 2 times precision times recall over precision plus recall",
    key=[(None, "F1", "One score", "low if either is low"), ("=", "2PR", "Precision × recall", "doubled"), ("÷", "P + R", "Their sum", "")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Judge a model only on examples it has not seen. Learn on the <a href="../../../glossary/#training-set">training set</a>, choose on the <a href="../../../glossary/#validation-set">validation set</a>, report once on the <a href="../../../glossary/#test-set">test set</a>. When one class is rare, use <a href="../../../glossary/#precision">precision</a> and <a href="../../../glossary/#recall">recall</a>, not accuracy.</p>'),
     dict(h="Formulas", body='<table><tr><td>Accuracy</td><td class="eq">(TP + TN) ÷ all</td></tr><tr><td>Precision</td><td class="eq">TP ÷ (TP + FP)</td></tr><tr><td>Recall</td><td class="eq">TP ÷ (TP + FN)</td></tr><tr><td>F1</td><td class="eq">2PR ÷ (P + R)</td></tr><tr><td>Ridge penalty</td><td class="eq">loss + λ Σ w²</td></tr></table>'),
     dict(h="Worked numbers", body='<table><tr><td>Factory</td><td class="eq">TP 19, FP 49, FN 1, TN 931</td></tr><tr><td></td><td class="eq">acc 0.95, P 0.28, R 0.95, F1 0.43</td></tr><tr><td>Always “fine”</td><td class="eq">acc 0.98, recall 0</td></tr><tr><td>Motors at 0.5</td><td class="eq">P 0.8, R 0.8</td></tr><tr><td>Motors at 0.2</td><td class="eq">P 0.71, R 1.0</td></tr><tr><td>Temperature</td><td>best degree 4 or 5</td></tr></table>'),
     dict(h="The U-curve", body='<ul><li><b>Underfitting:</b> both errors high; make the model more flexible.</li><li><b>Just right:</b> validation error at its lowest.</li><li><b>Overfitting:</b> training error low, validation high; more data, a penalty, or stop early.</li></ul>'),
     dict(h="Keep it honest", body='<ul><li>No duplicates across piles.</li><li>Train on the past, test on the future.</li><li>Fit scaling on training rows only.</li><li>Look at the test set once.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>from sklearn.model_selection import train_test_split, cross_val_score\nfrom sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)\nconfusion_matrix(y_true, y_pred)        # [[TN, FP], [FN, TP]]\nprecision_score(y_true, y_pred), recall_score(y_true, y_pred)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the U-curve on temperature readings, "
          "cross-validation and a penalty, the factory’s confusion matrix, the motors’ threshold and ROC curve. The quiz is at the end.")

H = DATA["h"]; T = DATA["T"]
NOTEBOOK = [
 ("md", "## 1. The temperature readings and the split\n\n20 readings through one day: hour and °C. Every third reading, starting with the second, is held out for validation."),
 ("code", f"h = np.array({H})\nT = np.array({T})\nval = np.arange(1, 20, 3)                  # indices 1, 4, 7, ... held out\ntr = np.setdiff1d(np.arange(20), val)\nu = h / 12 - 1                             # hours rescaled to -1..1 so high powers stay tame\nprint(len(tr), \"for training,\", len(val), \"for validation\")"),
 ("md", "## 2. The U-curve"),
 ("code", "rows = []\nfor d in range(10):\n    c = np.polyfit(u[tr], T[tr], d)\n    e_tr = np.mean((np.polyval(c, u[tr]) - T[tr]) ** 2)\n    e_va = np.mean((np.polyval(c, u[val]) - T[val]) ** 2)\n    rows.append((d, e_tr, e_va))\n    print(f\"degree {d}: training error {e_tr:6.2f} | validation error {e_va:6.2f}\")\nd_, a_, b_ = zip(*rows)\nplt.figure(figsize=(5, 3)); plt.semilogy(d_, a_, \"o-\", label=\"training\"); plt.semilogy(d_, b_, \"s--\", label=\"validation\")\nplt.xlabel(\"degree\"); plt.ylabel(\"mean squared error\"); plt.legend(); plt.grid(alpha=.3); plt.show()"),
 ("code", "def show(degree=4):\n    c = np.polyfit(u[tr], T[tr], degree)\n    g = np.linspace(0, 24, 300)\n    plt.figure(figsize=(5, 3.2))\n    plt.plot(g, np.polyval(c, g / 12 - 1), lw=3)\n    plt.plot(h[tr], T[tr], \"ko\", label=\"training\"); plt.plot(h[val], T[val], \"o\", mfc=\"white\", mec=\"crimson\", mew=2, label=\"validation\")\n    plt.ylim(0, 26); plt.xlabel(\"hour\"); plt.ylabel(\"°C\"); plt.legend(); plt.title(f\"degree {degree}\"); plt.show()\n\nwidgets.interact(show, degree=(0, 9));"),
 ("md", "## 3. Cross-validation and a penalty\n\nFive folds: reading i goes to fold i mod 5."),
 ("code", "for d in [1, 3, 4, 5, 6, 9]:\n    errs = []\n    for k in range(5):\n        va = np.arange(20) % 5 == k\n        c = np.polyfit(u[~va], T[~va], d)\n        errs.append(np.mean((np.polyval(c, u[va]) - T[va]) ** 2))\n    print(f\"degree {d}: average error {np.mean(errs):10.2f} | folds {np.round(errs, 2)}\")"),
 ("code", "from sklearn.linear_model import Ridge\nfrom sklearn.preprocessing import PolynomialFeatures\nP = PolynomialFeatures(9, include_bias=False)\nfor lam in [1e-9, 1e-3, 1e-1, 1.0]:\n    m = Ridge(alpha=lam).fit(P.fit_transform(u[tr, None]), T[tr])\n    e_va = np.mean((m.predict(P.transform(u[val, None])) - T[val]) ** 2)\n    print(f\"degree 9 with penalty {lam:g}: validation error {e_va:6.2f} | biggest weight {np.abs(m.coef_).max():8.1f}\")"),
 ("md", "## 4. The factory’s confusion matrix (Lesson 5)"),
 ("code", "TP, FN = 19, 1          # 20 faulty boards, 95% caught\nFP, TN = 49, 931        # 980 fine boards, 5% false alarms\nacc = (TP + TN) / 1000\nP, R = TP / (TP + FP), TP / (TP + FN)\nprint(f\"accuracy {acc:.2f} | precision {P:.3f} | recall {R:.2f} | F1 {2 * P * R / (P + R):.3f}\")\nprint(\"always 'fine': accuracy\", 980 / 1000, \"| recall\", 0 / 20)"),
 ("md", "## 5. The motors: thresholds and the ROC curve (Lesson 8)"),
 ("code", "from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_curve, roc_auc_score\nx = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5])\ny = np.array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1])\np = 1 / (1 + np.exp(-(1.3534 * x - 4.3986)))     # the Lesson 8 model\nfor t in [0.2, 0.5, 0.9]:\n    pred = (p >= t).astype(int)\n    print(f\"threshold {t}: [[TN FP] [FN TP]] = {confusion_matrix(y, pred).tolist()} | \"\n          f\"precision {precision_score(y, pred):.2f} recall {recall_score(y, pred):.2f} F1 {f1_score(y, pred):.2f}\")\nfpr, tpr, _ = roc_curve(y, p)\nprint(\"AUC:\", roc_auc_score(y, p))\nplt.figure(figsize=(3.6, 3.4)); plt.plot(fpr, tpr, \"o-\"); plt.plot([0, 1], [0, 1], \":\", color=\"gray\")\nplt.xlabel(\"false positive rate\"); plt.ylabel(\"recall (true positive rate)\"); plt.title(\"ROC\"); plt.show()"),
 ("md", "## Try changing this\n\n- Hold out a different third of the temperature readings (`val = np.arange(0, 20, 3)`). Does the best degree change?\n- In section 3, find the penalty that gives degree 9 its lowest validation error.\n- In section 5, make the motor at 4.0 mm/s a failure. What happens to the AUC?"),
]

F = "../lessons/09-evaluation/"
TERMS = [
 dict(id="generalisation", name="Generalisation", also="generalization, out-of-sample performance", defn="How well a model does on examples it did not see while training. The thing we actually care about.",
      phys="Passing the real exam, not last year’s papers you memorised.", first=(F + "#exam", "Lesson 9 · 1 The exam problem"), rel=["overfitting", "test-set"]),
 dict(id="training-set", name="Training set", also="train split", defn="The examples a model learns its weights from.",
      phys="Homework: you learn from it, so you cannot use it to check yourself.", first=(F + "#split", "Lesson 9 · 2 Three piles"), rel=["validation-set", "test-set"]),
 dict(id="validation-set", name="Validation set", also="dev set, development set, hold-out set", defn="Examples kept out of training and used to choose between models and settings, such as degree, learning rate or when to stop.",
      phys="Mock exams you use to decide how to study.", first=(F + "#split", "Lesson 9 · 2 Three piles"), rel=["training-set", "test-set", "cross-validation"]),
 dict(id="test-set", name="Test set", also="held-out test data", defn="Examples locked away until the end and used once to report how good the final model is.",
      phys="The real exam in a sealed envelope.", first=(F + "#split", "Lesson 9 · 2 Three piles"), rel=["validation-set", "data-leakage"]),
 dict(id="underfitting", name="Underfitting", also="high bias", defn="When a model is too simple to capture the pattern, so its error is high on training and new data alike.",
      phys="A flat line through a day that warms up and cools down.", first=(F + "#ucurve", "Lesson 9 · 3 Too simple, too wiggly"), rel=["overfitting"]),
 dict(id="regularisation", name="Regularisation", also="regularization, weight penalty, ridge, L2", defn="Adding a cost for large weights to the loss, λ × Σ w², so the model stays smoother and overfits less.",
      phys="Charging a fee for every sharp bend in the curve: only bends that really pay off survive.", first=(F + "#fight", "Lesson 9 · 4 Fighting overfitting"), rel=["overfitting", "loss"]),
 dict(id="cross-validation", name="Cross-validation", also="k-fold cross-validation, CV", defn="Split the data into k parts, train on k − 1 and validate on the remaining one, k times, and average the scores.",
      phys="Five mock exams, each made from a different fifth of the questions.", first=(F + "#fight", "Lesson 9 · 4 Fighting overfitting"), rel=["validation-set"]),
 dict(id="accuracy", name="Accuracy", also="", defn="The share of answers that were right: (TP + TN) ÷ all. Misleading when one class is rare.",
      phys="An “always fine” tester is 98% accurate on boards that are 2% faulty, and catches nothing.", first=(F + "#accuracy", "Lesson 9 · 5 Accuracy can lie"), rel=["confusion-matrix", "precision", "recall"]),
 dict(id="confusion-matrix", name="Confusion matrix", also="error matrix, TP FP FN TN", defn="A table counting true positives, false positives, false negatives and true negatives.",
      phys="For the factory tester: 19 caught, 49 false alarms, 1 missed, 931 correctly passed.", first=(F + "#accuracy", "Lesson 9 · 5 Accuracy can lie"), rel=["precision", "recall", "accuracy"]),
 dict(id="precision", name="Precision", also="positive predictive value", defn="Of everything the model flagged, the share that really was positive: TP ÷ (TP + FP).",
      phys="Of 68 tester alarms, 19 were real faults: precision 0.28.", first=(F + "#pr", "Lesson 9 · 6 Precision and recall"), rel=["recall", "f1-score", "confusion-matrix"]),
 dict(id="recall", name="Recall", also="sensitivity, true positive rate, hit rate", defn="Of all real positives, the share the model flagged: TP ÷ (TP + FN).",
      phys="The tester caught 19 of the 20 faulty boards: recall 0.95.", first=(F + "#pr", "Lesson 9 · 6 Precision and recall"), rel=["precision", "f1-score"]),
 dict(id="f1-score", name="F1 score", also="F-measure, F1", defn="2 × precision × recall ÷ (precision + recall): one number that is low if either of the two is low.",
      phys="The factory tester: precision 0.28 and recall 0.95 give F1 0.43.", first=(F + "#pr", "Lesson 9 · 6 Precision and recall"), rel=["precision", "recall"]),
 dict(id="data-leakage", name="Data leakage", also="leakage, train-test contamination", defn="Any way information from the test data gets into training, making a model look better than it is.",
      phys="The same board photographed twice, one copy in training and one in the test.", first=(F + "#leak", "Lesson 9 · 8 Honest testing"), rel=["test-set"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l09_yt.py"))
