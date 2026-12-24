"""Lesson 11 · Clustering, PCA and nearest neighbours. Every number recomputed in the notebook.
Data: 60 pump readings (tools/lessons/l11_data.json, from l11_make_data.py): vibration mm/s, temperature °C, no labels.
k-NN uses the Lesson 10 flights; PCA uses five pairs of thermometer readings."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

PUMP = json.load(open(os.path.join(os.path.dirname(__file__), "l11_data.json")))["pts"]
FL = json.load(open(os.path.join(os.path.dirname(__file__), "l10_data.json")))
G = "../../glossary/#"
S = []
S.append(dict(id="nolabels", toc="No labels", h2="Learning without answers", body=f'''
  <p>So far every example came with an answer: the charge, failed or not, flew fine or not. Often there is no answer column at all. A pump logs its vibration and temperature every hour for months, and nobody wrote down what it was doing. Can a computer still find structure?</p>
  <p>Yes. Learning from examples with answers is <a href="{G}supervised-learning">supervised learning</a>; finding structure in examples without answers is <a href="{G}unsupervised-learning">unsupervised learning</a>. This lesson has two unsupervised tools, clustering and PCA, and one supervised method so simple it does no training at all: nearest neighbours. All three rest on one idea from Lesson 1, the distance between two vectors.</p>'''))

STEP = stepper_html("kmsteps", "Worked example: k-means on six points",
    "Six readings, two groups wanted, and two badly placed starting centres. Press Play, or use Back and Next.", "Step-through of k-means on six points", "0 0 440 230")
S.append(dict(id="kmeans", toc="k-means", h2="Finding groups: k-means", body=f'''
  <p><a href="{G}k-means">k-means</a> splits the points into k groups, called <a href="{G}cluster">clusters</a>, with a two-step loop. You pick k.</p>
  <div class="ex">
   <div><h3>1. Assign</h3><p>Each point joins the nearest centre.</p></div>
   <div><h3>2. Move</h3><p>Each centre moves to the average of its points.</p></div>
  </div>
  <p>Repeat until nothing changes. Each round can only lower the total squared distance from points to their centres, called the <a href="{G}inertia">inertia</a>, so the loop always stops.</p>
  {STEP}'''))

S.append(dict(id="pump", toc="The pump lab", h2="Try it: how many ways does the pump run?", body=f'''
  <p>60 hourly readings from the pump. Choose k and press Step to run the loop one assign-and-move at a time. Temperature is counted in tens of degrees, so both features spread about equally: the scaling habit from <a href="../07-linear-regression/#gd">Lesson 7</a>, which matters even more here because everything is a distance.</p>
  <div class="lab2">
   <svg id="km" class="fig2" viewBox="0 0 380 300" role="img" aria-label="Pump readings coloured by cluster, with the cluster centres"></svg>
   <div>
    <div class="ctl"><label for="kk">Number of clusters k</label><input id="kk" type="range" min="1" max="6" step="1" value="3"><output id="kko">3</output></div>
    <div class="btns"><button id="kstep" class="am-btn pri">Step</button><button id="krun">Run to the end</button><button id="kreset">Start again</button></div>
    <div class="res" id="kres" aria-live="polite"></div>
   </div>
  </div>
  <p>With k = 3 the centres settle at about (1.35 mm/s, 30 °C), (3.9, 44.5) and (6.45, 62.7): idle, normal and overloaded, three modes nobody labelled. How do you choose k when you do not know the answer? Plot the inertia against k: 337 for one cluster, 110 for two, 28.5 for three, then only 21.5, 17.7 and 15.3. The big drops stop at 3. That bend, the <a href="{G}elbow-method">elbow</a>, is the usual guide.</p>
  <p class="small">The lab starts every run from one fixed placement, so for k above 3 it can settle on a slightly worse grouping than the best one. Libraries restart k-means several times and keep the best; the notebook uses 10 starts.</p>
  {quizbox("q1")}'''))

S.append(dict(id="knn", toc="Nearest neighbours", h2="Predicting from neighbours: k-NN", body=f'''
  <p>Back to the labelled drone flights of <a href="../10-trees/#grow">Lesson 10</a>. A new flight comes up. Find the k past flights closest to it on the wind-temperature map and let them vote. That is <a href="{G}k-nearest-neighbours">k-nearest neighbours</a>. There is no training step: the model is the stored data. Drag the new flight and change k:</p>
  <div class="lab2">
   <svg id="nn" class="fig2" viewBox="0 0 380 320" role="img" aria-label="Training flights on the wind-temperature map, a new flight, and lines to its nearest neighbours"></svg>
   <div>
    <div class="ctl"><label for="nk">Neighbours k</label><input id="nk" type="range" min="1" max="15" step="2" value="5"><output id="nko">5</output></div>
    <div class="res" id="nres" aria-live="polite"></div>
    <p class="small">Click or drag on the map to move the new flight.</p>
   </div>
  </div>
  <p>k = 1 copies the single closest flight: 100% on training flights (each is its own neighbour) but 80% on validation. k = 5 smooths out the odd flights: 83.75% on validation. Very large k blurs everything toward the majority. The same U-curve as tree depth, so k is chosen on validation data.</p>
  <div class="note"><p><b>Units matter.</b> Measure wind in metres per hour instead of km/h and every wind difference becomes 1,000 times bigger. Distances then ignore temperature almost completely, and validation accuracy with k = 9 drops from 82.5% to 71.25%. Always put features on similar scales before using distances.</p></div>
  {quizbox("q2")}'''))

STEP2 = stepper_html("pcsteps", "Worked example: two thermometers, one temperature",
    "Two thermometers on the same machine read (20, 21), (22, 22), (24, 25), (26, 25), (28, 29). Press Play, or use Back and Next.", "Step-through of PCA on two thermometer readings", "0 0 440 240")
S.append(dict(id="pca", toc="PCA", h2="Squeezing many numbers into few: PCA", body=f'''
  <p>Two thermometers on one machine nearly always agree. Storing both numbers is mostly storing the same thing twice. <a href="{G}pca">Principal component analysis</a> (PCA) finds the directions in which the data spreads the most, so you can keep the few that matter and drop the rest.</p>
  {STEP2}
  <h3>Try it: turn the line to catch the most spread</h3>
  <div class="lab2">
   <svg id="pl" class="fig2" viewBox="0 0 380 260" role="img" aria-label="The thermometer readings with a line through their average and their shadows on it"></svg>
   <div>
    <div class="ctl"><label for="pa">Angle of the line</label><input id="pa" type="range" min="0" max="179" step="1" value="10"><output id="pao">10°</output></div>
    <div class="res" id="pres" aria-live="polite"></div>
   </div>
  </div>
  <p>The spread of the shadows (their variance) is largest, 19.40, at an angle of 44.7°: the direction (0.711, 0.703), almost “the average of the two thermometers”. At right angles, 134.7°, it is smallest, 0.40: the small disagreements between the two.</p>
  <p>Keeping only the first direction keeps 19.40 ÷ 19.80 = 98% of the spread with half the numbers. Each shadow is a dot product with the direction, the <a href="../01-vectors/#formulas">projection from Lesson 1</a>. The directions themselves are the <a href="{G}eigenvector">eigenvectors</a> of the data’s covariance matrix, which is how libraries find them in one step.</p>
  {quizbox("q3")}'''))

S.append(dict(id="search", toc="Vector search", h2="From here to vector search", body=f'''
  <p>Stage 9 searches millions of document embeddings for the ones nearest a question: k-NN at a huge scale. Comparing the question with every vector is too slow on a small computer, and the indexes that make it fast are this lesson’s two tools:</p>
  <div class="ex">
   <div><h3>Clusters as buckets (IVF)</h3><p>Run k-means once on all the vectors, say 1,000 clusters for a million vectors. To search, compare the question with the 1,000 centres, then only with the vectors in the closest few clusters: about 10,000 comparisons instead of 1,000,000.</p></div>
   <div><h3>Squeezed vectors (PQ and PCA)</h3><p>Shrinking each vector, by PCA or by product quantisation (k-means on small slices of each vector), lets far more of them fit in the memory of an edge board, at a small cost in accuracy.</p></div>
  </div>
  <p>Open-source libraries such as FAISS, and the vector databases in Stage 9, are built on exactly these ideas.</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where these tools work every day", body=f'''
  <div class="ex">
   <div><h3>Machine health</h3><p>Clustering a machine’s normal readings, then flagging any new reading far from every centre, is a simple anomaly detector that needs no failure examples.</p></div>
   <div><h3>Colour palettes</h3><p>k-means on a photo’s pixel colours picks its k main colours; that is how many images are compressed to 16 or 256 colours.</p></div>
   <div><h3>Recommendations</h3><p>“People who liked this also liked” is often nearest neighbours on rating vectors, with cosine distance from Lesson 1.</p></div>
   <div><h3>Seeing high dimensions</h3><p>PCA down to two numbers lets you plot 768-dimensional embeddings on a flat screen and see which documents group together.</p></div>
   <div><h3>Sensor fusion and noise</h3><p>When many sensors measure one thing, PCA finds the shared signal and separates the noise, as with the two thermometers.</p></div>
  </div>'''))

S.append(dict(id="curse", toc="High dimensions", num=False, fold=True, h2="Why distances get strange in high dimensions", body='''
  <p>In 2 dimensions, some points are near and some are far. In 1,000 dimensions, with random data, almost every point ends up at nearly the same distance from every other one, so “nearest” loses its meaning. This is called the curse of dimensionality.</p>
  <p>Real data is kinder than random data: embeddings of meaningful text lie close to a much smaller surface inside their big space, so nearest neighbours still work well. But it is one more reason to reduce dimensions with PCA, or to learn good embeddings (Stage 6), before searching.</p>'''))

ROUTE = [("The idea", "Section 1 · learning without answers", ["nolabels"]),
         ("Groups", "Sections 2–3 · k-means by hand, then the pump lab", ["kmeans", "pump"]),
         ("Neighbours and directions", "Sections 4–5 · k-NN, then PCA", ["knn", "pca"]),
         ("Use it and prove it", "Sections 6–7, the quiz, then the notebook", ["search", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In k-means, what happens in the “move” step?", ["Each point moves to its nearest centre", "Each centre moves to its points’ average", "k grows by one, adding a new centre", "Each point is given its true label"], 1, "Points are assigned; centres move to their points’ mean.",
   ["Points never move; they only choose a centre in the assign step.", None, "k stays fixed while the loop runs.", "k-means never sees labels."]],
  ["Inertia for k = 1 to 4 is 337, 110, 28.5, 21.5. A good k is…", ["1", "2", "3", "4"], 2, "The big drops stop after 3: the elbow.",
   ["One cluster ignores the obvious groups.", "Going to 3 still cuts the inertia by three quarters.", None, "4 barely improves on 3."]],
 ],
 "q2": [
  ["k-NN with k = 1 scores 100% on its own training data. Why is that not impressive?", ["Each point is its own nearest neighbour", "k = 1 is the best k for any data", "The test set leaked into training", "Scaled distances make it perfect"], 0, "It just looks itself up; only validation data shows real skill.",
   [None, "On validation, k = 5 beats k = 1.", "No test data was used.", "Scaling does not explain a perfect training score."]],
  ["Wind is changed from km/h to metres per hour. What happens to k-NN?", ["Nothing changes: k-NN ignores units", "Wind rules every distance", "It trains faster on bigger numbers", "It needs a larger k to stay accurate"], 1, "Wind differences become 1,000 times larger, so they swamp temperature, which is nearly ignored.",
   ["Distance-based models care a lot about units.", None, "k-NN does not train at all.", "Changing k does not fix the scale problem."]],
 ],
 "q3": [
  ["Two thermometers that nearly always agree are fed to PCA. The first direction is close to…", ["(1, 0): the first thermometer only", "(0.7, 0.7): their average", "(0.7, −0.7): their difference", "(0, 0)"], 1, "Most of the spread is the shared temperature, along (0.711, 0.703).",
   ["That ignores the second thermometer, which carries the same signal.", None, "The difference is the second, tiny direction.", "A direction must have length 1."]],
  ["The first direction keeps a variance of 19.40 out of a total of 19.80. Keeping only it keeps…", ["about 2% of the spread", "about 98%", "half the spread, one per direction", "all of it"], 1, "19.40 ÷ 19.80 ≈ 0.98.",
   ["That is the share in the second direction.", None, "The two directions are far from equal.", "The second direction still holds 0.40."]],
 ],
 "final": [
  ["Which task is unsupervised?", ["Predicting a delivery charge from past orders", "Finding a pump’s modes in unlabelled readings", "Deciding whether a motor will fail", "Sorting drone flights into fine and faulty"], 1, "No answer column: the computer finds the groups itself.",
   ["That has a charge column to learn from.", None, "That has failed or not as labels.", "Those flights come labelled fine or faulty."]],
  ["k-means always stops because…", ["k is small, so few steps are needed", "every step lowers or keeps the inertia", "the data has been scaled to similar ranges", "gradient descent always converges"], 1, "Each assign or move step can only lower the inertia or leave it, and there are finitely many groupings, so the loop cannot go on for ever.",
   ["It stops for any k.", None, "Scaling changes the answer, not whether it stops.", "It uses assign-and-move, not gradients."]],
  ["Where do k-means centres end up?", ["At the average of their points", "At the first k points of the data", "At the origin, where they started", "At the point farthest from the rest"], 0, "Each centre is the mean of its cluster.",
   [None, "Those may be where they start, not where they end.", "Only if the data sits around 0.", "Centres sit in the middle of their groups."]],
  ["k-NN’s training step is…", ["running gradient descent on weights", "storing the training examples", "growing a decision tree", "computing PCA on the training set"], 1, "All the work happens when a new example arrives.",
   ["k-NN has no weights to learn.", None, "That is Lesson 10.", "PCA is optional preparation, not k-NN itself."]],
  ["For k-NN, a very large k tends to…", ["memorise every training point", "blur toward the majority class", "remove the need for distances", "always beat smaller values of k"], 1, "With many neighbours, the local detail is averaged away and the majority wins.",
   ["That is k = 1.", None, "Distances are still needed.", "k is chosen on validation data."]],
  ["PCA’s first direction is the one that…", ["shows the most spread once projected", "shows the least spread once projected", "points from the origin to the data", "is the first feature in the table"], 0, "It catches the most variance of the projected data.",
   [None, "That is the last direction.", "Directions start at the data’s average, not the origin.", "It can mix all features."]],
  ["IVF vector search uses k-means to…", ["give every document a label", "split vectors into buckets to search few", "make every vector longer and easier to find", "train the embedding model itself"], 1, "Compare with the centres first, then only with the vectors in the closest clusters.",
   ["No labels are involved.", None, "It does not change the vectors.", "The embeddings are made beforehand."]],
  ["Why do distance-based methods need features on similar scales?", ["The biggest numbers rule every distance", "Training is faster with small numbers", "PCA cannot run on unscaled features", "They do not need it; distance is fair"], 0, "Metres per hour drowns out degrees: the feature with the biggest numbers decides every distance.",
   [None, "k-NN does not train.", "PCA also needs it, but that is not the reason here.", "The units demo shows they do."]],
 ],
}

JS_KSTEP = r'''
const P=[[1,1],[1.5,2],[3,4],[5,7],[3.5,5],[4.5,5]],N='ABCDEF';
const ST=[
 {c:[[1,1],[1.5,2]],lab:null},
 {c:[[1,1],[1.5,2]],lab:[0,1,1,1,1,1]},
 {c:[[1,1],[3.5,4.6]],lab:[0,1,1,1,1,1]},
 {c:[[1,1],[3.5,4.6]],lab:[0,0,1,1,1,1]},
 {c:[[1.25,1.5],[4,5.25]],lab:[0,0,1,1,1,1]},
 {c:[[1.25,1.5],[4,5.25]],lab:[0,0,1,1,1,1]},
];
const S=[
 ['Start','Six readings A to F. Two centres start badly placed, on A and B.','centre 1 = (1, 1) · centre 2 = (1.5, 2)'],
 ['Assign','Every point joins its nearest centre. Only A is nearer centre 1.','group 1: A · group 2: B, C, D, E, F · inertia <mark>74.5</mark>'],
 ['Move','Each centre moves to the average of its group.','centre 1 = (1, 1) · centre 2 = (3.5, 4.6) · inertia <mark>20.7</mark>'],
 ['Assign again','B is now 1.12 from centre 1 but 3.28 from centre 2, so it switches.','group 1: A, B · group 2: C, D, E, F'],
 ['Move again','Both centres move to their new averages.','centre 1 = (1.25, 1.5) · centre 2 = (4, 5.25) · inertia <mark>7.875</mark>'],
 ['Done','Assigning again changes nothing, so the loop stops.','two clusters: {A, B} and {C, D, E, F}'],
];
const X=v=>40+v*52,Y=v=>215-v*27;
function draw(st){
 const s=ST[st];let h='';
 for(let v=0;v<=7;v++)h+=`<text x="${X(v)}" y="228" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`;
 P.forEach((p,i)=>{const l=s.lab?s.lab[i]:-1,col=l===0?'var(--hot)':l===1?'var(--acc)':'var(--mute)';
  if(s.lab)h+=`<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(s.c[l][0])}" y2="${Y(s.c[l][1])}" style="stroke:${col}" stroke-width="1" opacity=".5"/>`;
  h+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="6" style="fill:${col}"/><text x="${X(p[0])+9}" y="${Y(p[1])-6}" style="font-size:12px;fill:var(--ink)">${N[i]}</text>`});
 s.c.forEach((c,j)=>h+=`<path d="M${X(c[0])-9} ${Y(c[1])}h18M${X(c[0])} ${Y(c[1])-9}v18" style="stroke:${j?'var(--acc)':'var(--hot)'}" stroke-width="4"/>`);
 h+=`<text x="420" y="18" text-anchor="end" class="mut" style="font-size:12px">+ centres</text>`;
 return h;
}
AM.stepper('kmsteps',{steps:S,draw});
'''

JS_PUMP = r'''
const D=__PUMP__,$=id=>document.getElementById(id),f=AM.fmt;
const Z=D.map(p=>[p[0],p[1]/10]),cols=['var(--hot)','var(--acc)','#2a9d6f','#c08a00','#7b4fb5','#5a6b7d'];
const X=v=>40+v*42,Y=t=>280-(t-15)*4.6;
let c=[],lab=null,steps=0,done=false;
const d2=(a,b)=>(a[0]-b[0])**2+(a[1]-b[1])**2;
function init(){const k=+$('kk').value;const idx=[0];while(idx.length<k){let best=-1,bi=0;Z.forEach((p,i)=>{const m=Math.min(...idx.map(j=>d2(p,Z[j])));if(m>best){best=m;bi=i}});idx.push(bi)}
 c=idx.map(i=>Z[i].slice());lab=null;steps=0;done=false;draw()}
function step(){if(done)return;const nl=Z.map(p=>{let b=0;c.forEach((q,j)=>{if(d2(p,q)<d2(p,c[b]))b=j});return b});
 const nc=c.map((q,j)=>{const m=Z.filter((p,i)=>nl[i]===j);return m.length?[m.reduce((s,p)=>s+p[0],0)/m.length,m.reduce((s,p)=>s+p[1],0)/m.length]:q});
 done=lab&&nl.every((v,i)=>v===lab[i])&&nc.every((q,j)=>d2(q,c[j])<1e-12);lab=nl;c=nc;if(!done)steps++;draw()}
function draw(){
 const k=+$('kk').value;$('kko').textContent=k;
 let h='';[0,2,4,6,8].forEach(v=>h+=`<text x="${X(v)}" y="296" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`);
 [20,40,60,70].forEach(t=>h+=`<line x1="36" y1="${Y(t)}" x2="372" y2="${Y(t)}" class="gr"/><text x="32" y="${Y(t)+4}" text-anchor="end" class="mut" style="font-size:12px">${t}</text>`);
 h+=`<text x="372" y="290" text-anchor="end" class="mut" style="font-size:12px">vibration mm/s</text><text x="40" y="14" class="mut" style="font-size:12px">temperature °C</text>`;
 D.forEach((p,i)=>h+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" style="fill:${lab?cols[lab[i]]:'var(--mute)'}"/>`);
 c.forEach((q,j)=>h+=`<path d="M${X(q[0])-10} ${Y(q[1]*10)}h20M${X(q[0])} ${Y(q[1]*10)-10}v20" style="stroke:${cols[j]};stroke-width:4"/>`);
 $('km').innerHTML=h;
 const inn=lab?Z.reduce((s,p,i)=>s+d2(p,c[lab[i]]),0):null;
 $('kres').innerHTML=`<div><span>Rounds</span><b class="big">${steps}</b></div><div><span>Inertia</span><b class="num">${inn===null?'press Step':f(inn,2)}</b></div><div><span>Status</span><b class="num">${done?'settled':lab?'still moving':'centres placed'}</b></div>`;
}
$('kstep').onclick=step;$('krun').onclick=()=>{for(let i=0;i<100&&!done;i++)step()};$('kreset').onclick=init;$('kk').addEventListener('input',init);init();
'''.replace("__PUMP__", json.dumps(PUMP, separators=(",", ":")))

FL_TR = {"w": FL["wind"][:120], "t": FL["temp"][:120], "y": FL["y"][:120]}
JS_KNN = r'''
const D=__FL__,$=id=>document.getElementById(id),svg=$('nn'),f=AM.fmt;
const X=w=>40+w*8.2,Y=t=>290-(t+5)*6,Xi=px=>(px-40)/8.2,Yi=py=>(290-py)/6-5;
let q=[12,20];
function draw(){
 const k=+$('nk').value;$('nko').textContent=k;
 const ds=D.w.map((w,i)=>[Math.hypot(w-q[0],D.t[i]-q[1]),i]).sort((a,b)=>a[0]-b[0]).slice(0,k);
 let h=`<rect x="40" y="20" width="${X(40)-40}" height="${Y(-5)-20}" fill="transparent"/>`;
 [0,10,20,30,40].forEach(v=>h+=`<text x="${X(v)}" y="308" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`);
 [-5,10,25,40].forEach(v=>h+=`<text x="34" y="${Y(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 h+=`<text x="368" y="318" text-anchor="end" class="mut" style="font-size:12px">wind km/h</text><text x="44" y="12" class="mut" style="font-size:12px">temperature °C</text>`;
 D.w.forEach((w,i)=>h+=`<circle cx="${X(w)}" cy="${Y(D.t[i])}" r="3.4" style="fill:${D.y[i]?'var(--acc)':'var(--hot)'};opacity:.55"/>`);
 ds.forEach(([d,i])=>h+=`<line x1="${X(q[0])}" y1="${Y(q[1])}" x2="${X(D.w[i])}" y2="${Y(D.t[i])}" style="stroke:var(--ink)" stroke-width="1"/><circle cx="${X(D.w[i])}" cy="${Y(D.t[i])}" r="6" style="fill:none;stroke:var(--ink);stroke-width:1.6"/>`);
 const fine=ds.filter(([d,i])=>D.y[i]).length,pred=fine*2>k;
 h+=`<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="8" style="fill:${pred?'var(--acc)':'var(--hot)'};stroke:var(--ink);stroke-width:2.5"/>`;
 svg.innerHTML=h;
 $('nres').innerHTML=`<div><span>New flight</span><b class="num">wind ${f(q[0],0)} km/h, ${f(q[1],0)} °C</b></div><div><span>Neighbours’ vote</span><b class="num">${fine} fine · ${k-fine} problem</b></div><div><span>Prediction</span><b class="big">${pred?'fly':'stay down'}</b></div>`;
}
function at(e){const r=svg.getBoundingClientRect(),vb=svg.viewBox.baseVal,px=(e.clientX-r.left)*vb.width/r.width,py=(e.clientY-r.top)*vb.height/r.height;q=[Math.max(0,Math.min(40,Xi(px))),Math.max(-5,Math.min(40,Yi(py)))];draw()}
let drag=false;svg.addEventListener('pointerdown',e=>{drag=true;svg.setPointerCapture(e.pointerId);at(e)});svg.addEventListener('pointermove',e=>{if(drag)at(e)});svg.addEventListener('pointerup',()=>drag=false);
$('nk').addEventListener('input',draw);draw();
'''.replace("__FL__", json.dumps(FL_TR, separators=(",", ":")))

JS_PSTEP = r'''
const T=[[20,21],[22,22],[24,25],[26,25],[28,29]],m=[24,24.4],v=[0.7108,0.7034];
const S=[
 ['The readings','Five moments, two thermometers.','(20, 21) (22, 22) (24, 25) (26, 25) (28, 29)'],
 ['Centre','Subtract the averages, 24 and 24.4, so the cloud sits around 0.','(−4, −3.4) (−2, −2.4) (0, 0.6) (2, 0.6) (4, 4.6)'],
 ['Spread and link','The covariance matrix: each thermometer’s variance, and how they move together.','C = [10 9.5; 9.5 9.8]'],
 ['Main direction','The direction with the most spread, found from C.','(0.711, 0.703), variance <mark>19.40</mark> of 19.80'],
 ['Project','Each reading becomes one number: its shadow on that direction (a dot product).','−5.24, −3.11, 0.42, 1.84, 6.08'],
 ['What is left','The second direction holds only the small disagreements.','variance 0.40: <mark>98%</mark> of the spread kept with one number'],
];
const X=a=>60+(a-18)*30,Y=b=>200-(b-18)*14;
function draw(st){
 let h='';[20,24,28].forEach(a=>h+=`<text x="${X(a)}" y="232" text-anchor="middle" class="mut" style="font-size:12px">${a}</text><text x="40" y="${Y(a)+4}" text-anchor="end" class="mut" style="font-size:12px">${a}</text>`);
 h+=`<text x="420" y="232" text-anchor="end" class="mut" style="font-size:12px">thermometer 1 °C</text><text x="46" y="14" class="mut" style="font-size:12px">thermometer 2 °C</text>`;
 if(st>=1)h+=`<circle cx="${X(m[0])}" cy="${Y(m[1])}" r="5" class="fhot"/>`;
 if(st>=3){const L=7;h+=`<line x1="${X(m[0]-L*v[0])}" y1="${Y(m[1]-L*v[1])}" x2="${X(m[0]+L*v[0])}" y2="${Y(m[1]+L*v[1])}" class="acc" stroke-width="3"/>`}
 if(st>=5){const L=2;h+=`<line x1="${X(m[0]-L*v[1])}" y1="${Y(m[1]+L*v[0])}" x2="${X(m[0]+L*v[1])}" y2="${Y(m[1]-L*v[0])}" class="hot" stroke-width="2" stroke-dasharray="4 3"/>`}
 T.forEach(p=>{h+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="5" class="fink"/>`;if(st>=4){const s=(p[0]-m[0])*v[0]+(p[1]-m[1])*v[1];h+=`<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(m[0]+s*v[0])}" y2="${Y(m[1]+s*v[1])}" class="hot" stroke-dasharray="3 3"/><circle cx="${X(m[0]+s*v[0])}" cy="${Y(m[1]+s*v[1])}" r="3.5" class="fhot"/>`}});
 return h;
}
AM.stepper('pcsteps',{steps:S,draw});
'''

JS_PLAB = r'''
const $=id=>document.getElementById(id),svg=$('pl'),f=AM.fmt;
const T=[[20,21],[22,22],[24,25],[26,25],[28,29]],m=[24,24.4],C=[[10,9.5],[9.5,9.8]];
const X=a=>60+(a-18)*28,Y=b=>220-(b-18)*16;
function draw(){
 const a=+$('pa').value;$('pao').textContent=a+'°';const r=a*Math.PI/180,v=[Math.cos(r),Math.sin(r)];
 const s=T.map(p=>(p[0]-m[0])*v[0]+(p[1]-m[1])*v[1]),va=s.reduce((q,x)=>q+x*x,0)/4;
 let h=`<line x1="${X(m[0]-9*v[0])}" y1="${Y(m[1]-9*v[1])}" x2="${X(m[0]+9*v[0])}" y2="${Y(m[1]+9*v[1])}" class="acc" stroke-width="3"/>`;
 T.forEach((p,i)=>h+=`<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(m[0]+s[i]*v[0])}" y2="${Y(m[1]+s[i]*v[1])}" class="hot" stroke-dasharray="3 3"/><circle cx="${X(m[0]+s[i]*v[0])}" cy="${Y(m[1]+s[i]*v[1])}" r="4" class="fhot"/><circle cx="${X(p[0])}" cy="${Y(p[1])}" r="5" class="fink"/>`);
 [20,24,28].forEach(t=>h+=`<text x="${X(t)}" y="252" text-anchor="middle" class="mut" style="font-size:12px">${t}</text>`);
 svg.innerHTML=h;
 $('pres').innerHTML=`<div><span>Variance of the shadows</span><b class="big">${f(va,2)}</b></div><div><span>Share of the total 19.80</span><b class="num">${f(va/19.8*100,1)}%</b></div><div><span>Best</span><b class="num">19.40 at 44.7°</b></div>`;
}
$('pa').addEventListener('input',draw);draw();
'''

LESSON = dict(
    num=11, slug="11-clustering-pca-knn", stage=2, stage_name="Classical machine learning and probabilistic models", concept="clustering",
    title="Clustering, PCA and nearest neighbours", short="Clustering, PCA and k-NN",
    lede="What if nobody wrote down the answers? You will let k-means find a pump’s three operating modes on its own, predict drone flights from their nearest neighbours, squeeze two thermometers into one number with PCA, and see how these ideas make vector search fast.",
    minutes=50, needs="needs Lessons 2 and 9",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_KSTEP, JS_PUMP, JS_KNN, JS_PSTEP, JS_PLAB],
    notebook="lesson-11-clustering-pca-knn.ipynb",
    nb_intro="Now type it yourself. The notebook runs k-means by hand on six points and with scikit-learn on the pump readings, draws the elbow, tries k-NN with several k and with bad units, works out PCA from the covariance matrix and checks it with scikit-learn, and times exact against clustered vector search.",
    keyterms=[("supervised-learning", "supervised learning"), ("unsupervised-learning", "unsupervised learning"), ("cluster", "cluster"), ("k-means", "k-means"), ("inertia", "inertia"), ("elbow-method", "elbow method"), ("k-nearest-neighbours", "k-nearest neighbours"), ("pca", "PCA"), ("eigenvector", "eigenvector")],
    prev=("Lesson 10 · Trees and ensembles", "The flights whose neighbours you now ask.", "../10-trees/"),
    next=("Lesson 12 · Bayesian networks", "Reasoning about causes with chances.", "../12-bayesian-networks/"),
    next_text="Next, Lesson 12: Bayesian networks, which link causes and effects with probabilities and reason from what you see back to what caused it.",
    read='<a href="../../sources/#src-mml">Mathematics for Machine Learning</a>, chapter 10, sections 10.1 to 10.3 (PCA as keeping the most variance), and chapter 11 (Gaussian mixture models, a soft k-means). Free; read them after the lesson.',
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
    lede="k-means, the elbow, k-nearest neighbours, scaling, PCA and the link to vector search on one page. Prints on one sheet.",
    key_aria="centre j equals the average of the points assigned to cluster j",
    key=[(None, "cⱼ", "Centre", "of cluster j"), ("=", "mean", "Average", "of its points"), ("of", "{x : nearest is j}", "Members", "points closest to it")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Distances between vectors (Lesson 1) power three tools. <a href="../../../glossary/#k-means">k-means</a> finds groups without labels; <a href="../../../glossary/#k-nearest-neighbours">k-NN</a> predicts from the closest labelled examples; <a href="../../../glossary/#pca">PCA</a> keeps the directions with the most spread.</p>'),
     dict(h="Formulas", body='<table><tr><td>Inertia</td><td class="eq">Σ ‖x − c(x)‖²</td></tr><tr><td>Covariance</td><td class="eq">C = XcᵀXc ÷ (n − 1)</td></tr><tr><td>PCA</td><td>eigenvectors of C, largest first</td></tr><tr><td>Projection</td><td class="eq">score = (x − mean) · v</td></tr><tr><td>Kept</td><td class="eq">λ₁ ÷ Σ λ</td></tr></table>'),
     dict(h="Worked numbers", body='<table><tr><td>Pump inertia, k = 1…4</td><td class="eq">337, 110, 28.5, 21.5</td></tr><tr><td>Pump modes</td><td class="eq">(1.35, 30) (3.9, 44.5) (6.45, 62.7)</td></tr><tr><td>Flights k-NN</td><td class="eq">k = 1: 80% · k = 5: 83.75%</td></tr><tr><td>Wind in m/h</td><td class="eq">k = 9: 82.5% → 71.25%</td></tr><tr><td>Thermometers</td><td class="eq">(0.711, 0.703), 98% kept</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>Clusters: the modes a machine runs in.</li><li>k-NN: ask the most similar past cases.</li><li>PCA: the shared signal of many sensors; the rest is noise.</li><li>IVF search: check only the nearest buckets.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Scale features before any distance.</li><li>You choose k (elbow, validation).</li><li>k-means can start badly; try several starts.</li><li>k-NN is slow on huge data without an index.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>from sklearn.cluster import KMeans\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.decomposition import PCA\nKMeans(3, n_init=10).fit(Z).cluster_centers_\nKNeighborsClassifier(5).fit(X_tr, y_tr).score(X_va, y_va)\nPCA(1).fit(T).explained_variance_ratio_          # array([0.98])</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: k-means by hand and on the pump, "
          "the elbow, k-NN on the flights, PCA on the thermometers, and a taste of clustered vector search. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. k-means by hand on six points"),
 ("code", "P = np.array([(1, 1), (1.5, 2), (3, 4), (5, 7), (3.5, 5), (4.5, 5)], float)\nc = P[[0, 1]].copy()                       # two badly placed starting centres, on A and B\nfor rnd in range(1, 10):\n    d2 = ((P[:, None, :] - c[None, :, :]) ** 2).sum(-1)\n    lab = d2.argmin(1)                         # assign\n    new = np.array([P[lab == j].mean(0) for j in range(2)])   # move\n    print(f\"round {rnd}: groups {lab.tolist()} | centres {new.round(3).tolist()} | inertia {((P - new[lab]) ** 2).sum():.3f}\")\n    if np.allclose(new, c):\n        break\n    c = new"),
 ("md", "## 2. The pump: k-means and the elbow\n\nTemperature is counted in tens of degrees so both features spread about equally."),
 ("code", f"pump = np.array({PUMP})\nZ = pump / np.array([1.0, 10.0])\n\nfrom sklearn.cluster import KMeans\nin_ = []\nfor k in range(1, 7):\n    km = KMeans(k, n_init=10, random_state=0).fit(Z)\n    in_.append(km.inertia_)\n    print(f\"k = {{k}}: inertia {{km.inertia_:7.2f}}\")\nkm3 = KMeans(3, n_init=10, random_state=0).fit(Z)\nprint(\"centres (mm/s, °C):\", (km3.cluster_centers_ * [1, 10]).round(2).tolist())\nfig, ax = plt.subplots(1, 2, figsize=(8, 3))\nax[0].plot(range(1, 7), in_, \"o-\"); ax[0].set_xlabel(\"k\"); ax[0].set_ylabel(\"inertia\"); ax[0].set_title(\"the elbow\")\nax[1].scatter(pump[:, 0], pump[:, 1], c=km3.labels_, cmap=\"brg\", s=15); ax[1].set_xlabel(\"vibration mm/s\"); ax[1].set_ylabel(\"°C\")\nplt.tight_layout(); plt.show()"),
 ("md", "## 3. k-NN on the Lesson 10 flights"),
 ("code", f"wind = np.array({FL['wind']})\ntemp = np.array({FL['temp']})\ny = np.array({FL['y']})\nX = np.c_[wind, temp]; tr, va = np.arange(120), np.arange(120, 200)\nfrom sklearn.neighbors import KNeighborsClassifier\nfor k in [1, 3, 5, 9, 15, 45]:\n    m = KNeighborsClassifier(k).fit(X[tr], y[tr])\n    print(f\"k = {{k:>2}}: training {{m.score(X[tr], y[tr]):.3f}} | validation {{m.score(X[va], y[va]):.4f}}\")\nXb = np.c_[wind * 1000, temp]                 # wind in metres per hour: bad units\nprint(\"k = 9 with wind in m/h:\", KNeighborsClassifier(9).fit(Xb[tr], y[tr]).score(Xb[va], y[va]))\nm5 = KNeighborsClassifier(5).fit(X[tr], y[tr])\ndist, idx = m5.kneighbors([[12, 20]])\nprint(\"new flight (12 km/h, 20 °C): neighbours\", X[tr][idx[0]].tolist(), \"labels\", y[tr][idx[0]].tolist(), \"->\", m5.predict([[12, 20]])[0])"),
 ("md", "## 4. PCA on two thermometers"),
 ("code", "T = np.array([(20, 21), (22, 22), (24, 25), (26, 25), (28, 29)], float)\nTc = T - T.mean(0)\nC = Tc.T @ Tc / (len(T) - 1)\nvals, vecs = np.linalg.eigh(C)              # smallest first\nv1 = vecs[:, -1] * np.sign(vecs[0, -1])     # make the first entry positive\nprint(\"mean:\", T.mean(0), \"\\ncovariance:\\n\", C)\nprint(\"variances along the directions:\", vals[::-1].round(3), \"| kept by the first:\", round(vals[-1] / vals.sum(), 4))\nprint(\"first direction:\", v1.round(4), \"angle\", round(np.degrees(np.arctan2(v1[1], v1[0])), 1), \"degrees\")\nprint(\"one number per reading:\", (Tc @ v1).round(3))\nfrom sklearn.decomposition import PCA\npca = PCA(1).fit(T)\nprint(\"scikit-learn:\", pca.components_.round(4), pca.explained_variance_ratio_.round(4))"),
 ("md", "## 5. A taste of clustered vector search\n\n20,000 random unit vectors in 64 dimensions, grouped into 100 clusters. Search only the 5 nearest clusters and compare with checking every vector."),
 ("code", "import time\nrng = np.random.default_rng(0)\nV = rng.normal(size=(20000, 64)).astype(np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True)\nq = V[123] + 0.1 * rng.normal(size=64).astype(np.float32); q /= np.linalg.norm(q)\nt = time.perf_counter(); exact = np.argsort(-V @ q)[:5]; t_exact = time.perf_counter() - t\nkm = KMeans(100, n_init=1, max_iter=20, random_state=0).fit(V)\ncent = km.cluster_centers_\nt = time.perf_counter()\nnear = np.argsort(-cent @ q)[:5]\ncand = np.where(np.isin(km.labels_, near))[0]\napprox = cand[np.argsort(-V[cand] @ q)[:5]]\nt_ivf = time.perf_counter() - t\nprint(f\"checked {len(cand)} of 20000 vectors | exact top 5 {exact.tolist()} | clustered top 5 {approx.tolist()}\")\nprint(f\"found {len(set(exact) & set(approx))} of the 5 | times: exact {t_exact*1000:.2f} ms, clustered {t_ivf*1000:.2f} ms\")"),
 ("md", "Random vectors are the hardest case for clusters; real embeddings group much better. With so few vectors, plain NumPy is already fast; the saving matters at millions.\n\n## Try changing this\n\n- In section 1, start the centres on C and D instead. Does the answer change?\n- In section 2, leave temperature in degrees (do not divide by 10). Do the clusters still match the three modes?\n- In section 5, search the nearest 1 or 20 clusters. How many of the true top 5 are found?"),
]

F = "../lessons/11-clustering-pca-knn/"
TERMS = [
 dict(id="supervised-learning", name="Supervised learning", also="learning from labelled data", defn="Learning from examples that come with the right answers, such as charges, or failed and not failed.",
      phys="Every lesson from 7 to 10: receipts with prices, motors with outcomes, flights marked fine or not.", first=(F + "#nolabels", "Lesson 11 · 1 No labels"), rel=["unsupervised-learning"]),
 dict(id="unsupervised-learning", name="Unsupervised learning", also="learning from unlabelled data", defn="Finding structure, such as groups or main directions, in examples that have no answers attached.",
      phys="Finding a pump’s operating modes from months of readings nobody labelled.", first=(F + "#nolabels", "Lesson 11 · 1 No labels"), rel=["supervised-learning", "k-means", "pca"]),
 dict(id="cluster", name="Cluster", also="group", defn="A set of examples that are closer to each other than to the examples in other sets.",
      phys="The pump’s idle readings around 1.35 mm/s and 30 °C.", first=(F + "#kmeans", "Lesson 11 · 2 k-means"), rel=["k-means"]),
 dict(id="k-means", name="k-means", also="Lloyd’s algorithm", defn="Clustering by repeating two steps: assign each point to its nearest centre, then move each centre to the average of its points.",
      phys="Three centres settling on the pump’s idle, normal and overloaded modes.", first=(F + "#kmeans", "Lesson 11 · 2 k-means"), rel=["cluster", "inertia", "elbow-method"]),
 dict(id="inertia", name="Inertia", also="within-cluster sum of squares", defn="The total squared distance from each point to the centre of its cluster. k-means lowers it every round.",
      phys="337 with one cluster for the pump, 28.5 with three.", first=(F + "#kmeans", "Lesson 11 · 2 k-means"), rel=["k-means", "elbow-method"]),
 dict(id="elbow-method", name="Elbow method", also="elbow", defn="Choosing the number of clusters by plotting inertia against k and picking the point where the big drops stop.",
      phys="Inertia 337, 110, 28.5, 25.7: the bend is at 3.", first=(F + "#pump", "Lesson 11 · 3 The pump lab"), rel=["k-means", "inertia"]),
 dict(id="k-nearest-neighbours", name="k-nearest neighbours", also="k-NN, kNN", defn="Predicting for a new example from the answers of the k stored examples closest to it, by vote or average.",
      phys="Asking the five past flights with the most similar wind and temperature whether to fly.", first=(F + "#knn", "Lesson 11 · 4 Nearest neighbours"), rel=["norm", "semantic-search"]),
 dict(id="pca", name="Principal component analysis", also="PCA", defn="Finding the directions in which data spreads the most, so it can be described by fewer numbers along the top few.",
      phys="Two thermometers reduced to one number, keeping 98% of their spread.", first=(F + "#pca", "Lesson 11 · 5 PCA"), rel=["projection", "eigenvector", "variance"]),
 dict(id="eigenvector", name="Eigenvector", also="principal direction, eigenvalue", defn="A direction that a matrix only stretches, without turning: C v = λ v. For a covariance matrix, the eigenvectors are PCA’s directions and the eigenvalues λ their variances.",
      phys="(0.711, 0.703) for the thermometers, with variance 19.40.", first=(F + "#pca", "Lesson 11 · 5 PCA"), rel=["pca", "matrix"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l11_yt.py"))
