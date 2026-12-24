"""Lesson 25 · Object detection. Every number recomputed in the notebook; lab data from l25_make_data.py (code in l25_core.py).
Scenes: 32 x 32, 1 to 3 scikit-learn digits at 8 x 8 or 16 x 16, never overlapping; train 6,000, validation 600, test 600 scenes
(test digits drawn from 597 pictures never used in training scenes). Test set: 1,190 digits, 828 small and 362 large.
Detector: 4 x 4 grid, 15 numbers per cell; 61,199 parameters; Adam 1e-3, batch 64, 25 epochs, seed 0 (about 45 s on 4 threads).
Test, score threshold 0.5, NMS 0.5, IoU 0.5: 1,043 found, 104 false alarms, 147 missed: precision 90.9%, recall 87.6%.
Without NMS 111 false alarms. Threshold 0.1: 1,068 / 157 / 122; 0.9: 893 / 36 / 297. mAP at IoU 0.5: 0.889.
Of the 104 false alarms at 0.5, 80 have a good box but the wrong digit. Mean IoU of correct boxes 0.79.
Small digits: 86.1% found with the right digit (93.4% boxed); large: 91.2% (95.9% boxed).
Worked IoU: (2,2)-(10,10) and (6,4)-(14,12): overlap 4 x 6 = 24, union 104, IoU 0.231.
NMS example: A (20,20,60,60) 0.92, B (24,22,64,62) 0.81, D (80,30,110,60) 0.77, C (28,26,68,64) 0.58; IoU(A,B)=0.747, IoU(A,C)=0.535, IoU(A,D)=0.
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 CPU), six runs: file 248,261 bytes;
one picture 32 x 32: 0.36-0.51 ms (1 thread), 0.24-0.32 ms (4); 128 x 128: 3.9-5.3 / 1.5-2.1 ms; 320 x 320: 23-30 / 7.7-9.4 ms;
600 test scenes at once: 146-217 / 44-70 ms."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
DATA = json.load(open(os.path.join(HERE, "l25_data.json")))
CORE = open(os.path.join(HERE, "l25_core.py")).read()
G = "../../glossary/#"
S = []
S.append(dict(id="what", toc="What and where", h2="From “what is it?” to “what is where?”", body=f'''
  <p>The CNN of Lesson 24 looked at a picture and named one digit. A real camera frame holds many things at once: three people, a car, a dog, a road sign. <a href="{G}object-detection">Object detection</a> answers two questions for each of them: what it is, and where it is, as a <a href="{G}bounding-box">bounding box</a> given by its corners (x₀, y₀) and (x₁, y₁).</p>
  <p>To learn this offline with no download, this lesson builds its own task: 32 × 32 scenes holding one to three handwritten digits, small (8 × 8) or large (16 × 16), placed at random. The network must find every digit, box it, and read it. 6,000 scenes train it; the 600 test scenes use digit pictures it has never seen.</p>
  <div class="ex">
   <div><h3>Classification</h3><p>One answer per picture: “a 3”.</p></div>
   <div><h3>Detection</h3><p>A list of answers: “a 3 at (4, 6)–(20, 22), a 7 at (22, 1)–(30, 9)”, each with a score for how sure.</p></div>
   <div><h3>Segmentation</h3><p>An answer for every pixel: next lesson.</p></div>
  </div>'''))

S.append(dict(id="iou", toc="Measuring a box", h2="How good is a box? Intersection over union", body=f'''
  <p>A predicted box is rarely exactly on the object. To decide whether it counts, detection uses <a href="{G}iou">intersection over union</a>, IoU: the area where the two boxes overlap, divided by the area that either one covers. Two identical boxes score 1; boxes that do not touch score 0. A prediction usually counts as a hit when its IoU with a true box of the same class is at least 0.5.</p>
  <h3>Worked example</h3>
  <ul class="work">
   <li>Box A from (2, 2) to (10, 10): 8 × 8 = 64 square pixels. Box B from (6, 4) to (14, 12): also 64.</li>
   <li>Overlap: x from 6 to 10 is 4 wide, y from 4 to 10 is 6 high, so 4 × 6 = <b>24</b>.</li>
   <li>Union: 64 + 64 − 24 = <b>104</b> (the overlap would otherwise be counted twice).</li>
   <li>IoU = 24 ÷ 104 = <b>0.23</b>: far below 0.5, so B is not a hit for A.</li>
  </ul>
  <p>Physically, IoU asks how much of the space the two boxes claim is shared. It punishes a box that is too big just as much as one that is too small or shifted.</p>
  {quizbox("q1")}'''))

S.append(dict(id="grid", toc="A grid detector", h2="A detector is a CNN with a grid of answers", body=f'''
  <p>The detector here is the CNN of Lesson 24 with the last linear layer replaced. Three rounds of convolution and pooling shrink the 32 × 32 scene to a 4 × 4 grid of feature vectors, so each grid cell covers 8 × 8 pixels. A final 1 × 1 convolution gives each cell 15 numbers:</p>
  <ul class="work">
   <li>an <b>objectness</b> score: is the centre of a digit in this cell?</li>
   <li>the <b>box</b>: the centre’s position inside the cell, and the width and height as fractions of the scene;</li>
   <li><b>10 digit scores</b>, turned into chances by softmax.</li>
  </ul>
  <p>The detection score of a cell is objectness × the chance of its best digit. Training uses three losses added together: cross-entropy on objectness for every cell, squared error on the box and cross-entropy on the digit, both only for cells that really hold a digit’s centre.</p>
  <p>It is a single forward pass for the whole picture, which is why detectors of this family run in real time. The design is the one-stage idea behind the open YOLO and SSD families, much simplified.</p>
  {quizbox("q2")}'''))

STEP = stepper_html("nmssteps", "Worked example: non-maximum suppression",
    "Four boxes come out with scores. Three of them sit on the same object. Press Play, or use Back and Next.",
    "Step-through of non-maximum suppression keeping the best box and removing overlapping ones", "0 0 440 230")
S.append(dict(id="nms", toc="Removing duplicates", h2="Cleaning up: thresholds and non-maximum suppression", body=f'''
  <p>A detector proposes far more boxes than there are objects: here, 16 per scene, one per cell, most with tiny scores. Two steps turn them into an answer. First, drop every box below a score threshold. Second, where several boxes of the same class overlap heavily, keep only the best: <a href="{G}non-maximum-suppression">non-maximum suppression</a>, NMS.</p>
  <ol class="work">
   <li>Sort the boxes by score.</li>
   <li>Keep the best one.</li>
   <li>Remove every other box of the same class whose IoU with it is above a limit, often 0.5.</li>
   <li>Repeat with the best box still left.</li>
  </ol>
  {STEP}
  <p>The NMS limit is a trade-off. At 0.5, a second box that overlaps by 0.54 is removed as a duplicate. At 0.6 it would survive, which is right if it is really a second object standing close behind the first, and wrong if it is a duplicate. Crowds of people are the classic hard case.</p>'''))

S.append(dict(id="lab", toc="The detection lab", h2="Try it: thresholds on real detections", body='''
  <p>These are the trained detector’s real outputs on six test scenes. Dashed boxes are the true digits; solid boxes are predictions above the score threshold, labelled with the digit read and the score. Move the threshold and switch NMS on and off. The numbers underneath count the whole test set of 600 scenes and 1,190 digits at your setting.</p>
  <div class="btns" id="dtsc" role="group" aria-label="Test scene"></div>
  <div class="ctl"><label for="dtth">Score threshold</label><input type="range" id="dtth" min="1" max="19" value="10" step="1"><output id="dtthv">0.50</output></div>
  <div class="btns" id="dtnms" role="group" aria-label="Non-maximum suppression"><button data-v="1" aria-pressed="true">NMS on (0.5)</button><button data-v="0" aria-pressed="false">NMS off</button></div>
  <svg id="dt" class="fig2" viewBox="0 0 520 200" role="img" aria-label="A test scene with true and predicted boxes"></svg>
  <div class="res" id="dtres" aria-live="polite"></div>
  <p>Drop the threshold to 0.05 and junk boxes appear in empty cells: more digits found, many more false alarms. Raise it to 0.9 and almost every box shown is right, but more digits are missed. That is the precision and recall trade-off of Lesson 9, now for boxes. NMS removes only a handful here, because each digit falls in one grid cell; detectors that predict several boxes per cell and at several scales rely on it far more.</p>'''))

S.append(dict(id="score", toc="Scoring a detector", h2="Precision, recall and mAP", body=f'''
  <p>On the 600 test scenes, at score threshold 0.5 with NMS:</p>
  <ul class="work">
   <li>1,043 boxes are hits (right digit, IoU at least 0.5), 104 are false alarms, and 147 of the 1,190 digits are missed.</li>
   <li>Precision = 1,043 ÷ (1,043 + 104) = <b>90.9%</b> of the boxes shown are right.</li>
   <li>Recall = 1,043 ÷ 1,190 = <b>87.6%</b> of the digits are found.</li>
  </ul>
  <p>To score a detector without picking one threshold, sweep the threshold from high to low, draw precision against recall, and take the area under that curve: the average precision of one class. Averaged over the ten digits it is the <a href="{G}mean-average-precision">mean average precision</a>, mAP. This detector scores <b>0.889</b> at IoU 0.5. Published detectors report the same number on public benchmarks, often also averaged over stricter IoU limits up to 0.95.</p>
  <p>Looking at the mistakes tells you what to fix. 80 of the 104 false alarms have a good box but the wrong digit, and small digits are found with the right label 86% of the time against 91% for large ones. Finding is not the weak part; reading 8 × 8 digits from a coarse grid is. A finer grid for small objects, which real detectors provide with several feature-map scales, would help most.</p>
  {quizbox("q3")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: cost grows with pixels", body='''
  <div class="note edge">
  <p><b>Measured</b> on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU), six separate runs; the machine is shared, so times spread. The detector is all convolutions, so it accepts pictures of any size; only the grid gets finer.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>picture</th><th>1 thread</th><th>4 threads</th></tr></thead><tbody>
   <tr><td>32 × 32</td><td>0.36 to 0.51 ms</td><td>0.24 to 0.32 ms</td></tr>
   <tr><td>128 × 128 (16 × the pixels)</td><td>3.9 to 5.3 ms</td><td>1.5 to 2.1 ms</td></tr>
   <tr><td>320 × 320 (100 × the pixels)</td><td>23 to 30 ms</td><td>7.7 to 9.4 ms</td></tr>
   <tr><td>600 scenes of 32 × 32 at once</td><td>146 to 217 ms</td><td>44 to 70 ms</td></tr>
  </tbody></table></div>
  <p>The file is 248 KB for 61,199 parameters. Time grows with the number of pixels, though a little less than in proportion here: 100 times the pixels, from 32 × 32 to 320 × 320, took about 60 times as long, because a small input also pays a fixed cost for every layer it passes through. Either way, input size is the first dial on a small device.</p>
  <p>A camera at 30 frames a second leaves 33 ms per frame: at 320 × 320 this small network fits on one core of this machine with little room to spare, and real detectors are far larger. On boards, people shrink the input, run detection on every second or third frame and track boxes in between, and use int8 on a neural accelerator. Measure your own board with the notebook’s timing cell before choosing.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where detectors run, and their licences", body=f'''
  <div class="ex">
   <div><h3>Traffic and parking</h3><p>Counting cars, reading number plates and spotting free bays from a pole-mounted camera, on a small computer beside it.</p></div>
   <div><h3>Drones</h3><p>Finding people for search and rescue, or animals for a wildlife count, onboard, because a radio link is not always there.</p></div>
   <div><h3>Shops and warehouses</h3><p>Shelf gaps, parcels on a belt, safety helmets on a building site.</p></div>
   <div><h3>Open models</h3><p>Pretrained open detectors exist in several families. Check the licence of the code and of the weights before you build on them: the popular Ultralytics YOLO releases are AGPL-3.0, which obliges you to share your own source if you distribute or serve the product, while others, such as the detectors in torchvision (BSD-3-Clause code), are permissive.</p>
  <p>A current detector with permissive weights is <a href="https://github.com/roboflow/rf-detr">RF-DETR</a>: its code and its Nano, Small, Medium and Large detection models (about 30 to 34 million weights) are Apache-2.0, while its smallest three and its two largest detection models are under Roboflow’s own platform licence, which needs a paid add-on for commercial self-hosting. One project, two licences: read the table for the size you pick.</p></div>
  </div>'''))

S.append(dict(id="anchors", toc="Anchors and beyond", num=False, fold=True, h2="Anchors, scales, and detectors without NMS", body=f'''
  <p>This detector allows one object per cell and guesses box sizes from scratch. Real one-stage detectors give each cell several <a href="{G}anchor-box">anchor boxes</a> of set shapes (tall, wide, square) and predict only small corrections to each, which makes learning easier and lets one cell hold a person and the bicycle beside them.</p>
  <p>They also predict from several feature maps: fine grids for small objects, coarse ones for large. Two-stage detectors first propose regions and then classify each one. A newer family, transformer detectors such as DETR, predicts a fixed set of boxes and learns during training not to repeat itself, so it needs no NMS at all (Stage 6).</p>'''))

ROUTE = [("The idea", "Sections 1–2 · what detection answers, and IoU", ["what", "iou"]),
         ("The detector", "Sections 3–4 · a grid of answers, thresholds and NMS", ["grid", "nms"]),
         ("Measure it", "Sections 5–7 · the lab, precision, recall and mAP, the edge corner", ["lab", "score", "edge"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Two boxes of 64 square pixels overlap in 32. What is their IoU?", ["0.5", "0.25", "0.33", "1"], 2, "32 ÷ (64 + 64 − 32) = 32 ÷ 96.",
   ["That divides by one box, not the union.", "That divides by both areas added.", None, "They would have to be identical."]],
  ["A prediction has the right digit but IoU 0.42 with the true box. With the usual 0.5 rule it is…", ["a hit, since the digit is right", "a false alarm and a miss", "ignored when the score is counted", "half a hit, rounded down later"], 1, "Below 0.5 the box is too far off: it is a false alarm, and the digit counts as missed.",
   ["The box is not close enough.", None, "Every shown box is scored.", "Detection counts are whole."]],
 ],
 "q2": [
  ["In the grid detector, which cells learn the box and the digit?", ["Every cell in the grid", "Cells holding a digit’s centre", "Only the top-left cell", "Cells with the brightest pixels"], 1, "Only cells that hold a digit’s centre; other cells only learn that objectness is 0.",
   ["Empty cells have no box to learn.", None, "Each digit has its own cell.", "Brightness is not the rule."]],
  ["Why can this detector run on a 320 × 320 picture though it trained on 32 × 32?", ["It cannot: it needs 32 × 32", "Being all convolutions, its grid grows", "It resizes the picture to 32 × 32", "NMS lets it handle any size"], 1, "Filters slide over any size, so a 320 × 320 input simply gives a 40 × 40 grid.",
   ["It runs; the edge corner measured it.", None, "Nothing is resized.", "NMS is cleanup, not size."]],
 ],
 "q3": [
  ["1,043 hits, 104 false alarms, 1,190 digits. What is the recall?", ["90.9%", "87.6%", "8.7%", "100%"], 1, "Hits ÷ all true digits.",
   ["That is precision.", None, "That is close to the false-alarm share.", "147 were missed."]],
  ["Most false alarms had a good box but the wrong digit. What would help most?", ["A lower score threshold", "Finer features to read small digits", "Turning NMS off completely", "Fewer training scenes"], 1, "Finding works; reading small digits is the weak part, so finer grids or features help most.",
   ["That adds false alarms.", None, "That adds duplicates.", "Less data rarely helps."]],
 ],
 "final": [
  ["What does object detection output for each object?", ["A class only", "A class, a box and a score", "A label for every pixel", "A probability for the whole picture"], 1, "What, where, and how sure.",
   ["That is classification.", None, "That is segmentation.", "That is classification again."]],
  ["Box A (0,0)-(4,4) and box B (2,0)-(6,4). What is their IoU?", ["0.5", "0.33", "0.25", "0.67"], 1, "Overlap 2 × 4 = 8; union 16 + 16 − 8 = 24.",
   ["That divides by one box.", None, "That divides by both boxes added.", "That is too large."]],
  ["What does non-maximum suppression remove?", ["Every box with a low score", "Duplicate boxes", "All boxes except the single best one", "Boxes that touch the picture’s edge"], 1, "Duplicates of the same object: boxes of the same class that overlap a better box by more than a limit.",
   ["That is the score threshold.", None, "Separate objects are kept.", "Position is not the rule."]],
  ["Raising the score threshold from 0.5 to 0.9 on the test set…", ["raises recall and precision", "raises precision, lowers recall", "changes nothing in the counts", "lowers precision and recall"], 1, "Fewer, surer boxes: 36 false alarms but 297 misses.",
   ["Fewer digits are found.", None, "The counts change a lot.", "Precision rises."]],
  ["What is mAP?", ["The mean IoU over every box", "PR-curve area, class-averaged", "The best accuracy at any threshold", "The number of boxes it finds"], 1, "The area under the precision–recall curve, averaged over classes: one number that does not depend on a single threshold.",
   ["IoU is for one box.", None, "Accuracy is for classification.", "Counts are not a score."]],
  ["Why did small 8 × 8 digits do worse than large ones?", ["They were blurred when scaled down", "A coarse 4 × 4 grid holds little detail", "There were far fewer of them", "NMS removed most of them"], 1, "A coarse 4 × 4 grid of features has little detail left to read them; real detectors add fine grids for small objects.",
   ["They were sharp copies.", None, "There were more small ones: 828 against 362.", "NMS removed very few boxes."]],
  ["A 320 × 320 picture took 23 to 30 ms on one core. What does that leave at 30 frames a second?", ["Plenty of time to spare", "Very little: 33 ms a frame", "Nothing; it is far too slow", "It depends on the licence"], 1, "1000 ms ÷ 30 = 33 ms per frame, and a real detector is much bigger.",
   ["A real detector would not fit.", None, "This small one just fits.", "Licences decide use, not speed."]],
  ["Why check the licence of an open detector’s weights as well as its code?", ["Weights are always free to use", "They may have their own terms", "Code never carries a licence", "It only matters for online use"], 1, "The weights can carry their own terms, which may differ from the code’s; both decide what you may do with the product.",
   ["Not always.", None, "Code is licensed too.", "Distribution and serving both count."]],
 ],
}

NMS = r'''
const B=[['A',20,20,60,60,0.92],['B',24,22,64,62,0.81],['D',80,30,110,60,0.77],['C',28,26,68,64,0.58]];
const ST=[['?','?','?','?'],['?','?','?','?'],['keep','?','?','?'],['keep','drop','?','?'],['keep','drop','keep','?'],['keep','drop','keep','drop']];
function draw(st){const s=ST[st],sc=3;let h='';const ox=20,oy=16;
 h+=`<rect x="${ox}" y="${oy}" width="${130*sc/1.0*0.95}" height="${76*sc*0.95}" rx="6" style="fill:var(--bg2);stroke:var(--line)"/>`;
 h+=`<circle cx="${ox+44*sc*0.95}" cy="${oy+42*sc*0.95}" r="${16*sc*0.95}" style="fill:var(--line)"/><rect x="${ox+86*sc*0.95}" y="${oy+34*sc*0.95}" width="${22*sc*0.95}" height="${22*sc*0.95}" style="fill:var(--line)"/>`;
 B.forEach((b,i)=>{const k=s[i];if(k==='drop')return;const [n,x0,y0,x1,y1,p]=b;const X=v=>ox+v*sc*0.95,Y=v=>oy+(v-6)*sc*0.95;
  h+=`<rect x="${X(x0)}" y="${Y(y0)}" width="${(x1-x0)*sc*0.95}" height="${(y1-y0)*sc*0.95}" style="fill:none;stroke:${k==='keep'?'var(--hot)':'var(--acc)'};stroke-width:${k==='keep'?3:1.6};${k==='?'?'stroke-dasharray:5 3':''}"/>`;
  h+=`<text x="${X(x0)+3}" y="${Y(y0)-3}" style="font:700 12px var(--f-mono);fill:${k==='keep'?'var(--hot)':'var(--acc)'}">${n} ${p}</text>`});
 return h}
const SS=[['The raw boxes','A, B and C all cover the round object; D covers the square one.','scores: A 0.92 · B 0.81 · D 0.77 · C 0.58'],
 ['Sort by score','Work from the most confident box down.','order: A, B, D, C'],
 ['Keep A','The best box is always kept.','kept: A'],
 ['Check B against A','They overlap in 1,368 square pixels; IoU 0.75.','<mark>0.75 > 0.5: drop B</mark>, a duplicate'],
 ['Check D against A','No overlap at all; IoU 0.','<mark>keep D</mark>: a different object'],
 ['Check C against A','Overlap 1,088, union 2,032: IoU 0.54.','<mark>0.54 > 0.5: drop C</mark>. With a limit of 0.6 it would have stayed.']];
AM.stepper('nmssteps',{steps:SS,draw});
'''

LAB = "const DS=" + json.dumps(DATA["scenes"]) + ";const DT=" + json.dumps(DATA["table"]) + ";\n" + r'''
const $=id=>document.getElementById(id);let si=0,nmsOn=1;
function iou(a,b){const ix=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0])),iy=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1])),i=ix*iy;return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)}
function nms(d,thr){const k=[];d.slice().sort((a,b)=>b[5]-a[5]).forEach(x=>{if(k.every(y=>y[4]!==x[4]||iou(x,y)<thr))k.push(x)});return k}
function shown(sc,th){let d=sc.pred.filter(p=>p[5]>=th);return nmsOn?nms(d,0.5):d}
function score(dets,gt){const used=new Set();let tp=0,fp=0;const ok=[];dets.slice().sort((a,b)=>b[5]-a[5]).forEach(d=>{let best=0,bi=-1;gt.forEach((g,n)=>{if(used.has(n)||g[4]!==d[4])return;const v=iou(d,g);if(v>best){best=v;bi=n}});if(best>=0.5){tp++;used.add(bi);ok.push(d)}else fp++});return {tp,fp,fn:gt.length-used.size,ok}}
$('dtsc').innerHTML=DS.map((s,i)=>`<button data-i="${i}" aria-pressed="${i===si}">Scene ${i+1}</button>`).join('');
$('dtsc').querySelectorAll('button').forEach(b=>b.onclick=()=>{si=+b.dataset.i;$('dtsc').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
$('dtnms').querySelectorAll('button').forEach(b=>b.onclick=()=>{nmsOn=+b.dataset.v;$('dtnms').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
$('dtth').oninput=draw;
function draw(){const th=(+$('dtth').value)*0.05,sc=DS[si];$('dtthv').textContent=th.toFixed(2);const z=5.6,ox=14,oy=10;let h='';
 sc.px.forEach((row,r)=>row.forEach((v,c)=>{if(v>0)h+=`<rect x="${(ox+c*z).toFixed(1)}" y="${(oy+r*z).toFixed(1)}" width="${z.toFixed(1)}" height="${z.toFixed(1)}" style="fill:var(--ink);fill-opacity:${(v/255).toFixed(2)}"/>`}));
 h+=`<rect x="${ox}" y="${oy}" width="${32*z}" height="${32*z}" style="fill:none;stroke:var(--line)"/>`;
 sc.gt.forEach(g=>h+=`<rect x="${ox+g[0]*z}" y="${oy+g[1]*z}" width="${(g[2]-g[0])*z}" height="${(g[3]-g[1])*z}" style="fill:none;stroke:var(--mute);stroke-width:1.5;stroke-dasharray:4 3"/>`);
 const d=shown(sc,th),s=score(d,sc.gt);
 d.forEach(p=>{const good=s.ok.includes(p);h+=`<rect x="${(ox+p[0]*z).toFixed(1)}" y="${(oy+p[1]*z).toFixed(1)}" width="${((p[2]-p[0])*z).toFixed(1)}" height="${((p[3]-p[1])*z).toFixed(1)}" style="fill:none;stroke:${good?'var(--hot)':'var(--acc)'};stroke-width:2.2"/><text x="${(ox+p[0]*z+2).toFixed(1)}" y="${(oy+p[1]*z+11).toFixed(1)}" style="font:700 12px var(--f-mono);fill:${good?'var(--hot)':'var(--acc)'}">${p[4]} ${p[5].toFixed(2)}</text>`});
 const lx=220;h+=`<text x="${lx}" y="30" style="font:700 12.5px var(--f-body);fill:var(--ink)">This scene</text>`;
 h+=`<text x="${lx}" y="52" style="font:500 12px var(--f-body);fill:var(--mute)">true digits: ${sc.gt.map(g=>g[4]).join(', ')}</text>`;
 h+=`<text x="${lx}" y="72" style="font:500 12px var(--f-body);fill:var(--hot)">hits: ${s.tp}</text><text x="${lx}" y="92" style="font:500 12px var(--f-body);fill:var(--acc)">false alarms: ${s.fp}</text><text x="${lx}" y="112" style="font:500 12px var(--f-body);fill:var(--mute)">missed: ${s.fn}</text>`;
 h+=`<text x="${lx}" y="148" style="font:500 12px var(--f-body);fill:var(--mute)">dashed: true box · red: hit · blue: false alarm</text>`;
 $('dt').innerHTML=h;
 const row=DT.find(r=>Math.abs(r[0]-th)<1e-6&&r[1]===nmsOn),[_,__,tp,fp,fn]=row;
 $('dtres').innerHTML=`<div><span>Whole test set: hits · false alarms · missed</span><b class="num">${tp.toLocaleString('en')} · ${fp} · ${fn}</b></div><div><span>Precision</span><b class="num">${(100*tp/(tp+fp)).toFixed(1)}%</b></div><div><span>Recall</span><b class="num">${(100*tp/(tp+fn)).toFixed(1)}%</b></div>`}
draw();
'''

SETUP_MD = ("## 0. Setup\n\nThis notebook needs PyTorch and scikit-learn. Colab has both. On your own computer, install them once (see the lesson page for the offline way). "
            "The scenes are built from the digits inside scikit-learn, so nothing is downloaded. The in-browser lab cannot run PyTorch; the next cell says so if you try.")
SETUP = '''import sys
if sys.platform == "emscripten":
    raise SystemExit("PyTorch does not run in the in-browser lab. Open this notebook in Colab or on your own computer.")
import torch, numpy as np, platform, time, os, tempfile
import matplotlib.pyplot as plt, matplotlib.patches as patches
torch.set_num_threads(max(1, torch.get_num_threads()))
print("PyTorch", torch.__version__, "| threads", torch.get_num_threads(), "| machine:", platform.machine(), platform.processor() or "")'''

_core = CORE.split("def detector():")
CORE_DATA, CORE_REST = _core[0], "def detector():" + _core[1]
CORE_MODEL, CORE_EVAL = CORE_REST.split("def decode(out):")
CORE_EVAL = "def decode(out):" + CORE_EVAL
CORE_EVAL, CORE_TRAIN = CORE_EVAL.split("def train_detector(")
CORE_TRAIN = "def train_detector(" + CORE_TRAIN

LESSON = dict(
    num=25, slug="25-detection", stage=5, stage_name="Vision, sequences and speech", concept="detect",
    title="Object detection: what is where", short="Object detection",
    lede="Find every object in a picture, draw a box round it and name it. You will score boxes with intersection over union, see how a CNN becomes a grid of answers, clean up duplicates with non-maximum suppression, train a small detector offline on scenes of handwritten digits, and measure its precision, recall, mAP and speed.",
    minutes=55, needs="needs Lesson 24",
    sections=S, route=ROUTE, quiz=QUIZ, js=[NMS, LAB], browser=False,
    notebook="lesson-25-detection.ipynb",
    nb_intro="Now type it yourself. The notebook builds the digit scenes, computes IoU and NMS by hand, trains the grid detector, sweeps the score threshold with and without NMS, computes mAP, looks at which digits it misses, draws its boxes, and times it on pictures of three sizes.",
    nb_note="This notebook needs PyTorch and scikit-learn, so it runs in Colab or on your own computer, not in the in-browser lab. It needs no internet once they are installed: the scenes are made from the digits inside scikit-learn. Training takes about a minute on a laptop processor. For a CPU-only PyTorch, which is much smaller, add <code>--index-url https://download.pytorch.org/whl/cpu</code> when you install torch.",
    pip="torch scikit-learn numpy matplotlib jupyterlab", nb_setup_md=SETUP_MD, nb_setup=SETUP,
    keyterms=[("object-detection", "object detection"), ("bounding-box", "bounding box"), ("iou", "IoU"), ("non-maximum-suppression", "non-maximum suppression"), ("mean-average-precision", "mAP"), ("anchor-box", "anchor box")],
    prev=("Lesson 24 · Convolutional networks", "Filters that slide.", "../24-cnn/"),
    next=("Lesson 26 · Segmentation", "A label for every pixel.", "../26-segmentation/"),
    next_text="Next, Lesson 26: segmentation, where the network labels every pixel instead of drawing boxes, by shrinking the picture to understand it and growing it back to point.",
    read='<a href="../../sources/#src-d2l">Dive into Deep Learning</a>, Computer Vision chapter, sections on object detection and bounding boxes, anchor boxes, multiscale object detection and single-shot multibox detection. Free; read them after the lesson.',
)

CHEAT = dict(
    lede="Boxes and IoU, the grid detector, thresholds and non-maximum suppression, precision, recall and mAP, and what detection costs. Prints on one sheet.",
    key_aria="IoU equals the area of overlap divided by the area of union",
    key=[(None, "IoU", "Box agreement", "1 identical, 0 apart"), ("=", "overlap ÷ union", "Areas", "hit if ≥ 0.5 and same class")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#object-detection">Detection</a> outputs a class, a <a href="../../../glossary/#bounding-box">box</a> and a score for every object. A CNN predicts a grid of candidates in one pass; a score threshold and <a href="../../../glossary/#non-maximum-suppression">NMS</a> turn them into the answer.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>IoU example</td><td class="eq">24 ÷ 104 = 0.23</td></tr><tr><td>NMS: A vs B</td><td class="eq">0.75 → drop B</td></tr><tr><td>NMS: A vs C</td><td class="eq">0.54 → drop C</td></tr><tr><td>Grid cell output</td><td class="eq">1 + 4 + 10 numbers</td></tr></table>'),
     dict(h="Digit scenes, test set", body='<table><tr><td>Threshold 0.5</td><td class="eq">1,043 hits · 104 false · 147 missed</td></tr><tr><td>Precision · recall</td><td class="eq">90.9% · 87.6%</td></tr><tr><td>Threshold 0.9</td><td class="eq">36 false · 297 missed</td></tr><tr><td>mAP at IoU 0.5</td><td class="eq">0.889</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz, 1 thread: 32 × 32 in 0.36 to 0.51 ms, 320 × 320 in 23 to 30 ms.</li><li>Time grows with pixels: input size is the first dial.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>A hit needs the right class and IoU ≥ 0.5.</li><li>NMS limit: too low merges neighbours, too high keeps duplicates.</li><li>Check the licence of code and weights.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def iou(a, b):\n    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))\n    inter = ix * iy\n    return inter / (area(a) + area(b) - inter)\nkeep = []\nfor d in sorted(dets, key=lambda d: -d.score):           # non-maximum suppression\n    if all(d.cls != k.cls or iou(d, k) < 0.5 for k in keep): keep.append(d)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch and scikit-learn, so use Colab or your own computer; it needs no internet. "
          "It follows the lesson: the scenes, IoU and NMS by hand, the grid detector, training, thresholds, mAP, mistakes, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The digit scenes\n\n32 × 32 pictures with 1 to 3 digits, small or large, never overlapping. Test scenes use digit pictures that training scenes never use."),
 ("code", CORE_DATA.strip() + "\nprint(\"scenes: training\", len(Xtr), \"| validation\", len(Xva), \"| test\", len(Xte), \"| digits in test scenes:\", sum(len(b) for b in Bte))\nfig, ax = plt.subplots(1, 6, figsize=(10, 2))\nfor a, k in zip(ax, range(6)):\n    a.imshow(Xte[k, 0], cmap=\"gray_r\")\n    for x0, y0, x1, y1, c in Bte[k]:\n        a.add_patch(patches.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec=\"tab:red\")); a.text(x0, y0 - 1, c, color=\"tab:red\", fontsize=8)\n    a.axis(\"off\")\nplt.show()"),
 ("md", "## 2. IoU and NMS, by hand"),
 ("code", "def iou(a, b):\n    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy\n    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)\n\ndef nms(dets, thr):\n    keep = []\n    for d in sorted(dets, key=lambda t: -t[5]):\n        if all(d[4] != k[4] or iou(d, k) < thr for k in keep): keep.append(d)\n    return keep\n\nprint(f\"worked example: IoU = {iou((2, 2, 10, 10, 0), (6, 4, 14, 12, 0)):.3f}\")\nA, B, D, C = (20, 20, 60, 60, 0, 0.92), (24, 22, 64, 62, 0, 0.81), (80, 30, 110, 60, 0, 0.77), (28, 26, 68, 64, 0, 0.58)\nprint(f\"IoU(A,B) {iou(A, B):.3f} | IoU(A,C) {iou(A, C):.3f} | IoU(A,D) {iou(A, D):.3f}\")\nprint(\"kept at 0.5:\", [n for n, b in zip('ABDC', (A, B, D, C)) if b in nms([A, B, D, C], 0.5)])\nprint(\"kept at 0.6:\", [n for n, b in zip('ABDC', (A, B, D, C)) if b in nms([A, B, D, C], 0.6)])"),
 ("md", "## 3. The grid detector and its loss\n\nThree rounds of convolution and pooling take 32 × 32 to a 4 × 4 grid; a 1 × 1 convolution gives each cell 15 numbers."),
 ("code", "import torch.nn as nn, torch.nn.functional as F\n" + CORE_MODEL.strip() + "\nm = detector()\nprint(\"output for one scene:\", tuple(m(Xte[:1]).shape), \"| parameters:\", sum(p.numel() for p in m.parameters()))"),
 ("md", "## 4. Decode, count and score"),
 ("code", CORE_EVAL.strip()),
 ("md", "## 5. Train it\n\nAdam, learning rate 0.001, batch 64, 25 epochs. Validation counts every 5 epochs: epoch, last batch loss, hits, false alarms, missed. About a minute on a laptop processor."),
 ("code", CORE_TRAIN.strip() + "\nt0 = time.time(); model, log = train_detector(); model.eval()\nfor row in log: print(row)\nprint(f\"trained in {time.time() - t0:.0f} s\")"),
 ("md", "## 6. Thresholds, NMS and mAP on the test set"),
 ("code", "with torch.no_grad():\n    P = decode(model(Xte))\nfor conf in [0.1, 0.3, 0.5, 0.7, 0.9]:\n    tp, fp, fn = count(P, Bte, conf, 0.5); tp2, fp2, fn2 = count(P, Bte, conf, None)\n    print(f\"threshold {conf}: hits {tp}, false alarms {fp} ({fp2} without NMS), missed {fn} | precision {tp / (tp + fp):.1%} recall {tp / (tp + fn):.1%}\")\nprint(\"mAP at IoU 0.5:\", mean_ap(P, Bte))"),
 ("md", "## 7. Where it goes wrong"),
 ("code", "wrong_digit = 0; ious = []\nfor preds, gt in zip(P, Bte):\n    for d in nms([t for t in preds if t[5] >= 0.5], 0.5):\n        best = max(gt, key=lambda g: iou(d, g)); v = iou(d, best)\n        if v >= 0.5 and best[4] == d[4]: ious.append(v)\n        elif v >= 0.5: wrong_digit += 1\nprint(f\"false alarms with a good box but the wrong digit: {wrong_digit} | mean IoU of hits {np.mean(ious):.2f}\")\nfor size in (8, 16):\n    tot = right = boxed = 0\n    for preds, gt in zip(P, Bte):\n        dets = nms([t for t in preds if t[5] >= 0.5], 0.5)\n        for g in gt:\n            if g[2] - g[0] != size: continue\n            tot += 1; right += any(iou(d, g) >= 0.5 and d[4] == g[4] for d in dets); boxed += any(iou(d, g) >= 0.5 for d in dets)\n    print(f\"{size} x {size} digits: {tot} | found and read right {right / tot:.1%} | boxed, any digit {boxed / tot:.1%}\")\nfig, ax = plt.subplots(1, 6, figsize=(10, 2))\nfor a, k in zip(ax, range(6)):\n    a.imshow(Xte[k, 0], cmap=\"gray_r\")\n    for x0, y0, x1, y1, c, s in nms([t for t in P[k] if t[5] >= 0.5], 0.5):\n        a.add_patch(patches.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec=\"tab:blue\")); a.text(x0, y0 - 1, f\"{c} {s:.2f}\", color=\"tab:blue\", fontsize=7)\n    a.axis(\"off\")\nplt.suptitle(\"predictions at threshold 0.5 with NMS\", fontsize=9); plt.show()"),
 ("md", "## 8. Edge corner: cost against picture size\n\nThe lesson’s numbers come from the course machine. These are yours."),
 ("code", "def median_time(f, n):\n    for _ in range(10): f()\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\npath = os.path.join(tempfile.gettempdir(), \"l25.pt\"); torch.save(model.state_dict(), path)\nprint(\"file:\", os.path.getsize(path), \"bytes\")\nfor threads in sorted({1, torch.get_num_threads()}):\n    torch.set_num_threads(threads)\n    with torch.inference_mode():\n        for size in (32, 128, 320):\n            x = torch.rand(1, 1, size, size)\n            print(f\"{threads} thread(s), {size} x {size}: {median_time(lambda: model(x), 100 if size < 320 else 30) * 1e3:.2f} ms, grid {tuple(model(x).shape[2:])}\")\n        print(f\"{threads} thread(s), all {len(Xte)} test scenes at once: {median_time(lambda: model(Xte), 20) * 1e3:.1f} ms\")"),
 ("md", "## Try changing this\n\n- Remove the third pooling layer so the grid is 8 × 8 (each cell 4 × 4 pixels). Do small digits get read better?\n- Train for 10 epochs instead of 25. How much does mAP drop?\n- Allow digits to overlap in the scenes. What happens to recall when two centres fall in the same cell?"),
]

F = "../lessons/25-detection/"
TERMS = [
 dict(id="object-detection", name="Object detection", also="detection, detector", defn="Finding every object of interest in a picture and giving, for each, its class, a bounding box and a confidence score.",
      phys="A small detector found 1,043 of 1,190 handwritten digits in 600 test scenes with 104 false alarms.", first=(F + "#what", "Lesson 25 · 1 What and where"), rel=["bounding-box", "iou", "non-maximum-suppression"]),
 dict(id="bounding-box", name="Bounding box", also="box, bbox", defn="The smallest upright rectangle round an object, given by two corners (x₀, y₀) and (x₁, y₁), or by a centre, width and height.",
      phys="A large digit fills a 16 × 16 box in a 32 × 32 scene.", first=(F + "#what", "Lesson 25 · 1 What and where"), rel=["object-detection", "iou"]),
 dict(id="iou", name="IoU (intersection over union)", also="Jaccard index", defn="The area two shapes share divided by the area either covers. 1 means identical, 0 means no overlap. In detection a box usually counts as right when its IoU with a true box of the same class is at least 0.5.",
      phys="Two 8 × 8 boxes overlapping in 24 square pixels: 24 ÷ 104 = 0.23.", first=(F + "#iou", "Lesson 25 · 2 Measuring a box"), rel=["bounding-box", "non-maximum-suppression"]),
 dict(id="non-maximum-suppression", name="Non-maximum suppression", also="NMS", defn="Removing duplicate detections: keep the highest-scoring box, drop other boxes of the same class that overlap it by more than an IoU limit, and repeat.",
      phys="Three boxes on one object become one; a box on a separate object survives.", first=(F + "#nms", "Lesson 25 · 4 Removing duplicates"), rel=["iou", "object-detection"]),
 dict(id="mean-average-precision", name="Mean average precision", also="mAP, mAP@0.5", defn="The usual single score for a detector: for each class, the area under its precision–recall curve as the score threshold is swept; then the mean over classes. Often reported at IoU 0.5 and averaged over stricter limits.",
      phys="The digit detector scores 0.889 at IoU 0.5.", first=(F + "#score", "Lesson 25 · 6 Scoring a detector"), rel=["precision", "recall", "object-detection"]),
 dict(id="anchor-box", name="Anchor box", also="anchor, prior box", defn="A box of set size and shape attached to each grid cell; the detector predicts small corrections to it instead of a box from scratch. Several anchors per cell let one cell hold more than one object.",
      phys="Tall anchors suit people, wide ones suit cars.", first=(F + "#anchors", "Lesson 25 · Anchors and beyond"), rel=["object-detection", "bounding-box"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l25_yt.py"))
