"""Lesson 24 · Convolutional networks. Every number recomputed in the notebook; lab data from l24_make_data.py.
Data: scikit-learn digits (bundled, no download), 8 x 8 pictures, the Lesson 22 split 1,078 / 359 / 360 (random_state 0, stratified).
Recipe for both models: Adam lr 0.01, batch 32, 30 epochs, seed 0, best validation epoch kept.
MLP 64-64-10: 4,810 parameters, val 98.1% (epoch 22), test 97.2%; 3 seeds test 96.4-97.2%.
CNN conv(1->8,3x3,pad 1) ReLU maxpool 2, conv(8->16,3x3,pad 1) ReLU maxpool 2, linear 64->10: 80 + 1,168 + 650 = 1,898 parameters,
val 98.9% (epoch 16), test 98.3%; 3 seeds test 97.5-98.3%.
Test pictures shifted 1 pixel (mean of right, left, down, up, zero fill): MLP 46.0% (3 seeds 46-47%), CNN 65.3% (3 seeds 60-65%). 2 pixels: MLP 12.4%, CNN 23.1%.
Trained with random 1-pixel shifts: MLP test 92.2%, shifted 92.4%; CNN test 96.7%, shifted 93.4%.
Worked convolution: 5 x 5 picture with a bright bar in columns 3-4, filter [-1 0 1] in every row: output rows 3, 3, -3.
Multiply-adds per picture: MLP 4,736; CNN 4,608 + 18,432 + 640 = 23,680.
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 CPU), twelve runs, 1 thread:
one picture MLP 15-24 us, CNN 42-65 us; 360 pictures MLP 57-94 us, CNN 2.1-2.8 ms (4 threads 0.75-1.2 ms). Files 21,429 and 10,341 bytes."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

DATA = json.load(open(os.path.join(os.path.dirname(__file__), "l24_data.json")))
G = "../../glossary/#"
S = []
S.append(dict(id="grid", toc="A picture is a grid", h2="A picture is a grid, not a list", body=f'''
  <p>The digit reader of Lesson 22 flattened each 8 × 8 picture into a list of 64 numbers. Every hidden neuron had its own weight for every pixel, so it had no idea that pixel 10 sits right next to pixel 11, or that a stroke looks the same wherever it is drawn. Two measurements show what that costs.</p>
  <div class="ex">
   <div><h3>It breaks when the digit moves</h3><p>Move every test digit by one pixel, up, down, left or right. The Lesson 22 network falls from 97.2% to <b>46%</b> correct. To it, a shifted 3 is a new pattern of 64 numbers.</p></div>
   <div><h3>It does not grow to photos</h3><p>A small colour photo of 224 × 224 pixels is 150,528 numbers. A first layer of 1,000 neurons would need <b>150.5 million</b> weights, before the network has learned anything.</p></div>
  </div>
  <p>A <a href="{G}convolutional-network">convolutional network</a>, or CNN, fixes both by building in two facts about pictures: what matters is local (a stroke is a few neighbouring pixels), and the same pattern can appear anywhere.</p>'''))

STEP = stepper_html("convsteps", "Worked example: sliding one filter",
    "A 5 × 5 picture with a bright vertical bar, and a 3 × 3 filter that looks for brightness rising from left to right. Press Play, or use Back and Next.",
    "Step-through of a 3 by 3 filter sliding across a 5 by 5 picture and filling a 3 by 3 output", "0 0 440 230")
S.append(dict(id="conv", toc="Convolution", h2="Convolution: one small filter, slid everywhere", body=f'''
  <p>A <a href="{G}convolution">convolution</a> takes a small grid of weights, the <a href="{G}conv-filter">filter</a> (also called a kernel), lays it over one patch of the picture, multiplies each weight by the pixel under it and adds them up. That one number says how strongly the patch looks like the filter. Then the filter slides one pixel along and does it again, until it has visited every position. The grid of answers is a <a href="{G}feature-map">feature map</a>.</p>
  <p>It is the dot product of Lesson 1 once more: the patch and the filter are two vectors of 9 numbers, and the answer is large when they point the same way.</p>
  <h3>Worked example: finding a vertical edge</h3>
  <ul class="work">
   <li>Picture: every row is 0, 0, 1, 1, 0, a bright bar in columns 3 and 4.</li>
   <li>Filter: every row is −1, 0, 1. It subtracts the left column and adds the right one.</li>
   <li>Top-left patch, columns 1 to 3: each row gives −1 × 0 + 0 × 0 + 1 × 1 = 1, and three rows give <b>3</b>.</li>
   <li>Next patch, columns 2 to 4: −1 × 0 + 0 × 1 + 1 × 1 = 1 per row, so <b>3</b> again.</li>
   <li>Last patch, columns 3 to 5: −1 × 1 + 0 × 1 + 1 × 0 = −1 per row, so <b>−3</b>: brightness falling, the bar’s right edge.</li>
  </ul>
  {STEP}
  <p>Two things make this cheap and robust. The same 9 weights are used at every position, which is called <a href="{G}weight-sharing">weight sharing</a>, so a filter that finds an edge in one corner finds it everywhere. And each output looks at only 9 pixels, not all of them. One detail of naming: deep learning libraries do not flip the filter before sliding it, as the mathematical convolution does. Strictly it is cross-correlation, but everyone calls it convolution.</p>
  {quizbox("q1")}'''))

S.append(dict(id="lab", toc="The filter lab", h2="Try it: filters on real digits", body='''
  <p>Pick a digit from the test set and a filter. The left grid is the picture (brightness 0 to 1), the middle shows the filter’s nine weights, and the right grid is the feature map: red where the filter answers strongly positive, blue where it answers negative. The last eight filters are the ones the small CNN in section 5 actually learned in its first layer, with nobody telling it what to look for.</p>
  <div class="btns" id="cvdig" role="group" aria-label="Test digit"></div>
  <div class="btns" id="cvfil" role="group" aria-label="Filter"></div>
  <div class="btns" id="cvrelu" role="group" aria-label="After the filter"><button data-r="0" aria-pressed="true">Raw output</button><button data-r="1" aria-pressed="false">After ReLU</button></div>
  <svg id="cv" class="fig2" viewBox="0 0 520 210" role="img" aria-label="Picture, filter and feature map"></svg>
  <div class="res" id="cvres" aria-live="polite"></div>
  <p>The vertical-edge filter lights up the left side of strokes and goes negative on their right side; the horizontal one does the same for tops and bottoms. The blur averages each pixel with its neighbours. Several learned filters turn out to be edge finders at different angles, which is what the first layer of almost every image network learns, from digits to photos. After ReLU only the positive answers are kept, as in the network itself.</p>'''))

S.append(dict(id="sizes", toc="Sizes and pooling", h2="Channels, padding and pooling", body=f'''
  <p>A real convolution layer runs many filters side by side, one feature map each. Eight filters on the digit make 8 maps, or 8 <em>channels</em>. The next layer’s filters then look at all 8 maps at once: each is 3 × 3 × 8 weights. The parameter count of a convolution layer is filter height × width × input channels × output channels, plus one bias per output channel.</p>
  <h3>Worked example: sizes through the digit CNN</h3>
  <ul class="work">
   <li>Output size = (n + 2p − k) ÷ s + 1, with n the input size, k the filter size, p the <a href="{G}padding">padding</a> (zeros added round the edge) and s the stride (how far the filter jumps). With n = 8, k = 3, p = 1, s = 1: (8 + 2 − 3) ÷ 1 + 1 = 8. Padding 1 keeps the size.</li>
   <li>Layer 1: 8 filters of 3 × 3 × 1: 3 × 3 × 1 × 8 + 8 = <b>80</b> parameters, output 8 maps of 8 × 8.</li>
   <li><a href="{G}pooling">Max pooling</a> 2 × 2 keeps the largest value of each 2 × 2 block: 8 maps of 4 × 4.</li>
   <li>Layer 2: 16 filters of 3 × 3 × 8: 3 × 3 × 8 × 16 + 16 = <b>1,168</b> parameters, then pooling: 16 maps of 2 × 2 = 64 numbers.</li>
   <li>A linear layer turns those 64 numbers into 10 digit scores: 64 × 10 + 10 = 650. Total <b>1,898</b>, fewer than half the MLP’s 4,810.</li>
  </ul>
  <p>Pooling does two jobs. It shrinks the maps, so later layers are cheaper, and it forgets exactly where in each block the strongest answer was, which buys a little tolerance to small shifts.</p>
  <p>Stacking also widens what each neuron sees, its <a href="{G}receptive-field">receptive field</a>: a layer-1 output sees 3 × 3 pixels, after pooling one value covers 4 × 4, and a layer-2 output sees 8 × 8, the whole digit. Early layers see edges; later layers see strokes and loops built from them.</p>
  {quizbox("q2")}'''))

S.append(dict(id="cnn", toc="A CNN on the digits", h2="The CNN against the MLP, measured", body=f'''
  <p>Same digits, same split, same recipe for both (Adam, learning rate 0.01, 30 epochs, best validation epoch kept), on the course machine:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>model</th><th>parameters</th><th>test</th><th>test, shifted 1 pixel</th><th>trained with shifts: test · shifted</th></tr></thead><tbody>
   <tr><td>MLP (Lesson 22)</td><td>4,810</td><td>97.2%</td><td>46%</td><td>92.2% · 92.4%</td></tr>
   <tr><td>CNN</td><td>1,898</td><td>98.3%</td><td>65%</td><td>96.7% · 93.4%</td></tr>
  </tbody></table></div>
  <p>With fewer than half the parameters the CNN is a point more accurate (over three seeds, 97.5 to 98.3% against 96.4 to 97.2%). On shifted digits it holds up better, but it still drops a lot. That is honest and worth understanding: convolution itself moves its answer along with the picture, but these 8 × 8 digits fill their whole frame, so a shift pushes strokes off the edge, and the last linear layer still cares where things are.</p>
  <p>The cure is <a href="{G}data-augmentation">data augmentation</a>: train on randomly shifted copies, so the network sees the variation it must tolerate. Both models then cope with shifts, and the CNN keeps a clear lead, 96.7% against 92.2% on the normal test pictures.</p>
  <p>The lesson for your own data: build in what you know about it (local patterns, the same pattern anywhere) and show it the variations you expect (shifts, lighting, rotation, noise).</p>
  {quizbox("q3")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: fewer weights, more arithmetic", body='''
  <div class="note edge">
  <p><b>Measured</b> on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU), twelve separate runs, which spread because the machine is shared:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>MLP</th><th>CNN</th></tr></thead><tbody>
   <tr><td>parameters · file</td><td>4,810 · 21 KB</td><td>1,898 · 10 KB</td></tr>
   <tr><td>multiply-adds per picture</td><td>4,736</td><td>23,680</td></tr>
   <tr><td>one picture, 1 thread</td><td>15 to 24 µs</td><td>42 to 65 µs</td></tr>
   <tr><td>all 360 test pictures, 1 thread</td><td>57 to 94 µs</td><td>2.1 to 2.8 ms</td></tr>
   <tr><td>all 360, 4 threads</td><td>about the same</td><td>0.75 to 1.2 ms</td></tr>
  </tbody></table></div>
  <p>The CNN is half the size but does five times the arithmetic, because each filter is reused at every position. Memory and compute are different budgets: a microcontroller may have room for the weights and still be too slow.</p>
  <p>Measured, one picture takes about three times as long through the CNN, and a batch of 360 takes 20 to 50 times as long, because convolutions on tiny 8 × 8 pictures spend much of their time on bookkeeping rather than arithmetic.</p>
  <p>Phone and board chips often have units built for convolutions in int8 (Lesson 23), and networks designed for them, such as MobileNet, cut the arithmetic with the trick in the last section. Run the notebook’s timing cell on your own board.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where convolutions see", body='''
  <div class="ex">
   <div><h3>Phone cameras</h3><p>Face finding, portrait blur and scene detection run small CNNs on the phone’s own chip, many times a second.</p></div>
   <div><h3>Factory inspection</h3><p>A camera over a conveyor belt flags scratched parts or bad solder joints; the defects are local patterns, which is exactly what filters find.</p></div>
   <div><h3>Medical scans</h3><p>CNNs mark suspicious regions in X-rays and skin photos for a doctor to check.</p></div>
   <div><h3>Drones and robots</h3><p>An onboard CNN finds obstacles, landing pads or people from the camera, with no link to a server (Stage 8).</p></div>
  </div>'''))

S.append(dict(id="depthwise", toc="Cheaper convolutions", num=False, fold=True, h2="Depthwise separable convolutions", body='''
  <p>A normal 3 × 3 layer from 64 channels to 64 channels has 3 × 3 × 64 × 64 = 36,864 weights, and does that many multiply-adds at every position. MobileNet splits it in two. First a depthwise step: one 3 × 3 filter per channel, each looking only at its own channel, 3 × 3 × 64 = 576 weights.</p>
  <p>Then a pointwise step: a 1 × 1 convolution that mixes the 64 channels into 64 new ones, 64 × 64 = 4,096 weights. Together 4,672, about eight times fewer weights and multiply-adds, usually for a small loss in accuracy. It is the main reason image networks run on phones and small boards.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · why grids need a new layer, and convolution by hand", ["grid", "conv"]),
         ("See it", "Section 3 · real filters on real digits", ["lab"]),
         ("Build a CNN", "Sections 4–6 · sizes and pooling, the measured comparison, the edge corner", ["sizes", "cnn", "edge"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A 3 × 3 filter of all −1, 0, 1 rows sits on a patch whose rows are all 1, 1, 0. What does it output?", ["3", "0", "−3", "−9"], 2, "Each row gives −1 + 0 + 0 = −1; three rows give −3.",
   ["That is brightness rising; here it falls.", "The left and right columns differ.", None, "That would need all nine products to be −1."]],
  ["What does weight sharing mean in a convolution layer?", ["Two layers use the same weights", "One filter used at every position", "Weights are copied between networks", "Every weight in the filter is equal"], 1, "The same small filter is used at every position of the picture: that is why an edge filter finds edges everywhere.",
   ["Each layer has its own filters.", None, "That is transfer learning, later.", "The nine weights differ."]],
 ],
 "q2": [
  ["An 8 × 8 input, 3 × 3 filter, padding 1, stride 1. What size is the output?", ["6 × 6", "8 × 8", "10 × 10", "4 × 4"], 1, "(8 + 2 − 3) ÷ 1 + 1 = 8.",
   ["That is without padding.", None, "Padding does not make it bigger than the input here.", "That is after pooling."]],
  ["How many parameters does a 3 × 3 convolution from 8 channels to 16 channels have?", ["144", "1,152", "1,168", "9"], 2, "3 × 3 × 8 × 16 weights plus 16 biases.",
   ["That leaves out the input channels.", "That leaves out the biases.", None, "That is one filter for one channel."]],
 ],
 "q3": [
  ["The CNN dropped from 98.3% to 65% on digits shifted one pixel. What helped most?", ["Training for more epochs", "Training on shifted copies", "A much bigger learning rate", "Removing the pooling layers"], 1, "Training on randomly shifted copies (data augmentation): the network must see the variation it is meant to tolerate.",
   ["The best epoch was already kept.", None, "That changes how fast it learns, not what.", "Pooling helps a little with shifts."]],
  ["Why did the CNN beat the MLP with fewer parameters?", ["It trained for more epochs", "It assumes local, anywhere patterns", "It used a different optimiser", "It saw more training pictures"], 1, "It builds in that patterns are local and can appear anywhere; those facts are true of pictures, so fewer weights are wasted.",
   ["Both trained 30 epochs.", None, "Both used Adam 0.01.", "Both used the same 1,078."]],
 ],
 "final": [
  ["What is a feature map?", ["The list of features in a dataset", "A filter’s answers at each position", "A map of the network’s layers", "The filter’s nine weights"], 1, "The grid of a filter’s answers at every position: one feature map per filter.",
   ["That is a table of inputs.", None, "That is an architecture diagram.", "The filter makes the map."]],
  ["The Lesson 22 MLP fell from 97.2% to about 46% on digits moved one pixel. Why?", ["It overfits the training digits", "Its weights are tied to positions", "One pixel of shift is just noise", "Its learning rate was set wrongly"], 1, "Each hidden neuron has a separate weight for each pixel position, so a moved digit is a new pattern; nothing in it says neighbouring pixels belong together.",
   ["It does well on unmoved test digits.", None, "It is a whole-picture shift.", "It trained well."]],
  ["What does 2 × 2 max pooling do to an 8 × 8 map?", ["Makes it 16 × 16", "Keeps each block’s largest: 4 × 4", "Averages all 64 values into one", "Adds two more channels to it"], 1, "It keeps the largest of each 2 × 2 block: it halves each side and keeps the strongest answer.",
   ["Pooling shrinks.", None, "That is global average pooling.", "Channels are unchanged."]],
  ["After conv 3 × 3, pool 2 × 2, conv 3 × 3, how many input pixels does one output of the second layer see?", ["3 × 3", "4 × 4", "8 × 8", "64 × 64"], 2, "The receptive field grows with depth: 3, then 4, then 8.",
   ["That is the first layer.", "That is after the pooling.", None, "The digit is only 8 × 8."]],
  ["How many weights would a first layer of 1,000 neurons need on a 224 × 224 colour photo, fully connected?", ["About 150 thousand", "About 1.5 million", "About 150 million", "About 1,000"], 2, "224 × 224 × 3 × 1,000 = 150,528,000.",
   ["That is one neuron.", "That is ten neurons.", None, "That is one weight per neuron."]],
  ["On the course machine, the CNN had fewer parameters but answered more slowly. Why?", ["Its file is bigger in memory", "It does about 5 times the maths", "PyTorch was not installed for it", "It ran on 4 threads, not 1"], 1, "Each filter is reused at every position, so it does about five times the multiply-adds: memory and arithmetic are separate budgets.",
   ["Its file is half the size.", None, "Both ran in PyTorch.", "The one-picture time was with 1 thread."]],
  ["What does a depthwise separable convolution save?", ["Nothing: it is the same cost", "About 8× the weights and maths", "Only memory, not arithmetic", "Nothing, but it adds accuracy"], 1, "For 64 to 64 channels, 576 + 4,096 instead of 36,864: about 8 times fewer weights and multiply-adds.",
   ["It is the trick behind MobileNet.", None, "It saves arithmetic too.", "It usually costs a little accuracy."]],
  ["What do first-layer filters learned on images usually look like?", ["Random noise, unchanged", "Whole digits, one per filter", "Edge and stroke detectors", "Copies of one another"], 2, "Edge and stroke detectors at different angles: several learned filters in the lab are edge finders.",
   ["Training shapes them.", "That is closer to what the last layers capture.", None, "They differ, so they find different things."]],
 ],
}

CONV = r'''
const IMG=[0,0,1,1,0],K=[-1,0,1],OUT=[3,3,-3];
function draw(st){let h='';const c=30,ix=12,iy=40,kx=196,ky=70,ox=320,oy=55;
 const pos=st>=1&&st<=3?st-1:-1,rows=st>=4?3:(st>=1?1:0),cols=st>=4?3:(st>=1?st:0);
 h+=`<text x="${ix}" y="26" style="font:700 12px var(--f-body);fill:var(--ink)">picture</text><text x="${kx}" y="${ky-14}" style="font:700 12px var(--f-body);fill:var(--ink)">filter</text><text x="${ox}" y="${oy-14}" style="font:700 12px var(--f-body);fill:var(--ink)">feature map</text>`;
 for(let r=0;r<5;r++)for(let q=0;q<5;q++){const v=IMG[q];h+=`<rect x="${ix+q*c}" y="${iy+r*c}" width="${c-2}" height="${c-2}" rx="3" style="fill:${v?'var(--ink)':'var(--bg2)'};stroke:var(--line)"/><text x="${ix+q*c+14}" y="${iy+r*c+19}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:${v?'var(--bg)':'var(--mute)'}">${v}</text>`}
 if(pos>=0)h+=`<rect x="${ix+pos*c-2}" y="${iy-2}" width="${3*c+2}" height="${3*c+2}" rx="5" style="fill:none;stroke:var(--hot);stroke-width:3"/>`;
 for(let r=0;r<3;r++)for(let q=0;q<3;q++)h+=`<rect x="${kx+q*c}" y="${ky+r*c}" width="${c-2}" height="${c-2}" rx="3" style="fill:var(--hot-soft);stroke:var(--hot)"/><text x="${kx+q*c+14}" y="${ky+r*c+19}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--ink)">${K[q]}</text>`;
 for(let r=0;r<3;r++)for(let q=0;q<3;q++){const on=r<rows&&q<cols;let v=OUT[q];if(st===5&&v<0)v=0;
  h+=`<rect x="${ox+q*36}" y="${oy+r*36}" width="34" height="34" rx="4" style="fill:${on?(v>0?'var(--hot)':v<0?'var(--acc)':'var(--bg2)'):'var(--bg2)'};opacity:${on?0.9:1};stroke:var(--line)"/>`;
  if(on)h+=`<text x="${ox+q*36+17}" y="${oy+r*36+22}" text-anchor="middle" style="font:700 13px var(--f-mono);fill:${v?'#fff':'var(--mute)'}">${v}</text>`}
 return h}
const SS=[['The setup','The bar is in columns 3 and 4. The filter subtracts the left column of a patch and adds the right one.','5 × 5 picture, 3 × 3 filter, no padding: 3 × 3 output'],
 ['Patch 1, columns 1–3','Each row: −1 × 0 + 0 × 0 + 1 × 1 = 1.','three rows: <mark>3</mark> (brightness rises: the left edge of the bar)'],
 ['Patch 2, columns 2–4','Each row: −1 × 0 + 0 × 1 + 1 × 1 = 1.','<mark>3</mark> again'],
 ['Patch 3, columns 3–5','Each row: −1 × 1 + 0 × 1 + 1 × 0 = −1.','<mark>−3</mark>: brightness falls, the bar’s right edge'],
 ['All rows','Every row of the picture is the same, so the next two rows of the output repeat.','9 outputs from the same 9 weights: weight sharing'],
 ['After ReLU','The network keeps only positive answers.','3, 3, 0 in every row: “a rising edge is here”']];
AM.stepper('convsteps',{steps:SS,draw});
'''

LAB = "const CD=" + json.dumps(DATA["digits"]) + ";const CL=" + json.dumps(DATA["learned"]) + ";\n" + r'''
const FIL=[{n:'Vertical edge',w:[[-1,0,1],[-1,0,1],[-1,0,1]],b:0},{n:'Horizontal edge',w:[[-1,-1,-1],[0,0,0],[1,1,1]],b:0},{n:'Blur',w:[[1/9,1/9,1/9],[1/9,1/9,1/9],[1/9,1/9,1/9]],b:0}];
CL.forEach((f,i)=>FIL.push({n:'Learned '+(i+1),w:f.w,b:f.b}));
const $=id=>document.getElementById(id);let di=0,fi=0,relu=0;
function conv(px,f){const o=[];for(let r=0;r<8;r++){o.push([]);for(let c=0;c<8;c++){let s=f.b;for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++){const rr=r+i,cc=c+j;if(rr>=0&&rr<8&&cc>=0&&cc<8)s+=f.w[i+1][j+1]*px[rr][cc]/16}o[r].push(s)}}return o}
function btns(id,labels,get,set){$(id).innerHTML=labels.map((l,i)=>`<button data-i="${i}" aria-pressed="${i===get()}">${l}</button>`).join('');
 $(id).querySelectorAll('button').forEach(b=>b.onclick=()=>{set(+b.dataset.i);$(id).querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()})}
btns('cvdig',CD.map(d=>'Digit '+d.label),()=>di,v=>di=v);
btns('cvfil',FIL.map(f=>f.n),()=>fi,v=>fi=v);
$('cvrelu').querySelectorAll('button').forEach(b=>b.onclick=()=>{relu=+b.dataset.r;$('cvrelu').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
function draw(){const px=CD[di].px,f=FIL[fi];let o=conv(px,f);if(relu)o=o.map(r=>r.map(v=>Math.max(0,v)));
 let m=0;o.forEach(r=>r.forEach(v=>m=Math.max(m,Math.abs(v))));m=m||1;
 const c=21,ix=10,iy=24,ox=330,oy=24;let h='';
 h+=`<text x="${ix}" y="16" style="font:700 12px var(--f-body);fill:var(--ink)">picture</text><text x="${ox}" y="16" style="font:700 12px var(--f-body);fill:var(--ink)">feature map</text><text x="200" y="56" style="font:700 12px var(--f-body);fill:var(--ink)">filter</text>`;
 for(let r=0;r<8;r++)for(let q=0;q<8;q++){const v=px[r][q]/16;h+=`<rect x="${ix+q*c}" y="${iy+r*c}" width="${c-1}" height="${c-1}" style="fill:var(--ink);fill-opacity:${v.toFixed(3)};stroke:var(--line);stroke-width:0.5"/>`}
 for(let i=0;i<3;i++)for(let j=0;j<3;j++){const w=f.w[i][j];h+=`<rect x="${200+j*36}" y="${66+i*36}" width="34" height="34" rx="4" style="fill:${w>=0?'var(--hot)':'var(--acc)'};fill-opacity:${Math.min(1,Math.abs(w)*0.8+0.08).toFixed(2)};stroke:var(--line)"/><text x="${217+j*36}" y="${87+i*36}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--ink)">${Math.abs(w-1/9)<1e-9?'1/9':w.toFixed(2).replace('-','−')}</text>`}
 for(let r=0;r<8;r++)for(let q=0;q<8;q++){const v=o[r][q];h+=`<rect x="${ox+q*c}" y="${oy+r*c}" width="${c-1}" height="${c-1}" style="fill:${v>=0?'var(--hot)':'var(--acc)'};fill-opacity:${(Math.abs(v)/m).toFixed(3)};stroke:var(--line);stroke-width:0.5"/>`}
 $('cv').innerHTML=h;
 let best=[0,0],lo=[0,0];o.forEach((r,i)=>r.forEach((v,j)=>{if(v>o[best[0]][best[1]])best=[i,j];if(v<o[lo[0]][lo[1]])lo=[i,j]}));
 const fmt=v=>v.toFixed(2).replace('-','−');
 $('cvres').innerHTML=`<div><span>Strongest positive answer</span><b class="num">${fmt(o[best[0]][best[1]])} at row ${best[0]+1}, column ${best[1]+1}</b></div><div><span>Most negative</span><b class="num">${fmt(o[lo[0]][lo[1]])}</b></div><div><span>Bias added to every position</span><b class="num">${fmt(f.b)}</b></div>`}
draw();
'''

SETUP_MD = ("## 0. Setup\n\nThis notebook needs PyTorch and scikit-learn. Colab has both. On your own computer, install them once (see the lesson page for the offline way). "
            "The digits are inside scikit-learn, so nothing is downloaded. The in-browser lab cannot run PyTorch; the next cell says so if you try.")
SETUP = '''import sys
if sys.platform == "emscripten":
    raise SystemExit("PyTorch does not run in the in-browser lab. Open this notebook in Colab or on your own computer.")
import torch, numpy as np, platform, time, os, tempfile, copy
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
print("PyTorch", torch.__version__, "| threads", torch.get_num_threads(), "| machine:", platform.machine(), platform.processor() or "")'''

LESSON = dict(
    num=24, slug="24-cnn", stage=5, stage_name="Vision, sequences and speech", concept="cnn",
    title="Convolutional networks: filters that slide", short="Convolutional networks",
    lede="Pictures are grids, and the same pattern can appear anywhere in them. You will slide a filter over a picture by hand, watch real and learned filters find edges in digits, work out sizes and parameters through a small CNN, and measure it against the Lesson 22 network on normal and shifted digits, and on a processor.",
    minutes=50, needs="needs Lesson 22",
    sections=S, route=ROUTE, quiz=QUIZ, js=[CONV, LAB], browser=False,
    notebook="lesson-24-cnn.ipynb",
    nb_intro="Now type it yourself. The notebook convolves the worked example by hand and checks it against PyTorch, runs edge filters on a digit, works out sizes and parameters, trains the MLP and the CNN on the same split, tests both on shifted digits, retrains with shifted copies, shows the filters the CNN learned, and times both models on your machine.",
    nb_note="This notebook needs PyTorch and scikit-learn, so it runs in Colab or on your own computer, not in the in-browser lab. It needs no internet once they are installed: the digits ship inside scikit-learn. For a CPU-only PyTorch, which is much smaller, add <code>--index-url https://download.pytorch.org/whl/cpu</code> when you install torch.",
    pip="torch scikit-learn numpy matplotlib jupyterlab", nb_setup_md=SETUP_MD, nb_setup=SETUP,
    keyterms=[("convolutional-network", "convolutional network"), ("convolution", "convolution"), ("conv-filter", "filter"), ("feature-map", "feature map"), ("pooling", "pooling"), ("receptive-field", "receptive field"), ("data-augmentation", "data augmentation")],
    prev=("Lesson 23 · Number formats and quantisation", "Fewer bits per weight.", "../23-number-formats/"),
    next=("Lesson 25 · Object detection", "What is where, with boxes.", "../25-detection/"),
    next_text="Next, Lesson 25: object detection, where the network says not only what is in the picture but where, by drawing boxes, and how overlapping guesses are cleaned up.",
    read='<a href="../../sources/#src-d2l">Dive into Deep Learning</a>, chapter 7, Convolutional Neural Networks (from fully connected layers to convolutions, padding and stride, channels, pooling, LeNet), with the Computer Vision chapter’s section on image augmentation. Free; read them after the lesson.',
)

CHEAT = dict(
    lede="Convolution as a sliding dot product, sizes and parameters, pooling and receptive fields, the CNN against the MLP, augmentation, and compute against memory. Prints on one sheet.",
    key_aria="output at a position equals the bias plus the sum of filter weights times the pixels under them",
    key=[(None, "out[r, c]", "Feature map", "one value per position"), ("=", "b + Σ w[i, j] · x[r+i, c+j]", "Filter · patch", "the same 9 weights everywhere")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#convolution">convolution</a> slides one small <a href="../../../glossary/#conv-filter">filter</a> over the whole picture and records how well each patch matches it: a <a href="../../../glossary/#feature-map">feature map</a>. Local patterns, the same weights everywhere.</p>'),
     dict(h="Sizes and parameters", body='<table><tr><td>Output size</td><td class="eq">(n + 2p − k) ÷ s + 1</td></tr><tr><td>8, k 3, p 1, s 1</td><td class="eq">8</td></tr><tr><td>Conv parameters</td><td class="eq">k × k × Cin × Cout + Cout</td></tr><tr><td>3 × 3, 8 → 16</td><td class="eq">1,168</td></tr><tr><td>Max pool 2 × 2</td><td class="eq">halves each side</td></tr></table>'),
     dict(h="Digits, measured", body='<table><tr><td>MLP</td><td class="eq">4,810 · test 97.2%</td></tr><tr><td>CNN</td><td class="eq">1,898 · test 98.3%</td></tr><tr><td>Shifted 1 pixel</td><td class="eq">MLP 46% · CNN 65%</td></tr><tr><td>Trained with shifts</td><td class="eq">MLP 92.2% · CNN 96.7%</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz, 1 thread: one digit MLP 15 to 24 µs, CNN 42 to 65 µs.</li><li>CNN: half the weights, 5 × the multiply-adds.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Libraries do not flip the filter (cross-correlation).</li><li>Shift tolerance needs augmentation too.</li><li>Memory and compute are separate budgets.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>model = nn.Sequential(\n    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 8 maps of 4 x 4\n    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 maps of 2 x 2\n    nn.Flatten(), nn.Linear(64, 10))                               # 1,898 parameters\nx = images.unsqueeze(1)          # (batch, channels, height, width)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch and scikit-learn, so use Colab or your own computer; it needs no internet. "
          "It follows the lesson: convolution by hand, filters on a digit, sizes, the MLP against the CNN, shifted digits, augmentation, learned filters, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Convolution by hand, checked against PyTorch"),
 ("code", "img = np.array([[0, 0, 1, 1, 0]] * 5, dtype=float)\nk = np.array([[-1, 0, 1]] * 3, dtype=float)\nout = np.array([[(img[i:i + 3, j:j + 3] * k).sum() for j in range(3)] for i in range(3)])\nprint(\"by hand:\\n\", out)\nprint(\"PyTorch conv2d:\\n\", F.conv2d(torch.tensor(img)[None, None], torch.tensor(k)[None, None])[0, 0].numpy())\nprint(\"after ReLU:\\n\", np.maximum(out, 0))"),
 ("md", "## 2. The data, and edge filters on one digit\n\nThe Lesson 22 split, now kept as 8 × 8 pictures with one channel."),
 ("code", "from sklearn.datasets import load_digits\nfrom sklearn.model_selection import train_test_split\nd = load_digits(); X = (d.images / 16).astype(np.float32); y = d.target\nXtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)\nXva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)\nXtr, Xva, Xte = [torch.tensor(a).unsqueeze(1) for a in (Xtr, Xva, Xte)]\nytr, yva, yte = map(torch.tensor, (ytr, yva, yte))\nprint(\"shapes:\", tuple(Xtr.shape), tuple(Xva.shape), tuple(Xte.shape))\nfilters = {\"vertical edge\": [[-1, 0, 1]] * 3, \"horizontal edge\": [[-1, -1, -1], [0, 0, 0], [1, 1, 1]], \"blur\": [[1 / 9] * 3] * 3}\nfig, ax = plt.subplots(1, 4, figsize=(9, 2.4))\nax[0].imshow(Xte[0, 0], cmap=\"gray_r\"); ax[0].set_title(f\"digit {int(yte[0])}\")\nfor a, (name, w) in zip(ax[1:], filters.items()):\n    fm = F.conv2d(Xte[:1], torch.tensor(w, dtype=torch.float32)[None, None], padding=1)[0, 0]\n    a.imshow(fm, cmap=\"coolwarm_r\", vmin=-fm.abs().max(), vmax=fm.abs().max()); a.set_title(name)\nfor a in ax: a.axis(\"off\")\nplt.show()"),
 ("md", "## 3. Sizes and parameters, layer by layer"),
 ("code", "def cnn():\n    return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),\n                         nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),\n                         nn.Flatten(), nn.Linear(64, 10))\ndef mlp():\n    return nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))\nh = Xte[:1]\nfor layer in cnn():\n    h = layer(h)\n    n = sum(p.numel() for p in layer.parameters())\n    print(f\"{layer.__class__.__name__:>9}: output {tuple(h.shape)}  parameters {n}\")\nprint(\"CNN total:\", sum(p.numel() for p in cnn().parameters()), \"| MLP total:\", sum(p.numel() for p in mlp().parameters()))\nprint(\"output size formula, n=8, k=3, p=1, s=1:\", (8 + 2 * 1 - 3) // 1 + 1)"),
 ("md", "## 4. Train both the same way\n\nAdam, learning rate 0.01, batch 32, 30 epochs, the best validation epoch kept. `shift` moves pictures by whole pixels with zeros filled in; `augment=True` trains on randomly shifted copies."),
 ("code", "def shift(X, dx, dy):\n    return torch.roll(F.pad(X, (1, 1, 1, 1)), shifts=(dy, dx), dims=(2, 3))[:, :, 1:-1, 1:-1]\n\ndef acc(m, X, y):\n    m.eval()\n    with torch.no_grad():\n        return (m(X).argmax(1) == y).float().mean().item()\n\ndef train(make, seed=0, augment=False, epochs=30):\n    torch.manual_seed(seed); m = make(); opt = torch.optim.Adam(m.parameters(), lr=0.01)\n    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True,\n                                         generator=torch.Generator().manual_seed(seed))\n    g = torch.Generator().manual_seed(1); best = -1\n    for epoch in range(1, epochs + 1):\n        m.train()\n        for xb, yb in loader:\n            if augment:\n                dx, dy = torch.randint(-1, 2, (2,), generator=g).tolist(); xb = shift(xb, dx, dy)\n            loss = F.cross_entropy(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step()\n        va = acc(m, Xva, yva)\n        if va > best: best, state, best_epoch = va, copy.deepcopy(m.state_dict()), epoch\n    m.load_state_dict(state); m.eval()\n    return m, best, best_epoch\n\nmodels = {}\nfor name, make in [(\"MLP\", mlp), (\"CNN\", cnn)]:\n    m, best, ep = train(make); models[name] = m\n    print(f\"{name}: validation {best:.1%} at epoch {ep} | test {acc(m, Xte, yte):.1%}\")"),
 ("md", "## 5. Move the test digits by one pixel"),
 ("code", "moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]\nfor name, m in models.items():\n    one = np.mean([acc(m, shift(Xte, dx, dy), yte) for dx, dy in moves])\n    two = np.mean([acc(m, shift(shift(Xte, dx, dy), dx, dy), yte) for dx, dy in moves])\n    print(f\"{name}: unmoved {acc(m, Xte, yte):.1%} | moved 1 pixel {one:.1%} | moved 2 pixels {two:.1%}\")"),
 ("md", "## 6. Data augmentation: train on shifted copies"),
 ("code", "for name, make in [(\"MLP\", mlp), (\"CNN\", cnn)]:\n    m, best, ep = train(make, augment=True)\n    one = np.mean([acc(m, shift(Xte, dx, dy), yte) for dx, dy in moves])\n    print(f\"{name} trained with shifts: test {acc(m, Xte, yte):.1%} | moved 1 pixel {one:.1%}\")"),
 ("md", "## 7. What the CNN learned in its first layer"),
 ("code", "W = models[\"CNN\"][0].weight.detach()[:, 0]\nfig, ax = plt.subplots(2, 8, figsize=(10, 2.8))\nfor k in range(8):\n    ax[0, k].imshow(W[k], cmap=\"coolwarm_r\", vmin=-W.abs().max(), vmax=W.abs().max()); ax[0, k].set_title(f\"filter {k + 1}\", fontsize=8)\n    fm = F.relu(F.conv2d(Xte[:1], W[k][None, None], bias=models[\"CNN\"][0].bias.detach()[k:k + 1], padding=1))[0, 0]\n    ax[1, k].imshow(fm, cmap=\"Reds\")\nfor a in ax.ravel(): a.axis(\"off\")\nplt.suptitle(\"top: learned 3 x 3 filters, bottom: their feature maps on one test digit, after ReLU\", fontsize=9); plt.show()"),
 ("md", "## 8. Edge corner: parameters, arithmetic and time\n\nThe lesson’s numbers come from the course machine. These are yours."),
 ("code", "def median_time(f, n=300):\n    for _ in range(30): f()\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\ndef size(m):\n    path = os.path.join(tempfile.gettempdir(), \"l24.pt\"); torch.save(m.state_dict(), path); return os.path.getsize(path)\nmacs = {\"MLP\": 64 * 64 + 64 * 10, \"CNN\": 8 * 8 * 8 * 9 + 4 * 4 * 16 * 8 * 9 + 64 * 10}\nfor threads in (1, torch.get_num_threads()):\n    torch.set_num_threads(threads)\n    with torch.inference_mode():\n        for name, m in models.items():\n            a, b = median_time(lambda: m(Xte[:1])), median_time(lambda: m(Xte), 100)\n            print(f\"{threads} thread(s) {name}: one picture {a * 1e6:.0f} us | all {len(Xte)} {b * 1e6:.0f} us | multiply-adds {macs[name]:,} | file {size(m):,} bytes\")"),
 ("md", "## Try changing this\n\n- Remove the two pooling layers and make the linear layer 1024 → 10. How many parameters now, and does it help with shifted digits?\n- Train the CNN with shifts of up to 2 pixels. What happens to the normal test score?\n- Replace layer 2 with a depthwise (`groups=8`) 3 × 3 convolution followed by a 1 × 1 convolution. Count the parameters."),
]

F = "../lessons/24-cnn/"
TERMS = [
 dict(id="convolutional-network", name="Convolutional network", also="CNN, ConvNet", defn="A neural network whose main layers are convolutions: small filters slid over a grid such as a picture or a spectrogram, usually with pooling between them and a few linear layers at the end.",
      phys="1,898 parameters read the digits at 98.3%, better than an MLP with 4,810.", first=(F + "#grid", "Lesson 24 · 1 A picture is a grid"), rel=["convolution", "pooling", "feature-map"]),
 dict(id="convolution", name="Convolution", also="conv layer, cross-correlation", defn="Sliding a small filter over a grid and, at each position, taking the dot product of the filter with the patch under it. Deep-learning libraries do not flip the filter, so strictly it is cross-correlation.",
      phys="A filter of −1, 0, 1 rows outputs 3 at the left edge of a bright bar and −3 at its right edge.", first=(F + "#conv", "Lesson 24 · 2 Convolution"), rel=["conv-filter", "feature-map", "weight-sharing", "dot-product"]),
 dict(id="conv-filter", name="Filter (convolution)", also="kernel, convolution kernel", defn="The small grid of learned weights, such as 3 × 3, that a convolution slides over its input. Each filter produces one feature map.",
      phys="The first layer of the digit CNN learned 8 filters, several of them edge detectors at different angles.", first=(F + "#conv", "Lesson 24 · 2 Convolution"), rel=["convolution", "feature-map"]),
 dict(id="feature-map", name="Feature map", also="activation map, channel", defn="The grid of a filter’s answers at every position of its input: large where the input looks like the filter.",
      phys="A vertical-edge filter on a digit lights up the left side of every stroke.", first=(F + "#conv", "Lesson 24 · 2 Convolution"), rel=["conv-filter", "convolution"]),
 dict(id="weight-sharing", name="Weight sharing", also="tied weights", defn="Using the same weights at many positions, as a convolution does with its filter. It cuts the number of parameters and lets a pattern learned in one place be found everywhere.",
      phys="9 weights produce all 9 outputs of the worked example.", first=(F + "#conv", "Lesson 24 · 2 Convolution"), rel=["convolution"]),
 dict(id="padding", name="Padding", also="zero padding, same padding", defn="Extra values, usually zeros, added round the edge of an input so a filter can sit over the border pixels. With a 3 × 3 filter, padding 1 keeps the output the same size as the input.",
      phys="(8 + 2 − 3) ÷ 1 + 1 = 8: the 8 × 8 digit stays 8 × 8.", first=(F + "#sizes", "Lesson 24 · 4 Sizes and pooling"), rel=["convolution"]),
 dict(id="pooling", name="Pooling", also="max pooling, average pooling, downsampling", defn="Shrinking a feature map by summarising each small block, usually by its largest value (max pooling). It makes later layers cheaper and adds a little tolerance to small shifts.",
      phys="2 × 2 max pooling turns 8 maps of 8 × 8 into 8 maps of 4 × 4.", first=(F + "#sizes", "Lesson 24 · 4 Sizes and pooling"), rel=["convolution", "receptive-field"]),
 dict(id="receptive-field", name="Receptive field", also="field of view", defn="The patch of the original input that one unit deep in a network can see. It grows with every convolution and pooling layer.",
      phys="In the digit CNN a layer-2 output sees all 8 × 8 pixels: early layers see edges, later ones whole strokes.", first=(F + "#sizes", "Lesson 24 · 4 Sizes and pooling"), rel=["pooling", "convolution"]),
 dict(id="data-augmentation", name="Data augmentation", also="augmentation", defn="Training on randomly changed copies of the examples, such as shifted, flipped, rotated or noisier pictures, so the model learns to ignore changes that do not alter the answer.",
      phys="Trained on digits shifted by a pixel, the CNN kept 93% on shifted test digits instead of 65%.", first=(F + "#cnn", "Lesson 24 · 5 A CNN on the digits"), rel=["overfitting", "generalisation"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l24_yt.py"))
