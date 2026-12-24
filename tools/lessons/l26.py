"""Lesson 26 · Segmentation. Every number recomputed in the notebook; lab data from l26_make_data.py (code in l26_core.py).
Scenes 32 x 32: 2 to 4 shapes (disc, square, triangle), each its own brightness, on a noisy background. Train 3,000 (seed 1), test 300 (seed 3).
Test pixels: background 69.8%, disc 9.2%, square 13.7%, triangle 7.3%. Pixels next to a boundary: 17.4%.
Adam 2e-3, batch 32, 15 epochs, seed 0. Results on the test set:
local (5 x 5 view, 9,700 parameters): pixel accuracy 86.3%, IoU bg/disc/square/triangle 0.992/0.137/0.496/0.344, mIoU 0.492; boundary pixels 78.3%, inside 87.9%.
encoder-decoder, no skips (105,284): 96.2%, 0.984/0.781/0.850/0.744, mIoU 0.840; boundary 86.0%, inside 98.3%.
U-Net with skips (116,804): 97.2%, 0.996/0.819/0.869/0.807, mIoU 0.873; boundary 91.5%, inside 98.4%.
"All background": pixel accuracy 69.8%, mIoU 0.17.
Worked example: 4 x 4 mask with a 2 x 2 square; prediction misses one square pixel and adds one: square IoU 3/5 = 0.6, background 11/13 = 0.846, mIoU 0.72, pixel accuracy 87.5%.
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 CPU), five runs, 1 thread:
one 32 x 32 scene: local 0.33-0.51 ms, encoder-decoder 1.2-1.4, U-Net 1.4-2.2; one 128 x 128: 4.1-7.3, 11.7-15, 13-21 ms;
300 scenes: 127-187, 226-304, 280-416 ms (U-Net 4 threads 91-126 ms). U-Net file 474 KB."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
DATA = json.load(open(os.path.join(HERE, "l26_data.json")))
CORE = open(os.path.join(HERE, "l26_core.py")).read()
R = DATA["results"]
G = "../../glossary/#"
S = []
S.append(dict(id="pixels", toc="A label per pixel", h2="A label for every pixel", body=f'''
  <p>A box says roughly where something is. Many jobs need its exact outline: how much of a field is weeds, where the road ends and the verge begins, the edge of a tumour on a scan. <a href="{G}semantic-segmentation">Semantic segmentation</a> gives every pixel a class. The output is a picture of the same size as the input, its <em>mask</em>, where each pixel holds a class number instead of a brightness.</p>
  <p>This lesson’s task is built in the notebook, with nothing to download: 32 × 32 scenes holding two to four shapes, discs, squares and triangles, on a noisy background. Each shape has its own random brightness, so brightness alone cannot tell the classes apart, and later shapes can cover earlier ones. The network must decide, pixel by pixel, which shape each one belongs to.</p>
  <div class="ex">
   <div><h3>Detection</h3><p>A box and a class for each object.</p></div>
   <div><h3>Semantic segmentation</h3><p>A class for each pixel; two touching squares are one square region.</p></div>
   <div><h3>Instance segmentation</h3><p>A class and an object number for each pixel, so the two squares stay apart.</p></div>
  </div>'''))

S.append(dict(id="score", toc="Scoring a mask", h2="Scoring a mask: why pixel accuracy misleads", body=f'''
  <p>The obvious score is the share of pixels labelled right. It is misleading, because most pixels are background: 69.8% of the test pixels here. A network that answers “background” everywhere scores 69.8% and has found nothing.</p>
  <p>Segmentation is scored instead with IoU per class, as in Lesson 25 but over pixels: for each class, the pixels both masks give that class, divided by the pixels either mask gives it. The average over classes is the <a href="{G}mean-iou">mean IoU</a>, or mIoU. For “all background” it is (0.698 + 0 + 0 + 0) ÷ 4 = 0.17.</p>
  <h3>Worked example: a 4 × 4 mask</h3>
  <ul class="work">
   <li>True mask: a 2 × 2 square in the middle (4 pixels), the other 12 background.</li>
   <li>Prediction: 3 of the square’s pixels, plus 1 wrong pixel above it.</li>
   <li>Square: both say square in 3 pixels; either says square in 5. IoU = 3 ÷ 5 = <b>0.6</b>.</li>
   <li>Background: both say background in 11; either says so in 13. IoU = 11 ÷ 13 = <b>0.85</b>.</li>
   <li>mIoU = (0.6 + 0.85) ÷ 2 = <b>0.72</b>, while pixel accuracy is 14 ÷ 16 = 87.5%.</li>
  </ul>
  <p>The related Dice score, 2 × overlap ÷ (size of one + size of the other), is common in medical imaging; it ranks models the same way as IoU.</p>
  {quizbox("q1")}'''))

S.append(dict(id="context", toc="Seeing enough", h2="A pixel needs context", body=f'''
  <p>Can a pixel be labelled by looking only at its neighbours? Try it: the first model here is two 3 × 3 convolutions and a final 1 × 1 convolution, with no pooling. Each 3 × 3 layer widens the view by one pixel on every side and the 1 × 1 layer only mixes channels, so each output pixel sees just the 5 × 5 patch around it.</p>
  <p>Inside a large shape, that patch is a flat bright area, the same for a disc, a square or a triangle. Measured on the test set it gets the background right (IoU 0.99), but the shapes badly wrong: disc 0.14, square 0.50, triangle 0.34, mIoU <b>{R["local"]["miou"]:.2f}</b>. Its pixel accuracy is still 86%, which shows again why pixel accuracy misleads.</p>
  <p>To know which shape a pixel belongs to, the network must see the whole shape, or at least its corners and curves. That needs a large <a href="{G}receptive-field">receptive field</a>, which in Lesson 24 came from pooling. But pooling shrinks the picture, and segmentation needs an answer at every original pixel. The solution is to shrink and then grow back.</p>'''))

STEP = stepper_html("unetsteps", "Worked example: shapes through a U-Net",
    "One 32 × 32 scene going down to 8 × 8 and back up. Press Play, or use Back and Next.",
    "Step-through of tensor sizes in a U-Net, down by pooling, up by transposed convolution, with skip connections", "0 0 440 230")
S.append(dict(id="unet", toc="Encoder and decoder", h2="Shrink to understand, grow back to point", body=f'''
  <p>An <a href="{G}encoder-decoder">encoder-decoder</a> network has two halves. The encoder is a normal CNN: convolutions and pooling take 32 × 32 down to 8 × 8 with 64 channels, where each value has seen most of the scene.</p>
  <p>The decoder grows it back to 32 × 32 with <a href="{G}transposed-convolution">transposed convolutions</a>: each 2 × 2 transposed convolution with stride 2 turns every value into a 2 × 2 block of learned weights, doubling the size. A final 1 × 1 convolution gives 4 scores per pixel, and the highest one is the pixel’s class.</p>
  <p>Growing back loses detail. At 8 × 8, each value stands for a 4 × 4 block of pixels, so the decoder knows “there is a triangle around here” but not exactly where its edge runs. The U-Net fixes this with <a href="{G}skip-connection">skip connections</a>: the encoder’s full-size and half-size feature maps are copied across and joined to the decoder’s maps of the same size. The deep path brings the meaning, the skips bring the exact position.</p>
  {STEP}
  {quizbox("q2")}'''))

S.append(dict(id="lab", toc="The segmentation lab", h2="Try it: three models, one scene", body='''
  <p>These are the three trained models’ real masks on six test scenes. Pick a scene and a model. Red is disc, blue is square, green is triangle. The numbers are this scene’s IoU per shape.</p>
  <div class="btns" id="sgsc" role="group" aria-label="Test scene"></div>
  <div class="btns" id="sgm" role="group" aria-label="Model"></div>
  <svg id="sg" class="fig2" viewBox="0 0 520 190" role="img" aria-label="Picture, true mask and predicted mask"></svg>
  <div class="res" id="sgres" aria-live="polite"></div>
  <p>The local model paints the inside of shapes with whatever class the nearby edge suggests, often several classes in one shape. The encoder-decoder gets the shapes right but rounds off corners and smears edges. The U-Net keeps the corners. Look at where two shapes overlap: the shape on top should win the shared pixels.</p>'''))

S.append(dict(id="results", toc="Measured", h2="The three models, measured", body=f'''
  <p>Same scenes, same training (Adam, learning rate 0.002, 15 epochs), on the 300 test scenes. “Boundary” is the 17.4% of pixels that touch a pixel of another class; “inside” is the rest.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>model</th><th>parameters</th><th>pixel accuracy</th><th>mIoU</th><th>boundary pixels</th><th>inside pixels</th></tr></thead><tbody>
   <tr><td>local, 5 × 5 view</td><td>9,700</td><td>86.3%</td><td>0.49</td><td>78.3%</td><td>87.9%</td></tr>
   <tr><td>encoder-decoder</td><td>105,284</td><td>96.2%</td><td>0.84</td><td>86.0%</td><td>98.3%</td></tr>
   <tr><td>U-Net (with skips)</td><td>116,804</td><td>97.2%</td><td>0.87</td><td>91.5%</td><td>98.4%</td></tr>
  </tbody></table></div>
  <p>The table separates the two problems cleanly. Context fixes the inside of shapes: from 87.9% to 98.3% when the network can see the whole shape. Skips fix the edges: from 86.0% to 91.5% on boundary pixels, for 11% more parameters, while the inside barely changes. Per shape, the U-Net’s IoU is 0.82 for discs, 0.87 for squares and 0.81 for triangles; triangles, with their thin tips, are the hardest.</p>
  {quizbox("q3")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: a full-size answer costs", body='''
  <div class="note edge">
  <p><b>Measured</b> on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU), five separate runs, 1 thread; the machine is shared, so times spread:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>model</th><th>one 32 × 32 scene</th><th>one 128 × 128 picture</th><th>300 scenes at once</th></tr></thead><tbody>
   <tr><td>local</td><td>0.33 to 0.51 ms</td><td>4.1 to 7.3 ms</td><td>127 to 187 ms</td></tr>
   <tr><td>encoder-decoder</td><td>1.2 to 1.4 ms</td><td>12 to 15 ms</td><td>226 to 304 ms</td></tr>
   <tr><td>U-Net</td><td>1.4 to 2.2 ms</td><td>13 to 21 ms</td><td>280 to 416 ms</td></tr>
  </tbody></table></div>
  <p>With 4 threads the U-Net did the 300 scenes in 91 to 126 ms; its file is 474 KB. Even the 9,700-parameter local model is not cheap, because it keeps 32 channels at full size everywhere: segmentation pays for working at full resolution, and the decoder adds its work on top of the encoder’s.</p>
  <p>On a device, the usual moves are a smaller input, a light encoder borrowed from a phone classifier (MobileNet, Lesson 24), and a decoder that outputs at half or quarter size and is stretched back up. Measure your board with the notebook’s timing cell.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where every pixel counts", body='''
  <div class="ex">
   <div><h3>Farming</h3><p>A camera on a sprayer separates crop from weeds pixel by pixel and sprays only the weeds, cutting herbicide use.</p></div>
   <div><h3>Medicine</h3><p>The U-Net was invented for microscope images of cells; outlining organs and tumours on scans is still its most famous use.</p></div>
   <div><h3>Maps from above</h3><p>Satellite and drone pictures segmented into water, roads and buildings, for flood maps after a storm.</p></div>
   <div><h3>Open models</h3><p>Meta’s Segment Anything model, released under the Apache-2.0 licence, outlines almost any object from a click or a box, and smaller distilled versions run on a laptop.</p></div>
  </div>'''))

S.append(dict(id="instance", toc="Instances", num=False, fold=True, h2="Semantic, instance and panoptic segmentation", body='''
  <p>Semantic segmentation gives two overlapping squares the same label, so it cannot count them. Instance segmentation gives each object its own mask; Mask R-CNN does it by running a small segmentation head inside each box a detector finds (Lesson 25 plus this lesson).</p>
  <p>Panoptic segmentation combines both: countable things, like people and cars, get instance masks, while uncountable stuff, like road, sky and grass, gets one semantic label. Which one you need depends on the question: “how much area is weed?” is semantic; “how many weeds?” is instance.</p>'''))

ROUTE = [("The idea", "Sections 1–3 · a label per pixel, scoring masks, why context matters", ["pixels", "score", "context"]),
         ("The U-Net", "Section 4 · shrink, grow back, and skip connections", ["unet"]),
         ("Measure it", "Sections 5–7 · the lab, the measured comparison, the edge corner", ["lab", "results", "edge"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["70% of pixels are background. A model that answers “background” everywhere has pixel accuracy…", ["0%", "70%, finding nothing", "100%", "17%"], 1, "It gets every background pixel right and finds no shape: that is why pixel accuracy misleads.",
   ["It gets every background pixel right.", None, "It misses every shape.", "That is its mIoU with four classes."]],
  ["True region 4 pixels, predicted 4 pixels, overlap 2. What is the IoU?", ["0.5", "0.33", "0.67", "0.25"], 1, "2 ÷ (4 + 4 − 2) = 2 ÷ 6.",
   ["That is the Dice score, 2 × 2 ÷ 8, not IoU.", None, "That divides the overlap by 3.", "That divides by both regions added."]],
 ],
 "q2": [
  ["What does a 2 × 2 transposed convolution with stride 2 do to an 8 × 8 map?", ["Makes it 4 × 4", "Makes it 16 × 16", "Keeps it 8 × 8", "Adds two channels"], 1, "Each value is spread into a 2 × 2 block of learned weights: the decoder’s way of growing back.",
   ["That is pooling.", None, "Stride 2 doubles it.", "It changes the size."]],
  ["What do the skip connections in a U-Net carry?", ["The labels, to guide every layer", "Exact positions from the encoder", "The loss, sent back to early layers", "Nothing; they are there for speed"], 1, "Full-size and half-size encoder maps, with exact positions, go across to the decoder: the deep path knows what, the skips know where.",
   ["Labels are only the target.", None, "The loss is computed at the end.", "They add work, and fix edges."]],
 ],
 "q3": [
  ["On boundary pixels the encoder-decoder scored 86.0% and the U-Net 91.5%. What made the difference?", ["Training for many more epochs", "Skips restoring positions", "A much bigger learning rate", "Adding more classes to learn"], 1, "Skip connections bring back exact positions: inside pixels barely changed, edges improved.",
   ["Both trained 15 epochs.", None, "Both used 0.002.", "Both had four classes."]],
  ["The local model saw only 5 × 5 pixels. Where did it fail most?", ["On the background", "Inside large shapes", "Nowhere: it did as well", "Only at the edges"], 1, "Inside large shapes a small patch looks the same for every shape: its inside pixels were 87.9% right against 98.3% with context.",
   ["Background IoU was 0.99.", None, "Its mIoU was 0.49.", "Inside pixels were its bigger problem."]],
 ],
 "final": [
  ["What does a semantic segmentation network output?", ["One label for the whole picture", "A box around each object", "A class for every pixel", "A score for each class"], 2, "A mask the size of the input: same height and width, one class per pixel.",
   ["That is classification.", "That is detection.", None, "That is classification too."]],
  ["Why is mean IoU better than pixel accuracy here?", ["It is faster to compute", "Each class counts equally", "It ignores the background", "It needs no labels"], 1, "It counts each class equally, so the large background cannot hide missed shapes: “all background” scores 70% pixel accuracy but mIoU 0.17.",
   ["Speed is not the reason.", None, "Background is one of the classes.", "It compares with the true mask."]],
  ["Why does segmentation need a large receptive field?", ["So it can run faster", "A pixel’s class needs its whole shape", "So it uses less memory", "It does not need one"], 1, "A pixel’s class depends on the whole shape it belongs to, not only its neighbours: inside a shape a 5 × 5 patch is a flat area for every class.",
   ["It costs more.", None, "It costs more.", "The local model showed it does."]],
  ["What is the encoder in an encoder-decoder?", ["The part that grows the map back up", "The part that shrinks to features", "The loss function it is trained with", "The final 1 × 1 convolution layer"], 1, "The part that shrinks the picture into deep, meaningful features: a normal CNN with pooling.",
   ["That is the decoder.", None, "The loss is separate.", "That is the output layer."]],
  ["The U-Net has 11% more parameters than the encoder-decoder. What did they buy?", ["Nothing measurable", "Sharper edges", "Faster answers", "A smaller file"], 1, "Boundary pixels went from 86.0% to 91.5%; the inside improved by only 0.1 point.",
   ["The edges improved clearly.", None, "It is a little slower.", "It is a little larger."]],
  ["Two squares overlap in a scene. Which task gives them separate masks?", ["Semantic segmentation", "Instance segmentation", "Classification", "Pixel accuracy"], 1, "Each object gets its own mask and number.",
   ["That gives both the label square, one region.", None, "That names one thing per picture.", "That is a score."]],
  ["Why is even the 9,700-parameter local model slow on a 128 × 128 picture?", ["Its code is badly written and slow", "It keeps 32 full-size channels", "Its pooling layers take most time", "It has a great many layers"], 1, "It keeps 32 channels at full size, so its work grows with every pixel: parameters do not measure work, full-size maps do.",
   ["It is three plain convolutions.", None, "It has no pooling at all.", "It has three."]],
  ["Which change most cuts a segmentation network’s cost on a small board?", ["Adding more layers to the decoder", "Smaller input, smaller output", "Removing the loss function at the end", "Switching every weight to float64"], 1, "A smaller input and a decoder that outputs at reduced size: work grows with the number of pixels processed at full size.",
   ["That adds work.", None, "The loss is for training.", "That doubles memory and time."]],
 ],
}

UNET = r'''
const BOX=[['input',1,32,0,0],['enc 1',16,32,1,0],['enc 2',32,16,2,0],['middle',64,8,3,0],['up 2 + skip',64,16,4,1],['dec 2',32,16,5,0],['up 1 + skip',32,32,6,1],['dec 1',16,32,7,0],['scores',4,32,8,0]];
const POS=[[30,40],[30,95],[110,140],[200,180],[290,140],[290,140],[370,95],[370,95],[370,40]];
function draw(st){let h='';const show=[0,1,2,3,4,5,6,7,8].slice(0,[1,2,3,4,6,6,8,8,9,9][st]);
 if(st>=4)h+=`<path d="M ${POS[2][0]+50} ${POS[2][1]+10} L ${POS[4][0]-4} ${POS[4][1]+10}" style="stroke:var(--ok);stroke-width:2.4;stroke-dasharray:6 4;fill:none"/>`;
 if(st>=6)h+=`<path d="M ${POS[1][0]+50} ${POS[1][1]+10} L ${POS[6][0]-4} ${POS[6][1]+10}" style="stroke:var(--ok);stroke-width:2.4;stroke-dasharray:6 4;fill:none"/>`;
 [[0,1],[1,2],[2,3],[3,4],[4,6],[6,8]].forEach(([a,b])=>{if(show.includes(b)){const A=POS[a],B=POS[b];h+=`<path d="M ${A[0]+25} ${A[1]+24} L ${B[0]+25} ${B[1]-2}" style="stroke:var(--line2);stroke-width:1.6;fill:none"/>`}});
 [0,1,2,3,4,6,8].forEach(i=>{if(!show.includes(i))return;let b=BOX[i];if(i===4&&st>=5)b=BOX[5];if(i===6&&st>=7)b=BOX[7];const [n,c,s]=b,[x,y]=POS[i];const on=(i===[0,1,2,3,4,4,6,6,8,8][st]);
  h+=`<rect x="${x}" y="${y}" width="50" height="22" rx="5" style="fill:${on?'var(--hot-soft)':'var(--bg2)'};stroke:${on?'var(--hot)':'var(--line)'}"/><text x="${x+25}" y="${y+15}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--ink)">${c}×${s}×${s}</text><text x="${x+25}" y="${y-4}" text-anchor="middle" style="font:500 12px var(--f-body);fill:var(--mute)">${n}</text>`});
 if(st>=9)h+=`<text x="300" y="20" style="font:700 12px var(--f-body);fill:var(--hot)">argmax → 32 × 32 mask</text>`;
 return h}
const SS=[['Input','One grey-scale scene.','1 channel × 32 × 32'],
 ['Encoder block 1','Two 3 × 3 convolutions.','16 × 32 × 32: edges, kept for later (skip 1)'],
 ['Pool, block 2','Half the size, twice the channels.','32 × 16 × 16: corners and curves (skip 2)'],
 ['Pool, middle','Each value now sees most of the scene.','64 × 8 × 8: “a triangle around here”'],
 ['Grow back, join skip 2','Transposed convolution doubles the size to 16 × 16; the encoder’s 16 × 16 maps are joined on.','32 + 32 = <mark>64 × 16 × 16</mark>'],
 ['Decoder block 2','Two convolutions mix meaning with position.','32 × 16 × 16'],
 ['Grow back, join skip 1','Up to 32 × 32; the encoder’s full-size edge maps are joined on.','16 + 16 = <mark>32 × 32 × 32</mark>'],
 ['Decoder block 1','Two more convolutions.','16 × 32 × 32'],
 ['Scores','A 1 × 1 convolution gives 4 numbers per pixel.','4 × 32 × 32: background, disc, square, triangle'],
 ['The mask','Each pixel takes its highest score.','<mark>32 × 32 class numbers</mark>, the same size as the input']];
AM.stepper('unetsteps',{steps:SS,draw});
'''

LAB = "const SG=" + json.dumps(DATA["scenes"]) + ";\n" + r'''
const $=id=>document.getElementById(id);let si=0,mi='unet';const MN={local:'Local (5 × 5 view)',encdec:'Encoder-decoder',unet:'U-Net'};
const COL=[null,'var(--hot)','var(--acc)','var(--ok)'],CN=['background','disc','square','triangle'];
$('sgsc').innerHTML=SG.map((s,i)=>`<button data-i="${i}" aria-pressed="${i===si}">Scene ${i+1}</button>`).join('');
$('sgsc').querySelectorAll('button').forEach(b=>b.onclick=()=>{si=+b.dataset.i;$('sgsc').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
$('sgm').innerHTML=Object.keys(MN).map(k=>`<button data-k="${k}" aria-pressed="${k===mi}">${MN[k]}</button>`).join('');
$('sgm').querySelectorAll('button').forEach(b=>b.onclick=()=>{mi=b.dataset.k;$('sgm').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
function grid(m,ox,oy,z,img){let h=`<rect x="${ox}" y="${oy}" width="${32*z}" height="${32*z}" style="fill:var(--bg2);stroke:var(--line)"/>`;
 m.forEach((row,r)=>row.forEach((v,c)=>{if(img)h+=`<rect x="${(ox+c*z).toFixed(1)}" y="${(oy+r*z).toFixed(1)}" width="${z.toFixed(1)}" height="${z.toFixed(1)}" style="fill:var(--ink);fill-opacity:${(v/255).toFixed(2)}"/>`;
  else if(v)h+=`<rect x="${(ox+c*z).toFixed(1)}" y="${(oy+r*z).toFixed(1)}" width="${z.toFixed(1)}" height="${z.toFixed(1)}" style="fill:${COL[v]}"/>`}));return h}
function draw(){const s=SG[si],z=4.8;let h='';
 [['picture',s.px,1],['true mask',s.mask,0],[MN[mi],s.pred[mi],0]].forEach(([t,m,img],i)=>{const ox=14+i*170;h+=`<text x="${ox}" y="14" style="font:700 12px var(--f-body);fill:var(--ink)">${t}</text>`+grid(m,ox,22,z,img)});
 $('sg').innerHTML=h;
 const iu=s.iou[mi];$('sgres').innerHTML=[1,2,3].map(c=>`<div><span>${CN[c]} IoU, this scene</span><b class="num">${iu[c]===null?'not in scene':iu[c].toFixed(2)}</b></div>`).join('')}
draw();
'''

SETUP_MD = ("## 0. Setup\n\nThis notebook needs PyTorch. Colab has it. On your own computer, install it once (see the lesson page for the offline way). "
            "The scenes are drawn by the notebook itself, so nothing is downloaded. The in-browser lab cannot run PyTorch; the next cell says so if you try.")
SETUP = '''import sys
if sys.platform == "emscripten":
    raise SystemExit("PyTorch does not run in the in-browser lab. Open this notebook in Colab or on your own computer.")
import torch, numpy as np, platform, time, os, tempfile
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
print("PyTorch", torch.__version__, "| threads", torch.get_num_threads(), "| machine:", platform.machine(), platform.processor() or "")'''

CORE_SCENE, CORE_REST = CORE.split("def block(")
CORE_REST = "def block(" + CORE_REST
CORE_MODELS, CORE_TRAIN = CORE_REST.split("def class_iou(")
CORE_TRAIN = "def class_iou(" + CORE_TRAIN

LESSON = dict(
    num=26, slug="26-segmentation", stage=5, stage_name="Vision, sequences and speech", concept="segment",
    title="Segmentation: a label for every pixel", short="Segmentation",
    lede="Give every pixel a class and you get an object’s exact outline. You will score masks with mean IoU and see why pixel accuracy misleads, find out why a pixel needs to see the whole shape, follow a scene through a U-Net and its skip connections, and measure three models offline on edges, insides and speed.",
    minutes=50, needs="needs Lesson 24",
    sections=S, route=ROUTE, quiz=QUIZ, js=[UNET, LAB], browser=False,
    notebook="lesson-26-segmentation.ipynb",
    nb_intro="Now type it yourself. The notebook draws the shape scenes, scores the 4 × 4 example by hand, builds the local model, the encoder-decoder and the U-Net, follows the tensor sizes, trains all three, measures pixel accuracy, IoU per shape, edges and insides, shows their masks, and times them on your machine.",
    nb_note="This notebook needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab. It needs no internet once PyTorch is installed: the notebook draws its own scenes. Training the three models takes about three minutes on a laptop processor. For a CPU-only PyTorch, which is much smaller, add <code>--index-url https://download.pytorch.org/whl/cpu</code> when you install torch.",
    pip="torch numpy matplotlib jupyterlab", nb_setup_md=SETUP_MD, nb_setup=SETUP,
    keyterms=[("semantic-segmentation", "semantic segmentation"), ("mean-iou", "mean IoU"), ("encoder-decoder", "encoder-decoder"), ("transposed-convolution", "transposed convolution"), ("skip-connection", "skip connection")],
    prev=("Lesson 25 · Object detection", "What is where.", "../25-detection/"),
    next=("Lesson 27 · RNNs and LSTMs", "Networks with memory.", "../27-rnn-lstm/"),
    next_text="Next, Lesson 27: sequences. Recurrent networks carry a memory from one step to the next, and LSTMs learn what to keep and what to forget.",
    read='<a href="../../sources/#src-d2l">Dive into Deep Learning</a>, Computer Vision chapter, sections on semantic segmentation and the dataset, transposed convolution, and fully convolutional networks. Free; read them after the lesson.',
)

CHEAT = dict(
    lede="Masks, mean IoU against pixel accuracy, context and receptive field, the encoder-decoder and the U-Net’s skips, and what full-size answers cost. Prints on one sheet.",
    key_aria="class IoU equals pixels where both masks give the class divided by pixels where either does; mean IoU averages over classes",
    key=[(None, "IoU_c", "Per class", "over pixels"), ("=", "|pred_c ∩ true_c| ÷ |pred_c ∪ true_c|", "Overlap ÷ union", "mIoU: mean over classes")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#semantic-segmentation">Segmentation</a> gives every pixel a class. The <a href="../../../glossary/#encoder-decoder">encoder</a> shrinks the picture to see whole objects; the decoder grows it back with <a href="../../../glossary/#transposed-convolution">transposed convolutions</a>; <a href="../../../glossary/#skip-connection">skips</a> bring back exact edges.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>4 × 4 example</td><td class="eq">square 3/5 = 0.6 · mIoU 0.72</td></tr><tr><td>“All background”</td><td class="eq">pixels 69.8% · mIoU 0.17</td></tr><tr><td>U-Net sizes</td><td class="eq">32 → 16 → 8 → 16 → 32</td></tr></table>'),
     dict(h="Shape scenes, test set", body='<table><tr><td>Local 5 × 5</td><td class="eq">mIoU 0.49 · edges 78%</td></tr><tr><td>Encoder-decoder</td><td class="eq">mIoU 0.84 · edges 86%</td></tr><tr><td>U-Net</td><td class="eq">mIoU 0.87 · edges 91.5%</td></tr><tr><td>Inside pixels</td><td class="eq">88% → 98.3% → 98.4%</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz, 1 thread: U-Net 1.4 to 2.2 ms per 32 × 32 scene, 13 to 21 ms at 128 × 128.</li><li>Full-size maps cost: work grows with pixels.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Pixel accuracy hides missed small classes.</li><li>Context fixes insides; skips fix edges.</li><li>Semantic masks cannot count objects.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>a = enc1(x); b = enc2(pool(a)); m = mid(pool(b))          # 32, 16, 8\nu = dec2(torch.cat([up2(m), b], 1))                        # back to 16, join skip\nu = dec1(torch.cat([up1(u), a], 1))                        # back to 32, join skip\nmask = head(u).argmax(1)                                   # a class per pixel\nloss = F.cross_entropy(head(u), true_mask)                 # cross-entropy per pixel</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch, so use Colab or your own computer; it needs no internet. "
          "It follows the lesson: the scenes, mIoU by hand, three models, training, the measured comparison, the masks, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The shape scenes"),
 ("code", CORE_SCENE.strip() + "\nXtr, Mtr = make_set(3000, 1); Xte, Mte = make_set(300, 3)\nprint(\"scenes: training\", len(Xtr), \"| test\", len(Xte))\nprint(\"share of test pixels:\", {n: f\"{(Mte == c).float().mean().item():.1%}\" for c, n in enumerate(NAMES)})\nCM = ListedColormap([\"#eeeeee\", \"#d62728\", \"#1f77b4\", \"#2ca02c\"])\nfig, ax = plt.subplots(2, 6, figsize=(10, 3.4))\nfor k in range(6):\n    ax[0, k].imshow(Xte[k, 0], cmap=\"gray_r\", vmin=0, vmax=1); ax[1, k].imshow(Mte[k], cmap=CM, vmin=0, vmax=3)\nfor a in ax.ravel(): a.axis(\"off\")\nplt.suptitle(\"top: scenes, bottom: true masks (red disc, blue square, green triangle)\", fontsize=9); plt.show()"),
 ("md", "## 2. Scoring a mask: the 4 × 4 example"),
 ("code", "T = np.zeros((4, 4), int); T[1:3, 1:3] = 1\nP = T.copy(); P[2, 2] = 0; P[0, 1] = 1\nfor c, name in [(0, \"background\"), (1, \"square\")]:\n    both, either = ((P == c) & (T == c)).sum(), ((P == c) | (T == c)).sum()\n    print(f\"{name}: {both} / {either} = {both / either:.3f}\")\nprint(f\"pixel accuracy {(P == T).mean():.1%}\")\nprint(f\"'all background' on the test scenes: pixel accuracy {(Mte == 0).float().mean().item():.1%}, mIoU {(Mte == 0).float().mean().item() / 4:.2f}\")"),
 ("md", "## 3. Three models\n\n`Local` sees only a 5 × 5 patch per pixel. `EncDec` shrinks to 8 × 8 and grows back. With `skips=True` it is a U-Net."),
 ("code", "import torch.nn as nn, torch.nn.functional as F\n" + CORE_MODELS.strip() + "\nfor name, m in [(\"local\", Local()), (\"encoder-decoder\", EncDec(False)), (\"U-Net\", EncDec(True))]:\n    print(f\"{name:>15}: {sum(p.numel() for p in m.parameters()):,} parameters, output {tuple(m(Xte[:1]).shape)}\")\nu = EncDec(True); a = u.d1(Xte[:1]); b = u.d2(F.max_pool2d(a, 2)); mid = u.mid(F.max_pool2d(b, 2))\nprint(\"U-Net sizes: enc1\", tuple(a.shape[1:]), \"enc2\", tuple(b.shape[1:]), \"middle\", tuple(mid.shape[1:]), \"after first up-step\", tuple(u.u2(mid).shape[1:]))"),
 ("md", "## 4. Train all three\n\nAdam, learning rate 0.002, batch 32, 15 epochs each. About three minutes in all on a laptop processor."),
 ("code", CORE_TRAIN.strip() + "\nmodels = {}\nfor name, make in [(\"local\", Local), (\"encoder-decoder\", lambda: EncDec(False)), (\"U-Net\", lambda: EncDec(True))]:\n    t0 = time.time(); torch.manual_seed(0); models[name] = train_seg(make(), Xtr, Mtr); models[name].eval()\n    print(f\"{name} trained in {time.time() - t0:.0f} s\")"),
 ("md", "## 5. Measured: pixel accuracy, IoU per shape, edges and insides"),
 ("code", "band = torch.zeros_like(Mte, dtype=torch.bool)\nband[:, 1:, :] |= Mte[:, 1:, :] != Mte[:, :-1, :]; band[:, :-1, :] |= Mte[:, 1:, :] != Mte[:, :-1, :]\nband[:, :, 1:] |= Mte[:, :, 1:] != Mte[:, :, :-1]; band[:, :, :-1] |= Mte[:, :, 1:] != Mte[:, :, :-1]\nprint(f\"pixels next to a boundary: {band.float().mean().item():.1%}\")\npreds = {}\nfor name, m in models.items():\n    pa, ious, mi = evaluate(m, Xte, Mte)\n    with torch.no_grad(): p = m(Xte).argmax(1)\n    preds[name] = p\n    print(f\"{name:>15}: pixels {pa:.1%} | IoU \" + \" \".join(f\"{n} {v:.3f}\" for n, v in zip(NAMES, ious)) + f\" | mIoU {mi:.3f} | boundary {(p[band] == Mte[band]).float().mean().item():.1%} | inside {(p[~band] == Mte[~band]).float().mean().item():.1%}\")"),
 ("md", "## 6. Look at the masks"),
 ("code", "fig, ax = plt.subplots(5, 6, figsize=(10, 8.6))\nfor k in range(6):\n    ax[0, k].imshow(Xte[k, 0], cmap=\"gray_r\", vmin=0, vmax=1); ax[1, k].imshow(Mte[k], cmap=CM, vmin=0, vmax=3)\n    for r, name in enumerate(preds, start=2): ax[r, k].imshow(preds[name][k], cmap=CM, vmin=0, vmax=3)\nfor r, t in enumerate([\"scene\", \"true\", \"local\", \"enc-dec\", \"U-Net\"]): ax[r, 0].set_ylabel(t)\nfor a in ax.ravel(): a.set_xticks([]); a.set_yticks([])\nplt.show()"),
 ("md", "## 7. Edge corner: what full-size answers cost\n\nThe lesson’s numbers come from the course machine. These are yours."),
 ("code", "def median_time(f, n):\n    for _ in range(5): f()\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\npath = os.path.join(tempfile.gettempdir(), \"l26.pt\"); torch.save(models[\"U-Net\"].state_dict(), path)\nprint(\"U-Net file:\", os.path.getsize(path), \"bytes\")\nbig = torch.rand(1, 1, 128, 128)\nfor threads in sorted({1, torch.get_num_threads()}):\n    torch.set_num_threads(threads)\n    with torch.inference_mode():\n        for name, m in models.items():\n            print(f\"{threads} thread(s) {name:>15}: one scene {median_time(lambda: m(Xte[:1]), 100) * 1e3:.2f} ms | 128 x 128 {median_time(lambda: m(big), 30) * 1e3:.1f} ms | all {len(Xte)} scenes {median_time(lambda: m(Xte), 10) * 1e3:.0f} ms\")"),
 ("md", "## Try changing this\n\n- Give the local model a 9 × 9 view (four 3 × 3 layers). How much does the inside improve?\n- Remove only the full-size skip from the U-Net. Which pixels get worse?\n- Make the background brighter than some shapes. Does the U-Net still find them?"),
]

F = "../lessons/26-segmentation/"
TERMS = [
 dict(id="semantic-segmentation", name="Semantic segmentation", also="segmentation, pixel labelling", defn="Giving every pixel of a picture a class, so the output is a mask the same size as the input. Objects of the same class that touch merge into one region.",
      phys="A sprayer camera marks each pixel crop or weed and sprays only the weeds.", first=(F + "#pixels", "Lesson 26 · 1 A label per pixel"), rel=["mean-iou", "encoder-decoder", "object-detection"]),
 dict(id="mean-iou", name="Mean IoU", also="mIoU, Jaccard, Dice (a close relative)", defn="For each class, the pixels where both masks give that class divided by the pixels where either does; then the mean over classes. Unlike pixel accuracy, it is not fooled by a large background.",
      phys="Answering “background” everywhere: 69.8% of pixels right, but mIoU 0.17.", first=(F + "#score", "Lesson 26 · 2 Scoring a mask"), rel=["iou", "semantic-segmentation"]),
 dict(id="encoder-decoder", name="Encoder-decoder", also="encoder, decoder", defn="A network in two halves: the encoder compresses the input into a small, meaningful representation; the decoder expands it back into the output, such as a full-size mask or a sentence.",
      phys="32 × 32 shrinks to 8 × 8, where each value has seen most of the scene, then grows back to 32 × 32.", first=(F + "#unet", "Lesson 26 · 4 Encoder and decoder"), rel=["transposed-convolution", "skip-connection"]),
 dict(id="transposed-convolution", name="Transposed convolution", also="up-convolution, deconvolution (a misnomer)", defn="A learned way to grow a feature map: each input value is spread over a block of output positions, weighted by the filter. With a 2 × 2 filter and stride 2 it doubles each side.",
      phys="8 × 8 becomes 16 × 16 in the U-Net’s decoder.", first=(F + "#unet", "Lesson 26 · 4 Encoder and decoder"), rel=["encoder-decoder", "convolution"]),
 dict(id="skip-connection", name="Skip connection", also="shortcut, residual connection (when added rather than joined)", defn="A path that carries a layer’s output past later layers to be joined or added further on. In a U-Net it brings full-detail encoder maps to the decoder; in residual networks and transformers it adds a layer’s input to its output.",
      phys="Skips lifted the U-Net’s accuracy on boundary pixels from 86.0% to 91.5%.", first=(F + "#unet", "Lesson 26 · 4 Encoder and decoder"), rel=["encoder-decoder"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l26_yt.py"))
