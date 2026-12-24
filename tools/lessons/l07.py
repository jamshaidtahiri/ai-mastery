"""Lesson 7 · Linear regression. Every number recomputed in the notebook.
Data: five deliveries, distance 1-5 km, charge 110, 140, 200, 220, 260 rupees. Best line: 38 per km + 72, MSE 56, R² 0.981."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="fit", toc="Predict a number", h2="Predicting a number from a number", body=f'''
  <p>A courier in your town charges by distance. Your last five deliveries:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:520px"><thead><tr><th>distance (km)</th><th>1</th><th>2</th><th>3</th><th>4</th><th>5</th></tr></thead><tbody>
   <tr><th>charge (rupees)</th><td>110</td><td>140</td><td>200</td><td>220</td><td>260</td></tr></tbody></table></div>
  <p>What will a 6 km delivery cost? The points almost sit on a straight line, so a good guess is a line: charge = w × distance + b. Two numbers describe it, and both mean something you could check at the counter:</p>
  <div class="ex">
   <div><h3>w, the slope</h3><p>Rupees per extra kilometre. If w = 38, each extra km adds 38 rupees.</p></div>
   <div><h3>b, the intercept</h3><p>The charge at 0 km: a fixed booking fee. The line crosses the charge axis at b.</p></div>
  </div>
  <p>Finding the w and b that fit the data best is <a href="{G}linear-regression">linear regression</a>. “Regression” just means predicting a number (a charge, a temperature, a voltage) rather than a category. The thing you predict from, here distance, is called a <a href="{G}feature">feature</a>.</p>'''))

S.append(dict(id="residual", toc="Residuals", h2="How far off is a line? Residuals and the loss", body=f'''
  <p>Try the line w = 40, b = 60. It predicts 100, 140, 180, 220, 260. Compare with what you paid:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:600px"><thead><tr><th>km</th><th>paid</th><th>line says</th><th>residual</th><th>residual²</th></tr></thead><tbody>
   <tr><td>1</td><td>110</td><td>100</td><td>10</td><td>100</td></tr><tr><td>2</td><td>140</td><td>140</td><td>0</td><td>0</td></tr><tr><td>3</td><td>200</td><td>180</td><td>20</td><td>400</td></tr><tr><td>4</td><td>220</td><td>220</td><td>0</td><td>0</td></tr><tr><td>5</td><td>260</td><td>260</td><td>0</td><td>0</td></tr></tbody></table></div>
  <p>The gap between what happened and what the line says is the <a href="{G}residual">residual</a>: actual − predicted. Square each one and average them, and you have the <a href="{G}mean-squared-error">mean squared error</a> from Lesson 4: (100 + 0 + 400 + 0 + 0) ÷ 5 = <b>100</b>.</p>
  <p>On the picture, each squared residual is a real square drawn on the gap. The best line makes their total area as small as possible, which is why this is called <a href="{G}least-squares">least squares</a>.</p>
  <div class="lab2">
   <svg id="r1" class="fig2" viewBox="0 0 380 300" role="img" aria-label="The five deliveries, your line, and a square on each gap"></svg>
   <div>
    <div class="ctl"><label for="rw">Slope w (rupees per km)</label><input id="rw" type="range" min="0" max="80" step="1" value="40"><output id="rwo">40</output></div>
    <div class="ctl"><label for="rb">Intercept b (fixed fee)</label><input id="rb" type="range" min="0" max="160" step="1" value="60"><output id="rbo">60</output></div>
    <div class="btns"><button id="rbest" class="am-btn pri">Show the best line</button><button id="rreset">Back to 40 and 60</button></div>
    <div class="res" id="rres" aria-live="polite"></div>
   </div>
  </div>
  <p>Move the sliders and watch the squares. You can get the mean squared error down to 56, but not below: no straight line passes through all five points.</p>
  {quizbox("q1")}'''))

STEP = stepper_html("lrsteps", "Worked example: the best line by hand",
    "Five sums give the exact answer. Press Play, or use Back and Next.", "Step-through of the least-squares formulas on the delivery data", "0 0 440 230")
S.append(dict(id="exact", toc="The exact answer", h2="The best line in five sums", body=f'''
  <p>For one feature there is a short recipe. Its idea: measure everything from the average point, then ask how distance and charge move together.</p>
  {STEP}
  <h3>Now the same thing as a formula</h3>
  <div class="eq">w = Σ (x − x̄)(y − ȳ) ÷ Σ (x − x̄)² &nbsp;&nbsp;&nbsp; b = ȳ − w x̄</div>
  <p>x̄ (say “x bar”) is the average distance and ȳ the average charge. The top sum is large and positive when long trips cost more than average and short trips cost less: the two move together. Dividing by the spread of the distances turns that into rupees per km.</p>
  <div class="note"><p><b>Physical meaning:</b> the best line always passes through the average point (x̄, ȳ) = (3, 186). It is like a seesaw balanced on that point; the slope is set so that the squared gaps above and below cancel out as well as they can.</p></div>
  {quizbox("q2")}'''))

S.append(dict(id="gd", toc="By gradient descent", h2="The same answer by walking downhill", body=f'''
  <p>The recipe works for straight lines, but most models in this course have no recipe. They learn by the method from Lesson 4. The loss L(w, b), the mean squared error, is a bowl over the (w, b) map, and its slopes are:</p>
  <div class="eq">∂L/∂w = average of 2 × error × x &nbsp;&nbsp;&nbsp; ∂L/∂b = average of 2 × error</div>
  <p>Start at w = 0, b = 0 (loss 37,540) and step with η = 0.05. After 1 step: (63.4, 18.6). After 10: (51.3, 23.9). After 100: (40.9, 61.6), loss 75.6. After 1,000 steps: (38.0, 72.0), loss 56, the same line the five sums gave.</p>
  <p>Why so many steps? The bowl is a long, narrow valley, as in Lesson 4: w settles fast, but b creeps along the valley floor. Momentum or Adam would get there sooner, and so would measuring distance from its average, which makes the bowl round. That trick, called centring or <a href="{G}feature-scaling">feature scaling</a>, is used in almost every model.</p>'''))

S.append(dict(id="matrix", toc="Many features", h2="Many features: the same thing with matrices", body=f'''
  <p>Real charges depend on more than distance: weight, time of night, a hill. With features x₁, x₂, …, the prediction is a dot product plus the fee, ŷ = w₁x₁ + w₂x₂ + … + b. That is one row of the matrix-times-vector product from <a href="../02-matrices/#mxv">Lesson 2</a>, so the whole dataset is one line:</p>
  <div class="eq">ŷ = X w</div>
  <p>Each row of X is one delivery. The trick for b: add a column of 1s, so b becomes just one more weight. For our data X has rows (1, 1), (2, 1), (3, 1), (4, 1), (5, 1). Setting the gradient to zero gives the <a href="{G}normal-equations">normal equations</a>:</p>
  <div class="eq">Xᵀ X w = Xᵀ y</div>
  <p>Here XᵀX = [55 15; 15 5] and Xᵀy = (3,170, 930). Solving that 2×2 system, as in the fold at the end of Lesson 2, gives w = 38 and b = 72 once more. With 50 features it is a 51×51 system, which a laptop solves in a blink; with millions of features or examples, gradient descent wins again.</p>'''))

S.append(dict(id="r2", toc="How good is it?", h2="How good is the fit? R²", body=f'''
  <p>A loss of 56 rupees² is hard to judge alone. Compare it with the dumbest possible model: always predict the average charge, 186. Its squared gaps add up to 14,720. The line’s add up to only 280. So the line removes 1 − 280 ÷ 14,720 ≈ <b>0.981</b> of the variation:</p>
  <div class="eq">R² = 1 − (sum of squared residuals) ÷ (sum of squared gaps from the average)</div>
  <p>That number is <a href="{G}r-squared">R²</a>. 1 means a perfect fit, 0 means no better than the average. Here distance explains about 98% of why charges differ. The typical miss is about √56 ≈ 7.5 rupees.</p>
  <p>And the 6 km delivery? 38 × 6 + 72 = <b>300 rupees</b>. That is a guess one step beyond the data, which is fairly safe for a straight line. Predicting a 50 km trip would be much riskier: the courier might charge differently for long trips, and five short deliveries cannot tell you that.</p>
  {quizbox("q3")}'''))

S.append(dict(id="curves", toc="Curves and overfitting", h2="Curves, and a warning about fitting too well", body=f'''
  <p>“Linear” means linear in the weights, not that the picture must be straight. Add x² as a second feature and the same method fits a curve: ŷ = w₂x² + w₁x + b. Add x³ and x⁴ and you can bend it more. Try it:</p>
  <div class="lab2">
   <svg id="p1" class="fig2" viewBox="0 0 380 300" role="img" aria-label="The five deliveries with a fitted line or curve, extended to 6 km"></svg>
   <div>
    <div class="btns" role="group" aria-label="Shape of the model"><button data-deg="1" class="am-btn pri">Straight line</button><button data-deg="2">Gentle curve (x²)</button><button data-deg="4">Wiggly curve (up to x⁴)</button></div>
    <div class="res" id="pres" aria-live="polite"></div>
    <p class="small" id="pnote"></p>
   </div>
  </div>
  <p>The wiggly curve has five numbers to set and only five points, so it passes through every point exactly: a training error of zero. But it says a 6 km trip costs 510 rupees and the booking fee is 310, which is nonsense. It has memorised the noise in five receipts instead of learning the price rule. That is <a href="{G}overfitting">overfitting</a>, and spotting it is the job of Lesson 9.</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where linear regression works every day", body=f'''
  <div class="ex">
   <div><h3>Calibrating a sensor</h3><p>A temperature probe gives a voltage. Measure it at a few known temperatures, fit a line, and the slope and intercept turn every later reading into degrees. Most cheap sensors on a drone or a PCB are calibrated this way.</p></div>
   <div><h3>Fuel and range</h3><p>Litres used against kilometres ridden: the slope is litres per km, and the line predicts how far the motorbike can go on what is left in the tank.</p></div>
   <div><h3>Battery on a small board</h3><p>Fit the battery voltage over the last minutes of flight or runtime and extend the line to the cut-off voltage: a simple time-remaining estimate that runs on any microcontroller.</p></div>
   <div><h3>Trend lines</h3><p>The trendline button in a spreadsheet is least squares. So is “sales grew by about X per month”.</p></div>
   <div><h3>The last layer of a network</h3><p>A neural network that predicts a number often ends in exactly this: a linear layer trained on mean squared error. Everything before it learns good features; this part is Lesson 7.</p></div>
  </div>'''))

S.append(dict(id="why", toc="Why squares", num=False, fold=True, h2="Why squared errors, and not plain gaps?", body='''
  <p>Three reasons. First, squaring makes every gap positive, so misses above and below the line cannot cancel. Second, the squared loss is a smooth bowl with one bottom, so its slope is easy (Lesson 3) and the five-sum recipe exists. Third, a link to Lesson 5: if the noise around the true line follows a bell curve, the line with the least squared error is exactly the most likely line given the data.</p>
  <p>The cost: one very wrong point, say a 1,000-rupee charge from a mistake on the bill, pulls the whole line toward it, because its square is huge. When data has such outliers, people use the absolute error |residual| instead, or remove the bad point first.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · a line through points, residuals and the loss", ["fit", "residual"]),
         ("Find the line", "Sections 3–5 · five sums, gradient descent, matrices", ["exact", "gd", "matrix"]),
         ("Judge it", "Sections 6–7 · R², curves and overfitting", ["r2", "curves"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A delivery of 3 km cost 200 rupees; the line says 180. The residual is…", ["20", "−20", "380", "180"], 0, "Residual = actual − predicted = 200 − 180 = 20.",
   [None, "That is predicted − actual. The residual is actual − predicted.", "That adds them.", "That is the prediction itself."]],
  ["Residuals of a line are 10, 0, 20, 0, 0. Its mean squared error is…", ["6", "30", "100", "500"], 2, "Squares 100, 0, 400, 0, 0 add to 500; divided by 5 gives 100.",
   ["That averages the residuals without squaring.", "That adds the residuals.", None, "That is the sum of squares; divide by 5 for the mean."]],
 ],
 "q2": [
  ["The average distance is 3 km and the average charge 186 rupees. The best line passes through…", ["(0, 186)", "(3, 186)", "(3, 0)", "(186, 3)"], 1, "The least-squares line always goes through the average point (x̄, ȳ).",
   ["That is the average charge at 0 km; the line only passes the average at the average distance.", None, "The line does not pass through 0 rupees at 3 km.", "x comes first: distance, then charge."]],
  ["Σ(x − x̄)(y − ȳ) = 380 and Σ(x − x̄)² = 10. The slope w is…", ["3,800", "38", "0.026", "390"], 1, "w = 380 ÷ 10 = 38 rupees per km.",
   ["That multiplies; divide the top sum by the bottom sum.", None, "That divides the wrong way round.", "That adds them."]],
 ],
 "q3": [
  ["The line’s squared residuals add to 280; the “always guess the average” model’s add to 14,720. R² is about…", ["0.98", "0.02", "52.6", "280"], 0, "R² = 1 − 280 ÷ 14,720 ≈ 0.981.",
   [None, "That is 280 ÷ 14,720 alone; subtract it from 1.", "That divides the wrong way round.", "That is the sum of squared residuals itself."]],
  ["With w = 38 and b = 72, a 6 km delivery is predicted to cost…", ["228", "300", "110", "266"], 1, "38 × 6 + 72 = 228 + 72 = 300 rupees.",
   ["That leaves out the fixed fee b.", None, "That is the 1 km charge from the table.", "Check: 38 × 6 = 228, plus 72."]],
 ],
 "final": [
  ["What does linear regression predict?", ["A number, such as a charge", "A category, such as cat or dog", "A probability for each class", "The best order for a list"], 0, "Regression predicts a quantity, such as a charge or a temperature; classification (Lesson 8) predicts a category.",
   [None, "That is classification, Lesson 8.", "That is what logistic regression gives, Lesson 8.", "That is ranking, Stage 9."]],
  ["In charge = w × distance + b, what does b mean physically?", ["Rupees charged for each km", "The charge at 0 km: a fixed fee", "The average charge over all trips", "The error left over by the line"], 1, "At distance 0 the line gives b: the part of the charge that does not depend on distance.",
   ["That is w, the slope.", None, "The average charge is ȳ = 186; b is 72.", "The error is the residual, not a weight."]],
  ["Why are residuals squared before averaging?", ["To make the numbers smaller", "So misses cannot cancel out", "Because rupees must be positive", "To make the line pass through 0"], 1, "Squares are never negative, so misses above and below cannot cancel, and a miss twice as big costs four times as much.",
   ["Squares make big numbers bigger, not smaller.", None, "The sign of a residual is about direction, not money.", "Squaring has nothing to do with where the line crosses."]],
  ["For one feature, the least-squares slope is…", ["Σ(x − x̄)(y − ȳ) ÷ Σ(x − x̄)²", "Σ(y − ȳ) ÷ Σ(x − x̄), the mean change", "Σ y ÷ Σ x over all the trips", "ȳ ÷ x̄, the average over the average"], 0, "How x and y move together, divided by how much x spreads: 380 ÷ 10 = 38.",
   [None, "Both sums are always 0, so this cannot work.", "930 ÷ 15 = 62: a line through the origin, which ignores the fee.", "186 ÷ 3 = 62, a line through the origin and the average point; it ignores the fee."]],
  ["Gradient descent and the normal equations on the same data give…", ["the same best line", "different lines, both best", "a better line from gradient descent", "nothing, they cannot be compared"], 0, "Both minimise the same loss bowl, which has one bottom: (38, 72).",
   [None, "The squared-error bowl has one lowest point.", "Gradient descent at best reaches the same bottom.", "They answer the same question: the w and b with the least loss."]],
  ["In ŷ = X w, how is the intercept b usually handled?", ["It is left out of the model", "A column of 1s is added to X", "It is added after training", "It is always set to zero"], 1, "With a 1 in every row, that column’s weight is added to every prediction: that weight is b.",
   ["Without b the line must pass through 0, which fits the fee badly.", None, "It is learned together with the other weights.", "Here b = 72; forcing 0 would fit worse."]],
  ["R² = 0 means the model is…", ["perfect on these points", "no better than the average", "wrong by exactly 0 every time", "overfitting the training data"], 1, "R² compares the model’s squared errors with those of always guessing the average; 0 means no improvement.",
   ["Perfect is R² = 1.", None, "A zero error would give R² = 1.", "An overfit model can show R² near 1 on its own training data."]],
  ["A curve passes exactly through all five training points but predicts 510 rupees for 6 km. What is wrong?", ["Nothing, zero error is best", "It memorised the noise", "It needs more features to settle", "The receipts must contain a typo"], 1, "Zero training error with wild predictions is the mark of overfitting: it memorised noise (Lesson 9).",
   ["Zero training error is not the goal; good predictions on new data are.", None, "More features would make the wiggling worse.", "The receipts are fine; the model is too flexible for five points."]],
 ],
}

JS_LAB = r'''
const $=id=>document.getElementById(id),svg=$('r1'),f=AM.fmt;
const x=[1,2,3,4,5],y=[110,140,200,220,260];
const X=v=>40+v*55,Y=v=>270-v*0.8;
const mse=(w,b)=>x.reduce((s,xi,i)=>s+(w*xi+b-y[i])**2,0)/5;
function draw(){
 const w=+$('rw').value,b=+$('rb').value;$('rwo').textContent=w;$('rbo').textContent=b;
 let h='';[0,100,200,300].forEach(v=>h+=`<line x1="35" y1="${Y(v)}" x2="370" y2="${Y(v)}" class="gr"/><text x="30" y="${Y(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 [0,1,2,3,4,5,6].forEach(v=>h+=`<text x="${X(v)}" y="290" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`);
 h+=`<text x="372" y="290" text-anchor="end" class="mut" style="font-size:12px">km</text><text x="40" y="14" class="mut" style="font-size:12px">rupees</text>`;
 x.forEach((xi,i)=>{const p=w*xi+b,r=y[i]-p,s=Math.abs(Y(y[i])-Y(p));const left=r>0?X(xi):X(xi)-s;
  if(s>0.5)h+=`<rect x="${left}" y="${Math.min(Y(y[i]),Y(p))}" width="${s}" height="${s}" style="fill:var(--hot);opacity:.16;stroke:var(--hot);stroke-width:1"/>`;
  h+=`<line x1="${X(xi)}" y1="${Y(y[i])}" x2="${X(xi)}" y2="${Y(p)}" class="hot" stroke-width="1.5"/>`});
 h+=`<line x1="${X(0)}" y1="${Y(b)}" x2="${X(6)}" y2="${Y(w*6+b)}" class="acc" stroke-width="3"/>`;
 x.forEach((xi,i)=>h+=`<circle cx="${X(xi)}" cy="${Y(y[i])}" r="5" class="fink"/>`);
 svg.innerHTML=h;
 const m=mse(w,b);
 $('rres').innerHTML=`<div><span>Mean squared error</span><b class="big">${f(m,1)}</b></div><div><span>Best possible</span><b class="num">56, at w = 38, b = 72</b></div><div><span>Your line at 6 km</span><b class="num">${f(w*6+b,0)} rupees</b></div>`;
}
['rw','rb'].forEach(i=>$(i).addEventListener('input',draw));
$('rbest').onclick=()=>{$('rw').value=38;$('rb').value=72;draw()};$('rreset').onclick=()=>{$('rw').value=40;$('rb').value=60;draw()};
draw();
'''

JS_STEP = r'''
const x=[1,2,3,4,5],y=[110,140,200,220,260],dx=[-2,-1,0,1,2],dy=[-76,-46,14,34,74];
const S=[
 ['The data','Five deliveries: distance x and charge y.','x = 1, 2, 3, 4, 5 &nbsp; y = 110, 140, 200, 220, 260'],
 ['Averages','Add each list and divide by 5.','x̄ = 15 ÷ 5 = <mark>3</mark> &nbsp; ȳ = 930 ÷ 5 = <mark>186</mark>'],
 ['Gaps from the average','Subtract the average from every value.','x − x̄ = −2, −1, 0, 1, 2 &nbsp; y − ȳ = −76, −46, 14, 34, 74'],
 ['Move together','Multiply the two gaps for each delivery and add.','152 + 46 + 0 + 34 + 148 = <mark>380</mark>'],
 ['Spread of x','Square the distance gaps and add.','4 + 1 + 0 + 1 + 4 = <mark>10</mark>'],
 ['Slope','Divide: rupees per km.','w = 380 ÷ 10 = <mark>38</mark>'],
 ['Intercept','The line passes through (3, 186), so the fee is what is left at 0 km.','b = 186 − 38 × 3 = <mark>72</mark>'],
];
const X=v=>40+v*62,Y=v=>205-v*0.62;
function draw(st){
 let h='';[0,100,200,300].forEach(v=>h+=`<line x1="35" y1="${Y(v)}" x2="420" y2="${Y(v)}" class="gr"/><text x="30" y="${Y(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 [1,2,3,4,5].forEach(v=>h+=`<text x="${X(v)}" y="222" text-anchor="middle" class="mut" style="font-size:12px">${v} km</text>`);
 if(st>=1){h+=`<line x1="${X(3)}" y1="${Y(0)}" x2="${X(3)}" y2="${Y(320)}" class="hot" stroke-dasharray="4 4" opacity=".6"/><line x1="35" y1="${Y(186)}" x2="420" y2="${Y(186)}" class="hot" stroke-dasharray="4 4" opacity=".6"/><circle cx="${X(3)}" cy="${Y(186)}" r="6" class="fhot"/><text x="${X(3)+8}" y="${Y(186)-8}" class="hot" style="font-size:12px">(3, 186)</text>`}
 if(st>=2&&st<=4)x.forEach((xi,i)=>{h+=`<rect x="${Math.min(X(xi),X(3))}" y="${Math.min(Y(y[i]),Y(186))}" width="${Math.abs(X(xi)-X(3))}" height="${Math.abs(Y(y[i])-Y(186))}" style="fill:${dx[i]*dy[i]>0?'var(--acc)':'var(--hot)'};opacity:${st===3?0.18:0.07}"/>`});
 if(st>=5){const w=38;h+=`<line x1="${X(0.4)}" y1="${Y(w*0.4+72)}" x2="${X(6.1)}" y2="${Y(w*6.1+72)}" class="acc" stroke-width="3"/>`}
 x.forEach((xi,i)=>h+=`<circle cx="${X(xi)}" cy="${Y(y[i])}" r="5" class="fink"/>`);
 return h;
}
AM.stepper('lrsteps',{steps:S,draw});
'''

JS_POLY = r'''
const $=id=>document.getElementById(id),svg=$('p1'),f=AM.fmt;
const x=[1,2,3,4,5],y=[110,140,200,220,260];
// least-squares coefficients, highest power first (recomputed with numpy.polyfit in the notebook)
const C={1:[38,72],2:[-1.4285714,46.5714286,62],4:[5.4166667,-65.8333333,274.5833333,-414.1666667,310]};
const P=(c,v)=>c.reduce((s,a)=>s*v+a,0);
const X=v=>40+v*52,Y=v=>270-v*0.44;
let deg=1;
function draw(){
 const c=C[deg];let h='';
 [0,200,400,600].forEach(v=>h+=`<line x1="35" y1="${Y(v)}" x2="370" y2="${Y(v)}" class="gr"/><text x="30" y="${Y(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 [0,1,2,3,4,5,6].forEach(v=>h+=`<text x="${X(v)}" y="290" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`);
 h+=`<text x="372" y="290" text-anchor="end" class="mut" style="font-size:12px">km</text><rect x="${X(5.15)}" y="20" width="${X(6.2)-X(5.15)}" height="250" style="fill:var(--hot);opacity:.07"/><text x="${X(5.7)}" y="34" text-anchor="middle" class="hot" style="font-size:12px">new trip</text>`;
 let d='';for(let v=0;v<=6.2;v+=0.05)d+=(d?'L':'M')+X(v).toFixed(1)+' '+Y(P(c,v)).toFixed(1);
 h+=`<path d="${d}" fill="none" class="acc" stroke-width="3"/>`;
 x.forEach((xi,i)=>h+=`<circle cx="${X(xi)}" cy="${Y(y[i])}" r="5" class="fink"/>`);
 h+=`<circle cx="${X(6)}" cy="${Y(P(c,6))}" r="6" class="fhot"/>`;
 svg.innerHTML=h;
 const sse=x.reduce((s,xi,i)=>s+(P(c,xi)-y[i])**2,0);
 $('pres').innerHTML=`<div><span>Training error (sum of squares)</span><b class="big">${f(sse<1e-6?0:sse,1)}</b></div><div><span>Predicted fee at 0 km</span><b class="num">${f(P(c,0),0)} rupees</b></div><div><span>Predicted 6 km trip</span><b class="num">${f(P(c,6),0)} rupees</b></div>`;
 $('pnote').textContent=deg===1?'Two numbers, a sensible fee and a sensible 6 km price.':deg===2?'Three numbers: slightly lower error, still sensible.':'Five numbers for five points: zero training error, and nonsense outside the data.';
 svg.parentElement.querySelectorAll('[data-deg]').forEach(b=>b.classList.toggle('pri',+b.dataset.deg===deg));
}
document.querySelectorAll('#curves [data-deg]').forEach(b=>b.onclick=()=>{deg=+b.dataset.deg;draw()});
draw();
'''

LESSON = dict(
    num=7, slug="07-linear-regression", stage=2, stage_name="Classical machine learning and probabilistic models", concept="linreg",
    title="Linear regression: fitting a line by minimising error", short="Linear regression",
    lede="What will a 6 km delivery cost? You will draw a line through real charges, measure its misses as squares, find the best line with five sums and again by walking downhill, and see a curve that fits perfectly and predicts nonsense.",
    minutes=50, needs="needs Lessons 2 and 4",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_LAB, JS_STEP, JS_POLY],
    notebook="lesson-07-linear-regression.ipynb",
    nb_intro="Now type it yourself. The notebook computes residuals and the loss for any line, finds the best line with the five sums, with gradient descent and with the normal equations, checks it against scikit-learn, works out R², and fits curves of rising degree to see overfitting happen.",
    keyterms=[("linear-regression", "linear regression"), ("feature", "feature"), ("residual", "residual"), ("least-squares", "least squares"), ("normal-equations", "normal equations"), ("feature-scaling", "feature scaling"), ("r-squared", "R²"), ("overfitting", "overfitting")],
    prev=("Lesson 6 · Information", "The last maths lesson: entropy and cross-entropy.", "../06-information/"),
    next=("Lesson 8 · Logistic regression", "One neuron that answers yes or no.", "../08-logistic-regression/"),
    next_text="Next, Lesson 8: logistic regression, the same idea bent through a sigmoid so the model answers yes or no, trained with the cross-entropy from Lesson 6.",
    read='<a href="../../sources/#src-mml">Mathematics for Machine Learning</a>, chapter 9, sections 9.1 and 9.2 (problem formulation, parameter estimation and least squares). Free; read it after the lesson.',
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
    lede="Residuals, least squares, the five-sum recipe, the normal equations, R² and overfitting on one page. Prints on one sheet.",
    key_aria="predicted y equals w times x plus b",
    key=[(None, "ŷ", "Prediction", "the line’s value"), ("=", "w x", "Slope × feature", "per-unit change"), ("+", "b", "Intercept", "value at x = 0")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#linear-regression">Linear regression</a> fits ŷ = w x + b to data by making the mean of the squared <a href="../../../glossary/#residual">residuals</a> as small as possible (<a href="../../../glossary/#least-squares">least squares</a>). One feature has a short recipe; many features use matrices or gradient descent.</p>'),
     dict(h="Formulas", body='<table><tr><td>Residual</td><td class="eq">y − ŷ</td></tr><tr><td>Slope</td><td class="eq">w = Σ(x−x̄)(y−ȳ) ÷ Σ(x−x̄)²</td></tr><tr><td>Intercept</td><td class="eq">b = ȳ − w x̄</td></tr><tr><td>Normal equations</td><td class="eq">XᵀX w = Xᵀy</td></tr><tr><td>R²</td><td class="eq">1 − SSE ÷ SST</td></tr></table>'),
     dict(h="Delivery example", body='<table><tr><td>Data</td><td>1–5 km → 110, 140, 200, 220, 260</td></tr><tr><td>Averages</td><td class="eq">x̄ = 3, ȳ = 186</td></tr><tr><td>Sums</td><td class="eq">380 and 10</td></tr><tr><td>Best line</td><td class="eq">38 per km + 72, MSE 56</td></tr><tr><td>R²</td><td class="eq">1 − 280 ÷ 14,720 ≈ 0.981</td></tr><tr><td>6 km</td><td class="eq">300 rupees</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li><b>w:</b> change in output per unit of input (rupees per km, volts per degree).</li><li><b>b:</b> the output when the input is 0 (a fixed fee, a sensor offset).</li><li>The best line passes through the average point.</li><li>R² is the share of the variation the line explains.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Zero training error with wild predictions is <a href="../../../glossary/#overfitting">overfitting</a>.</li><li>Predicting far outside the data is risky.</li><li>One huge outlier drags a least-squares line.</li><li>Scale or centre features before gradient descent.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>x = np.array([1, 2, 3, 4, 5.]); y = np.array([110, 140, 200, 220, 260.])\nw = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean())**2).sum()   # 38.0\nb = y.mean() - w * x.mean()                                               # 72.0\nfrom sklearn.linear_model import LinearRegression\nLinearRegression().fit(x[:, None], y).coef_                               # array([38.])</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the delivery data and residuals, "
          "a slider lab for any line, the five-sum recipe, gradient descent, the normal equations, scikit-learn, R² and overfitting. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The data, residuals and the loss\n\nFive deliveries: distance in km and the charge in rupees. Model: charge = w × distance + b."),
 ("code", "x = np.array([1, 2, 3, 4, 5.0])\ny = np.array([110, 140, 200, 220, 260.0])\n\ndef predict(w, b, x=x):\n    return w * x + b\n\ndef mse(w, b):\n    return np.mean((y - predict(w, b)) ** 2)\n\nr = y - predict(40, 60)\nprint(\"line w=40, b=60 predicts:\", predict(40, 60))\nprint(\"residuals:\", r, \"| squared:\", r ** 2, \"| MSE:\", mse(40, 60))"),
 ("code", "def plot_line(w=40, b=60):\n    p = predict(w, b)\n    plt.figure(figsize=(5, 3.4))\n    for xi, yi, pi in zip(x, y, p):\n        s = abs(yi - pi)\n        plt.gca().add_patch(plt.Rectangle((xi if yi > pi else xi - s / 60, min(yi, pi)), s / 60, s, alpha=.15, color=\"crimson\"))\n        plt.plot([xi, xi], [yi, pi], color=\"crimson\")\n    g = np.linspace(0, 6, 50)\n    plt.plot(g, predict(w, b, g), lw=3); plt.plot(x, y, \"ko\")\n    plt.ylim(0, 340); plt.xlabel(\"km\"); plt.ylabel(\"rupees\")\n    plt.title(f\"MSE = {mse(w, b):.1f}  (best is 56)\"); plt.grid(alpha=.3); plt.show()\n\nwidgets.interact(plot_line, w=(0, 80, 1), b=(0, 160, 1));"),
 ("md", "The squares are drawn squashed sideways (width ÷ 60) so they fit on the plot; their heights are the residuals."),
 ("md", "## 2. The best line in five sums"),
 ("code", "xbar, ybar = x.mean(), y.mean()\ndx, dy = x - xbar, y - ybar\nprint(\"averages:\", xbar, ybar)\nprint(\"gaps:\", dx, dy)\nprint(\"sum of (x-xbar)(y-ybar):\", (dx * dy).sum(), \"| sum of (x-xbar)^2:\", (dx ** 2).sum())\nw = (dx * dy).sum() / (dx ** 2).sum()\nb = ybar - w * xbar\nprint(f\"w = {w}, b = {b}, MSE = {mse(w, b)}\")"),
 ("md", "## 3. The same answer by gradient descent (Lesson 4)"),
 ("code", "w, b, lr = 0.0, 0.0, 0.05\nprint(f\"start: loss {mse(w, b):,.0f}\")\nfor step in range(1, 1001):\n    e = predict(w, b) - y\n    w, b = w - lr * np.mean(2 * e * x), b - lr * np.mean(2 * e)\n    if step in (1, 10, 100, 1000):\n        print(f\"step {step:>4}: w = {w:.2f}, b = {b:.2f}, loss = {mse(w, b):.2f}\")\n\n# centring the feature makes the bowl round, so far fewer steps are needed\nxc = x - x.mean()\nw2, b2 = 0.0, 0.0\nfor step in range(1, 51):\n    e = w2 * xc + b2 - y\n    w2, b2 = w2 - 0.1 * np.mean(2 * e * xc), b2 - 0.1 * np.mean(2 * e)\nprint(f\"centred, 50 steps: w = {w2:.2f}, b at the average point = {b2:.2f}, so b = {b2 - w2 * x.mean():.2f}\")"),
 ("md", "## 4. Many features: the normal equations\n\nAdd a column of 1s so b is just another weight, then solve XᵀX w = Xᵀy."),
 ("code", "X = np.c_[x, np.ones(5)]\nprint(\"X:\\n\", X)\nprint(\"XᵀX:\\n\", X.T @ X, \"\\nXᵀy:\", X.T @ y)\nprint(\"solve:\", np.linalg.solve(X.T @ X, X.T @ y))\nprint(\"lstsq (the safer way):\", np.linalg.lstsq(X, y, rcond=None)[0])"),
 ("code", "from sklearn.linear_model import LinearRegression\nmodel = LinearRegression().fit(x.reshape(-1, 1), y)\nprint(\"scikit-learn: w =\", model.coef_[0], \"b =\", model.intercept_)\nprint(\"6 km:\", model.predict([[6]])[0], \"rupees\")"),
 ("md", "## 5. How good is the fit? R²"),
 ("code", "sse = np.sum((y - predict(38, 72)) ** 2)\nsst = np.sum((y - y.mean()) ** 2)\nprint(\"SSE (line):\", sse, \"| SST (always guess the average):\", sst)\nprint(\"R² =\", round(1 - sse / sst, 4), \"| scikit-learn says:\", round(model.score(x.reshape(-1, 1), y), 4))\nprint(\"typical miss ≈ sqrt(MSE) =\", round(np.sqrt(sse / 5), 2), \"rupees\")"),
 ("md", "## 6. Curves and overfitting\n\nFit polynomials of degree 1, 2 and 4. Degree 4 has five numbers for five points."),
 ("code", "g = np.linspace(0, 6.2, 200)\nplt.figure(figsize=(5, 3.4))\nfor d, col in [(1, \"navy\"), (2, \"teal\"), (4, \"crimson\")]:\n    c = np.polyfit(x, y, d)\n    sse = np.sum((np.polyval(c, x) - y) ** 2)\n    print(f\"degree {d}: training SSE {sse:8.2f} | fee at 0 km {np.polyval(c, 0):6.1f} | 6 km {np.polyval(c, 6):6.1f}\")\n    plt.plot(g, np.polyval(c, g), color=col, label=f\"degree {d}\")\nplt.plot(x, y, \"ko\"); plt.axvspan(5.15, 6.2, alpha=.08, color=\"crimson\")\nplt.ylim(0, 600); plt.xlabel(\"km\"); plt.ylabel(\"rupees\"); plt.legend(); plt.show()"),
 ("md", "## Try changing this\n\n- Change the 3 km charge from 200 to 400 (a billing mistake). How far does the best line move? That is the pull of one outlier.\n- Add a sixth delivery, 6 km for 300 rupees, and refit degree 4. Does it calm down?\n- In section 3, try learning rates 0.01 and 0.07."),
]

F = "../lessons/07-linear-regression/"
TERMS = [
 dict(id="linear-regression", name="Linear regression", also="least-squares regression, line of best fit", defn="Predicting a number as a weighted sum of features plus an intercept, with the weights chosen to make the mean squared error smallest.",
      phys="A courier’s charge as 38 rupees per km plus a 72-rupee fee, fitted from five receipts.", first=(F + "#fit", "Lesson 7 · 1 Predict a number"), rel=["residual", "least-squares", "mean-squared-error"]),
 dict(id="feature", name="Feature", also="input variable, predictor, x", defn="One measured input a model uses to make its prediction.",
      phys="Distance in km for a delivery charge; temperature, vibration and current for a motor’s health.", first=(F + "#fit", "Lesson 7 · 1 Predict a number"), rel=["linear-regression", "feature-scaling"]),
 dict(id="residual", name="Residual", also="error, miss", defn="Actual value minus the model’s prediction for one example.",
      phys="Paid 200 rupees, the line said 180: the residual is 20 rupees, the vertical gap on the plot.", first=(F + "#residual", "Lesson 7 · 2 Residuals"), rel=["mean-squared-error", "least-squares"]),
 dict(id="least-squares", name="Least squares", also="ordinary least squares, OLS", defn="Choosing a model’s weights to make the sum of squared residuals as small as possible.",
      phys="Drawing a square on every gap between the data and the line, and moving the line until their total area is smallest.", first=(F + "#residual", "Lesson 7 · 2 Residuals"), rel=["residual", "linear-regression", "normal-equations"]),
 dict(id="normal-equations", name="Normal equations", also="XᵀX w = Xᵀy", defn="The equations you get by setting the gradient of the squared error to zero; solving them gives the least-squares weights exactly.",
      phys="For the deliveries, [55 15; 15 5] (w, b) = (3,170, 930), which gives w = 38 and b = 72.", first=(F + "#matrix", "Lesson 7 · 5 Many features"), rel=["least-squares", "transpose", "inverse"]),
 dict(id="feature-scaling", name="Feature scaling", also="centring, standardising, normalising", defn="Shifting and stretching each feature, often to mean 0 and spread 1, so that gradient descent sees a round bowl instead of a narrow valley.",
      phys="Measuring distance from the average trip instead of from the shop: the same line is found in 50 steps instead of 1,000.", first=(F + "#gd", "Lesson 7 · 4 By gradient descent"), rel=["gradient-descent", "feature"]),
 dict(id="r-squared", name="R²", also="coefficient of determination, R squared", defn="1 minus the model’s squared error divided by the squared error of always guessing the average. 1 is perfect; 0 is no better than the average.",
      phys="0.981 for the deliveries: distance explains about 98% of why charges differ.", first=(F + "#r2", "Lesson 7 · 6 How good is it?"), rel=["linear-regression", "residual"]),
 dict(id="overfitting", name="Overfitting", also="memorising, high variance", defn="When a model fits its training examples, noise included, so closely that it predicts badly on new ones.",
      phys="A curve through all five receipts that says a 6 km trip costs 510 rupees.", first=(F + "#curves", "Lesson 7 · 7 Curves and overfitting"), rel=["r-squared", "linear-regression"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l07_yt.py"))
