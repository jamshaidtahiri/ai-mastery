"""Lesson 45 · Frames, rotations and kinematics.
Experiment (course machine, NumPy, /home/user/s8/l45/exp.py): every number on the page is computed there and stored in l45_results.json.
Rotating (1, 0) by 30 degrees gives (0.866, 0.5). A drone at (10, 5) heading 90 degrees sees an object 3 m ahead and 1 m to its left:
in the map it is at (9, 8); the map point (8, 9) is (4, 2) in the drone's frame. Two 90-degree turns in the two orders leave the nose at
(0, 0, -1) and (0, 1, 0). At pitch 90 degrees, yaw 30 and roll -30 give the same rotation (gimbal lock). Two-link arm 1.0 m and 0.8 m:
30 and 45 degrees put the tip at (1.073, 1.273); the target (1.2, 0.6) has two answers, (-9.83, 84.26) and (62.96, -84.26) degrees.
Damped least squares from (0.1, 0.1) rad: 8 / 7 / 21 steps for damping 0.05 / 0.2 / 0.5; for the out-of-reach target (2, 0) damping 0.05
thrashes and stops at (1.328, -0.023), 0.2 and 0.5 stretch the arm to (1.8, 0). Edge corner (Intel Xeon 2.10 GHz): 200,000 small rotations
in float32 leave an orthogonality error of 0.006 (float64 2e-11); re-orthogonalising every 1,000 steps keeps float32 at 3e-8.
Moving 100,000 points: 1.17 ms float64, 0.73 ms float32. Forward kinematics 1.6 us per call; numerical inverse kinematics 139 us.
Reading: Lynch and Park, Modern Robotics, chapters 2 to 6 (chapter titles checked on the book's page, free preprint PDF)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l45_results.json")))
DR = R["drift_200k"]; DM = R["ik_damp"]; S1, S2 = R["ik_sols"]

def f(v, d=3): return f"{v:.{d}f}".replace("-", "−")

S = []
S.append(dict(id="why", toc="Where is it?", h2="Where is it? It depends who is asking", body=f'''
  <p>Stage 8 moves from programs to machines that move: drones, robot arms, wheeled robots. The first question any of them has to answer is <i>where things are</i>. That question has no single answer. The camera on your drone says the landing pad is “3 metres ahead and 1 to the left”. The map says the pad is at (9, 8). Both are right; they are measured from different places, facing different ways.</p>
  <p>Each of those viewpoints is a <a href="{G}coordinate-frame">coordinate frame</a>: an origin (where zero is) and a set of axes (which way is x, which way is y). Robots juggle several at once: the <b>world</b> or map frame, fixed to the ground; the <b>body</b> frame, fixed to the drone and moving with it; the <b>camera</b> frame, fixed to a camera that may turn on a gimbal. Every sensor reading arrives in its own frame, and every command has to be given in the frame the motors understand.</p>
  <p>You do this yourself without noticing. When someone on the phone says “turn left at the petrol pump”, you turn <i>your</i> left, not theirs. This lesson writes that turn as numbers: a rotation and a shift, which a computer can apply a million times a second.</p>
'''))

S.append(dict(id="rot2", toc="Rotations in 2D", h2="Turning a point: the rotation matrix", body=f'''
  <p>Start flat, on a sheet of paper. Take the point (1, 0), one step along x, and turn it 30° anticlockwise about the origin. From school trigonometry it lands at (cos 30°, sin 30°) = ({f(R["rot30"][0])}, {f(R["rot30"][1])}). The point (0, 1) turns to (−sin 30°, cos 30°) = (−0.5, 0.866).</p>
  <p>Any other point is some of x plus some of y, so it turns by the same amounts. Put the two turned axes side by side as columns and you have the <a href="{G}rotation-matrix">rotation matrix</a>:</p>
  <p class="eq">R(θ) = [ cos θ  −sin θ ; sin θ  cos θ ],  p′ = R p</p>
  <p>Worked example: the point (2, 1) turned by 30° is (0.866 × 2 − 0.5 × 1, 0.5 × 2 + 0.866 × 1) = (1.232, 1.866). Its length was √5 ≈ 2.236 and is still 2.236: turning never stretches.</p>
  <p>Three facts make rotation matrices easy to live with, and each has a plain meaning:</p>
  <ul>
   <li><b>The columns are the new axes.</b> Read a rotation matrix by looking at its columns: they say where x and y point after the turn.</li>
   <li><b>Undoing is transposing.</b> The columns are unit length and at right angles (the dot products of Lesson 1 are 0 and 1), so Rᵀ R = I. To turn back, use Rᵀ: no division, no inverse to compute.</li>
   <li><b>The determinant is 1.</b> Areas are kept and nothing is mirrored. A matrix with determinant −1 would turn a left hand into a right hand.</li>
  </ul>
'''))

STEPS = stepper_html("frsteps", "Worked example: from the drone’s view to the map",
    "The drone is at (10, 5) in the map, facing 90° (map north). Its camera sees the pad 3 m ahead and 1 m to its left. Press Play, or use Back and Next.",
    "Step-through of turning a point from the drone frame into the map frame and back", viewbox="0 0 420 320")

S.append(dict(id="transform", toc="Turn and shift", h2="Turn, then shift: the homogeneous transform", body=f'''
  <p>A frame differs from another by a turn <i>and</i> a shift. To move a point from the drone’s frame to the map: turn it by the drone’s heading, then add the drone’s position.</p>
  <p class="eq">p<sub>map</sub> = R(heading) · p<sub>drone</sub> + t</p>
  {STEPS}
  <p>Writing “turn then add” every time gets clumsy when frames chain: camera to body, body to map. The trick is to add a 1 to every point, (x, y, 1), and pack R and t into one 3 × 3 matrix, the <a href="{G}homogeneous-transform">homogeneous transform</a>:</p>
  <p class="eq">T = [ R  t ; 0 0 1 ],  T · (x, y, 1) = (R(x, y) + t, 1)</p>
  <p>Now a chain of frames is a chain of matrix products, T<sub>map←camera</sub> = T<sub>map←body</sub> · T<sub>body←camera</sub>, worked out once and then applied to every point. Going back is the inverse, which for a transform is cheap: turn by Rᵀ and shift by −Rᵀt. Checked on the course machine: the map point (8, 9) is ({f(R["back_body"][0],0)}, {f(R["back_body"][1],0)}) in the drone’s frame, 4 m ahead and 2 m to its left. In 3D everything is the same with 4 × 4 matrices.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="rot3", toc="Rotations in 3D", h2="Three dimensions: order matters", body=f'''
  <p>A drone turns in three ways. Name them by the axes of its body: <b>roll</b> about the nose (one wing down), <b>pitch</b> about the wings (nose up or down), <b>yaw</b> about the vertical (turn left or right). Each alone is a 2D rotation in a plane, and three of them together, the <a href="{G}euler-angles">Euler angles</a>, describe any orientation.</p>
  <p>But in 3D, the order of turns changes the result. Hold a phone flat in front of you, screen up, top pointing away. Yaw it 90° to the left, then pitch it 90°. Now start again and pitch first, then yaw. The phone ends up pointing two different ways. Measured with matrices, a nose that starts along x ends at ({", ".join(f(v,0) for v in R["yaw_then_pitch"])}) one way and ({", ".join(f(v,0) for v in R["pitch_then_yaw"])}) the other. Matrix products do not commute, and neither do turns. Any code that uses Euler angles has to say which order it means; the usual one for aircraft is yaw, then pitch, then roll.</p>
  <p>Euler angles have a worse problem, <a href="{G}gimbal-lock">gimbal lock</a>. Pitch the nose straight up (90°). Now yaw and roll turn the drone about the same line, so one of the three numbers no longer does anything: on the course machine, yaw 30° with roll 0° gives <i>exactly</i> the same rotation as yaw 0° with roll −30° (checked: {"same matrix" if R["gimbal_same"] else "different"}). A controller that steers by Euler angles gets confused near that point.</p>
  <h3>Quaternions</h3>
  <p>Flight software therefore stores orientation as a <a href="{G}quaternion">quaternion</a>: four numbers (w, x, y, z) with w² + x² + y² + z² = 1. A turn by angle θ about a unit axis (a, b, c) is</p>
  <p class="eq">q = ( cos θ/2,  a sin θ/2,  b sin θ/2,  c sin θ/2 )</p>
  <p>Worked example: 90° about the vertical z axis is q = (cos 45°, 0, 0, sin 45°) = ({", ".join(f(v,4) for v in R["q_z90"])}). Applying it to the nose (1, 0, 0) gives ({", ".join(f(v,0) for v in R["q_rot_x"])}): a quarter turn to the left, as it should. Quaternions have no gimbal lock, combine with one product of four numbers, and are easy to keep at length 1. You do not need to love them: read them as “an axis and how far to turn about it”, and convert to a matrix when you need to move points.</p>
'''))

S.append(dict(id="fk", toc="Forward kinematics", h2="Forward kinematics: from joint angles to where the tip is", body=f'''
  <p>A robot arm is a chain of frames. Each joint turns the next link; each link shifts to the next joint. <a href="{G}forward-kinematics">Forward kinematics</a> answers: given the joint angles, where is the tip? You already have the tool: multiply the transforms along the chain.</p>
  <p>Our example is a flat arm with two links, the first 1.0 m long, the second 0.8 m, like a desk lamp or the two motors of a camera gimbal. With the shoulder at θ₁ and the elbow bent by θ₂ further:</p>
  <p class="eq">x = L₁ cos θ₁ + L₂ cos(θ₁ + θ₂),  y = L₁ sin θ₁ + L₂ sin(θ₁ + θ₂)</p>
  <p>Worked example: θ₁ = 30°, θ₂ = 45°. The first link reaches (0.866, 0.5). The second points at 30 + 45 = 75°, adding (0.8 × 0.259, 0.8 × 0.966) = (0.207, 0.773). The tip is at ({f(R["fk_30_45"][0])}, {f(R["fk_30_45"][1])}).</p>
  <p>Forward kinematics always has exactly one answer and is cheap: {R["fk_us"]} µs per call in Python on the course machine. The hard direction is the other one.</p>
'''))

S.append(dict(id="ik", toc="Inverse kinematics", h2="Inverse kinematics: from where you want the tip to the angles", body=f'''
  <p><a href="{G}inverse-kinematics">Inverse kinematics</a> asks the useful question: I want the tip <i>there</i>; what angles do I set? Try reaching for a cup. Your shoulder and elbow can do it with the elbow down or the elbow up; there are two answers. Reach for something too far away and there is none.</p>
  <h3>By geometry</h3>
  <p>For two links the triangle shoulder–elbow–tip has known sides L₁, L₂ and d (the distance to the target), so the law of cosines gives the elbow angle:</p>
  <p class="eq">cos θ₂ = (d² − L₁² − L₂²) ÷ (2 L₁ L₂)</p>
  <p>Worked example, target (1.2, 0.6): d² = 1.80, so cos θ₂ = (1.80 − 1 − 0.64) ÷ 1.6 = {f(R["ik_c2"],2)} and θ₂ = ±84.26°. Each sign gives one answer: θ₁, θ₂ = ({f(S1[0],2)}°, {f(S1[1],2)}°) with the elbow one way, ({f(S2[0],2)}°, {f(S2[1],2)}°) with it the other. Put either into forward kinematics and the tip lands on (1.2, 0.6). If |cos θ₂| comes out above 1, the target is out of reach: no triangle has those sides.</p>
  <h3>By small steps</h3>
  <p>Real arms have six joints and drones have more complicated chains; geometry runs out. The general method nudges the angles towards the target, using the <a href="{G}jacobian">Jacobian</a> J: the matrix of partial derivatives (Lesson 4) that says how far the tip moves for a small turn of each joint. Each step solves for the joint change that best closes the gap e:</p>
  <p class="eq">Δθ = Jᵀ (J Jᵀ + λ² I)⁻¹ e</p>
  <p>The λ is <b>damping</b>, and it matters. When the arm is straight, turning the elbow barely moves the tip outwards: the Jacobian loses a direction, a <a href="{G}kinematic-singularity">singularity</a>, and an undamped step asks for huge joint moves. Measured from a nearly straight start:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>damping λ</th><th>steps to reach (1.2, 0.6)</th><th>out-of-reach target (2, 0): where the tip ends</th></tr></thead><tbody>
   {"".join(f'<tr><td class="num">{k}</td><td class="num">{v["near_its"]}</td><td>({f(v["far"][0])}, {f(v["far"][1])}), {f(v["far_miss"])} m short{", after thrashing between bent poses" if v["far_miss"] > 0.3 else ", with the arm stretched straight towards it"}</td></tr>' for k, v in DM.items())}
  </tbody></table></div>
  <p>Light damping gains nothing on the easy target ({DM['0.05']['near_its']} steps against {DM['0.2']['near_its']} for λ = 0.2) and thrashes near the edge of its reach; heavy damping is safe but slow ({DM['0.5']['near_its']} steps). λ = 0.2 is fast and safe here. Real controllers pick λ by how close the arm is to a singularity, light far from it and heavier near it.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Arm lab", h2="Try it: move the arm, then ask it to reach", body='''
  <p>The left sliders set the joint angles (forward kinematics). The target sliders pick a point, and the arm solves the triangle to reach it (inverse kinematics).</p>
  <div class="ctl"><label for="k1">Shoulder θ₁</label><input type="range" id="k1" min="-180" max="180" step="1" value="30"><output id="k1o" class="num">30°</output></div>
  <div class="ctl"><label for="k2">Elbow θ₂</label><input type="range" id="k2" min="-170" max="170" step="1" value="45"><output id="k2o" class="num">45°</output></div>
  <div class="ctl"><label for="kx">Target x</label><input type="range" id="kx" min="-2" max="2" step="0.05" value="1.2"><output id="kxo" class="num">1.20</output></div>
  <div class="ctl"><label for="ky">Target y</label><input type="range" id="ky" min="-2" max="2" step="0.05" value="0.6"><output id="kyo" class="num">0.60</output></div>
  <div class="ctl"><label for="kel">Elbow</label><select id="kel"><option value="1">one way (θ₂ positive)</option><option value="-1">the other way (θ₂ negative)</option></select><button id="kgo" class="pri">Reach the target</button></div>
  <svg id="karm" viewBox="0 0 420 420" width="420" role="img" aria-label="The two-link arm, the circle it can reach and the target"></svg>
  <div class="res" id="kres" aria-live="polite"></div>
  <ol class="try">
   <li>Set θ₁ = 30°, θ₂ = 45°. Does the tip read (1.073, 1.273), as worked out above?</li>
   <li>Press Reach with each elbow choice. Same tip, two poses: which would you pick to avoid a wall above the arm?</li>
   <li>Move the target to x = 1.9. Why does the arm refuse? Which circle is the edge of its reach, and which is the hole in the middle?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: small numbers, many times a second", body=f'''
  <p>A flight controller updates its orientation hundreds of times a second, and a small companion computer moves thousands of points from a depth camera into the map. Measured on the course machine (an Intel Xeon at 2.10 GHz, NumPy); a small board will be slower, but the ratios hold.</p>
  <ul>
   <li><b>Rounding drifts.</b> Multiply a rotation matrix by a 0.01° turn 200,000 times (about eight minutes of a 400 Hz loop). In 32-bit floats the result is no longer a rotation: its columns are off from unit length and right angles by {f(DR["f32"]["orth"],3)}, and its determinant is {f(DR["f32"]["det"],3)}, so it slowly stretches every point. In 64-bit floats the error is {DR["f64"]["orth"]:.0e}. Re-squaring the matrix every 1,000 steps keeps 32-bit floats at {R["drift_renorm_f32"]:.0e}. Quaternions need only one division to fix: divide by their length.</li>
   <li><b>Many points at once.</b> Moving 100,000 points with one 3 × 3 matrix and a shift took {R["pts100k_float64_ms"]} ms in 64-bit and {R["pts100k_float32_ms"]} ms in 32-bit floats: a depth image a frame, with time to spare.</li>
   <li><b>Kinematics is cheap.</b> Forward kinematics took {R["fk_us"]} µs; the damped step-by-step inverse took {R["ik_num_us"]} µs (seven or eight steps). Geometry, when you have it, is faster still and has no damping to tune.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where frames and kinematics are used", body='''
  <ul>
   <li><b>Drones:</b> the flight controller keeps the body’s orientation as a quaternion, and turns the motors’ thrust (body frame) into motion over the ground (world frame). Lessons 46 and 47 control and estimate it.</li>
   <li><b>Camera gimbals:</b> a rotatable camera is a two- or three-joint arm. To keep it pointed at a target while the drone tilts, you solve inverse kinematics every frame.</li>
   <li><b>Robot arms:</b> pick-and-place in factories is inverse kinematics plus a plan (Lesson 48) that keeps clear of singularities and obstacles.</li>
   <li><b>Phones and AR:</b> the screen turns when you rotate the phone because its sensors estimate a quaternion; AR glasses place a virtual object by chaining camera and world frames.</li>
  </ul>
  <p>Two cautions. Every library has its own conventions: which axis points up, which order Euler angles go in, whether a quaternion is written (w, x, y, z) or (x, y, z, w). Most frame bugs are a convention mismatch, so check the documentation and test with a 90° turn you can picture. And a transform is only as good as the measurement behind it: a camera mounted 2° off makes every point it reports 3.5 cm wrong per metre.</p>
'''))

ROUTE = [("Frames and turns", "Sections 1–3 · frames, the rotation matrix, turn and shift", ["why", "rot2", "transform"]),
         ("3D and arms", "Sections 4–6 · order, gimbal lock, quaternions, forward and inverse kinematics", ["rot3", "fk", "ik"]),
         ("Try and size it", "Sections 7–9, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A drone at (0, 0) faces 90° (map north). An object is 2 m straight ahead of it. Where is it in the map?", ["(2, 0)", "(0, 2)", "(−2, 0)", "(0, −2)"], 1, "Ahead is the drone’s x axis, which points north after a 90° turn: (0, 2).",
   ["That ignores the heading.", None, "That would be a turn the other way, or behind.", "That is behind the drone."]],
  ["How do you undo a rotation matrix R?", ["Multiply by −R, which points every axis back the other way", "Multiply by its transpose Rᵀ", "Divide every entry by its determinant", "Rotate by the same angle again"], 1, "Its columns are unit length and at right angles, so Rᵀ R = I.",
   ["−R mirrors through the origin; it is not a turn back.", None, "The determinant is 1, so that changes nothing.", "That turns twice as far."]],
 ],
 "q2": [
  ["The two-link arm has links 1.0 m and 0.8 m. Which target can it not reach?", ["(1.2, 0.6)", "(1.9, 0)", "(0.5, 0.5)", "(0, 1.5)"], 1, "1.9 m is more than 1.0 + 0.8 = 1.8 m.",
   ["That is the worked example: two answers.", None, "0.71 m is between 0.2 and 1.8 m.", "1.5 m is within reach."]],
  ["Why does the step-by-step solver need damping near a straight arm?", ["Because the arm is heavier and much slower to move when held out straight", "Near there the tip can hardly move outwards, so plain steps blow up", "Damping makes the arm longer", "The law of cosines fails there"], 1, "At a singularity the Jacobian loses a direction; damping limits the step.",
   ["Weight is not in the kinematics.", None, "Links keep their length.", "The step method does not use it."]],
 ],
 "final": [
  ["What is a coordinate frame?", ["A rectangular window drawn on the screen to show the robot", "An origin and a set of axes to measure positions from", "A single photo taken by the drone’s camera", "The metal body of the robot"], 1, "The same point has different numbers in different frames.",
   ["That is a picture frame.", None, "That is an image frame.", "That is a mechanical frame."]],
  ["Turn (1, 0) by 30° anticlockwise. Where does it land?", ["(0.5, 0.866)", "(0.866, 0.5)", "(1, 0.5)", "(0.866, −0.5)"], 1, "(cos 30°, sin 30°).",
   ["That is 60°.", None, "That is not unit length.", "That is clockwise."]],
  ["Why pack R and t into one 3 × 3 (or 4 × 4) matrix?", ["So that rotations become faster than shifts", "So that chains of frames become matrix products", "So that points have more digits", "Because a shift cannot be done otherwise"], 1, "Camera to body to map is one product, worked out once.",
   ["Speed is not the point.", None, "The extra 1 carries no digits.", "You can shift by adding; the matrix just keeps chains tidy."]],
  ["Yaw 90° then pitch 90°, or pitch then yaw: what happens?", ["The same orientation either way, as with numbers", "Two different results: 3D turns do not commute", "The drone flips upside down both times", "Nothing; one turn cancels the other"], 1, "Measured: the nose ends at (0, 0, −1) one way and (0, 1, 0) the other.",
   ["Matrix products are not like multiplying numbers.", None, "Neither result is upside down.", "Neither cancels."]],
  ["What is gimbal lock?", ["A safety catch that stops the camera gimbal moving during take-off", "At 90° pitch, yaw and roll act alike and one angle is lost", "A quaternion with length above 1", "A broken motor"], 1, "Yaw 30° and roll −30° give the same rotation there.",
   ["That is a mechanical lock.", None, "That is just an unnormalised quaternion.", "It is a property of the angles, not the hardware."]],
  ["Which quaternion turns 90° about the vertical z axis?", ["(1, 0, 0, 0)", "(0.707, 0, 0, 0.707)", "(0, 0, 0, 1)", "(0.5, 0.5, 0.5, 0.5)"], 1, "(cos 45°, 0, 0, sin 45°).",
   ["That is no turn at all.", None, "That is 180° about z.", "That turns about a diagonal axis."]],
  ["θ₁ = 30°, θ₂ = 45° with links 1.0 and 0.8 m. Where is the tip?", ["(1.80, 0)", "(1.073, 1.273)", "(0.866, 0.5)", "(1.273, 1.073)"], 1, "(0.866 + 0.207, 0.5 + 0.773).",
   ["That is the arm held straight along x.", None, "That is only the first link.", "x and y are swapped."]],
  ["After 200,000 small float32 rotations the matrix has determinant 1.006. What should the flight software do?", ["Nothing; 1.006 is close enough to 1 to fly on safely", "Re-square it now and then, or keep a quaternion at length 1", "Switch to Euler angles", "Restart the drone"], 1, "Re-squaring every 1,000 steps kept the error at 3e-8.",
   ["It stretches every point a little, and keeps growing.", None, "Euler angles bring gimbal lock.", "A cheap fix exists."]],
 ],
}

DRJ = json.dumps(dict(body=[3, 1], pos=[10, 5]))
STEPSJS = r'''
const FS=[['The drone’s view','In its own frame the pad is at (3, 1): 3 m ahead along its x axis, 1 m to the left along its y axis.','p<sub>drone</sub> = (3, 1)'],
 ['Turn by the heading','The drone faces 90°. Turning (3, 1) by 90°: (cos 90 · 3 − sin 90 · 1, sin 90 · 3 + cos 90 · 1) = (−1, 3).','R(90°) · (3, 1) = (−1, 3)'],
 ['Shift by the position','Add the drone’s place in the map, (10, 5): the pad is at (9, 8).','(−1, 3) + (10, 5) = (9, 8)'],
 ['One matrix','The same in one step: put R and t in a 3 × 3 matrix and give the point a 1.','[0 −1 10; 1 0 5; 0 0 1] · (3, 1, 1) = (9, 8, 1)'],
 ['And back','To go from the map to the drone: shift by −t, turn by Rᵀ. The map point (8, 9) is (4, 2) for the drone: 4 m ahead, 2 m left.','Rᵀ · ((8, 9) − (10, 5)) = (4, 2)']];
function drawFr(st){const X=v=>30+v*26,Y=v=>290-v*26;let h='';
 for(let i=0;i<=14;i+=2)h+=`<line x1="${X(i)}" y1="${Y(0)}" x2="${X(i)}" y2="${Y(10.5)}" style="stroke:var(--line);stroke-width:1"/><text x="${X(i)}" y="${Y(0)+16}" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--mute)">${i}</text>`;
 for(let j=0;j<=10;j+=2)h+=`<line x1="${X(0)}" y1="${Y(j)}" x2="${X(14)}" y2="${Y(j)}" style="stroke:var(--line);stroke-width:1"/><text x="${X(0)-8}" y="${Y(j)+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${j}</text>`;
 h+=`<text x="${X(14)}" y="${Y(10.5)-4}" text-anchor="end" style="font:600 12px var(--f-body);fill:var(--mute)">map</text>`;
 const dx=10,dy=5;h+=`<circle cx="${X(dx)}" cy="${Y(dy)}" r="9" style="fill:var(--acc)"/>`;
 h+=`<line x1="${X(dx)}" y1="${Y(dy)}" x2="${X(dx)}" y2="${Y(dy+2)}" style="stroke:var(--acc);stroke-width:3"/><text x="${X(dx)+6}" y="${Y(dy+2)}" style="font:600 12px var(--f-body);fill:var(--acc)">drone x (ahead)</text>`;
 h+=`<line x1="${X(dx)}" y1="${Y(dy)}" x2="${X(dx-2)}" y2="${Y(dy)}" style="stroke:var(--acc);stroke-width:3;opacity:.6"/><text x="${X(dx-2)}" y="${Y(dy)+16}" style="font:600 12px var(--f-body);fill:var(--acc)">drone y (left)</text>`;
 if(st===0){h+=`<polyline points="${X(dx)},${Y(dy)} ${X(dx)},${Y(dy+3)} ${X(dx-1)},${Y(dy+3)}" style="fill:none;stroke:var(--hot);stroke-width:2;stroke-dasharray:4 3"/><circle cx="${X(dx-1)}" cy="${Y(dy+3)}" r="6" style="fill:var(--hot)"/><text x="40" y="24" style="font:600 13px var(--f-body);fill:var(--ink)">3 along the drone’s x, 1 along its y: (3, 1)</text>`}
 if(st===1){h+=`<polyline points="${X(dx)},${Y(dy)} ${X(dx-1)},${Y(dy)} ${X(dx-1)},${Y(dy+3)}" style="fill:none;stroke:var(--hot);stroke-width:2;stroke-dasharray:4 3"/><circle cx="${X(dx-1)}" cy="${Y(dy+3)}" r="6" style="fill:var(--hot)"/><text x="40" y="24" style="font:600 13px var(--f-body);fill:var(--ink)">in map directions: −1 along x, 3 along y</text>`}
 if(st>=2){h+=`<circle cx="${X(9)}" cy="${Y(8)}" r="8" style="fill:var(--ok)"/><text x="${X(9)-12}" y="${Y(8)-12}" text-anchor="end" style="font:600 13px var(--f-mono);fill:var(--ink)">pad (9, 8)</text>`;
  h+=`<line x1="${X(dx)}" y1="${Y(dy)}" x2="${X(9)}" y2="${Y(8)}" style="stroke:var(--hot);stroke-width:2"/>`}
 if(st===4){h+=`<circle cx="${X(8)}" cy="${Y(9)}" r="7" style="fill:var(--hot)"/><text x="${X(8)-12}" y="${Y(9)+4}" text-anchor="end" style="font:600 13px var(--f-mono);fill:var(--ink)">(8, 9) → drone (4, 2)</text>`}
 return h}
AM.stepper('frsteps',{steps:FS,draw:drawFr});
'''

LABJS = r'''
const $=id=>document.getElementById(id),L1=1.0,L2=0.8,D=Math.PI/180;
function fk(a,b){return[L1*Math.cos(a)+L2*Math.cos(a+b),L1*Math.sin(a)+L2*Math.sin(a+b)]}
function draw(note){const a=+$('k1').value*D,b=+$('k2').value*D,tx=+$('kx').value,ty=+$('ky').value;
 $('k1o').textContent=$('k1').value+'°';$('k2o').textContent=$('k2').value+'°';$('kxo').textContent=tx.toFixed(2);$('kyo').textContent=ty.toFixed(2);
 const S=95,O=210,P=(x,y)=>`${O+x*S},${O-y*S}`;const e=[L1*Math.cos(a),L1*Math.sin(a)],t=fk(a,b);let h='';
 h+=`<circle cx="${O}" cy="${O}" r="${(L1+L2)*S}" style="fill:var(--acc);opacity:.06;stroke:var(--line2)"/><circle cx="${O}" cy="${O}" r="${(L1-L2)*S}" style="fill:var(--card);stroke:var(--line2)"/>`;
 h+=`<line x1="10" y1="${O}" x2="410" y2="${O}" style="stroke:var(--line)"/><line x1="${O}" y1="10" x2="${O}" y2="410" style="stroke:var(--line)"/>`;
 h+=`<polyline points="${P(0,0)} ${P(...e)} ${P(...t)}" style="fill:none;stroke:var(--acc);stroke-width:8;stroke-linecap:round;stroke-linejoin:round"/>`;
 h+=`<circle cx="${O}" cy="${O}" r="7" style="fill:var(--ink)"/><circle cx="${O+e[0]*S}" cy="${O-e[1]*S}" r="6" style="fill:var(--ink)"/><circle cx="${O+t[0]*S}" cy="${O-t[1]*S}" r="6" style="fill:var(--ok)"/>`;
 h+=`<path d="M${O+tx*S-8},${O-ty*S}h16M${O+tx*S},${O-ty*S-8}v16" style="stroke:var(--hot);stroke-width:3"/>`;
 $('karm').innerHTML=h;
 $('kres').innerHTML=`<div><span>Tip (forward kinematics)</span><b class="num">(${t[0].toFixed(3)}, ${t[1].toFixed(3)})</b></div><div><span>Distance to target</span><b class="num">${Math.hypot(t[0]-tx,t[1]-ty).toFixed(3)} m</b></div>`+(note?`<div><span>Inverse kinematics</span><b>${note}</b></div>`:'')}
function reach(){const tx=+$('kx').value,ty=+$('ky').value,s=+$('kel').value,c2=(tx*tx+ty*ty-L1*L1-L2*L2)/(2*L1*L2);
 if(Math.abs(c2)>1){draw(`out of reach: cos θ₂ = ${c2.toFixed(2)}, no triangle has those sides`);return}
 const b=s*Math.acos(c2),a=Math.atan2(ty,tx)-Math.atan2(L2*Math.sin(b),L1+L2*Math.cos(b));
 $('k1').value=Math.round(a/D);$('k2').value=Math.round(b/D);draw(`θ₁ = ${(a/D).toFixed(2)}°, θ₂ = ${(b/D).toFixed(2)}° (sliders round to whole degrees)`)}
['k1','k2','kx','ky'].forEach(i=>$(i).oninput=()=>draw());$('kgo').onclick=reach;draw();
'''

LESSON = dict(
    num=45, slug="45-frames-kinematics", stage=8, stage_name="Robotics and control", concept="frames",
    title="Frames, rotations and kinematics", short="Frames and kinematics",
    lede="Where is it? It depends who is asking. You will turn points with a rotation matrix, carry a sighting from your drone’s camera into the map, see why the order of turns matters in 3D, and work out where a two-link arm reaches and how to make it reach a target.",
    minutes=50, needs="needs Lessons 2 and 3",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-45-frames-kinematics.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: rotations and transforms in NumPy, the order of 3D turns and gimbal lock, a quaternion, forward and inverse kinematics of the two-link arm, and the rounding drift of the edge corner.",
    keyterms=[("coordinate-frame", "coordinate frame"), ("rotation-matrix", "rotation matrix"), ("homogeneous-transform", "homogeneous transform"), ("quaternion", "quaternion"), ("forward-kinematics", "forward kinematics"), ("inverse-kinematics", "inverse kinematics")],
    prev=("Lesson 44 · Multi-agent RL", "The end of Stage 7.", "../44-multi-agent-rl/"),
    next=("Lesson 46 · Feedback control and PID", "Holding a drone at a height with a loop that corrects its own errors.", "../46-pid/"),
    next_text="Now that we can say where the drone is and which way it points, Lesson 46 keeps it there: a feedback loop that measures the error and corrects it, many times a second.",
    read='Lynch and Park, <a href="https://hades.mech.northwestern.edu/index.php/Modern_Robotics"><i>Modern Robotics</i></a> (free preprint PDF), chapters 2 to 6: Configuration Space; Rigid-Body Motions; Forward Kinematics; Velocity Kinematics and Statics; Inverse Kinematics. Chapter 3 is the one for this lesson; 4 to 6 go further. See the <a href="../../sources/#src-modrob">sources page</a>.',
)

CHEAT = dict(
    lede="Frames, the rotation matrix, turn-and-shift transforms, quaternions, and the kinematics of a two-link arm. Prints on one sheet.",
    key_aria="a point in the map is the rotation of the point in the body frame plus the body's position; the tip of a two-link arm is the sum of two links at angles theta one and theta one plus theta two",
    key=[(None, "p<sub>map</sub> = R p<sub>body</sub> + t", "Transform", "(3, 1) at (10, 5), 90° → (9, 8)"), ("FK", "x = L₁ cos θ₁ + L₂ cos(θ₁+θ₂)", "Arm", "30°, 45° → (1.073, 1.273)")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Every position is measured in a <a href="../../../glossary/#coordinate-frame">frame</a>. A <a href="../../../glossary/#rotation-matrix">rotation</a> and a shift carry points between frames; chains of frames are products of <a href="../../../glossary/#homogeneous-transform">transforms</a>. <a href="../../../glossary/#forward-kinematics">Forward kinematics</a> goes from joint angles to the tip; <a href="../../../glossary/#inverse-kinematics">inverse kinematics</a> goes back, with two answers, one, or none.</p>'),
     dict(h="Rotation matrix", body='<table><tr><td>columns</td><td>the new axes</td></tr><tr><td>undo</td><td>Rᵀ</td></tr><tr><td>determinant</td><td>1</td></tr><tr><td>(1, 0) by 30°</td><td class="eq">(0.866, 0.5)</td></tr></table>'),
     dict(h="3D orientation", body='<table><tr><td>Euler angles</td><td>order matters; gimbal lock at 90° pitch</td></tr><tr><td>quaternion</td><td class="eq">(cos θ/2, axis · sin θ/2)</td></tr><tr><td>90° about z</td><td class="eq">(0.707, 0, 0, 0.707)</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Conventions differ: axis up, angle order, (w, x, y, z) or (x, y, z, w).</li><li>float32 rotations drift: re-orthogonalise.</li><li>Near a straight arm, damp the steps.</li><li>Out of reach: |cos θ₂| &gt; 1.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def T(x, y, th):                      # 2D homogeneous transform\n    c, s = np.cos(th), np.sin(th)\n    return np.array([[c, -s, x], [s, c, y], [0, 0, 1]])\nT(10, 5, np.radians(90)) @ [3, 1, 1]  # array([9., 8., 1.])\nc2 = (x*x + y*y - L1**2 - L2**2) / (2 * L1 * L2)   # inverse kinematics, elbow angle\nth2 = np.arccos(c2); th1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(th2), L1 + L2 * np.cos(th2))</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain NumPy, so all of it runs in the browser lab.")

C1 = '''import numpy as np, time

def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])

R30 = rot2(np.radians(30))
print("(1, 0) turned by 30 degrees:", (R30 @ [1, 0]).round(4))
print("(2, 1) turned by 30 degrees:", (R30 @ [2, 1]).round(3), " length before", round(np.hypot(2, 1), 3), "after", round(np.linalg.norm(R30 @ [2, 1]), 3))
print("R transpose times R:\\n", (R30.T @ R30).round(12), "\\ndeterminant:", round(np.linalg.det(R30), 12))'''

C2 = '''def T2(x, y, theta):
    """Homogeneous transform: turn by theta, then shift by (x, y)."""
    M = np.eye(3); M[:2, :2] = rot2(theta); M[:2, 2] = [x, y]
    return M

def inv_T2(M):
    """Undo a transform cheaply: turn back by R transpose, shift by -R transpose t."""
    Rt = M[:2, :2].T; out = np.eye(3); out[:2, :2] = Rt; out[:2, 2] = -Rt @ M[:2, 2]
    return out

map_from_drone = T2(10, 5, np.radians(90))
print("pad seen at (3, 1) by the drone is at", (map_from_drone @ [3, 1, 1])[:2].round(4), "in the map")
print("map point (8, 9) is at", (inv_T2(map_from_drone) @ [8, 9, 1])[:2].round(4), "for the drone")
print("cheap inverse equals the full inverse:", np.allclose(inv_T2(map_from_drone), np.linalg.inv(map_from_drone)))'''

C3 = '''def Rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
nose, q90 = np.array([1, 0, 0]), np.radians(90)
print("yaw then pitch:", (Rz(q90) @ Ry(q90) @ nose).round(4))
print("pitch then yaw:", (Ry(q90) @ Rz(q90) @ nose).round(4))

def zyx(yaw, pitch, roll): return Rz(yaw) @ Ry(pitch) @ Rx(roll)
same = np.allclose(zyx(np.radians(30), q90, 0), zyx(0, q90, np.radians(-30)))
print("at pitch 90, yaw 30 equals roll -30 (gimbal lock):", same)

def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])
def qrot(q, v):
    return qmul(qmul(q, np.r_[0, v]), q * np.array([1, -1, -1, -1]))[1:]
q = np.array([np.cos(q90 / 2), 0, 0, np.sin(q90 / 2)])
print("quaternion for 90 degrees about z:", q.round(4), " turns the nose to", qrot(q, nose).round(4))'''

C4 = '''L1, L2 = 1.0, 0.8
def fk(t1, t2):
    return np.array([L1 * np.cos(t1) + L2 * np.cos(t1 + t2), L1 * np.sin(t1) + L2 * np.sin(t1 + t2)])

print("tip at 30 and 45 degrees:", fk(np.radians(30), np.radians(45)).round(4))
t = time.perf_counter()
for _ in range(10000): fk(0.3, 0.4)
print(f"forward kinematics: {(time.perf_counter() - t) / 10000 * 1e6:.1f} microseconds per call")'''

C5 = '''def jac(t1, t2):
    return np.array([[-L1 * np.sin(t1) - L2 * np.sin(t1 + t2), -L2 * np.sin(t1 + t2)],
                     [ L1 * np.cos(t1) + L2 * np.cos(t1 + t2),  L2 * np.cos(t1 + t2)]])

def ik_steps(target, lam, start=(0.1, 0.1), tol=1e-6, maxit=200):
    th = np.array(start, float)
    for k in range(maxit):
        e = np.array(target) - fk(*th)
        if np.linalg.norm(e) < tol:
            return th, k
        J = jac(*th)
        th = th + J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(2), e)
    return th, maxit

for lam in (0.05, 0.2, 0.5):
    th, k = ik_steps((1.2, 0.6), lam); far, _ = ik_steps((2.0, 0.0), lam)
    print(f"damping {lam}: reached (1.2, 0.6) in {k} steps at {np.degrees(th).round(2)} deg;  for (2, 0) the tip ends at {fk(*far).round(3)}")'''

C6 = '''def drift(dtype, n=200_000, fix_every=None):
    c, s = dtype(np.cos(np.radians(0.01))), dtype(np.sin(np.radians(0.01)))
    step = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=dtype); M = np.eye(3, dtype=dtype)
    for i in range(n):
        M = M @ step
        if fix_every and i % fix_every == fix_every - 1:
            U, _, Vt = np.linalg.svd(M); M = (U @ Vt).astype(dtype)     # nearest true rotation
    M = M.astype(np.float64)
    return np.abs(M.T @ M - np.eye(3)).max(), np.linalg.det(M)

for name, dt, fix in (("float32", np.float32, None), ("float64", np.float64, None), ("float32, fixed every 1000", np.float32, 1000)):
    err, det = drift(dt, fix_every=fix)
    print(f"{name:>26}: off by {err:.1e}, determinant {det:.6f}")

P = np.random.default_rng(0).random((100_000, 3)); M = np.eye(4); M[:3, :3] = Rz(0.3) @ Ry(0.2); M[:3, 3] = [1, 2, 3]
for dt in (np.float64, np.float32):
    Pd, Md = P.astype(dt), M.astype(dt); t = time.perf_counter()
    for _ in range(20): Y = Pd @ Md[:3, :3].T + Md[:3, 3]
    print(f"moving 100,000 points in {np.dtype(dt).name}: {(time.perf_counter() - t) / 20 * 1000:.2f} ms")'''

NOTEBOOK = [
 ("md", "## 1. The rotation matrix\n\nTurn points, check that lengths stay, and undo with the transpose."),
 ("code", C1),
 ("md", "## 2. Turn and shift: from the drone to the map and back"),
 ("code", C2),
 ("md", "## 3. Three dimensions: order, gimbal lock, a quaternion"),
 ("code", C3),
 ("md", "## 4. Forward kinematics of the two-link arm"),
 ("code", C4),
 ("md", "## 5. Inverse kinematics by small steps, and why damping matters"),
 ("code", C5),
 ("md", "## 6. Edge corner: rounding drift and many points at once"),
 ("code", C6),
 ("md", "## Try changing this\n\n- In section 2, move the drone to (0, 0) facing 180 degrees. Where in the map is the pad it sees at (3, 1) now? Work it out by hand first.\n- In section 5, start from `(2.0, -2.0)` instead. Which of the two answers does the solver find?\n- In section 6, fix the matrix every 10,000 steps instead. Is the error still small?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l45_yt.py"))

F = "../lessons/45-frames-kinematics/"
TERMS = [
 dict(id="coordinate-frame", name="Coordinate frame", also="frame, reference frame", defn="An origin and a set of axes from which positions and directions are measured; the same point has different coordinates in different frames.",
      phys="Your drone’s camera sees the pad at (3, 1); the map has it at (9, 8). Same pad, two frames.", first=(F + "#why", "Lesson 45 · 1 Where is it?"), rel=["rotation-matrix", "homogeneous-transform"]),
 dict(id="rotation-matrix", name="Rotation matrix", also="direction cosine matrix, R", defn="A square matrix whose columns are unit length and at right angles, with determinant 1; multiplying by it turns vectors without stretching them, and its transpose undoes it.",
      phys="R(30°) sends (1, 0) to (0.866, 0.5) and keeps every length.", first=(F + "#rot2", "Lesson 45 · 2 Turning a point"), rel=["coordinate-frame", "quaternion", "matrix"]),
 dict(id="homogeneous-transform", name="Homogeneous transform", also="rigid transform, pose matrix, SE(3)", defn="A matrix that holds a rotation and a shift together, acting on points written with an extra 1, so that chains of frames become matrix products.",
      phys="[0 −1 10; 1 0 5; 0 0 1] carries a point from the drone’s frame into the map in one product.", first=(F + "#transform", "Lesson 45 · 3 Turn, then shift"), rel=["rotation-matrix", "coordinate-frame"]),
 dict(id="euler-angles", name="Euler angles", also="roll, pitch and yaw", defn="Three angles that describe an orientation as turns about three axes in a fixed order; the order matters and one angle is lost at gimbal lock.",
      phys="Yaw 90° then pitch 90° and the reverse leave a drone’s nose pointing two different ways.", first=(F + "#rot3", "Lesson 45 · 4 Three dimensions"), rel=["gimbal-lock", "quaternion"]),
 dict(id="gimbal-lock", name="Gimbal lock", also="singularity of Euler angles", defn="The loss of one degree of freedom in Euler angles when the middle turn reaches 90°, so that the first and third angles turn about the same line.",
      phys="With the nose pitched straight up, yaw 30° and roll −30° give exactly the same rotation.", first=(F + "#rot3", "Lesson 45 · 4 Three dimensions"), rel=["euler-angles", "quaternion"]),
 dict(id="quaternion", name="Quaternion", also="unit quaternion, (w, x, y, z)", defn="Four numbers of total length 1 that store a 3D orientation as an axis and half the angle of turn; they combine by a fixed product and have no gimbal lock.",
      phys="A 90° turn about the vertical is (0.707, 0, 0, 0.707); flight controllers store attitude this way.", first=(F + "#rot3", "Lesson 45 · 4 Three dimensions"), rel=["rotation-matrix", "gimbal-lock"]),
 dict(id="forward-kinematics", name="Forward kinematics", also="FK", defn="Working out where a robot’s tip (or any link) is from its joint angles, by chaining the transforms of its links.",
      phys="A 1.0 m and 0.8 m arm at 30° and 45° puts its tip at (1.073, 1.273).", first=(F + "#fk", "Lesson 45 · 5 Forward kinematics"), rel=["inverse-kinematics", "homogeneous-transform"]),
 dict(id="inverse-kinematics", name="Inverse kinematics", also="IK", defn="Finding joint angles that put a robot’s tip at a wanted place; there may be several answers, one, or none.",
      phys="The target (1.2, 0.6) is reached with the elbow either way: (−9.83°, 84.26°) or (62.96°, −84.26°).", first=(F + "#ik", "Lesson 45 · 6 Inverse kinematics"), rel=["forward-kinematics", "jacobian"]),
 dict(id="jacobian", name="Jacobian", also="J, matrix of partial derivatives", defn="The matrix whose entries say how much each output changes for a small change in each input; in robotics, how the tip moves when each joint turns a little.",
      phys="Step-by-step inverse kinematics uses it to choose the joint change that best closes the gap to the target.", first=(F + "#ik", "Lesson 45 · 6 Inverse kinematics"), rel=["inverse-kinematics", "partial-derivative", "kinematic-singularity"]),
 dict(id="kinematic-singularity", name="Kinematic singularity", also="singular configuration", defn="A pose in which the robot loses the ability to move its tip in some direction, so the Jacobian loses a rank and solvers ask for huge joint moves.",
      phys="A straight arm cannot push its tip further out; undamped steps there thrash.", first=(F + "#ik", "Lesson 45 · 6 Inverse kinematics"), rel=["jacobian", "inverse-kinematics"]),
]
