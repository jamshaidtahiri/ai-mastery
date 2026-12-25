"""Lesson 49 · ROS 2, PX4 and simulation.
Facts from the PX4 guide (docs.px4.io, read Dec 25 2026): PX4 code is BSD 3-clause, documentation CC BY 4.0. Main-branch ROS 2 guide:
"The supported and recommended ROS 2 platform for working with PX4 is ROS 2 "Jazzy" LTS on Ubuntu 24.04"; Humble LTS on 22.04 as the
alternative. Bridge: uXRCE-DDS client in PX4, Micro XRCE-DDS Agent on the companion (MicroXRCEAgent udp4 -p 8888); topics under /fmu/out/
and /fmu/in/; PX4 topics need the sensor-data QoS profile on the ROS side. Simulation: make px4_sitl gz_x500, HEADLESS=1 for no window;
Gazebo Harmonic, Ionic and Jetty on 24.04. Multicopter control: "a standard cascaded control architecture": position P, velocity PID
(anti-windup by clamping), attitude P-law on quaternions with a reference model, angular rate K-PID with a filtered D path. Estimator: EKF2.
Experiment (course machine, /home/user/s8/l49/exp.py with stack.py): a small stack of nodes on a simulated topic bus, using Lessons 46 and 47:
IMU 400 Hz and barometer 10 Hz -> estimator node (3-state Kalman) publishing /height_estimate at 100 Hz -> controller node (PID 10, 6, 6, D
from the estimated speed) -> motors; a planner publishes setpoints 2, 5 then 1 m at 0, 10 and 20 s. Hold error (RMS, 4 to 10 s after each
setpoint): 0.134 m, peak 5.51 m on the climb to 5 m. 20% / 50% estimate messages lost: 0.134 / 0.135 m; 90% lost: a gap over 0.5 s set off
the watchdog at 11.5 s. Estimate delayed 0.05 / 0.1 / 0.2 / 0.3 s: 0.135 / 0.135 / 0.237 / 2.15 m (0.3 s: peak 9.63 m). Estimator dies at
15 s: with a 0.5 s watchdog that commands a slow descent, touchdown at 22.4 s at 1.14 m/s; without it the controller trusts the frozen
estimate and the drone hits the ground at 8.97 m/s at 21.1 s. Edge: UDP round trip on the same machine, 32-byte message: median 36 us,
99th percentile 91 us; packing and unpacking it 0.18 us. Nothing in this lesson ran ROS 2, PX4 or Gazebo here."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l49_results.json")))
WT, WF = R["dies_wd_True"], R["dies_wd_False"]

def f(v, d=2): return f"{v:.{d}f}".replace("-", "−")

S = []
S.append(dict(id="why", toc="Wiring the parts", h2="Four parts, one drone", body=f'''
  <p>Lessons 45 to 48 built the four parts of a flying robot: frames, control, estimation and planning. On a real drone they run at different speeds, on different chips, written by different people, and they have to talk. This lesson is about the open software that wires them together, and about testing all of it in a simulator before anything leaves the ground.</p>
  <p>A typical open drone has two computers. The <a href="{G}flight-controller">flight controller</a> is a small board running the autopilot, here <b>PX4</b> (open source, BSD 3-clause licence): it reads the gyroscope, accelerometer, barometer and GPS, estimates the state and runs the fast control loops, hundreds of times a second. Beside it sits a <a href="{G}companion-computer">companion computer</a>, a Raspberry Pi or Jetson class board, which does the slow, heavy thinking: the camera, mapping, planning, and in Stage 10 an agent. The companion runs <b>ROS 2</b>, the open Robot Operating System; the two are bridged over a serial or network link.</p>
  <p>Think of a motorbike and its rider. The bike’s own systems balance the engine and brakes in milliseconds; the rider looks ahead and decides where to go. Neither does the other’s job, and if the rider looks away for a second, the bike must not fall over.</p>
'''))

S.append(dict(id="ros", toc="ROS 2 in one picture", h2="ROS 2: nodes that publish and subscribe", body=f'''
  <p>ROS 2 is not an operating system; it is a way of splitting a robot’s software into small programs that send each other messages.</p>
  <ul>
   <li>A <a href="{G}ros-node">node</a> is one program with one job: read the camera, estimate the state, plan a path.</li>
   <li>A <a href="{G}ros-topic">topic</a> is a named channel, such as <code>/height_estimate</code>. Nodes <a href="{G}publish-subscribe">publish</a> messages to a topic, and any node that subscribes receives them. The publisher does not know who is listening, so you can add a logger or swap a planner without touching the rest.</li>
   <li>Each topic has a <a href="{G}quality-of-service">quality of service</a> (QoS): <i>reliable</i> (resend until it arrives) or <i>best effort</i> (send and move on), how many old messages to keep, and more. Sensor streams are usually best effort: a reading that arrives late is worse than one that never arrives, because a newer one is on its way.</li>
  </ul>
  <p>PX4 joins this world through a bridge called uXRCE-DDS: a client inside PX4 and an agent on the companion computer turn PX4’s internal messages into ROS 2 topics. Data from PX4 appears under <code>/fmu/out/</code> (for example <code>/fmu/out/sensor_combined</code>), commands go in under <code>/fmu/in/</code>. The PX4 guide warns that the ROS defaults do not work for subscribing to PX4’s topics: you must use the sensor-data QoS profile. It is a classic first-day bug: everything runs, and nothing arrives.</p>
'''))

STEPS = stepper_html("pxsteps", "Worked example: PX4’s cascade of loops",
    "How PX4 turns “go to that point” into motor commands, as its guide describes it. Outer loops are slow and give targets to faster inner ones. Press Play, or use Back and Next.",
    "Step-through of PX4's multicopter control cascade from position to motors", viewbox="0 0 420 300")

S.append(dict(id="px4", toc="Inside PX4", h2="Inside the autopilot: everything you have built", body=f'''
  <p>PX4’s guide calls its multicopter controller “a standard cascaded control architecture”: loops inside loops, as Lesson 46 described.</p>
  {STEPS}
  <p>The estimator under all of it is EKF2, an extended Kalman filter (Lesson 47) fusing the inertial sensors with barometer, GPS, magnetometer and others. Under the attitude loop sits Lesson 45’s mathematics: orientation kept as a quaternion. You now know what each box does; the hard part of a real autopilot is the thousands of details around them: sensor checks, failsafes, mixing for different airframes, logging.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="sim", toc="Simulate first", h2="Simulation first: software in the loop", body=f'''
  <p>A crash in a simulator costs a restart. The standard path for any new code is:</p>
  <ol>
   <li><a href="{G}software-in-the-loop">Software in the loop</a> (SITL): the real PX4 code runs on your PC, and a physics simulator (Gazebo) pretends to be the drone, the sensors and the world.</li>
   <li><b>Hardware in the loop</b> (HITL): the real flight controller board runs, fed by the simulator instead of real sensors. This catches timing and memory problems a PC hides.</li>
   <li><b>Tethered or caged flight</b>, then open flight with a kill switch in hand.</li>
  </ol>
  <p>The commands below are from the PX4 guide for its recommended setup, ROS 2 Jazzy on Ubuntu 24.04 with Gazebo; they need a PC with that system and were <b>not run here</b> (the course machine has no simulator display, and Lesson 49 measures its own small stack instead, below).</p>
  <pre><code># terminal 1: PX4 and Gazebo (add HEADLESS=1 in front for no window)
git clone https://github.com/PX4/PX4-Autopilot.git --recursive
bash ./PX4-Autopilot/Tools/setup/ubuntu.sh
cd PX4-Autopilot && make px4_sitl gz_x500

# terminal 2: the bridge agent (build Micro-XRCE-DDS-Agent first, as the guide shows)
MicroXRCEAgent udp4 -p 8888

# terminal 3: a ROS 2 workspace with PX4's messages and examples
mkdir -p ~/ws_px4/src && cd ~/ws_px4/src
git clone https://github.com/PX4/px4_msgs.git && git clone https://github.com/PX4/px4_ros_com.git
cd .. && source /opt/ros/jazzy/setup.bash && colcon build
source install/local_setup.bash && ros2 launch px4_ros_com sensor_combined_listener.launch.py</code></pre>
  <p>If the listener prints sensor values, PX4, the bridge and ROS 2 are talking. Check the PX4 guide’s “version selection” notes for the agent version that matches your ROS 2 release, and expect the details to change between PX4 releases.</p>
'''))

S.append(dict(id="ours", toc="A stack you can run", h2="A small stack you can run anywhere", body=f'''
  <p>To measure what the wiring does to a flight, the notebook builds a miniature of the same structure in plain Python: a topic bus, and nodes for the sensors, the estimator (Lesson 47’s three-state filter, publishing <code>/height_estimate</code> at 100 Hz), the controller (Lesson 46’s PID, using the estimated speed for its D term) and a planner that asks for 2 m, then 5 m, then 1 m. The bus can drop or delay messages on any topic, like a congested radio link. Height error while holding (RMS):</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>on /height_estimate</th><th>holding error</th><th>highest point</th></tr></thead><tbody>
   <tr><td>perfect link</td><td class="num">{f(R["base"]["rms_hold"],3)} m</td><td class="num">{f(R["base"]["maxz"])} m</td></tr>
   <tr><td>20% of messages lost</td><td class="num">{f(R["loss20"]["rms_hold"],3)} m</td><td class="num">{f(R["loss20"]["maxz"])} m</td></tr>
   <tr><td>50% lost</td><td class="num">{f(R["loss50"]["rms_hold"],3)} m</td><td class="num">{f(R["loss50"]["maxz"])} m</td></tr>
   <tr><td>90% lost</td><td colspan="2">a gap over 0.5 s set off the watchdog at {R["loss90"]["land_t"]:.1f} s, and the drone came down</td></tr>
   <tr><td>every message 0.1 s late</td><td class="num">{f(R["d100"]["rms_hold"],3)} m</td><td class="num">{f(R["d100"]["maxz"])} m</td></tr>
   <tr><td>0.2 s late</td><td class="num">{f(R["d200"]["rms_hold"],3)} m</td><td class="num">{f(R["d200"]["maxz"])} m</td></tr>
   <tr><td>0.3 s late</td><td class="num">{f(R["d300"]["rms_hold"],3)} m</td><td class="num">{f(R["d300"]["maxz"])} m</td></tr>
  </tbody></table></div>
  <p>Losing half the messages changed almost nothing, because a fresh estimate follows every 10 ms: that is why best effort suits sensor streams. Delay is different. Up to 0.1 s it was harmless here; at 0.3 s the loop acts on old news and swings up to {f(R["d300"]["maxz"],1)} m. <b>Late is worse than lost.</b> That is why the fast loops live on the flight controller, next to the sensors, and only slow commands cross the link.</p>
'''))

S.append(dict(id="failsafe", toc="When a node dies", h2="When a node dies: watchdogs and failsafes", body=f'''
  <p>Now kill the estimator node at 15 s, while the drone holds 5 m. Its last message stays in the controller’s memory, frozen.</p>
  <ul>
   <li><b>Without a check,</b> the controller keeps trusting that frozen height. When the planner asks for 1 m at 20 s, the controller sees a 4 m error that never shrinks, cuts the thrust, and the drone hits the ground at {f(WF["touch_speed"],1)} m/s, as fast as a fall from about 4 m.</li>
   <li><b>With a <a href="{G}failsafe">watchdog</a></b> (if no estimate for 0.5 s, switch to a slow descent just under hover thrust), the controller notices at {WT["land_t"]} s and the drone touches down at {f(WT["touch_speed"])} m/s.</li>
  </ul>
  <p>Every serious autopilot has failsafes like this: lost radio, lost GPS, low battery, a geofence crossed, each with a defined action (hold, return home, land). When you add your own nodes, give each of them the same question: <i>what happens if my input stops?</i></p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Stack lab", h2="Try it: break the link", body='''
  <p>The same stack in your browser: sensors → estimator → controller, with the link to the controller made worse by you.</p>
  <div class="ctl"><label for="slo">Messages lost</label><input type="range" id="slo" min="0" max="0.95" step="0.05" value="0"><output id="sloo" class="num">0%</output></div>
  <div class="ctl"><label for="sde">Delay</label><input type="range" id="sde" min="0" max="0.4" step="0.02" value="0"><output id="sdeo" class="num">0 s</output></div>
  <div class="ctl"><label><input type="checkbox" id="skill"> estimator dies at 15 s</label> <label><input type="checkbox" id="swd" checked> watchdog (0.5 s)</label></div>
  <svg id="splot" viewBox="0 0 440 260" width="440" role="img" aria-label="Height over thirty seconds with the setpoints"></svg>
  <div class="res" id="sres" aria-live="polite"></div>
  <ol class="try">
   <li>Lose 50% of the messages. Can you see any difference? Now try 0.25 s of delay and no loss.</li>
   <li>Kill the estimator with the watchdog off. Where does the drone end up, and how fast?</li>
   <li>Turn the watchdog on. How long after the estimator dies does the drone start down?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: the link, measured", body=f'''
  <ul>
   <li><b>A message between processes is cheap.</b> On the course machine (an Intel Xeon at 2.10 GHz), a 32-byte message (a time stamp and three numbers) sent over UDP to another program on the same machine and back took a median of {R["udp_rt_us"]["median"]:.0f} µs, and {R["udp_rt_us"]["p99"]:.0f} µs for the slowest 1%. Packing and unpacking it took {f(R["pack_us"])} µs. ROS 2’s middleware adds its own work on top, and a small board is slower; the order of size holds.</li>
   <li><b>The link to the flight controller is the slow part</b>: a serial line or Wi-Fi, where milliseconds and dropouts are normal. Our table shows the loop tolerates loss well and delay badly, so keep fast loops on the flight controller.</li>
   <li><b>Simulation is fast.</b> Our whole 30-second stack ran in {R["stack30s_s"]} s, about two hundred times real time. Gazebo with full physics and cameras is far heavier, which is what the headless mode and a desktop PC are for.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this is used, and the safety rules", body='''
  <ul>
   <li><b>Research and industry drones:</b> PX4 or ArduPilot on the flight controller, ROS 2 on the companion for vision and autonomy.</li>
   <li><b>Ground robots and arms:</b> the same ROS 2 ideas, with planning frameworks such as MoveIt and Nav2.</li>
   <li><b>Air-gapped work:</b> everything here runs without the internet once installed: mirror the PX4 and ROS 2 packages to a local server, pin their versions, and keep a log of which version flew.</li>
  </ul>
  <p>Before any real flight: simulate first, then fly tethered or in a net; set a geofence and a return-home failsafe; keep a kill switch in hand; never fly over people; and check the drone rules where you fly.</p>
'''))

ROUTE = [("The pieces", "Sections 1–3 · two computers, ROS 2 topics, inside PX4", ["why", "ros", "px4"]),
         ("Test before you fly", "Sections 4–6 · simulation, a stack you can run, watchdogs", ["sim", "ours", "failsafe"]),
         ("Try and size it", "Sections 7–9, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why do PX4’s topics need the sensor-data QoS profile in ROS 2?", ["Because sensor data is secret and must be encrypted on the link", "The ROS defaults do not match PX4’s, so nothing would arrive", "It makes messages larger", "It turns off the bridge"], 1, "The PX4 guide warns about it: everything runs, nothing arrives.",
   ["QoS is not about encryption.", None, "It does not change size.", "The bridge stays on."]],
  ["In PX4’s cascade, which loop is innermost and fastest?", ["The position loop that holds the drone’s place", "The angular rate loop", "The planner", "The estimator"], 1, "Rate inside attitude inside velocity inside position.",
   ["That is the outermost.", None, "That is above the cascade.", "That feeds all the loops."]],
 ],
 "q2": [
  ["Half the estimate messages were lost, yet the hold barely changed. Why?", ["The controller quietly resends every message that was lost", "A fresh estimate comes every 10 ms anyway", "Lost messages arrive later", "The barometer took over"], 1, "Best effort suits streams: a newer reading is always on its way.",
   ["Nothing is resent here.", None, "Lost ones never arrive.", "The controller only reads the estimate."]],
  ["The estimator dies and there is no watchdog. What happens?", ["The controller notices at once and lands the drone gently", "It trusts the frozen value and hits the ground at 9 m/s", "The drone stays at 5 m for ever", "Nothing, the barometer takes over"], 1, "A frozen input looks like a valid one unless something checks its age.",
   ["Only a watchdog notices.", None, "The planner later asks for 1 m.", "No node uses the barometer directly."]],
 ],
 "final": [
  ["What runs on the flight controller and what on the companion computer?", ["Everything runs on the companion; the flight controller only powers the motors", "Fast loops on the flight controller; vision and planning on the companion", "Only the camera on the flight controller", "ROS 2 on the flight controller, PX4 on the companion"], 1, "Fast loops near the sensors, heavy thinking beside them.",
   ["It runs the autopilot.", None, "It runs much more.", "The other way round."]],
  ["What is a ROS 2 topic?", ["A folder on the disk where every node saves its results", "A named channel nodes publish to and subscribe from", "A kind of node", "A Gazebo world"], 1, "Publishers do not need to know who listens.",
   ["Topics are live channels.", None, "Nodes use topics.", "That is the simulator’s map."]],
  ["Why is best effort the usual QoS for sensor streams?", ["Because best effort guarantees that every message arrives in the right order", "A late reading is worse than a lost one, as a newer one is coming", "It uses encryption", "ROS 2 has no other choice"], 1, "Resending old sensor data only adds delay.",
   ["That is reliable.", None, "Not about encryption.", "Reliable exists too."]],
  ["What does software in the loop mean?", ["Writing the drone’s software inside a for loop", "Real autopilot code on a PC, against a simulated drone", "The real board runs against a simulator", "Flying with a tether"], 1, "SITL first, then hardware in the loop, then tethered flight.",
   ["It is about testing.", None, "That is hardware in the loop.", "That comes later."]],
  ["Which command starts PX4 with the x500 quadcopter in Gazebo, according to the PX4 guide?", ["ros2 run px4 x500", "make px4_sitl gz_x500", "MicroXRCEAgent udp4 -p 8888", "colcon build"], 1, "Add HEADLESS=1 in front to run without a window.",
   ["No such ROS 2 package command.", None, "That starts the bridge agent.", "That builds a ROS 2 workspace."]],
  ["In our stack, 0.3 s of delay on the estimate did what?", ["Nothing at all; a delay is harmless once the drone is hovering", "The loop acted on old news and swung up to 9.6 m", "It lost half the messages", "It set off the watchdog"], 1, "Late is worse than lost.",
   ["It was badly unstable.", None, "Delay drops nothing.", "Messages kept arriving."]],
  ["What should a watchdog check?", ["How many nodes are running on the companion", "How old the latest message on an input is", "The battery’s brand", "Whether ROS 2 is installed"], 1, "No estimate for 0.5 s: descend slowly.",
   ["A running node can still be stuck.", None, "Not relevant.", "That is a set-up check."]],
  ["Which belongs on the checklist before a first real flight?", ["Skipping simulation if the code compiled cleanly", "A geofence, return-home failsafe, kill switch, tether", "Flying over a crowd to test the GPS", "Turning off the estimator"], 1, "Simulate, then tether, then open flight.",
   ["Compiling proves little.", None, "Never over people.", "The drone needs it."]],
 ],
}

STEPSJS = r'''
const XS=[['Position loop (P)','Compares where the drone is with where it should be and asks for a velocity. A simple proportional gain.','v<sub>sp</sub> = K · (p<sub>sp</sub> − p)'],
 ['Velocity loop (PID)','Turns the velocity error into an acceleration, with anti-windup by clamping: Lesson 46.','a<sub>sp</sub> = PID(v<sub>sp</sub> − v)'],
 ['Thrust and tilt','The acceleration becomes a total thrust and a tilt of the drone: to move sideways, a multicopter leans.','a<sub>sp</sub> → thrust, attitude<sub>sp</sub>'],
 ['Attitude loop (P, quaternions)','Compares the wanted and actual orientation as quaternions (Lesson 45) and asks for turning rates.','ω<sub>sp</sub> = K · attitude error'],
 ['Rate loop (PID)','The fastest loop: turns rate errors into torques, with a filtered D path and a limited integral.','torque = PID(ω<sub>sp</sub> − ω)'],
 ['Mixer and motors','Torques and thrust are split between the four motors. EKF2 (Lesson 47) feeds every loop its estimate.','motors = mix(thrust, torques)']];
function drawPx(st){const B=[['position','P'],['velocity','PID'],['thrust + tilt',''],['attitude','P'],['rate','PID'],['motors','mix']];let h='';
 B.forEach(([n,k],i)=>{const x=10+i*68,on=i<=st,cur=i===st;h+=`<rect x="${x}" y="90" width="60" height="70" rx="8" style="fill:${cur?'var(--acc)':'var(--card)'};stroke:var(--line2);opacity:${on?1:0.35}"/>`;
  h+=`<text x="${x+30}" y="120" text-anchor="middle" style="font:600 11px var(--f-body);fill:${cur?'#fff':'var(--ink)'};opacity:${on?1:0.5}">${n}</text><text x="${x+30}" y="140" text-anchor="middle" style="font:600 11px var(--f-mono);fill:${cur?'#fff':'var(--mute)'};opacity:${on?1:0.5}">${k}</text>`;
  if(i<5)h+=`<path d="M${x+60},125h8" style="stroke:var(--mute);stroke-width:2;opacity:${on?1:0.35}"/>`});
 h+=`<rect x="10" y="200" width="400" height="34" rx="8" style="fill:var(--ok);opacity:.18"/><text x="210" y="222" text-anchor="middle" style="font:600 12px var(--f-body);fill:var(--ink)">EKF2 estimator: position, velocity, attitude, rates → every loop</text>`;
 h+=`<text x="10" y="70" style="font:12px var(--f-body);fill:var(--mute)">slow, outer</text><text x="410" y="70" text-anchor="end" style="font:12px var(--f-body);fill:var(--mute)">fast, inner</text>`;return h}
AM.stepper('pxsteps',{steps:XS,draw:drawPx});
'''

LABJS = r'''
const $=id=>document.getElementById(id),M=1.2,GR=9.81,DRG=0.3,TAU=0.05,UMAX=2*M*GR,DT=0.0025,T=30;
function rnd(s){return()=>{s=(s*16807)%2147483647;return s/2147483647}}
function gauss(r){let u=0;while(u===0)u=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r())}
function run(){const loss=+$('slo').value,delay=+$('sde').value,kill=$('skill').checked,wd=$('swd').checked;$('sloo').textContent=Math.round(loss*100)+'%';$('sdeo').textContent=delay.toFixed(2)+' s';
 const g=rnd(4242),gl=rnd(99);let z=0,v=0,th=0,u=0,x=[0,0,0],P=[[1,0,0],[0,1,0],[0,0,0.1]],q=[],zh=0,vh=0,stamp=-1,I=0,land=null,touch=null,tv=0,sp=2;const b1=0.5*DT*DT,b2=DT,zs=[];
 const F=[[1,DT,-b1],[0,1,-DT],[0,0,1]],Bv=[b1,b2,0];
 for(let k=0;k<T/DT;k++){const t=k*DT;sp=t<10?2:t<20?5:1;const alive=!(kill&&t>=15);
  const at=(z>0||th>M*GR)?(th-M*GR-DRG*M*v)/M:0,acc=at+0.05+0.3*gauss(g);
  if(alive){x=[x[0]+DT*x[1]-b1*x[2]+b1*acc,x[1]-DT*x[2]+b2*acc,x[2]];const FP=F.map(r=>[0,1,2].map(j=>r[0]*P[0][j]+r[1]*P[1][j]+r[2]*P[2][j]));P=FP.map(r=>[0,1,2].map(j=>r[0]*F[j][0]+r[1]*F[j][1]+r[2]*F[j][2]));for(let i=0;i<3;i++)for(let j=0;j<3;j++)P[i][j]+=0.09*Bv[i]*Bv[j];P[2][2]+=1e-8;
   if(k%40===0){const zb=z+0.3*gauss(g),S=P[0][0]+0.09,K=[P[0][0]/S,P[1][0]/S,P[2][0]/S],y=zb-x[0];x=x.map((a,i)=>a+K[i]*y);const r0=P[0].slice();P=P.map((r,i)=>r.map((a,j)=>a-K[i]*r0[j]))}
   if(k%4===0&&gl()>=loss)q.push([t+delay,t,x[0],x[1]])}
  while(q.length&&q[0][0]<=t+1e-12){const m=q.shift();stamp=m[1];zh=m[2];vh=m[3]}
  if(k%4===0){if(wd&&land===null&&t>1&&t-stamp>0.5)land=t;if(land!==null)u=M*GR*0.96;else{const e=sp-zh,d=-vh,c=10*e+6*(I+e*0.01)+6*d;if(c>0&&c<UMAX)I+=e*0.01;u=10*e+6*I+6*d}u=Math.min(UMAX,Math.max(0,u))}
  th+=DT/TAU*(u-th);const f=th-M*GR-DRG*M*v;v+=f/M*DT;z+=v*DT;if(z<0){if(touch===null&&t>1){touch=t;tv=-v}z=0;v=Math.max(v,0)}if(k%20===0)zs.push(z)}
 const N=zs.length,X=i=>40+i/(N-1)*390,Y=a=>225-a*19;let h='';for(let a=0;a<=10;a+=2)h+=`<line x1="40" y1="${Y(a)}" x2="430" y2="${Y(a)}" style="stroke:var(--line)"/><text x="34" y="${Y(a)+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${a} m</text>`;
 for(let s=0;s<=30;s+=10)h+=`<text x="${X(s/T*(N-1))}" y="243" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--mute)">${s} s</text>`;
 h+=`<polyline points="${X(0)},${Y(2)} ${X(N/3)},${Y(2)} ${X(N/3)},${Y(5)} ${X(2*N/3)},${Y(5)} ${X(2*N/3)},${Y(1)} ${X(N-1)},${Y(1)}" style="fill:none;stroke:var(--ok);stroke-dasharray:5 4"/>`;
 h+=`<polyline points="${zs.map((a,i)=>X(i)+','+Y(Math.min(a,11))).join(' ')}" style="fill:none;stroke:var(--acc);stroke-width:2.5"/>`;$('splot').innerHTML=h;
 $('sres').innerHTML=`<div><span>Highest point</span><b class="num">${Math.max(...zs).toFixed(2)} m</b></div><div><span>Watchdog</span><b>${land===null?'not set off':'set off at '+land.toFixed(1)+' s'}</b></div><div><span>Touchdown</span><b class="num">${touch===null?'none':touch.toFixed(1)+' s at '+tv.toFixed(2)+' m/s'}</b></div>`}
['slo','sde','skill','swd'].forEach(i=>$(i).oninput=run);run();
'''

LESSON = dict(
    num=49, slug="49-ros2-px4-sim", stage=8, stage_name="Robotics and control", concept="ros",
    title="ROS 2, PX4 and simulation", short="ROS 2, PX4 and simulation",
    lede="How real open drone software wires frames, control, estimation and planning together, and how to test it all before anything leaves the ground. You will meet ROS 2’s nodes and topics, walk through PX4’s cascade of loops, run a small stack of your own, and find out why a late message is worse than a lost one.",
    minutes=55, needs="needs Lessons 46 to 48",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-49-ros2-px4-sim.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed. It does not need ROS 2 or PX4: it builds a small stack with the same structure in plain Python.",
    nb_intro="Now build it yourself: a topic bus with loss and delay, sensor, estimator, controller and planner nodes, a full flight, broken links, a dead node and a watchdog.",
    keyterms=[("ros-node", "node"), ("ros-topic", "topic"), ("publish-subscribe", "publish and subscribe"), ("quality-of-service", "quality of service"), ("software-in-the-loop", "software in the loop"), ("failsafe", "failsafe")],
    prev=("Lesson 48 · Motion planning", "Grids, RRT and flying time.", "../48-motion-planning/"),
    next=("Lesson 50 · Learned control and sim-to-real", "Training a controller in simulation, and carrying it to the real world.", "../50-learned-control/"),
    next_text="Everything so far was designed by hand. Lesson 50 trains a controller with Stage 7’s reinforcement learning in simulation, and faces the hardest step of robotics: making it still work when the real drone is not quite the simulated one.",
    read='The <a href="https://docs.px4.io/main/en/">PX4 Autopilot User Guide</a> (free, CC BY 4.0): the ROS 2 user guide, the uXRCE-DDS bridge, Gazebo simulation and the controller diagrams. See the <a href="../../sources/#src-px4">sources page</a>.',
)

CHEAT = dict(
    lede="Two computers, nodes and topics, PX4’s cascade, simulation first, and what loss, delay and dead nodes do. Prints on one sheet.",
    key_aria="a node publishes messages to a topic and other nodes subscribe to it; PX4 runs a cascade from position to velocity to attitude to rate to the motors",
    key=[(None, "node → /topic → node", "ROS 2", "best effort for sensor streams"), ("PX4", "position P → velocity PID → attitude P → rate PID → mixer", "Cascade", "EKF2 feeds every loop")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>The <a href="../../../glossary/#flight-controller">flight controller</a> runs fast estimation and control; the <a href="../../../glossary/#companion-computer">companion computer</a> runs ROS 2 <a href="../../../glossary/#ros-node">nodes</a> that <a href="../../../glossary/#publish-subscribe">publish and subscribe</a> on <a href="../../../glossary/#ros-topic">topics</a>. Test in <a href="../../../glossary/#software-in-the-loop">software in the loop</a> first, and give every node a <a href="../../../glossary/#failsafe">failsafe</a>.</p>'),
     dict(h="PX4 set-up (guide)", body='<table><tr><td>ROS 2</td><td>Jazzy, Ubuntu 24.04</td></tr><tr><td>simulator</td><td class="eq">make px4_sitl gz_x500</td></tr><tr><td>bridge</td><td class="eq">MicroXRCEAgent udp4 -p 8888</td></tr><tr><td>topics</td><td class="eq">/fmu/out/…, /fmu/in/…</td></tr><tr><td>QoS</td><td>sensor-data profile</td></tr></table>'),
     dict(h="Our stack", body='<table><tr><td>perfect link</td><td class="eq">0.134 m</td></tr><tr><td>50% lost</td><td class="eq">0.135 m</td></tr><tr><td>0.3 s late</td><td class="eq">2.15 m, swings to 9.6</td></tr><tr><td>dead estimator</td><td class="eq">9.0 m/s crash</td></tr><tr><td>with watchdog</td><td class="eq">1.1 m/s landing</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Default QoS: nothing arrives from PX4.</li><li>Late is worse than lost.</li><li>A frozen input looks valid.</li><li>Simulate, tether, then fly.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>bus.subscribe("/height_estimate", on_estimate)       # a node reacts to a topic\nbus.publish("/height_estimate", (t, z, v))\nif t - last_stamp &gt; 0.5: mode = "descend"             # watchdog</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs no ROS 2 or PX4: plain Python and NumPy build a stack with the same shape, so all of it runs in the browser lab.")

SRC = open(os.path.join(HERE, "l49_stack_ref.py")).read()
C1 = SRC.split("M, GR, DRAG")[0].strip() + '''

bus = Bus()
bus.subscribe("/hello", lambda m: print("listener 1 got", m))
bus.subscribe("/hello", lambda m: print("listener 2 got", m))
bus.publish("/hello", "first message"); bus.deliver_until(0.0)'''

C2 = "M, GR, DRAG" + SRC.split("M, GR, DRAG")[1].split("def score")[0].rstrip()

C3 = "def score" + SRC.split("def score")[1].rstrip() + '''

o = fly()
print("perfect link:", score(o))'''

C4 = '''for name, kw in (("20% lost", dict(loss=0.2)), ("50% lost", dict(loss=0.5)), ("90% lost", dict(loss=0.9)),
                 ("0.1 s late", dict(delay=0.1)), ("0.2 s late", dict(delay=0.2)), ("0.3 s late", dict(delay=0.3))):
    o = fly(**kw)
    print(f"{name:<11} hold error {score(o)['rms_hold']:.3f} m, highest {o['z'].max():.2f} m" + (f", watchdog at {o['land_t']:.1f} s" if o["land_t"] else ""))'''

C5 = '''for wd in (True, False):
    o = fly(est_dies_at=15, watchdog=wd)
    print(f"estimator dies at 15 s, watchdog {wd!s:>5}: " + (f"descent from {o['land_t']} s, " if o["land_t"] else "") + f"touchdown at {o['touch']:.1f} s at {o['touch_speed']:.2f} m/s")'''

C6 = '''import socket, struct, threading, time
srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); srv.bind(("127.0.0.1", 0)); port = srv.getsockname()[1]
def echo():
    for _ in range(2000):
        d, a = srv.recvfrom(64); srv.sendto(d, a)
try:
    th = threading.Thread(target=echo); th.start(); cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rt = []
    for i in range(2000):
        m = struct.pack("<dddd", time.perf_counter(), 1.0, 2.0, 3.0); t0 = time.perf_counter()
        cli.sendto(m, ("127.0.0.1", port)); cli.recvfrom(64); rt.append(time.perf_counter() - t0)
    th.join(); rt = np.array(rt) * 1e6
    print(f"UDP round trip on this machine, {len(m)}-byte message: median {np.median(rt):.0f} us, slowest 1% {np.percentile(rt, 99):.0f} us")
except OSError as err:
    print("This environment has no network sockets (the browser lab does not):", err)'''

NOTEBOOK = [
 ("md", "## 1. A topic bus\n\nNodes publish to named topics; every subscriber gets the message. The bus can drop or delay messages on a topic, like a congested link."),
 ("code", C1),
 ("md", "## 2. The nodes: sensors, estimator, controller, planner\n\nThe estimator is Lesson 47's three-state filter; the controller is Lesson 46's PID; a watchdog switches to a slow descent if the estimate is more than 0.5 s old."),
 ("code", C2),
 ("md", "## 3. A whole flight: 2 m, then 5 m, then 1 m"),
 ("code", C3),
 ("md", "## 4. A worse link: lost and late messages"),
 ("code", C4),
 ("md", "## 5. A node dies"),
 ("code", C5),
 ("md", "## 6. Edge corner: a message between two programs\n\nThis cell needs real network sockets, so it runs in Colab or Jupyter on your computer; the browser lab will say it cannot."),
 ("code", C6),
 ("md", "## Try changing this\n\n- Make the watchdog wait 2 s instead of 0.5 s. How fast does the drone land after the estimator dies?\n- Delay the setpoint topic by 1 s instead of the estimate. Does it matter? Why is that so different?\n- Add a logger node that subscribes to `/height_estimate` and counts messages. Did you have to change any other node?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l49_yt.py"))

F = "../lessons/49-ros2-px4-sim/"
TERMS = [
 dict(id="flight-controller", name="Flight controller", also="autopilot board", defn="The small computer on a drone that reads its inertial sensors and runs the estimator and fast control loops, such as a board running PX4.",
      phys="It runs the rate loop hundreds of times a second, close to the gyroscope it reads.", first=(F + "#why", "Lesson 49 · 1 Four parts, one drone"), rel=["companion-computer", "pid-controller"]),
 dict(id="companion-computer", name="Companion computer", also="mission computer, onboard computer", defn="A second, more powerful computer on a robot that runs slower, heavier work such as vision, mapping, planning and AI, and talks to the flight controller.",
      phys="A Raspberry Pi or Jetson class board running ROS 2 beside the flight controller.", first=(F + "#why", "Lesson 49 · 1 Four parts, one drone"), rel=["flight-controller", "ros-node"]),
 dict(id="ros-node", name="Node (ROS 2)", also="ROS node", defn="One program in a ROS 2 system, with one job, that communicates with other nodes through topics, services and actions.",
      phys="In the course’s stack: sensors, estimator, controller and planner are each a node.", first=(F + "#ros", "Lesson 49 · 2 ROS 2"), rel=["ros-topic", "publish-subscribe"]),
 dict(id="ros-topic", name="Topic (ROS 2)", also="message channel", defn="A named channel to which nodes publish messages and from which other nodes subscribe to receive them.",
      phys="PX4’s data appears on topics such as /fmu/out/sensor_combined.", first=(F + "#ros", "Lesson 49 · 2 ROS 2"), rel=["ros-node", "quality-of-service"]),
 dict(id="publish-subscribe", name="Publish and subscribe", also="pub/sub", defn="A messaging pattern in which senders publish to a named channel without knowing the receivers, and every subscriber to that channel receives the messages.",
      phys="A logger can listen to /height_estimate without the estimator or controller changing at all.", first=(F + "#ros", "Lesson 49 · 2 ROS 2"), rel=["ros-topic"]),
 dict(id="quality-of-service", name="Quality of service", also="QoS", defn="Settings for how a topic delivers messages, such as reliable or best effort and how many old messages to keep; publisher and subscriber must be compatible.",
      phys="Subscribing to PX4 with the ROS default settings delivers nothing; the sensor-data profile works.", first=(F + "#ros", "Lesson 49 · 2 ROS 2"), rel=["ros-topic"]),
 dict(id="software-in-the-loop", name="Software in the loop", also="SITL", defn="Testing the real control software on a computer against a simulated vehicle and world, before any hardware.",
      phys="make px4_sitl gz_x500 runs PX4 against a simulated quadcopter in Gazebo.", first=(F + "#sim", "Lesson 49 · 4 Simulation first"), rel=["flight-controller"]),
 dict(id="failsafe", name="Failsafe", also="watchdog", defn="A rule that switches a system to a safe action when something goes wrong, such as an input going silent, a lost radio or a low battery.",
      phys="When the estimate stopped, a 0.5 s watchdog brought the drone down at 1.1 m/s instead of a 9 m/s crash.", first=(F + "#failsafe", "Lesson 49 · 6 When a node dies"), rel=["companion-computer"]),
]
