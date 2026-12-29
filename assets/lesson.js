/* Shared lesson parts for lessons 2 on (Lesson 1 keeps its own inline copy).
   AM.quiz(Q)            renders every .quiz[data-quiz] box from Q[name] = [[question, [options], rightIndex, whyRight, [whyWrong per option, null for the right one]], ...]
   AM.stepper(id, opts)  wires a play/pause step-through: opts.steps = [[title, text, eqHTML]], opts.draw(step, t) returns SVG markup; opts.animate = [step numbers that tween]
   Copy buttons: <button data-c="codeId">Copy</button> copies the text of #codeId. */
(function () {
  const AM = window.AM = window.AM || {};
  const L = 'ABCDE';
  AM.fmt = (x, d = 2) => { const s = (+x).toFixed(d); return /^-0\.?0*$/.test(s) ? s.slice(1) : s.replace('-', '−'); };

  const PK = 'am.progress.v2';
  const prog = () => { try { return JSON.parse(localStorage.getItem(PK)) || {}; } catch (e) { return {}; } };
  const keep = d => { try { localStorage.setItem(PK, JSON.stringify(d)); } catch (e) {} };

  AM.quiz = function (Q) {
    document.querySelectorAll('.quiz').forEach(box => {
      const qs = Q[box.dataset.quiz]; if (!qs) return;
      render(box, qs, box.dataset.quiz === 'final' ? 'final' : box.dataset.quiz === 'review' ? 'review' : 'check');
    });
  };

  // kind: 'final' saves the score and each question's first try; 'check' saves each first try; 'review' saves nothing
  function render(box, qs, kind) {
      const done = new Map(), lesson = document.body.dataset.lesson;
      const title = kind === 'check' ? '<h3 class="qt">Quick check</h3>' : '';
      box.innerHTML = title + qs.map((q, i) => `<fieldset class="qq" data-i="${i}"><legend>${i + 1}. ${q[0]}</legend><div class="qo">${q[1].map((o, j) => `<button type="button" data-j="${j}"><span>${L[j]}</span> ${o}</button>`).join('')}</div><p class="qf" aria-live="polite"></p></fieldset>`).join('') + '<p class="qs"></p><button type="button" class="qr">Try again</button>';
      const score = box.querySelector('.qs'), reset = box.querySelector('.qr');
      function upd() {
        const n = [...done.values()].filter(Boolean).length;
        if (kind === 'final' && done.size === qs.length) {
          const d = prog(); d.quiz = d.quiz || {}; d.quiz[lesson] = { right: n, total: qs.length, t: Date.now() }; keep(d);
        }
        score.textContent = done.size ? `${n} of ${qs.length} right on the first try` + (done.size < qs.length ? ` (${qs.length - done.size} left)` : '') : '';
        reset.hidden = !done.size;
      }
      box.querySelectorAll('.qq').forEach(fs => {
        const i = +fs.dataset.i, q = qs[i], fb = fs.querySelector('.qf');
        fs.querySelectorAll('button').forEach(bt => bt.onclick = () => {
          const j = +bt.dataset.j, ok = j === q[2];
          if (!done.has(i)) {
            done.set(i, ok);
            if (kind !== 'review') { const d = prog(); d.qs = d.qs || {}; d.qs[lesson] = d.qs[lesson] || {}; d.qs[lesson][(kind === 'final' ? 'f' : box.dataset.quiz) + i] = ok ? 1 : 0; keep(d); }
          }
          bt.classList.add(ok ? 'ok' : 'no');
          if (ok) fs.querySelectorAll('button').forEach(b => b.disabled = true);
          fb.className = 'qf ' + (ok ? 'ok' : 'no');
          fb.textContent = ok ? 'Right. ' + q[3] : 'Not quite. ' + ((q[4] && q[4][j]) || '') + ' Try another.';
          upd();
        });
      });
      reset.onclick = () => { done.clear(); box.querySelectorAll('.qq button').forEach(b => { b.disabled = false; b.classList.remove('ok', 'no'); }); box.querySelectorAll('.qf').forEach(p => { p.textContent = ''; p.className = 'qf'; }); upd(); };
      upd();
  }

  // Warm-up: three questions from earlier lessons (the last lesson, the last stage, further back),
  // taking first the ones this browser got wrong on the first try. Questions come from assets/review.json.
  AM.review = async function (box) {
    if (!box) return;
    const num = +box.dataset.num, stage = +box.dataset.stage;
    let bank; try { bank = await (await fetch(box.dataset.src)).json(); } catch (e) { box.closest('section').hidden = true; return; }
    const d = prog(), seen = d.qs || {};
    const earlier = Object.keys(bank).map(Number).filter(n => n < num).sort((a, b) => a - b);
    if (!earlier.length) { box.closest('section').hidden = true; return; }
    const pickQ = n => {
      const L = bank[n], s = seen[L.slug] || {}, idx = L.qs.map((_, i) => i);
      const wrong = idx.filter(i => s['f' + i] === 0), fresh = idx.filter(i => !('f' + i in s));
      const pool = wrong.length ? wrong : fresh.length ? fresh : idx;
      const i = pool[Math.floor(Math.random() * pool.length)];
      const q = L.qs[i];
      return [`<span class="rv-from">Lesson ${n} · ${L.short}</span>${q[0]}`, q[1], q[2], q[3], q[4]];
    };
    const any = a => a[Math.floor(Math.random() * a.length)];
    const last = num - 1, lastStage = earlier.filter(n => bank[n].stage === stage - 1 && n !== last),
          back = earlier.filter(n => n !== last && bank[n].stage < stage - 1), chosen = [];
    if (earlier.includes(last)) chosen.push(last);
    if (lastStage.length) chosen.push(any(lastStage));
    if (back.length) chosen.push(any(back));
    for (const n of earlier.slice().reverse()) { if (chosen.length >= 3) break; if (!chosen.includes(n)) chosen.push(n); }
    const rn = box.closest('section').querySelector('.rv-n'); rn.textContent = chosen.length;
    const rw = rn.nextSibling;   // the text after the count: "questions from earlier lessons", singular for one
    if (rw && rw.nodeType === 3) rw.textContent = rw.textContent.replace(/^ questions?\b/, chosen.length === 1 ? ' question' : ' questions');
    render(box, chosen.map(pickQ), 'review');
  };

  AM.stepper = function (id, o) {
    const root = document.getElementById(id); if (!root) return;
    const q = s => root.querySelector(s);
    const svg = q('svg'), list = q('.stlist'), eq = q('.steq'), count = q('.stcount');
    const back = q('[data-st=back]'), play = q('[data-st=play]'), next = q('[data-st=next]'), again = q('[data-st=reset]');
    const S = o.steps, anim = new Set(o.animate || []);
    const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    list.innerHTML = S.map(s => `<li>${s[0]}</li>`).join('');
    const items = [...list.children];
    let step = 0, playing = false, timer = null, raf = null;
    function show(n, animate = true) {
      step = Math.max(0, Math.min(S.length - 1, n));
      items.forEach((li, i) => { li.classList.toggle('on', i === step); li.classList.toggle('done', i < step); });
      eq.innerHTML = S[step][2] || ""; eq.style.display = S[step][2] ? "" : "none";
      count.textContent = `Step ${step + 1} of ${S.length}: ${S[step][1]}`;
      cancelAnimationFrame(raf);
      if (anim.has(step) && animate && !reduce) {
        const t0 = performance.now();
        const tick = now => { const t = Math.min(1, (now - t0) / 900); svg.innerHTML = o.draw(step, 1 - Math.pow(1 - t, 3)); if (t < 1) raf = requestAnimationFrame(tick); };
        raf = requestAnimationFrame(tick);
      } else svg.innerHTML = o.draw(step, 1);
      back.disabled = step === 0; next.disabled = step === S.length - 1;
    }
    function setPlay(on) {
      playing = on; clearInterval(timer);
      play.textContent = on ? 'Pause' : 'Play'; play.setAttribute('aria-label', on ? 'Pause' : 'Play');
      if (on) { if (step === S.length - 1) show(0); timer = setInterval(() => { if (step >= S.length - 1) setPlay(false); else show(step + 1); }, o.ms || 2800); }
    }
    play.onclick = () => setPlay(!playing);
    next.onclick = () => { setPlay(false); show(step + 1); };
    back.onclick = () => { setPlay(false); show(step - 1); };
    again.onclick = () => { setPlay(false); show(0); };
    items.forEach((li, i) => { li.tabIndex = 0; li.onclick = () => { setPlay(false); show(i); }; li.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setPlay(false); show(i); } }; });
    show(0, false);
    return { show };
  };

  // simple slider wiring: AM.sliders(['id1','id2'], fn) calls fn() on input and once at start; output[for=id] shows the value
  AM.sliders = function (ids, fn, fmt) {
    ids.forEach(id => { const el = document.getElementById(id); if (el) el.addEventListener('input', fn); });
    fn();
  };

  document.addEventListener('click', async e => {
    const btn = e.target.closest('button[data-c]'); if (!btn) return;
    const el = document.getElementById(btn.dataset.c); if (!el) return;
    try { await navigator.clipboard.writeText(el.textContent); btn.textContent = 'Copied'; } catch (err) { btn.textContent = 'Select and copy'; }
    setTimeout(() => btn.textContent = 'Copy', 1800);
  });
})();
