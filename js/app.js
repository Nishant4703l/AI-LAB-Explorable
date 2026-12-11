'use strict';
/* AI LAB — vanilla JS. Sections: helpers, state, quiz engine, ML model, labs 1-7, pages, router. */

// ---------- helpers ----------
const $ = (s, r = document) => r.querySelector(s);
const h = (t, a = {}, ...k) => {
  const e = document.createElement(t);
  for (const [n, v] of Object.entries(a)) n.startsWith('on') ? e.addEventListener(n.slice(2), v) : n === 'class' ? (e.className = v) : e.setAttribute(n, v);
  for (const c of k.flat()) { if (c == null || c === false) continue; e.append(c.nodeType ? c : document.createTextNode(c)); }
  return e;
};
const clamp = v => Math.min(1, Math.max(0, v));
const pct = v => (v == null ? '–' : Math.round(v * 100) + '%');
// Seeded random numbers (mulberry32) so experiments are repeatable.
function rng(seed) { return () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const gauss = r => Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(2 * Math.PI * r()); // Box-Muller
const sig = z => 1 / (1 + Math.exp(-z));
let off = () => {}; // cleanup for timers of the current page

// ---------- state (localStorage, no personal data) ----------
const KEY = 'ailab.v1';
let S = { best: {}, name: '' };
try { S = Object.assign(S, JSON.parse(localStorage.getItem(KEY) || '{}')); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {} };
const xp = () => Object.values(S.best).reduce((a, b) => a + b, 0);
const done = n => n in S.best;
const BADGES = [
  ['First Experiment', 'Complete any lab', () => Object.keys(S.best).length > 0],
  ['Data Detective', 'Score 70%+ in Lab 6', () => (S.best[6] || 0) >= 70],
  ['Neural Network Explorer', 'Complete Lab 3', () => done(3)],
  ['Prediction Master', 'Score 80%+ in Lab 5', () => (S.best[5] || 0) >= 80],
  ['AI Ethics Guardian', 'Score 70%+ in Lab 7', () => (S.best[7] || 0) >= 70],
  ['Certified AI Explorer', 'Complete all 7 labs', () => [1, 2, 3, 4, 5, 6, 7].every(done)],
];
function toast(t) { const e = h('div', { class: 'toast', role: 'status' }, t); document.body.append(e); setTimeout(() => e.remove(), 2600); }
function award(lab, score) {
  const before = BADGES.filter(b => b[2]()).length, old = S.best[lab] ?? -1;
  S.best[lab] = Math.max(old < 0 ? 0 : old, Math.round(score)); save();
  const gained = S.best[lab] - Math.max(old, 0);
  toast(gained > 0 ? `+${gained} XP` : 'Score saved (best score kept)');
  if (BADGES.filter(b => b[2]()).length > before) setTimeout(() => toast('New badge unlocked!'), 2700);
}
let sound = false, ac;
function beep(f = 660) { if (!sound) return; try { ac = ac || new AudioContext(); const o = ac.createOscillator(), g = ac.createGain(); o.frequency.value = f; g.gain.value = .05; o.connect(g); g.connect(ac.destination); o.start(); o.stop(ac.currentTime + .12); } catch (e) {} }

// ---------- quiz engine (used for labs 1, 6, 7 and knowledge checks) ----------
function quiz(items, onDone, title) {
  const box = h('div', { class: 'panel' }); let i = 0, right = 0;
  const show = () => {
    box.replaceChildren();
    if (i >= items.length) { const p = right / items.length * 100; box.append(h('h3', {}, `Result: ${right}/${items.length}`), h('p', {}, p >= 70 ? 'Great work!' : 'Review the explanations and replay to improve your score.')); onDone(p); return; }
    const it = items[i], fb = h('div', { class: 'fb', 'aria-live': 'polite' }), opts = h('div', { class: 'opts' });
    it.o.forEach((t, j) => opts.append(h('button', { class: 'opt', onclick: () => {
      if (opts.dataset.l) return; opts.dataset.l = 1;
      const ok = j === it.a; if (ok) right++; beep(ok ? 740 : 220);
      [...opts.children].forEach((b, k) => { b.disabled = true; if (k === it.a) b.classList.add('ok'); else if (k === j) b.classList.add('bad'); });
      fb.append(h('p', {}, (ok ? '✔ Correct. ' : '✘ Not quite. ') + it.w), h('button', { class: 'btn', onclick: () => { i++; show(); } }, i + 1 < items.length ? 'Next' : 'Finish'));
    } }, t)));
    box.append(h('p', { class: 'muted' }, `${title || 'Question'} ${i + 1}/${items.length}`), h('h3', {}, it.q), opts, fb);
  };
  show(); return box;
}
function quizBlock(n, items, label) {
  const w = h('div');
  const start = () => w.replaceChildren(quiz(items, p => { award(n, p); w.append(h('p', { class: 'xp' }, `Score ${Math.round(p)}% · best ${S.best[n]}%`), h('button', { class: 'btn', onclick: start }, 'Replay'), h('a', { class: 'btn ghost', href: '#/dash' }, 'Back to labs')); }, label));
  w.append(h('button', { class: 'btn', onclick: start }, 'Start knowledge check')); return w;
}
const seg = (labels, on) => { const d = h('div', { class: 'seg', role: 'group' }); labels.forEach((t, i) => d.append(h('button', { class: 'opt' + (i ? '' : ' on'), 'aria-pressed': i ? 'false' : 'true', onclick: () => { [...d.children].forEach((x, k) => { x.classList.toggle('on', k === i); x.setAttribute('aria-pressed', String(k === i)); }); on(i); } }, t))); return d; };

// ---------- the machine-learning model (Labs 2 and 5) ----------
// Logistic regression on two features (x, y): p(class B) = sigmoid(w1*x + w2*y + b).
// Each step() is one gradient-descent update that nudges the weights to reduce the log-loss on the examples.
class Model {
  constructor() { this.reset(); }
  reset() { this.w = [0, 0]; this.b = 0; this.steps = 0; this.loss = null; }
  p(x, y) { return sig(this.w[0] * x + this.w[1] * y + this.b); }
  step(data, lr = 3) {
    if (!data.length) return; let g0 = 0, g1 = 0, gb = 0, loss = 0;
    for (const d of data) { const p = this.p(d.x, d.y), e = p - d.c; g0 += e * d.x; g1 += e * d.y; gb += e; loss -= Math.log(Math.max(1e-9, d.c ? p : 1 - p)); }
    const n = data.length; this.w[0] -= lr * g0 / n; this.w[1] -= lr * g1 / n; this.b -= lr * gb / n; this.steps++; this.loss = loss / n;
  }
}
const acc = (m, d) => d.length ? d.filter(q => (m.p(q.x, q.y) > .5 ? 1 : 0) === q.c).length / d.length : null;
function draw(cv, m, tr, te, trained) {
  const c = cv.getContext('2d'), W = cv.width; c.clearRect(0, 0, W, W);
  if (trained) { const n = 30, s = W / n; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const p = m.p((i + .5) / n, (j + .5) / n), a = .08 + .25 * Math.abs(p - .5) * 2; c.fillStyle = p > .5 ? `rgba(255,150,60,${a})` : `rgba(60,160,255,${a})`; c.fillRect(i * s, j * s, s + 1, s + 1); } }
  c.strokeStyle = 'rgba(255,255,255,.15)'; c.strokeRect(.5, .5, W - 1, W - 1);
  for (const [set, hollow] of [[tr, false], [te, true]]) for (const d of set) {
    const col = d.c ? '#ff9a3c' : '#3fa9ff', x = d.x * W, y = d.y * W;
    c.beginPath(); c.arc(x, y, hollow ? 7 : 6, 0, 7);
    if (hollow) { c.lineWidth = 2.5; c.strokeStyle = col; c.stroke(); } else { c.fillStyle = col; c.fill(); }
    if (trained && (m.p(d.x, d.y) > .5 ? 1 : 0) !== d.c) { c.beginPath(); c.arc(x, y, 11, 0, 7); c.lineWidth = 2; c.strokeStyle = '#ff5d73'; c.stroke(); } // red ring = wrong prediction
  }
}
function trainAnim(m, getData, render, after) { // animated real training: 40 frames x 10 gradient steps
  let n = 0; const t = setInterval(() => { for (let k = 0; k < 10; k++) m.step(getData()); render(); if (++n >= 40) { clearInterval(t); after && after(); } }, 30);
  const prev = off; off = () => { clearInterval(t); prev(); }; return t;
}

// ---------- LAB 1 ----------
const L1 = [
  { q: 'Multiplying 4,872 × 391 on a calculator app.', o: ['Human', 'Traditional program', 'AI system'], a: 1, w: 'A calculator follows fixed rules written by a programmer. It never learns from data.' },
  { q: 'Your phone unlocks by recognising your face.', o: ['Human', 'Traditional program', 'AI system'], a: 2, w: 'Nobody can write exact rules for every face angle and light. A model learned the pattern from many example images.' },
  { q: 'A thermostat turns on the heater when the room is below 18°C.', o: ['Human', 'Traditional program', 'AI system'], a: 1, w: 'This is one simple rule: IF temperature < 18 THEN heat on.' },
  { q: 'A teacher notices a student looks confused and slows down.', o: ['Human', 'Traditional program', 'AI system'], a: 0, w: 'Reading a face with empathy and deciding what to do is a human skill.' },
  { q: 'A spam filter that improves by studying millions of emails marked spam or not spam.', o: ['Human', 'Traditional program', 'AI system'], a: 2, w: 'It learns word patterns from labelled examples. This is machine learning.' },
  { q: 'A video app suggests what to watch next from your history.', o: ['Human', 'Traditional program', 'AI system'], a: 2, w: 'A recommendation model finds patterns in what you and similar people watched.' },
];
function lab1() {
  return h('div', {}, h('div', { class: 'panel' }, h('h3', {}, 'Rules vs learning'),
    h('p', {}, 'A traditional program is given rules: "IF the email contains WIN MONEY, mark it spam". Machine learning is given examples and works out the rules itself by finding patterns. AI is the wider goal of making machines do tasks that normally need intelligence.'),
    h('p', { class: 'muted' }, 'Game: decide who or what is doing each task.')), quizBlock(1, L1, 'Task'));
}

// ---------- LAB 2: How does AI learn? ----------
function lab2() {
  const m = new Model(), r = rng(7); let train = [], test = [], cls = 0, mode = 0, trained = false;
  const mk = (c, sd = .09) => ({ x: clamp((c ? .7 : .3) + gauss(r) * sd), y: clamp((c ? .7 : .3) + gauss(r) * sd), c });
  const seed = () => { train = []; for (let i = 0; i < 6; i++) train.push(mk(0), mk(1)); test = []; trained = false; m.reset(); };
  seed();
  const cv = h('canvas', { width: 400, height: 400, class: 'plot', role: 'img', 'aria-label': 'Plot of examples. Blue is class A, orange is class B. Shaded background shows the model prediction.' });
  const stats = h('div', { class: 'stats', 'aria-live': 'polite' });
  const render = () => { draw(cv, m, train, test, trained); stats.textContent = `Training examples: ${train.length} · Test points: ${test.length}` + (trained ? ` · Training accuracy: ${pct(acc(m, train))} · Test accuracy: ${pct(acc(m, test))} · Steps: ${m.steps} · Loss: ${m.loss?.toFixed(3)}` : ' · Not trained yet'); };
  cv.addEventListener('click', e => { const b = cv.getBoundingClientRect(); (mode ? test : train).push({ x: clamp((e.clientX - b.left) / b.width), y: clamp((e.clientY - b.top) / b.height), c: cls }); render(); });
  const add = () => { (mode ? test : train).push(mk(cls, .13)); render(); };
  render();
  const ui = h('div', { class: 'row' }, h('div', {}, cv, stats), h('div', {},
    h('p', {}, h('b', {}, '1. Features: '), 'each dot is described by two numbers, its x and y position. Colour is its label (A or B).'),
    h('p', {}, h('b', {}, '2. Pick a label, then click the plot '), 'to add examples.'),
    seg(['Label A (blue)', 'Label B (orange)'], i => cls = i), seg(['Add training example', 'Add test point'], i => mode = i),
    h('div', {}, h('button', { class: 'btn', onclick: () => trainAnim(m, () => train, () => { trained = true; render(); }) }, 'Train model'),
      h('button', { class: 'btn ghost', onclick: add }, 'Add random example'),
      h('button', { class: 'btn ghost', onclick: () => { seed(); render(); } }, 'Reset data')),
    h('p', { class: 'muted' }, 'Training is real gradient descent: the model adjusts two weights and a bias to reduce its error on your examples. The shaded areas show what it predicts everywhere. Red rings mark wrong predictions. Hollow circles are test points the model never trained on.'),
    h('p', {}, 'Try it: add a few B examples in the A area, retrain and watch the boundary and accuracy change.')));
  return h('div', {}, ui, h('h2', {}, 'Knowledge check'), quizBlock(2, [
    { q: 'A model scores 100% on its training data but 60% on new test data. What is likely?', o: ['It memorised the examples and does not generalise well', 'The test data is magic', 'The model is perfect'], a: 0, w: 'This is overfitting. Test data you did not train on is the honest measure.' },
    { q: 'Where does the model get its "knowledge" in this lab?', o: ['It was born knowing it', 'From the labelled examples you gave it', 'From the internet'], a: 1, w: 'Change the examples and the learned boundary changes. That is learning from data.' }], 'Question'));
}

// ---------- LAB 3: neural network ----------
// Fixed weights stand in for a trained network (hand-set for teaching). Hidden layers use ReLU, output uses sigmoid.
const NW = [[[1.2, .4], [-.8, 1.1], [.5, .9]], [[1, -.6, .7], [.3, 1.2, -.5], [-.9, .8, 1.1]], [[1.3, .9, 1.1]]], NB = [[-.3, .1, -.4], [0, -.2, .1], [-1.5]];
function forward(x) { const a = [x]; let v = x; for (let l = 0; l < 3; l++) { const u = v; v = NW[l].map((row, j) => { const z = row.reduce((s, w, i) => s + w * u[i], NB[l][j]); return l < 2 ? Math.max(0, z) : sig(z); }); a.push(v); } return a; }
function lab3() {
  const inp = [.7, .4], svg = h('div', { class: 'nn' }), res = h('p', { 'aria-live': 'polite', class: 'xp' });
  const X = [60, 190, 330, 460], Y = (l, i, n) => 150 + (i - (n - 1) / 2) * 70, sizes = [2, 3, 3, 1];
  const render = () => {
    const a = forward(inp); let s = '<svg viewBox="0 0 540 300" role="img" aria-label="Neural network diagram: 2 inputs, two hidden layers of 3 neurons, 1 output">';
    for (let l = 0; l < 3; l++) NW[l].forEach((row, j) => row.forEach((w, i) => { const act = Math.min(1, Math.abs(w * a[l][i])); s += `<line x1="${X[l]}" y1="${Y(l, i, sizes[l])}" x2="${X[l + 1]}" y2="${Y(l + 1, j, sizes[l + 1])}" stroke="${w > 0 ? '#31d0ff' : '#ff9a3c'}" stroke-width="${(.5 + Math.abs(w) * 2.5).toFixed(1)}" opacity="${(.15 + .75 * act).toFixed(2)}"/>`; }));
    a.forEach((layer, l) => layer.forEach((v, i) => { const x = X[l], y = Y(l, i, sizes[l]); s += `<g class="nn"><circle cx="${x}" cy="${y}" r="20" fill="rgba(139,107,255,${(.1 + .9 * Math.min(1, v)).toFixed(2)})" stroke="#9aa6ff"/><text x="${x}" y="${y + 4}" text-anchor="middle">${v.toFixed(2)}</text></g>`; }));
    ['Input', 'Hidden 1', 'Hidden 2', 'Output'].forEach((t, l) => s += `<text x="${X[l]}" y="20" text-anchor="middle" fill="#a3aee0" style="fill:#a3aee0">${t}</text>`);
    svg.innerHTML = s + '</svg>';
    const o = a[3][0]; res.textContent = `Network output: ${Math.round(o * 100)}% → ${o > .5 ? 'take an umbrella ☂' : 'no umbrella needed'}`;
  };
  const sl = (t, i) => h('div', {}, h('label', { for: 's' + i }, t), h('input', { type: 'range', id: 's' + i, min: 0, max: 1, step: .05, value: inp[i], oninput: e => { inp[i] = +e.target.value; render(); } }));
  render();
  return h('div', {}, h('div', { class: 'panel' }, h('p', {}, 'This tiny network decides whether to carry an umbrella. Move the inputs. Numbers flow left to right: each neuron multiplies its inputs by weights (line thickness), adds a bias, then applies an activation (ReLU keeps positives, sigmoid squashes to 0–1). Brighter neurons are more active. Cyan lines are positive weights, orange are negative.'),
    sl('Cloudiness', 0), sl('Humidity', 1), res, svg, h('p', { class: 'muted' }, 'Honest note: the weights here are hand-set to stand in for a trained network. Training (as in Lab 2) is what finds good weights automatically.')),
    h('h2', {}, 'Knowledge check'), quizBlock(3, [
      { q: 'What does a weight control?', o: ['How strongly one neuron influences the next', 'The colour of a neuron', 'How many layers exist'], a: 0, w: 'Large positive weights amplify a signal, negative weights suppress it. Learning means adjusting weights.' },
      { q: 'What does a ReLU neuron output for a negative input sum?', o: ['The negative number', '0', '1'], a: 1, w: 'ReLU = max(0, value). It switches the neuron off for negative sums.' }], 'Question'));
}

// ---------- LAB 4: next-word prediction ----------
// A bigram model: it only looks at the LAST token. Real language models use thousands of tokens of context and billions of parameters.
const CORPUS = 'the cat sat on the mat . the cat chased the mouse . the dog sat on the rug . the dog chased the cat . a student wrote a program . the student asked a question . the teacher answered the question . the model reads text and predicts the next word . the model learns patterns from examples . the model can sound sure and still be wrong . the student checks the answer . the teacher checks the answer . the cat sat on the rug .';
function lab4() {
  const T = CORPUS.split(/\s+/), big = {}, uni = {}, rnd = rng(42);
  T.forEach((w, i) => { uni[w] = (uni[w] || 0) + 1; if (i < T.length - 1) { big[w] = big[w] || {}; big[w][T[i + 1]] = (big[w][T[i + 1]] || 0) + 1; } });
  const input = h('input', { type: 'text', id: 'txt', value: 'the cat', maxlength: 60, 'aria-label': 'Your starting sentence' });
  let temp = 1; const chips = h('p'), bars = h('div'), note = h('p', { class: 'muted' }), gen = h('p', { class: 'gen', 'aria-live': 'polite' });
  const toks = () => input.value.toLowerCase().replace(/\./g, ' . ').split(/\s+/).filter(Boolean);
  const dist = () => { const t = toks(), last = t[t.length - 1], tab = big[last], src = tab || uni; const e = Object.entries(src).map(([w, c]) => [w, Math.pow(c, 1 / temp)]); const z = e.reduce((s, x) => s + x[1], 0); return { e: e.map(([w, v]) => [w, v / z]).sort((a, b) => b[1] - a[1]), known: !!tab, last }; };
  const pick = d => { let u = rnd(), s = 0; for (const [w, p] of d.e) { s += p; if (u <= s) return w; } return d.e[0][0]; };
  const push = w => { input.value = (input.value.trim() + ' ' + w).trim(); gen.replaceChildren('Text so far: ', input.value.slice(0, -w.length), h('em', {}, w)); render(true); };
  const render = keep => {
    const d = dist(); if (!keep) gen.textContent = '';
    chips.replaceChildren('Tokens: ', ...toks().map(t => h('span', { class: 'chip' }, t)));
    note.textContent = d.known ? `Context used: only the last token "${d.last}". Probabilities come from counting what followed it in the tiny training text.` : `The model never saw "${d.last}", so it can only fall back to the most common words overall. Unknown input is where models guess.`;
    bars.replaceChildren(...d.e.slice(0, 6).map(([w, p]) => h('div', { class: 'prob' }, h('button', { class: 'opt', onclick: () => push(w), 'aria-label': `Choose ${w}, ${Math.round(p * 100)} percent` }, w), h('div', { class: 'bar' }, h('i', { style: `width:${p * 100}%` })), h('span', {}, Math.round(p * 100) + '%'))));
  };
  input.addEventListener('input', () => render());
  render();
  return h('div', {}, h('div', { class: 'panel' },
    h('p', {}, 'A language model writes by repeatedly predicting a likely next token (a word or word piece). Type a start, see the probabilities, click a word to choose it or let the model sample.'),
    h('label', { for: 'txt' }, 'Starting text (try: the dog, a student, or an unknown word)'), input, chips, h('h3', {}, 'Possible next words'), bars, note,
    h('label', { for: 'tmp' }, 'Temperature: low = safest word, high = more surprising'),
    h('input', { type: 'range', id: 'tmp', min: .3, max: 2.5, step: .1, value: 1, oninput: e => { temp = +e.target.value; render(true); } }),
    h('button', { class: 'btn', onclick: () => { for (let i = 0; i < 6; i++) push(pick(dist())); } }, 'Generate 6 words'), gen,
    h('p', { class: 'muted' }, 'This is a toy model trained on about 60 words. It shows the idea, not the scale or quality of a real LLM. Because it predicts likely words and not verified facts, it can produce fluent sentences that are wrong.')),
    h('h2', {}, 'Knowledge check'), quizBlock(4, [
      { q: 'Why can a language model give a confident but wrong answer?', o: ['It picks likely-sounding words and does not check facts', 'It always looks facts up', 'It is lying on purpose'], a: 0, w: 'It predicts plausible text. Plausible is not the same as true.' },
      { q: 'What does raising the temperature do?', o: ['Makes it pick less likely words more often', 'Makes it faster', 'Makes it always pick the top word'], a: 0, w: 'Temperature flattens the probabilities, so unlikely words get more chances.' }], 'Question'));
}

// ---------- LAB 5: train your own classifier ----------
function lab5() {
  let att = 0, tr, te, m, trained, revealed, r;
  const hidden = () => { const q = rng(999), a = []; for (let i = 0; i < 30; i++) a.push(gen(q, i % 2)); return a; };
  const gen = (q, c) => ({ x: clamp(.3 + .4 * c + gauss(q) * .13), y: clamp(.3 + .3 * c + gauss(q) * .13), c }); // cats (0) vs dogs (1)
  const cv = h('canvas', { width: 400, height: 400, class: 'plot', role: 'img', 'aria-label': 'Plot of collected cat (blue) and dog (orange) examples' });
  const stats = h('div', { class: 'stats', 'aria-live': 'polite' }), out = h('div', { 'aria-live': 'polite' }), msg = h('p');
  const render = () => { draw(cv, m, tr, revealed ? te : [], trained); const a = tr.filter(d => !d.c).length; stats.textContent = `Collected: ${tr.length}/14 (${a} cats, ${tr.length - a} dogs)` + (trained ? ` · Training accuracy ${pct(acc(m, tr))}` : ''); };
  const reset = () => { att++; r = rng(100 + att * 17); tr = []; te = hidden(); m = new Model(); trained = false; revealed = false; msg.textContent = 'Collect up to 14 examples. Both classes matter.'; out.replaceChildren(); render(); };
  const collect = c => { if (tr.length >= 14 || revealed) return; tr.push(gen(r, c)); trained = false; render(); };
  const train = () => { if (revealed) return; if (!tr.some(d => d.c) || !tr.some(d => !d.c)) { msg.textContent = 'You need at least one cat and one dog example.'; return; } m = new Model(); trainAnim(m, () => tr, () => { trained = true; render(); }, () => msg.textContent = 'Trained. Now test it on 30 hidden animals.'); };
  const test = () => {
    if (!trained) { msg.textContent = 'Train the model first.'; return; }
    revealed = true; const a = acc(m, te); render(); award(5, a * 100);
    out.replaceChildren(h('p', { class: 'xp' }, `Test accuracy: ${pct(a)} (${te.filter(d => (m.p(d.x, d.y) > .5 ? 1 : 0) === d.c).length}/30 correct)`), h('p', {}, a >= .8 ? 'Strong result. Your examples covered both classes well.' : 'Room to improve. Try balanced classes and more examples, then retry.'), h('button', { class: 'btn', onclick: reset }, 'Retry'));
  };
  reset();
  return h('div', { class: 'row' }, h('div', {}, cv, stats), h('div', {},
    h('div', { class: 'panel' }, h('p', {}, 'Challenge: teach the model to tell cats (blue) from dogs (orange). Horizontal axis: body weight. Vertical axis: ear floppiness (lower on screen = floppier). Each "collect" gives you one real labelled example. Your score is the accuracy on 30 hidden animals.'),
      h('button', { class: 'btn', onclick: () => collect(0) }, 'Collect a cat'), h('button', { class: 'btn', onclick: () => collect(1) }, 'Collect a dog'),
      h('div', {}, h('button', { class: 'btn ghost', onclick: train }, '2. Train'), h('button', { class: 'btn ghost', onclick: test }, '3. Test on hidden data'), h('button', { class: 'btn ghost', onclick: reset }, 'Retry')),
      msg, out, h('p', { class: 'muted' }, `Best score: see your dashboard. Red rings show wrong predictions on test animals.`))));
}

// ---------- LAB 6: can AI make mistakes? ----------
const L6 = [
  { q: 'An image AI labels a husky as a "wolf". It was trained with wolf photos that all had snow in the background. What is the problem and best fix?', o: ['Biased, incomplete data: add wolves and huskies in varied backgrounds', 'The AI is too smart', 'Delete the test images'], a: 0, w: 'The model learned "snow = wolf", a shortcut from unrepresentative data. Better, more varied data fixes it.' },
  { q: 'A chatbot cites a book title with a real-sounding author. You cannot find the book anywhere. What is this and what do you do?', o: ['A hallucination: verify with a trusted source before using it', 'A rare but always-correct citation', 'A search engine failure'], a: 0, w: 'Language models generate plausible text, including made-up references. Always check important claims.' },
  { q: 'A model says "99% sure" but was trained on only 10 examples. What is wrong?', o: ['Overconfidence: the confidence is not backed by enough data', 'Nothing, 99% is 99%', 'The screen is broken'], a: 0, w: 'Model confidence can be badly calibrated. Judge reliability by testing on lots of new data.' },
  { q: 'A hiring AI trained on past hires (mostly men) keeps ranking women lower. Best response?', o: ['Audit the data and results, rebalance, keep human review', 'Trust it because it is a computer', 'Hide the gender column and stop checking'], a: 0, w: 'Bias in history becomes bias in predictions. Auditing outcomes matters, and other features can still leak gender.' },
  { q: 'A photo AI says a mushroom is safe to eat. What is missing?', o: ['Context and expert checking: a photo cannot show everything, and the cost of error is high', 'Nothing, eat it', 'A bigger screen'], a: 0, w: 'High-stakes decisions need human experts and more information than the AI sees.' },
];
function lab6() { return h('div', {}, h('div', { class: 'panel' }, h('p', {}, 'You are an AI detective. Each case shows something going wrong. Spot the problem and pick the best fix. Rule of the lab: check AI output, do not blindly trust it.')), quizBlock(6, L6, 'Case')); }

// ---------- LAB 7: ethics ----------
const L7 = [
  { q: 'Privacy: a school app wants to record students\' voices all day to "improve learning". Best choice?', o: ['Collect only what is needed, with clear consent and deletion', 'Record everything, store forever', 'Sell the data to cover costs'], a: 0, w: 'Data minimisation and consent protect people. Collect the least data that does the job.' },
  { q: 'Fairness: a loan model is accurate overall but rejects one neighbourhood far more often. What now?', o: ['Check performance per group and fix the cause', 'Ignore it: overall accuracy is high', 'Reject that area permanently'], a: 0, w: 'Average accuracy can hide unfair outcomes. Test results for different groups.' },
  { q: 'Healthcare: an AI suggests a diagnosis. Who decides the treatment?', o: ['A doctor, using the AI as one input', 'The AI alone', 'The patient with no advice'], a: 0, w: 'Human supervision keeps accountability where lives are at stake.' },
  { q: 'Education: a student asks AI to write their whole essay. Most responsible use?', o: ['Use AI to brainstorm and get feedback, then write and cite honestly', 'Submit its text as your own', 'Never learn anything'], a: 0, w: 'AI works best as a helper for learning, not a replacement for it.' },
  { q: 'Business: a company wants an AI chatbot for customer help. Responsible choice?', o: ['Tell users it is AI and offer a route to a human', 'Pretend it is a person', 'Hide that it can be wrong'], a: 0, w: 'Transparency builds trust, and a human fallback handles what AI gets wrong.' },
  { q: 'Science: AI finds a promising drug candidate. What next?', o: ['Validate it with experiments and peer review', 'Publish as proven', 'Skip trials to save time'], a: 0, w: 'AI generates hypotheses quickly. Evidence still has to be gathered the careful way.' },
];
function lab7() { return h('div', {}, h('div', { class: 'panel' }, h('p', {}, 'Powerful tools need responsible choices. Make the call in each short scenario about privacy, fairness, human oversight and real-world use.')), quizBlock(7, L7, 'Scenario')); }

// ---------- pages ----------
const LABS = [
  { t: 'What Is AI?', d: 'Human, program or AI? Rules vs learning.', f: lab1 },
  { t: 'How Does AI Learn?', d: 'Label data, train a real model, see accuracy.', f: lab2 },
  { t: 'Inside a Neural Network', d: 'Watch signals flow through neurons.', f: lab3 },
  { t: 'How Does Generative AI Work?', d: 'Predict the next word, step by step.', f: lab4 },
  { t: 'Train Your Own AI', d: 'Collect data, train, test on hidden examples.', f: lab5 },
  { t: 'Can AI Make Mistakes?', d: 'Detective game: bias, hallucination, overconfidence.', f: lab6 },
  { t: 'AI Ethics and the Future', d: 'Decision scenarios in privacy and fairness.', f: lab7 },
];
function home() {
  return h('div', {}, h('section', { class: 'hero' }, h('p', { class: 'muted' }, 'An interactive AI laboratory'), h('h1', {}, 'AI LAB: ', h('span', { class: 'grad' }, 'Inside the Mind of Artificial Intelligence')),
    h('p', {}, 'Don\'t just learn AI. Experiment with it. Train a model, open up a neural network, predict words, and catch AI making mistakes. About 10–15 minutes, no sign-up.'),
    h('a', { class: 'btn', href: '#/dash' }, '▶ Press Start'), h('a', { class: 'btn ghost', href: '#/about' }, 'About')),
    h('div', { class: 'grid' }, ...['Your Mission: Teach a Machine to Think|Complete 7 labs as an AI researcher and earn XP, badges and a certificate.', 'Real experiments|The training in Lab 2 and Lab 5 is real gradient descent, not a fake animation.', 'Private and offline|Progress is saved only in your browser. No accounts, no APIs.'].map(s => { const [a, b] = s.split('|'); return h('div', { class: 'panel' }, h('h3', {}, a), h('p', { class: 'muted' }, b)); })));
}
function dash() {
  const n = Object.keys(S.best).length, lvl = Math.floor(xp() / 150) + 1; let armed = false;
  const rb = h('button', { class: 'btn ghost', onclick: () => { if (!armed) { armed = true; rb.textContent = 'Click again to confirm reset'; setTimeout(() => { armed = false; rb.textContent = 'Reset progress'; }, 3000); } else { S.best = {}; save(); route(); } } }, 'Reset progress');
  return h('div', {}, h('h1', {}, 'Laboratory dashboard'),
    h('div', { class: 'panel' }, h('p', {}, `Level ${lvl} · ${xp()} XP · ${n}/7 labs completed`), h('div', { class: 'bar', role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 7, 'aria-valuenow': n, 'aria-label': 'Labs completed' }, h('i', { style: `width:${n / 7 * 100}%` })), n === 7 && h('p', {}, h('a', { class: 'btn', href: '#/cert' }, 'View your certificate'))),
    h('div', { class: 'grid' }, ...LABS.map((l, i) => h('a', { class: 'panel card', href: `#/lab/${i + 1}` }, h('span', { class: 'n' }, `LAB 0${i + 1}` + (done(i + 1) ? ` · best ${S.best[i + 1]}%` : '')), h('h3', {}, l.t), h('p', { class: 'muted' }, l.d)))),
    h('h2', {}, 'Achievements'), h('div', { class: 'grid' }, ...BADGES.map(b => h('div', { class: 'panel badge' + (b[2]() ? ' got' : '') }, h('b', {}, (b[2]() ? '🏅 ' : '🔒 ') + b[0]), h('p', { class: 'muted' }, b[1])))), rb);
}
function lab(n) {
  const L = LABS[n - 1]; if (!L) return dash();
  return h('div', {}, h('a', { href: '#/dash' }, '← All labs'), h('p', { class: 'muted' }, `LAB 0${n}`), h('h1', {}, L.t), L.f(),
    h('p', {}, n > 1 && h('a', { class: 'btn ghost', href: `#/lab/${n - 1}` }, '← Previous'), n < 7 && h('a', { class: 'btn ghost', href: `#/lab/${n + 1}` }, 'Next lab →')));
}
function about() {
  return h('div', {}, h('h1', {}, 'About AI LAB'),
    h('div', { class: 'panel' }, h('p', {}, 'AI LAB is a free, hands-on explorable for students aged 13–18. Each lab teaches one idea by letting you change something and see the result.'), h('p', {}, 'Built with plain HTML, CSS, JavaScript, SVG and Canvas. No frameworks, no external APIs, no tracking. Your progress is stored only in your browser\'s localStorage. All graphics are made with code.'),
      h('p', { class: 'muted' }, 'Simplifications: the Lab 3 weights are hand-set, and the Lab 4 text model is a toy bigram model. Real systems are far larger. This project is independent and is not endorsed by or affiliated with OpenAI, Hack Club or Hour of AI.')),
    h('h2', {}, 'Keep learning'), h('div', { class: 'panel' }, h('ul', {}, h('li', {}, 'Search for "3Blue1Brown neural networks" for a visual video series.'), h('li', {}, 'Try Google\'s "Teachable Machine" to train a model with your webcam.'), h('li', {}, 'Search "TensorFlow Playground" for another neural network sandbox.'))));
}
function cert() {
  if (![1, 2, 3, 4, 5, 6, 7].every(done)) return dash();
  const nm = h('input', { type: 'text', id: 'nm', maxlength: 40, value: S.name, placeholder: 'Your name (stays on your device)', 'aria-label': 'Name for certificate' }), who = h('h2', {}, S.name || 'AI Explorer');
  nm.addEventListener('input', () => { S.name = nm.value; who.textContent = nm.value || 'AI Explorer'; save(); });
  return h('div', {}, h('div', { class: 'noprint' }, nm), h('div', { class: 'panel cert' }, h('p', { class: 'muted' }, 'AI LAB'), h('h1', {}, 'Certificate of Completion'), h('p', {}, 'awarded to'), who, h('p', {}, `for completing all 7 labs with ${xp()} XP (level ${Math.floor(xp() / 150) + 1})`), h('p', { class: 'muted' }, new Date().toLocaleDateString()), h('p', {}, 'AI Researcher · Certified AI Explorer')), h('button', { class: 'btn', onclick: () => window.print() }, 'Print / save as PDF'), h('a', { class: 'btn ghost', href: '#/dash' }, 'Back'));
}

// ---------- router ----------
function route() {
  off(); off = () => {}; const p = location.hash.replace(/^#\/?/, '').split('/'), m = $('#main'); m.replaceChildren();
  try { m.append(p[0] === 'dash' ? dash() : p[0] === 'lab' ? lab(+p[1]) : p[0] === 'about' ? about() : p[0] === 'cert' ? cert() : home()); }
  catch (e) { console.error(e); m.append(h('p', {}, 'Something went wrong. Please go back to the dashboard.')); }
  window.scrollTo(0, 0);
}
addEventListener('hashchange', route);
$('#snd').addEventListener('click', e => { sound = !sound; e.target.textContent = 'Sound: ' + (sound ? 'on' : 'off'); e.target.setAttribute('aria-pressed', sound); beep(); });
route();

// ---------- subtle background particles (disabled for reduced motion) ----------
(function () {
  const cv = $('#bg'), c = cv.getContext('2d'); if (!c || matchMedia('(prefers-reduced-motion:reduce)').matches) return;
  let W, H; const P = Array.from({ length: 40 }, (_, i) => { const q = rng(i + 1); return { x: q(), y: q(), s: .00004 + q() * .00008 }; });
  const size = () => { W = cv.width = innerWidth; H = cv.height = innerHeight; }; size(); addEventListener('resize', size);
  (function f() { c.clearRect(0, 0, W, H); c.fillStyle = 'rgba(49,208,255,.35)'; for (const p of P) { p.y = (p.y - p.s * 16 + 1) % 1; c.fillRect(p.x * W, p.y * H, 2, 2); } requestAnimationFrame(f); })();
})();
