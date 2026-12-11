'use strict';
/* fx.js — visual effects on top of app.js. It only watches #main, so app.js never needs to know about it. */
(function () {
  const calm = matchMedia('(prefers-reduced-motion:reduce)').matches;
  const main = document.getElementById('main');
  if (!main) return;

  // Landing hero: nodes drift around, and small "signals" travel along nearby links like a network thinking.
  function mesh(hero) {
    const cv = document.createElement('canvas');
    cv.className = 'mesh'; cv.setAttribute('aria-hidden', 'true'); hero.prepend(cv);
    const c = cv.getContext('2d'); if (!c) return;
    const N = 26, signals = [];
    const pts = Array.from({ length: N }, () => ({ x: Math.random(), y: Math.random(), vx: (Math.random() - .5) * .0004, vy: (Math.random() - .5) * .0004 }));
    let W, H;
    const fit = () => { W = cv.width = hero.clientWidth; H = cv.height = hero.clientHeight; };
    fit(); addEventListener('resize', fit);

    (function frame() {
      if (!cv.isConnected) return;               // stop when we leave the landing page
      c.clearRect(0, 0, W, H);
      for (const p of pts) {                     // drift, bouncing off the edges
        p.x += p.vx; p.y += p.vy;
        if (p.x < 0 || p.x > 1) p.vx *= -1;
        if (p.y < 0 || p.y > 1) p.vy *= -1;
      }
      for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) {
        const a = pts[i], b = pts[j], d = Math.hypot((a.x - b.x) * W, (a.y - b.y) * H);
        if (d > 170) continue;                   // only link close neighbours; fainter when far
        c.strokeStyle = `rgba(255,255,255,${.4 * (1 - d / 170)})`;
        c.beginPath(); c.moveTo(a.x * W, a.y * H); c.lineTo(b.x * W, b.y * H); c.stroke();
        if (Math.random() < .0008 && signals.length < 14) signals.push({ a: i, b: j, t: 0 });
      }
      for (let k = signals.length - 1; k >= 0; k--) {
        const s = signals[k]; s.t += .02;
        if (s.t >= 1) { signals.splice(k, 1); continue; }
        const a = pts[s.a], b = pts[s.b];
        c.fillStyle = '#ffe14d'; c.beginPath();
        c.arc((a.x + (b.x - a.x) * s.t) * W, (a.y + (b.y - a.y) * s.t) * H, 3, 0, 7); c.fill();
      }
      requestAnimationFrame(frame);
    })();
  }

  // Runs after every page render: add the hero mesh, and number grid items so cards fade in one after another.
  new MutationObserver(() => {
    const hero = main.querySelector('.hero');
    if (hero && !hero.querySelector('.mesh') && !calm) mesh(hero);
    main.querySelectorAll('.grid').forEach(g => [...g.children].forEach((el, i) => el.style.setProperty('--i', i)));
  }).observe(main, { childList: true, subtree: true });

  // Game feel: a robot mascot on the landing page, confetti on right answers.
  const BOT = '<svg class="bot" viewBox="0 0 120 130" aria-hidden="true"><line x1="60" y1="8" x2="60" y2="24" stroke="#fff" stroke-width="4"/><circle cx="60" cy="8" r="7" fill="#ff4fd8"/><rect x="20" y="24" width="80" height="62" rx="20" fill="#00e5ff"/><circle cx="42" cy="52" r="10" fill="#fff"/><circle cx="78" cy="52" r="10" fill="#fff"/><circle class="pupil" cx="42" cy="52" r="5" fill="#2b1a6b"/><circle class="pupil" cx="78" cy="52" r="5" fill="#2b1a6b"/><path d="M44 70 Q60 82 76 70" stroke="#2b1a6b" stroke-width="4" fill="none" stroke-linecap="round"/><rect x="34" y="92" width="52" height="30" rx="12" fill="#ffd23f"/></svg>';
  const COLORS = ['#ffd23f', '#00e5ff', '#ff4fd8', '#2ee66b', '#ffffff'];
  function confetti(x, y) {
    for (let i = 0; i < 24; i++) {
      const e = document.createElement('i'), a = Math.random() * Math.PI * 2, d = 60 + Math.random() * 90;
      e.className = 'confetti';
      e.style.cssText = `left:${x}px;top:${y}px;background:${COLORS[i % 5]};--dx:${Math.cos(a) * d}px;--dy:${Math.sin(a) * d - 40}px;--r:${Math.random() * 720 - 360}deg`;
      document.body.append(e); setTimeout(() => e.remove(), 900);
    }
  }
  // A right answer turns green (class "ok"). If no wrong answer ("bad") is in the same group, the player got it right.
  new MutationObserver(ms => {
    for (const m of ms) {
      const el = m.target;
      if (!el.classList.contains('opt') || !el.classList.contains('ok') || el.dataset.fx) continue;
      el.dataset.fx = 1;
      if (calm || el.parentElement.querySelector('.bad')) continue;
      const r = el.getBoundingClientRect(); confetti(r.left + r.width / 2, r.top + r.height / 2);
    }
  }).observe(main, { attributes: true, attributeFilter: ['class'], subtree: true });
  new MutationObserver(() => { const hero = main.querySelector('.hero'); if (hero && !hero.querySelector('.bot')) hero.insertAdjacentHTML('beforeend', BOT); }).observe(main, { childList: true, subtree: true });
})();
