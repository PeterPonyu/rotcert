/* Drawings of the RotCert pages. Boxes are [centre x, centre y, width, height, angle in radians].
   Overlap: exact, by clipping one box with the other. GWD: the Gaussian Wasserstein distance of the package (rotcert/gwd.py). */
(() => {
  const D = Math.PI / 180, $ = (id) => document.getElementById(id), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const el = (n, a, t = '') => `<${n} ${Object.entries(a).map(([k, v]) => `${k}="${typeof v === 'number' ? +v.toFixed(2) : v}"`).join(' ')}>${t}</${n}>`;
  const path = (p) => 'M' + p.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join('L');

  const corners = ([cx, cy, w, h, t]) => { const c = Math.cos(t), s = Math.sin(t); return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => [cx + a * w / 2 * c - b * h / 2 * s, cy + a * w / 2 * s + b * h / 2 * c]); };
  const area = (p) => Math.abs(p.reduce((s, [x, y], i) => { const [u, v] = p[(i + 1) % p.length]; return s + x * v - u * y; }, 0)) / 2;
  const clip = (subject, window) => window.reduce((inp, A, i) => {
    const B = window[(i + 1) % window.length], side = (p) => (B[0] - A[0]) * (p[1] - A[1]) - (B[1] - A[1]) * (p[0] - A[0]), out = [];
    inp.forEach((P, j) => { const Q = inp[(j + 1) % inp.length], a = side(P), b = side(Q); if (a >= 0) out.push(P); if ((a >= 0) !== (b >= 0)) { const u = a / (a - b); out.push([P[0] + u * (Q[0] - P[0]), P[1] + u * (Q[1] - P[1])]); } });
    return out;
  }, subject);
  const iou = (a, b) => { const i = clip(corners(a), corners(b)), s = i.length ? area(i) : 0; return s / (a[2] * a[3] + b[2] * b[3] - s); };
  const cov = ([, , w, h, t]) => { const a = w * w / 4, b = h * h / 4, c = Math.cos(t), s = Math.sin(t); return [a * c * c + b * s * s, (a - b) * s * c, a * s * s + b * c * c]; };
  const gwd = (p, q) => { const [a, b, c] = cov(p), [d, e, f] = cov(q), tr = a * d + 2 * b * e + c * f, det = Math.max(0, (a * c - b * b) * (d * f - e * e));
    return Math.sqrt(Math.max(0, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + a + c + d + f - 2 * Math.sqrt(Math.max(0, tr + 2 * Math.sqrt(det))))); };
  window.rotcert = { iou, gwd, corners };

  /* ---- pieces shared by the plates; --l and --k are the line and its casing, on water and on land ---- */
  const two = (n, a, wd) => el(n, { ...a, stroke: 'var(--k)', 'stroke-opacity': .4, 'stroke-width': wd + 3, 'stroke-dasharray': 'none' }) + el(n, { ...a, stroke: 'var(--l)', 'stroke-width': wd });
  const polar = (X, Y, r, d) => [X + r * Math.cos(d * D), Y + r * Math.sin(d * D)];
  const ring = (X, Y, R, t) => { let k = ''; for (let d = 0; d < 360; d += 10) k += path([polar(X, Y, R, d + t), polar(X, Y, R + (d % 30 ? 7 : 13), d + t)]); return two('circle', { cx: X, cy: Y, r: R, fill: 'none' }, 1.6) + two('path', { d: k, fill: 'none' }, 1.6); };
  const scaleBar = (W, H, s, steps) => { const m = steps.filter((v) => v * s < 170).pop(), w = m * s; return `<g transform="translate(${W - w - 22} ${H - 24})">${two('path', { d: `M0 -8V0H${w}V-8`, fill: 'none' }, 2.5)}${el('text', { x: w / 2, y: -10, 'text-anchor': 'middle' }, `${m} m`)}</g>`; };
  const deg1 = (v) => `${v.toFixed(0).replace('-', '−')}°`, metres = (v) => `${v < 9.95 ? v.toFixed(1) : v.toFixed(0)} m`;
  const radios = (name, act) => document.querySelectorAll(`input[name=${name}]`).forEach((i) => i.addEventListener('change', () => act(i.value)));
  const drag = (svg, act) => svg.addEventListener('pointerdown', (e) => {
    if (!e.target.closest('.grab')) return; e.preventDefault();
    const at = (ev) => { const r = svg.getBoundingClientRect(); act(ev.clientX - r.left - r.width / 2, ev.clientY - r.top - r.height / 2); };
    const end = () => { removeEventListener('pointermove', at); removeEventListener('pointerup', end); removeEventListener('pointercancel', end); };
    addEventListener('pointermove', at); addEventListener('pointerup', end); addEventListener('pointercancel', end);
  });

  /* ---- front page: turn the predicted box over the harbour ---- */
  const world = $('world'); if (world) (() => {
    const over = $('over'), chart = $('curve'), slider = $('angle');
    // places in the drawing, in metres; m = half the object's length as a share of the ring
    const O = { ship: { name: 'ship', cx: 0, cy: 0, w: 300, h: 43, t: -24, m: .84 }, tug: { name: 'tug', cx: 192, cy: -60, w: 30, h: 11.5, t: 10, m: .66 }, tank: { name: 'tank', cx: -297.8, cy: -153.9, w: 52, h: 52, t: -24, m: .47, land: 1 } };
    for (const o of Object.values(O)) {
      o.f = (d) => iou([0, 0, o.w, o.h, 0], [0, 0, o.w, o.h, d * D]);
      o.curve = Array.from({ length: 181 }, (_, i) => o.f(i / 2)); o.low = Math.min(...o.curve);
      let a = 0, b = 90; if (o.low < .5) { for (let i = 0; i < 40; i++) { const c = (a + b) / 2; if (o.f(c) >= .5) a = c; else b = c; } o.half = a; } else o.half = 90;
    }
    let cur = 'ship', deg = 12, view = null, raf = 0;
    const size = () => { const r = world.getBoundingClientRect(), R = Math.min(r.width * .5 - 34, r.height * .5 - 36, 252); return { W: r.width, H: r.height, R }; };
    const target = (k) => { const { R } = size(), o = O[k]; return { x: o.cx, y: o.cy, s: R * o.m / (o.w / 2) }; };
    const paint = () => { const { W, H } = size(); world.setAttribute('viewBox', `${view.x - W / 2 / view.s} ${view.y - H / 2 / view.s} ${W / view.s} ${H / view.s}`); };
    const fly = (k) => {
      const a = view, b = target(k), t0 = performance.now(), T = calm ? 0 : 850; cancelAnimationFrame(raf); over.style.opacity = 0;
      const step = (now) => { const u = T ? Math.min(1, Math.max(0, (now - t0) / T)) : 1, e = u < .5 ? 2 * u * u : 1 - 2 * (1 - u) ** 2, s = Math.exp(Math.log(a.s) + (Math.log(b.s) - Math.log(a.s)) * e), g = Math.abs(b.s - a.s) < 1e-6 ? e : (1 / s - 1 / a.s) / (1 / b.s - 1 / a.s);
        view = { x: a.x + (b.x - a.x) * g, y: a.y + (b.y - a.y) * g, s }; paint(); if (u < 1) raf = requestAnimationFrame(step); else { over.style.opacity = 1; draw(); } };
      raf = requestAnimationFrame(step);
    };
    const num = (v) => (Math.round(v * 2) / 2).toString().replace('-', '−');

    function draw() {
      const { W, H, R } = size(), o = O[cur], s = view.s, X = W / 2, Y = H / 2, dir = (d, r) => { const t = (o.t + d) * D; return [X + r * Math.cos(t), Y + r * Math.sin(t)]; };
      over.parentNode.classList.toggle('ashore', !!o.land);
      const arc = (d0, d1) => `M${X} ${Y}L${dir(d0, R).join(' ')}A${R} ${R} 0 ${d1 - d0 > 180 ? 1 : 0} 1 ${dir(d1, R).join(' ')}Z`;
      let g = o.half < 90 ? el('path', { d: arc(-o.half, o.half) + arc(180 - o.half, 180 + o.half), fill: 'var(--l)', 'fill-opacity': .26 }) : el('circle', { cx: X, cy: Y, r: R, fill: 'var(--l)', 'fill-opacity': .1 });
      g += ring(X, Y, R, o.t);
      for (const d of [-90, -60, -30, 0, 30, 60, 90]) { const [x, y] = dir(d, R + 27); if (x > 14 && x < W - 14 && y > 10 && y < H - 6) g += el('text', { x, y: y + 5, 'text-anchor': 'middle' }, deg1(d)); }
      const box = (d) => path(corners([X, Y, o.w * s, o.h * s, (o.t + d) * D])) + 'Z';
      g += two('path', { d: box(0), fill: 'none', 'stroke-dasharray': '9 7' }, 2.6);
      const [hx, hy] = dir(deg, R), [ex, ey] = dir(deg, o.w * s / 2);
      g += `<g class="grab">${el('path', { d: box(deg), fill: 'var(--sig)', 'fill-opacity': .16, stroke: '#3a1200', 'stroke-opacity': .45, 'stroke-width': 8, 'stroke-linejoin': 'round' })}${el('path', { d: box(deg), fill: 'none', stroke: 'var(--sig)', 'stroke-width': 4.5, 'stroke-linejoin': 'round' })}${el('path', { d: path([[ex, ey], [hx, hy]]), stroke: 'var(--sig)', 'stroke-width': 4.5 })}${el('circle', { cx: hx, cy: hy, r: 26, fill: 'transparent' })}${el('circle', { cx: hx, cy: hy, r: 15, fill: 'var(--sig)', stroke: '#fff', 'stroke-width': 4 })}</g>`;
      over.innerHTML = g + scaleBar(W, H, s, [5, 10, 20, 50, 100, 200]); read();
    }

    function read() {
      const o = O[cur], v = o.f(Math.abs(deg)), found = v >= .5;
      $('deg').textContent = `${num(deg)}°`; $('iou').textContent = v.toFixed(2);
      $('verdict').textContent = found ? 'At 0.5 or more, the box counts as found.' : 'Below 0.5, the object counts as missed.';
      slider.value = deg; slider.setAttribute('aria-valuetext', `${num(deg)} degrees, overlap ${v.toFixed(2)}`);
      const W = chart.clientWidth, H = chart.clientHeight, L = 34, B = 28, T = 10, Rr = 6, x = (d) => L + d / 90 * (W - L - Rr), y = (q) => T + (1 - q) * (H - T - B);
      let g = ''; for (const q of [0, .5, 1]) g += el('line', { x1: L, x2: W - Rr, y1: y(q), y2: y(q), stroke: q === .5 ? 'var(--ink)' : 'var(--line)', 'stroke-dasharray': q === .5 ? '5 5' : 'none' }) + el('text', { x: L - 8, y: y(q) + 5, 'text-anchor': 'end' }, q || '0');
      for (const d of [0, 30, 60, 90]) g += el('text', { x: x(d), y: H - 6, 'text-anchor': d === 90 ? 'end' : d ? 'middle' : 'start' }, `${d}°`);
      const at = { tank: [58, 'end', -9], tug: [62, 'start', -9], ship: [74, 'start', -9] };
      for (const [k, q] of Object.entries(O)) { const on = k === cur, [d, , dy] = at[k]; g += el('path', { d: path(q.curve.map((c, i) => [x(i / 2), y(c)])), fill: 'none', stroke: on ? 'var(--ink)' : 'var(--soft)', 'stroke-width': on ? 4 : 1.6 }) + el('text', { x: x(d), y: y(q.f(d)) + dy, 'font-weight': on ? 800 : 500, 'text-anchor': 'middle' }, q.name); }
      if (o.half < 90) g += el('line', { x1: x(o.half), x2: x(o.half), y1: y(.5), y2: y(0), stroke: 'var(--ink)', 'stroke-dasharray': '2 4' }) + el('text', { class: 'cased', x: x(o.half) + 5, y: y(0) - 6, 'font-weight': 600 }, `${o.half.toFixed(0)}°`);
      g += el('circle', { cx: x(Math.abs(deg)), cy: y(v), r: 8.5, fill: 'var(--sig)', stroke: 'var(--page)', 'stroke-width': 3 });
      chart.innerHTML = `<title id="curve-t">Overlap against angle error for the ship, the tug and the tank. The ${o.name} turned by ${num(deg)} degrees has an overlap of ${v.toFixed(2)}.</title>` + g;
    }

    const turn = (e) => { const r = over.getBoundingClientRect(), o = O[cur]; let d = Math.atan2(e.clientY - r.top - r.height / 2, e.clientX - r.left - r.width / 2) / D - o.t - grab; d = ((d + 90) % 180 + 180) % 180 - 90; deg = Math.round(d * 2) / 2; draw(); };
    let grab = 0;
    over.addEventListener('pointerdown', (e) => { if (!e.target.closest('.grab')) { const hit = document.elementsFromPoint(e.clientX, e.clientY).find((n) => n.closest?.('[data-go]')); if (hit) choose(hit.closest('[data-go]').dataset.go); return; }
      e.preventDefault(); const r = over.getBoundingClientRect(), a = Math.atan2(e.clientY - r.top - r.height / 2, e.clientX - r.left - r.width / 2) / D; grab = a - O[cur].t - deg;
      const end = () => { removeEventListener('pointermove', turn); removeEventListener('pointerup', end); removeEventListener('pointercancel', end); }; addEventListener('pointermove', turn); addEventListener('pointerup', end); addEventListener('pointercancel', end); });
    const choose = (k) => { if (k === cur) return; cur = k; document.querySelector(`input[name=object][value=${k}]`).checked = true; read(); fly(k); };
    document.querySelectorAll('input[name=object]').forEach((i) => i.addEventListener('change', () => choose(i.value)));
    slider.addEventListener('input', () => { deg = +slider.value; draw(); });
    new ResizeObserver(() => { cancelAnimationFrame(raf); over.style.opacity = 1; view = target(cur); paint(); draw(); }).observe(world);
    view = target(cur); paint(); draw();
  })();

  /* ---- geometry page: the heading is written between -90 and 90 degrees ---- */
  const seam = $('seam'); if (seam) (() => {
    const plot = $('seam-plot'), slider = $('seam-angle'), S = { tug: [30, 11.5], tank: [52, 52] }, truth = 80;
    let k = 'tug', p = 62;
    const G = (d) => gwd([0, 0, ...S[k], d * D], [0, 0, ...S[k], truth * D]);
    const draw = () => {
      const { width: W, height: H } = seam.getBoundingClientRect(), X = W / 2, Y = H / 2, R = Math.min(X - 50, Y - 44, 236), [w, h] = S[k], s = R * (k === 'tug' ? .72 : .6) / (w / 2), box = (d) => path(corners([X, Y, w * s, h * s, d * D])) + 'Z';
      seam.parentNode.classList.toggle('ashore', k === 'tank');
      let g = ring(X, Y, R, 0) + two('path', { d: path([polar(X, Y, R + 32, -90), polar(X, Y, R + 32, 90)]), fill: 'none', 'stroke-dasharray': '3 6' }, 1.6);
      for (const d of [-60, -30, 0, 30, 60]) { const [x, y] = polar(X, Y, R + 30, d); g += el('text', { x, y: y + 5, 'text-anchor': 'middle' }, deg1(d)); }
      g += el('text', { x: X + 9, y: Y - R - 20 }, '−90°') + el('text', { x: X + 9, y: Y + R + 31 }, '90°');
      g += `<g transform="translate(${X} ${Y}) scale(${s}) rotate(${k === 'tug' ? truth : 0})">${$(`${k}-drawing`).content.firstElementChild.innerHTML}</g>`;
      const [hx, hy] = polar(X, Y, R, p), v = G(p), diff = Math.abs(p - truth);
      g += two('path', { d: box(truth), fill: 'none', 'stroke-dasharray': '9 7' }, 2.6) + `<g class="grab">${el('path', { d: box(p), fill: 'var(--sig)', 'fill-opacity': .16, stroke: '#3a1200', 'stroke-opacity': .45, 'stroke-width': 8, 'stroke-linejoin': 'round' })}${el('path', { d: `${box(p)}M${polar(X, Y, w * s / 2, p).join(' ')}L${hx} ${hy}`, fill: 'none', stroke: 'var(--sig)', 'stroke-width': 4.5, 'stroke-linejoin': 'round' })}${el('circle', { cx: hx, cy: hy, r: 26, fill: 'transparent' })}${el('circle', { cx: hx, cy: hy, r: 15, fill: 'var(--sig)', stroke: '#fff', 'stroke-width': 4 })}</g>`;
      seam.innerHTML = g + scaleBar(W, H, s, [2, 5, 10, 20]);
      $('seam-p').textContent = deg1(p); $('seam-d').textContent = deg1(diff); $('seam-g').textContent = `${v.toFixed(1)} m`;
      slider.value = p; slider.setAttribute('aria-valuetext', `written heading ${p} degrees, difference of the numbers ${diff} degrees, Gaussian Wasserstein distance ${v.toFixed(1)} metres`);
      const w2 = plot.clientWidth, h2 = plot.clientHeight, L = 46, Rr = 46, T = 28, B = 28, x = (d) => L + (d + 90) / 180 * (w2 - L - Rr), y1 = (q) => h2 - B - q / 180 * (h2 - T - B), y2 = (q) => y1(q * 12), all = Array.from({ length: 181 }, (_, i) => i - 90);
      let q = ''; for (const d of [0, 60, 120, 180]) q += el('line', { x1: L, x2: w2 - Rr, y1: y1(d), y2: y1(d), stroke: 'var(--line)' }) + el('text', { x: L - 8, y: y1(d) + 5, 'text-anchor': 'end' }, `${d}°`) + el('text', { x: w2 - Rr + 8, y: y1(d) + 5, fill: 'var(--sigt)' }, `${d / 12} m`);
      for (const d of [-90, -45, 0, 45, 90]) q += el('text', { x: x(d), y: h2 - 5, 'text-anchor': 'middle' }, deg1(d));
      q += el('path', { d: path(all.map((d) => [x(d), y1(Math.abs(d - truth))])), fill: 'none', stroke: 'var(--ink)', 'stroke-width': 2.5 }) + el('path', { d: path(all.map((d) => [x(d), y2(G(d))])), fill: 'none', stroke: 'var(--sig)', 'stroke-width': 4 });
      q += el('text', { x: L, y: 14, 'font-weight': 600 }, 'Difference of the two numbers') + el('text', { x: w2 - Rr, y: 14, 'text-anchor': 'end', 'font-weight': 600, fill: 'var(--sigt)' }, 'GWD');
      q += el('circle', { cx: x(p), cy: y1(diff), r: 7.5, fill: 'var(--ink)', stroke: 'var(--page)', 'stroke-width': 3 }) + el('circle', { cx: x(p), cy: y2(v), r: 8.5, fill: 'var(--sig)', stroke: 'var(--page)', 'stroke-width': 3 });
      plot.innerHTML = plot.querySelector('title').outerHTML + q;
    };
    drag(seam, (x, y) => { p = Math.round(((Math.atan2(y, x) / D + 90) % 180 + 180) % 180 - 90); draw(); });
    slider.addEventListener('input', () => { p = +slider.value; draw(); });
    radios('shape', (v) => { k = v; draw(); }); new ResizeObserver(draw).observe(seam); draw();
  })();

  /* ---- location page: boxes at a distance q from the predicted one ---- */
  const cloud = $('cloud'); if (cloud) (() => {
    const slider = $('radius'), S = { ship: [300, 43], tug: [30, 11.5], tank: [52, 52] }; let k = 'ship', u = 30, seed;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    // half the range of headings within the distance q (rotcert/geometry.py); every heading from (w - h) / (2 sqrt 2) on
    const heading = (w, h, q) => { if (q >= (w - h) / (2 * Math.SQRT2)) return 90; const a = w * w / 4, b = h * h / 4; return .5 * Math.acos(Math.min(1, Math.sqrt(Math.max(0, ((a + b) / 2 - q * q) ** 2 - a * b)) / ((a - b) / 2))) / D; };
    /* A part of q goes into the shift of the centre, the rest e into the shape: draw a heading from the range that e allows, start from the
       shape that comes closest with this heading (the largest eigenvector of a 2 x 2 matrix) and change its size until the distance is e. */
    const boxes = (w, h, q, n) => {
      seed = 7; const a = w * w / 4, b = h * h / 4, g = Math.sqrt(a * b), out = [];
      while (out.length < n) {
        const share = rnd(), way = rnd() * 2 * Math.PI, c = q * Math.sqrt(1 - share), e = q * Math.sqrt(share), r = (2 * rnd() - 1) * heading(w, h, e) * D, C = Math.cos(r) ** 2;
        const P = a * C + b * (1 - C), L = (a + b + Math.hypot(2 * P - a - b, 2 * g)) / 2, z = Math.sqrt(L) / Math.hypot(g, L - P), psi = rnd() * 2 * Math.PI;
        const at = (m) => [2 * (z * g + m * Math.cos(psi)), 2 * (z * (L - P) + m * Math.sin(psi)), r], d = (m) => gwd([0, 0, ...at(m)], [0, 0, w, h, 0]);
        let lo = 0, hi = e / 8; while (d(hi) < e) hi *= 1.5; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (d(m) < e) lo = m; else hi = m; }
        const v = at(hi); if (v[0] > 0 && v[1] > 0) out.push([c * Math.cos(way), c * Math.sin(way), ...v]);
      }
      return out;
    };
    Object.assign(window.rotcert, { heading, boxes });
    const draw = () => {
      const [w, h] = S[k], q = u / 100 * w * .3, { width: W, height: H } = cloud.getBoundingClientRect(), X = W / 2, Y = H / 2, R = Math.min(X - 24, Y - 24, 268), s = R * (k === 'tank' ? .5 : .7) / (w / 2), t = -24, half = heading(w, h, q), ct = Math.cos(t * D), st = Math.sin(t * D);
      cloud.parentNode.classList.toggle('ashore', k === 'tank');
      const sector = half < 90 ? [0, 180].map((o) => `M${X} ${Y}L${polar(X, Y, R, t + o - half).join(' ')}A${R} ${R} 0 0 1 ${polar(X, Y, R, t + o + half).join(' ')}Z`).join('') : `M${X - R} ${Y}a${R} ${R} 0 1 1 ${2 * R} 0a${R} ${R} 0 1 1 ${-2 * R} 0Z`;
      let g = el('path', { d: sector, fill: 'var(--l)', 'fill-opacity': k === 'tank' ? .08 : .2 }) + ring(X, Y, R, t);
      g += el('path', { d: boxes(w, h, q, 70).map(([x, y, a, b, r]) => path(corners([X + s * (x * ct - y * st), Y + s * (x * st + y * ct), a * s, b * s, r + t * D])) + 'Z').join(''), fill: 'none', stroke: 'var(--l)', 'stroke-opacity': .5, 'stroke-width': 1.1 });
      const box = path(corners([X, Y, w * s, h * s, t * D])) + 'Z';
      g += el('path', { d: box, fill: 'none', stroke: '#3a1200', 'stroke-opacity': .5, 'stroke-width': 8 }) + el('path', { d: box, fill: 'none', stroke: 'var(--sig)', 'stroke-width': 4.5 });
      g += el('circle', { cx: X, cy: Y, r: Math.max(2, q * s), fill: 'var(--sig)', 'fill-opacity': .3, stroke: 'var(--sig)', 'stroke-width': 2.5 }) + el('circle', { cx: X, cy: Y, r: 3, fill: 'var(--l)' });
      cloud.innerHTML = `<title>The predicted box of a ${k} and 70 boxes at a distance of ${metres(q)} from it.</title>${g}${scaleBar(W, H, s, [2, 5, 10, 20, 50, 100])}`;
      $('rq').textContent = $('rc').textContent = metres(q); $('rh').textContent = half < 90 ? `± ${half.toFixed(half < 9.95 ? 1 : 0)}°` : 'any';
      slider.setAttribute('aria-valuetext', `radius ${metres(q)}, heading ${half < 90 ? `within ${half.toFixed(1)} degrees` : 'free'}`);
    };
    slider.addEventListener('input', () => { u = +slider.value; draw(); });
    radios('object', (v) => { k = v; draw(); }); new ResizeObserver(draw).observe(cloud); draw();
  })();

  /* ---- location page: the radius is one of the sorted distances; the distances are made up ---- */
  const rank = $('rank'); if (rank) (() => {
    const slider = $('rank-n'), alpha = .1; let seed = 5;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }, raw = Array.from({ length: 60 }, () => -Math.log(rnd() * rnd() * rnd())), all = raw.map((v) => v / Math.max(...raw) * 8.8);
    const draw = () => {
      const n = +slider.value, d = all.slice(0, n).sort((a, b) => a - b), r = n + 1 - Math.floor((n + 1) * alpha + 1e-9), ok = r <= n, W = rank.clientWidth, H = rank.clientHeight, L = 40, T = 26, B = 28;
      const step = Math.min(46, (W - L - 4) / Math.max(n, r)), y = (v) => H - B - v / 9 * (H - T - B), bar = (i, v, a) => el('rect', { x: L + i * step + step * .13, width: step * .74, y: y(v), height: y(0) - y(v), ...a });
      let g = ''; for (const v of [0, 3, 6, 9]) g += el('line', { x1: L, x2: W, y1: y(v), y2: y(v), stroke: 'var(--line)' }) + el('text', { x: L - 8, y: y(v) + 5, 'text-anchor': 'end' }, v === 9 ? '9 m' : v);
      d.forEach((v, i) => { g += bar(i, v, i === r - 1 ? { fill: 'var(--sig)' } : i < r ? { fill: 'var(--data)' } : { fill: 'none', stroke: 'var(--soft)', 'stroke-dasharray': '3 3' }); });
      const mid = L + (r - .5) * step, side = mid > W * .6 ? 'end' : 'middle';
      if (ok) g += el('line', { x1: L, x2: W, y1: y(d[r - 1]), y2: y(d[r - 1]), stroke: 'var(--sig)', 'stroke-width': 3 }) + el('text', { class: 'cased', x: L + 8, y: y(d[r - 1]) - 9, 'font-weight': 600 }, `radius ${metres(d[r - 1])}`);
      else g += bar(r - 1, 9, { fill: 'none', stroke: 'var(--sig)', 'stroke-width': 2.5, 'stroke-dasharray': '5 5' });
      g += el('text', { x: Math.min(W - 2, mid + (side === 'end' ? step / 2 : 0)), y: H - 6, 'text-anchor': side, 'font-weight': 600 }, `number ${r}`) + (r > 6 ? el('text', { x: L + step / 2, y: H - 6, 'text-anchor': 'middle' }, '1') : '');
      rank.innerHTML = rank.querySelector('title').outerHTML + g; $('rank-out').textContent = n;
      $('rank-text').textContent = ok ? `${n} objects: the radius is distance number ${r} of ${n}, from short to long.` : `${n} objects: it would have to be distance number ${r}, and there are only ${n}. RotCert refuses.`;
      slider.setAttribute('aria-valuetext', `${n} objects, ${ok ? `radius is distance number ${r}` : 'refused'}`);
    };
    slider.addEventListener('input', draw); new ResizeObserver(draw).observe(rank); draw();
  })();

  /* ---- recall page: the stored counts at four values of beta ---- */
  const beta = document.querySelectorAll('input[name=beta]'); if (beta.length) { const show = () => { const b = [...beta].find((i) => i.checked).value; document.querySelectorAll('[data-at]').forEach((r) => { const v = +JSON.parse(r.dataset.at)[b], n = +r.dataset.n; r.querySelector('.count').textContent = `${v} of ${n}`; r.querySelectorAll('.tally path').forEach((p, i) => p.classList.toggle('yes', i < v)); r.querySelectorAll('.split').forEach((s) => { s.hidden = b !== '020'; }); }); document.querySelectorAll('.only020').forEach((e) => { e.style.visibility = b === '020' ? '' : 'hidden'; }); }; beta.forEach((i) => i.addEventListener('change', show)); }

  /* ---- results page: filter by data set, sort the class table ---- */
  document.querySelectorAll('input[name=set]').forEach((i) => i.addEventListener('change', () => document.querySelectorAll('[data-set]').forEach((r) => { r.classList.toggle('dim', i.value !== 'all' && r.dataset.set !== i.value); })));
  document.querySelectorAll('table.sort th button').forEach((b) => b.addEventListener('click', () => {
    const th = b.closest('th'), body = th.closest('table').tBodies[0], c = th.cellIndex, up = th.getAttribute('aria-sort') === 'descending', val = (r) => r.cells[c].dataset.v ?? r.cells[c].textContent;
    th.parentNode.querySelectorAll('th').forEach((o) => o.removeAttribute('aria-sort')); th.setAttribute('aria-sort', up ? 'ascending' : 'descending');
    [...body.rows].sort((p, q) => { const a = val(p), d = val(q), z = isNaN(a) || isNaN(d) ? String(a).localeCompare(d) : a - d; return up ? z : -z; }).forEach((r) => body.append(r)); }));
  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => { const s = $(b.dataset.copy); try { await navigator.clipboard.writeText(s.textContent.trim()); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren(s); b.textContent = 'Selected'; } setTimeout(() => { b.textContent = 'Copy'; }, 1600); }));
})();
