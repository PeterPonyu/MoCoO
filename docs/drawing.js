/* The drawing of MoCoO: a latent space of two dimensions that is trained while you look on. The cells are made up.
   Every cell is seen twice, as a dot and as a ring. The loss terms are those of the package, written for a plane:
   the count model holds each view near the place that its own noisy counts suggest; momentum contrast (InfoNCE) lets the
   two views of a cell agree and different cells differ; the neural ODE follows dz/dt = f(z) from the earliest cell and
   gives every cell a time on that path. The latent position is the mean of the encoder and the path. */
(() => {
  const box = document.getElementById('drawing'), canvas = box?.querySelector('canvas'), pen = canvas?.getContext('2d');
  if (!pen) return;
  const still = matchMedia('(prefers-reduced-motion: reduce)'), clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const on = { moco: true, ode: true }, show = { ode: 0 };            // show: 0 to 1, how much of the path is mixed in and drawn
  const phis = [], spot = {};                                         // weights of the knots at every step of the path; places of the two labels
  let W, H, A, N, K = 44, x, z, k, m, t, start, C, w, g1, g2, steps, path, frame, color;

  function random(a) { return () => { a = a + 0x6D2B79F5 | 0; let u = Math.imul(a ^ a >>> 15, 1 | a); u = u + Math.imul(u ^ u >>> 7, 61 | u) ^ u; return ((u ^ u >>> 14) >>> 0) / 4294967296; }; }

  // ---- made-up cells along a bend, each with two noisy copies
  function cells() {
    const r = random(20), normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.2832 * r()), wide = A > 1.5;
    N = wide ? 104 : 60;
    x = new Float64Array(4 * N); m = new Float64Array(2 * N); t = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const s = (i + r()) / N, turns = wide ? 2.15 : 1.55, cx = A * (.07 + .86 * s) + .03 * normal(), cy = .5 + .3 * Math.cos(Math.PI * (turns * s + .15)) + .05 * normal();
      for (let v = 0; v < 2; v++) { x[4 * i + 2 * v] = clamp(cx + .047 * normal(), .04 * A, .96 * A); x[4 * i + 2 * v + 1] = clamp(cy + .047 * normal(), .05, .95); }
    }
    z = Float64Array.from(x); k = Float64Array.from(x);
  }

  // ---- the direction field f(z): a smooth function with one adjustable direction at every knot of a grid
  function field() {
    const r = random(5), nx = Math.max(4, Math.round(A / .27)), ny = 4; C = []; w = [];
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) { C.push([A * (i + .5) / nx, (j + .5) / ny]); w.push(A * .62 + .3 * (r() - .5), .5 * (r() - .5)); }
    g1 = new Float64Array(w.length); g2 = new Float64Array(w.length); steps = 0; start = null; phis.length = 0;
    for (let i = 0; i < N; i++) t[i] = clamp(.5 + .55 * ((x[4 * i] + x[4 * i + 2]) / 2 / A - .5) + .06 * (r() - .5), .02, .98);
  }
  const S2 = 2 * .22 * .22;
  function f(px, py, phi) {
    let sum = 1e-9, u = 0, v = 0;
    for (let j = 0; j < C.length; j++) { const a = px - C[j][0], b = py - C[j][1]; sum += phi[j] = Math.exp(-(a * a + b * b) / S2); }
    for (let j = 0; j < C.length; j++) { phi[j] /= sum; u += phi[j] * w[2 * j]; v += phi[j] * w[2 * j + 1]; }
    return [u, v];
  }
  const at = (time) => { const a = clamp(time, 0, 1) * K, i = Math.min(K - 1, a | 0), q = a - i; return [path[2 * i] * (1 - q) + path[2 * i + 2] * q, path[2 * i + 1] * (1 - q) + path[2 * i + 3] * q, i, q]; };
  function follow(phis) {                                             // Euler steps from the earliest cell
    path = path || new Float64Array(2 * K + 2); let [a, b] = start;
    for (let i = 0; i <= K; i++) { path[2 * i] = a; path[2 * i + 1] = b; if (i < K) { const p = phis ? (phis[i] = phis[i] || new Float64Array(C.length)) : (follow.p = follow.p?.length === C.length ? follow.p : new Float64Array(C.length)), d = f(a, b, p); a += d[0] / K; b += d[1] / K; } }
  }

  // ---- one training step; its scale goes from 1 to 0 in the course of the training. It returns how far the cell went that moved most
  function step(scale) {
    let moved = 0; const pull = 9, rate = .06 * scale, T2 = 2 * .06 * .06;
    if (on.ode) {                                                     // the path: gradient through the Euler steps, then Adam
      let first = 0; for (let i = 1; i < N; i++) if (t[i] < t[first]) first = i;
      const e = [m[2 * first], m[2 * first + 1]]; start = start ? [start[0] + .04 * scale * (e[0] - start[0]), start[1] + .04 * scale * (e[1] - start[1])] : e;
      follow(phis); const G = new Float64Array(2 * K + 2), grad = new Float64Array(w.length), slope = [];
      for (let i = 0; i < K; i++) slope.push([(path[2 * i + 2] - path[2 * i]) * K, (path[2 * i + 3] - path[2 * i + 1]) * K]);
      for (let i = 0; i < N; i++) {
        const [px, py, a, q] = at(t[i]), ex = px - m[2 * i], ey = py - m[2 * i + 1], s = slope[a];
        G[2 * a] += (1 - q) * ex / N; G[2 * a + 1] += (1 - q) * ey / N; G[2 * a + 2] += q * ex / N; G[2 * a + 3] += q * ey / N;
        const d = scale * clamp(-.2 * (ex * s[0] + ey * s[1]) / (s[0] * s[0] + s[1] * s[1] + .05), -.03, .03); t[i] = clamp(t[i] + d, 0, 1); moved = Math.max(moved, Math.abs(d) * .3);
      }
      let lx = G[2 * K], ly = G[2 * K + 1];
      for (let i = K - 1; i >= 0; i--) {
        const p = phis[i], px = path[2 * i], py = path[2 * i + 1]; let mx = 0, my = 0, jx = 0, jy = 0;
        for (let j = 0; j < C.length; j++) { mx += p[j] * (px - C[j][0]); my += p[j] * (py - C[j][1]); }
        for (let j = 0; j < C.length; j++) { grad[2 * j] += p[j] * lx / K; grad[2 * j + 1] += p[j] * ly / K; const c = (w[2 * j] * lx + w[2 * j + 1] * ly) * p[j] * 2 / S2; jx += c * (mx - px + C[j][0]); jy += c * (my - py + C[j][1]); }
        lx += jx / K + G[2 * i]; ly += jy / K + G[2 * i + 1];
      }
      steps++; const lr = scale * .09 / (1 + steps / 260);
      for (let j = 0; j < w.length; j++) { const g = grad[j]; g1[j] = .9 * g1[j] + .1 * g; g2[j] = .985 * g2[j] + .015 * g * g; w[j] -= lr * (g1[j] / (1 - .9 ** steps)) / (Math.sqrt(g2[j] / (1 - .985 ** steps)) + 2e-4); }
    }
    for (let i = 0; i < N; i++) {
      const q = on.ode ? at(t[i]) : null;
      for (let v = 0; v < 2; v++) {
        const a = 4 * i + 2 * v, zx = z[a], zy = z[a + 1]; let gx = zx - x[a], gy = zy - x[a + 1];
        if (on.moco) {                                                // query: this view. keys: the slowly following copies of the other view, of this and of all other cells
          let sum = 0, rx = 0, ry = 0; for (let j = 0; j < N; j++) { const b = 4 * j + 2 - 2 * v, dx = zx - k[b], dy = zy - k[b + 1], p = Math.exp(-(dx * dx + dy * dy) / T2); sum += p; rx += p * dx; ry += p * dy; }
          const b = 4 * i + 2 - 2 * v; gx += pull * (zx - k[b] - rx / (sum + 1e-9)); gy += pull * (zy - k[b + 1] - ry / (sum + 1e-9));
        }
        if (q) { gx += .5 * (zx - q[0]); gy += .5 * (zy - q[1]); }
        const dx = clamp(rate * gx, -.03, .03), dy = clamp(rate * gy, -.03, .03);
        z[a] = clamp(zx - dx, 13 / H, A - 13 / H); z[a + 1] = clamp(zy - dy, .03, .97); moved = Math.max(moved, Math.abs(dx) + Math.abs(dy));
      }
    }
    for (let i = 0; i < 4 * N; i++) k[i] += .15 * (z[i] - k[i]);
    for (let i = 0; i < N; i++) { m[2 * i] = (z[4 * i] + z[4 * i + 2]) / 2; m[2 * i + 1] = (z[4 * i + 1] + z[4 * i + 3]) / 2; }
    return moved;
  }

  // ---- drawing
  const hex = (s) => { s = s.trim(); return [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)); }, mix = (a, b, q) => a.map((v, i) => v + (b[i] - v) * q), css = (c, a = 1) => `rgb(${c.map(Math.round).join(' ')} / ${a})`;
  function colors() { const s = getComputedStyle(box), v = (n) => hex(s.getPropertyValue(n)); color = { ink: v('--ink'), soft: v('--soft'), paper: v('--panel'), field: v('--sim'), ramp: [v('--sim'), v('--data'), v('--method')], font: s.fontFamily }; color.lift = color.paper[0] < 90 ? 1.45 : 1; }
  const ramp = (q) => q < .5 ? mix(color.ramp[0], color.ramp[1], q * 2) : mix(color.ramp[1], color.ramp[2], q * 2 - 1);
  function draw() {
    const d = Math.min(2.5, devicePixelRatio || 1); if (canvas.width !== Math.round(W * d) || canvas.height !== Math.round(H * d)) { canvas.width = Math.round(W * d); canvas.height = Math.round(H * d); }
    pen.setTransform(d, 0, 0, d, 0, 0); pen.clearRect(0, 0, W, H); pen.lineCap = 'round'; pen.lineJoin = 'round';
    const o = show.ode, half = .5 * o, big = W > 700 ? 1 : .86;
    if (o > .01 && path) {
      const gap = W > 700 ? 31 : 25, phi = new Float64Array(C.length);
      for (let gy = gap / 2; gy < H; gy += gap) for (let gx = gap / 2; gx < W; gx += gap) {
        const px = gx / H, py = gy / H; let near = 0; for (let i = 0; i < N; i++) { const a = px - m[2 * i], b = py - m[2 * i + 1]; near += Math.exp(-(a * a + b * b) / .022); }
        const alpha = o * clamp(near * .5, .1, .5), [u, v] = f(px, py, phi), s = Math.hypot(u, v) + 1e-6, l = (4 + 8 * clamp(s / A / 1.3, 0, 1)) * big, ux = u / s, uy = v / s;
        pen.fillStyle = css(color.field, alpha * color.lift); pen.beginPath(); pen.moveTo(gx - ux * l, gy - uy * l); pen.lineTo(gx + ux * l * .75 - uy * 2.1, gy + uy * l * .75 + ux * 2.1); pen.arc(gx + ux * l * .75, gy + uy * l * .75, 2.1, Math.atan2(ux, -uy), Math.atan2(-ux, uy), true); pen.closePath(); pen.fill();
      }
      pen.beginPath(); pen.moveTo(path[0] * H, path[1] * H); for (let i = 1; i < K; i++) pen.quadraticCurveTo(path[2 * i] * H, path[2 * i + 1] * H, (path[2 * i] + path[2 * i + 2]) / 2 * H, (path[2 * i + 1] + path[2 * i + 3]) / 2 * H); pen.lineTo(path[2 * K] * H, path[2 * K + 1] * H);
      pen.strokeStyle = css(color.paper, .9 * o); pen.lineWidth = 8; pen.stroke(); pen.strokeStyle = css(color.ink, o); pen.lineWidth = 3; pen.stroke();
    }
    for (let i = 0; i < N; i++) {
      const p = half && path ? at(t[i]) : [0, 0], c = o > .01 ? mix(color.soft, ramp(t[i]), o) : color.soft, P = [0, 2].map((v) => [(z[4 * i + v] * (1 - half) + p[0] * half) * H, (z[4 * i + v + 1] * (1 - half) + p[1] * half) * H]), [a, b] = P, R = 7.4 * big, D = Math.hypot(a[0] - b[0], a[1] - b[1]);
      pen.strokeStyle = css(c); pen.lineWidth = 1.9 * big;
      if (D > R) { pen.beginPath(); pen.moveTo(a[0], a[1]); pen.lineTo(b[0] + (a[0] - b[0]) * R / D, b[1] + (a[1] - b[1]) * R / D); pen.stroke(); }
      pen.beginPath(); pen.arc(b[0], b[1], R, 0, 7); pen.fillStyle = css(color.paper, .75); pen.fill(); pen.stroke();
      pen.beginPath(); pen.arc(a[0], a[1], 4.2 * big, 0, 7); pen.fillStyle = css(c); pen.fill();
    }
    if (o > .5 && path) {
      pen.font = `700 ${W > 700 ? 17 : 15}px ${color.font}`; pen.textBaseline = 'middle';
      for (const [i, s] of [[0, 'time 0'], [K, 'time 1']]) {
        const X = path[2 * i] * H, Y = path[2 * i + 1] * H, l = pen.measureText(s).width; let best, least = 1e9, n = 0;
        for (const [dx, dy] of [[0, 28], [0, -28], [0, 46], [0, -46], [l / 2 + 16, 0], [-l / 2 - 16, 0], [l / 2, 30], [-l / 2, 30], [l / 2, -30], [-l / 2, -30], [l / 2, 52], [-l / 2, 52], [l / 2, -52], [-l / 2, -52]]) {
          const tx = clamp(X + dx, l / 2 + 4, W - l / 2 - 4), ty = clamp(Y + dy, 14, H - 14), hit = (px, py, r) => Math.max(0, r + 3 - Math.hypot(Math.max(0, Math.abs(px - tx) - l / 2), Math.max(0, Math.abs(py - ty) - 9))); let c = .02 * Math.hypot(tx - X, ty - Y) + 3 * hit(X, Y, 6);
          for (let j = 0; j < N; j++) for (const v of [0, 2]) c += hit((z[4 * j + v] * (1 - half) + at(t[j])[0] * half) * H, (z[4 * j + v + 1] * (1 - half) + at(t[j])[1] * half) * H, 7);
          for (let j = 0; j <= K; j += 2) c += .4 * hit(path[2 * j] * H, path[2 * j + 1] * H, 3);
          if (n === spot[i]) c -= 14;                                 // a label stays where it is unless another place is clearly better
          if (c < least) { least = c; best = [tx - l / 2, ty, n]; } n++;
        }
        spot[i] = best.pop();
        pen.beginPath(); pen.arc(X, Y, 6, 0, 7); pen.fillStyle = css(color.ink, o); pen.fill();
        pen.strokeStyle = css(color.paper, o); pen.lineWidth = 6; pen.strokeText(s, ...best); pen.fillText(s, ...best);
      }
    }
  }

  // ---- the course of things: a training takes about five seconds. Its steps get smaller, so that the picture comes to rest; a switch starts it again
  const LAST = 5000, PACE = 4;                                        // milliseconds: of a training, of one step
  function run() {
    cancelAnimationFrame(frame); let before, spent = 0, quiet = 0;
    if (still.matches) { for (let i = 0; i < 400; i++) step(1 - i / 400); show.ode = +on.ode; draw(); return; }
    const tick = (now) => {
      const dt = Math.min(250, now - (before ?? now - 16)); before = now; spent += dt; let far = 0;      // a page in the background waits
      for (let i = Math.max(1, Math.round(dt / PACE)); i > 0; i--) far += step(Math.max(0, 1 - spent / LAST));
      show.ode = clamp(show.ode + (on.ode ? dt / 480 : -dt / 280), 0, 1); draw(); quiet = far * H < .1 ? quiet + 1 : 0;
      if (spent < LAST && (quiet < 20 || show.ode !== +on.ode)) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
  }
  const say = () => {
    for (const b of box.querySelectorAll('[role=switch]')) { const v = on[b.dataset.part]; b.setAttribute('aria-checked', v); document.getElementById(b.getAttribute('aria-describedby')).textContent = v ? b.dataset.on : b.dataset.off; }
    box.querySelector('[data-call]').textContent = `MoCoO(adata, use_moco=${on.moco ? 'True' : 'False'}, use_ode=${on.ode ? 'True' : 'False'})`;
    box.classList.toggle('no-ode', !on.ode);
  };
  box.addEventListener('click', (e) => { const b = e.target.closest('[role=switch]'); if (!b) return; const p = b.dataset.part; on[p] = !on[p]; if (p === 'ode' && on.ode) field(); say(); run(); });
  function size() {
    const r = canvas.getBoundingClientRect(); if (!r.width || (r.width === W && r.height === H)) return; const old = A; W = r.width; H = r.height; A = W / H;
    if (!old || Math.abs(old / A - 1) > .06) { cells(); for (let i = 0; i < N; i++) { m[2 * i] = (z[4 * i] + z[4 * i + 2]) / 2; m[2 * i + 1] = (z[4 * i + 1] + z[4 * i + 3]) / 2; } field(); run(); } else draw();
  }
  colors(); say(); size(); new ResizeObserver(size).observe(canvas);
  const again = () => { colors(); draw(); }; addEventListener('zf-theme', () => setTimeout(again)); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', again); document.fonts?.ready.then(() => { if (path) draw(); });
})();
