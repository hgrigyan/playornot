// Draws the cloud: 100 dots (versions of you), a blob squeezed around them, contour lines, and a heartbeat.

const STEP = 7;             // size of the squares in which the density of the dots is measured, in pixels
const EDGE = 20;            // squares measured beyond the picture, so that lines run off it instead of along its edge
const NEAR = 17, FAR = 44;  // how far a dot's influence reaches: for the blob, and for the contour lines
const FOLLOW = 0.7;         // how much the picture moves along with the cloud: enough to keep it whole, not enough to hide that it moves
const still = matchMedia("(prefers-reduced-motion: reduce)");

// How crowded each spot is: every dot adds a small hill.
function density(dots, cols, rows, reach) {
  const field = new Float32Array(cols * rows), span = Math.ceil((3 * reach) / STEP);
  for (const [x, y] of dots) {
    const cx = Math.round(x / STEP) + EDGE, cy = Math.round(y / STEP) + EDGE;
    for (let r = Math.max(1, cy - span); r <= Math.min(rows - 2, cy + span); r++) {
      for (let c = Math.max(1, cx - span); c <= Math.min(cols - 2, cx + span); c++) {
        const d = ((c - EDGE) * STEP - x) ** 2 + ((r - EDGE) * STEP - y) ** 2;
        field[r * cols + c] += Math.exp(-d / (2 * reach * reach));
      }
    }
  }
  return field;
}

// The line around everything more crowded than `level`, as closed smooth shapes (marching squares).
function outline(field, cols, rows, level) {
  const next = new Map(), point = new Map();
  const cut = (a, b) => (level - a) / (b - a);
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const i = r * cols + c, tl = field[i], tr = field[i + 1], br = field[i + cols + 1], bl = field[i + cols];
      const kind = (tl > level) * 8 + (tr > level) * 4 + (br > level) * 2 + (bl > level);
      if (kind === 0 || kind === 15) continue;
      const edge = {
        t: () => [`h${i}`, c + cut(tl, tr), r], b: () => [`h${i + cols}`, c + cut(bl, br), r + 1],
        l: () => [`v${i}`, c, r + cut(tl, bl)], r: () => [`v${i + 1}`, c + 1, r + cut(tr, br)],
      };
      const join = (from, to) => {
        const [a, ax, ay] = edge[from](), [b, bx, by] = edge[to]();
        point.set(a, [(ax - EDGE) * STEP, (ay - EDGE) * STEP]).set(b, [(bx - EDGE) * STEP, (by - EDGE) * STEP]);
        next.set(a, b);
      };
      // Always walk with the crowded side on the right, so that the pieces join up into loops.
      const walks = { 1: ["bl"], 2: ["rb"], 3: ["rl"], 4: ["tr"], 5: ["tl", "br"], 6: ["tb"], 7: ["tl"], 8: ["lt"], 9: ["bt"], 10: ["lb", "rt"], 11: ["rt"], 12: ["lr"], 13: ["br"], 14: ["lb"] }[kind];
      for (const [from, to] of walks) join(from, to);
    }
  }
  const path = new Path2D();
  while (next.size) {
    const loop = [];
    for (let at = next.keys().next().value; next.has(at); ) {
      loop.push(point.get(at));
      const to = next.get(at);
      next.delete(at);
      at = to;
    }
    if (loop.length < 3) continue;
    const half = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    path.moveTo(...half(loop.at(-1), loop[0]));
    loop.forEach((p, i) => path.quadraticCurveTo(...p, ...half(p, loop[(i + 1) % loop.length])));
    path.closePath();
  }
  return path;
}

// lub-dub: two bumps at the start of every beat
const beat = (t) => Math.exp(-(((t - 0.08) / 0.045) ** 2)) + 0.6 * Math.exp(-(((t - 0.25) / 0.05) ** 2));

export class CloudView {
  // home: the middle of an unknown player's cloud
  constructor(canvas, crowd, home) {
    Object.assign(this, { canvas, crowd, home, centre: home, from: [], to: [], started: 0, phase: 0, last: 0, beats: 110 });
    const css = getComputedStyle(document.documentElement);
    this.colour = Object.fromEntries(["cloud", "dot", "line", "ink"].map((n) => [n, css.getPropertyValue(`--${n}`).trim()]));
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    requestAnimationFrame((t) => this.frame(t));
  }

  resize() {
    const { width, height } = this.canvas.getBoundingClientRect(), dense = Math.min(devicePixelRatio || 1, 2);
    if (!width) return;
    Object.assign(this, { width, height, dense, unit: Math.min(width / 5.6, height / 5.7) });
    this.canvas.width = Math.round(width * dense);
    this.canvas.height = Math.round(height * dense);
    this.shapes = null;
  }

  // versions: the 100 spots. beats: heartbeats per minute.
  show(versions, beats) {
    this.from = this.from.length ? this.now() : versions.map(() => this.home);
    this.to = versions;
    this.started = performance.now();
    this.beats = beats;
  }

  now() {
    const t = still.matches ? 1 : Math.min(1, (performance.now() - this.started) / 1100), k = 1 - (1 - t) ** 3;
    return this.to.map(([x, y], i) => [this.from[i][0] + (x - this.from[i][0]) * k, this.from[i][1] + (y - this.from[i][1]) * k]);
  }

  pixel = ([x, y]) => [this.width / 2 + (x - this.centre[0]) * this.unit, this.height / 2 - (y - this.centre[1]) * this.unit];

  frame(time) {
    requestAnimationFrame((t) => this.frame(t));
    if (!this.width) return;
    const passed = Math.min(0.1, (time - this.last) / 1000);
    this.last = time;
    const moving = performance.now() - this.started < 1200;
    if (still.matches && !moving && this.shapes) return;
    if (moving || !this.shapes) this.measure();
    this.phase = (this.phase + (passed * this.beats) / 60) % 1;
    this.draw(still.matches ? 0 : beat(this.phase));
  }

  measure() {
    const cols = Math.ceil(this.width / STEP) + 2 * EDGE, rows = Math.ceil(this.height / STEP) + 2 * EDGE;
    const spots = this.now(), average = (axis) => spots.reduce((s, p) => s + p[axis], 0) / spots.length;
    this.centre = this.home.map((h, axis) => (spots.length ? h + FOLLOW * (average(axis) - h) : h));
    const dots = spots.map(this.pixel), zoom = Math.min(1, this.unit / 105);
    const near = density(dots, cols, rows, NEAR * zoom), far = density(dots, cols, rows, FAR * zoom);
    this.shapes = { dots, blob: outline(near, cols, rows, 0.42), rings: [1.1, 0.42, 0.12].map((l) => outline(far, cols, rows, l)) };
    const middle = dots.reduce((a, d) => [a[0] + d[0] / dots.length, a[1] + d[1] / dots.length], [0, 0]);
    this.middle = dots.length ? middle : [this.width / 2, this.height / 2];
  }

  draw(push) {
    const g = this.canvas.getContext("2d"), { dots, blob, rings } = this.shapes, [mx, my] = this.middle;
    const around = (size) => {
      g.setTransform(this.dense, 0, 0, this.dense, 0, 0);
      g.translate(mx, my);
      g.scale(size, size);
      g.translate(-mx, -my);
    };
    around(1);
    g.clearRect(0, 0, this.width, this.height);
    g.fillStyle = this.colour.ink;
    g.globalAlpha = 0.26;
    for (const p of this.crowd) {
      const [x, y] = this.pixel(p);
      g.fillRect(x - 1, y - 1, 2, 2);
    }
    g.globalAlpha = 1;
    g.strokeStyle = this.colour.line;
    g.lineWidth = 1.3;
    rings.forEach((ring, i) => (around(1 + push * (0.018 - i * 0.005)), g.stroke(ring)));   // the beat fades outwards
    around(1 + push * 0.038);
    g.fillStyle = this.colour.cloud;
    g.fill(blob);
    g.fillStyle = this.colour.dot;
    for (const [x, y] of dots) g.beginPath(), g.arc(x, y, 2.3, 0, 7), g.fill();
  }
}
