// brainviz.js — draws the champion's neural network with live activations.
// Node fill: blue = positive activation, red = negative (diverging encoding),
// brightness scales with magnitude. Edges show the strongest weights only.

const POS = '#3987e5';
const NEG = '#e66767';

const INPUT_LABELS = [
  'spine', 'hipL', 'hipR', 'kneeL', 'kneeR', 'ankL', 'ankR',
  'shoL', 'shoR', 'elbL', 'elbR',
  'up.x', 'up.y', 'up.z', 'height', 'vel.x', 'vel.y',
  'footL', 'footR', 'clk sin', 'clk cos', 'ray lo', 'ray mid', 'ray hi',
];

export class BrainViz {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
    this.ctx.scale(dpr, dpr);
    this.w = canvas.clientWidth;
    this.h = canvas.clientHeight;
    this.brain = null;
    this.layout = null;
    this.edges = null;
  }

  setBrain(brain) {
    this.brain = brain;
    if (!this.layout || this.layoutSizes !== brain.sizes.join()) {
      this.computeLayout(brain.sizes);
    }
    this.pickEdges(brain);
  }

  computeLayout(sizes) {
    this.layoutSizes = sizes.join();
    const cols = sizes.length;
    this.layout = sizes.map((n, l) => {
      const x = 30 + (l / (cols - 1)) * (this.w - 78);
      const pts = [];
      for (let i = 0; i < n; i++) {
        const y = 14 + ((i + 0.5) / n) * (this.h - 28);
        pts.push([x, y]);
      }
      return pts;
    });
  }

  // keep only the strongest weights so the picture stays readable
  pickEdges(brain) {
    const edges = [];
    let k = 0;
    for (let l = 1; l < brain.sizes.length; l++) {
      const prev = brain.sizes[l - 1];
      for (let j = 0; j < brain.sizes[l]; j++) {
        k++; // skip bias
        for (let i = 0; i < prev; i++) {
          const w = brain.g[k++];
          if (Math.abs(w) > 0.001) edges.push([l - 1, i, l, j, w]);
        }
      }
    }
    edges.sort((a, b) => Math.abs(b[4]) - Math.abs(a[4]));
    this.edges = edges.slice(0, 130);
  }

  draw() {
    const { ctx, w, h } = this;
    ctx.clearRect(0, 0, w, h);
    if (!this.brain || !this.layout) return;
    const acts = this.brain.acts;

    // edges first (under nodes), signal strength = |source activation * weight|
    for (const [la, ia, lb, ib, wt] of this.edges) {
      const [x1, y1] = this.layout[la][ia];
      const [x2, y2] = this.layout[lb][ib];
      const signal = (acts[la][ia] || 0) * wt;
      const mag = Math.min(1, Math.abs(signal));
      ctx.strokeStyle = signal >= 0 ? POS : NEG;
      ctx.globalAlpha = 0.06 + mag * 0.55;
      ctx.lineWidth = 0.5 + Math.min(1.6, Math.abs(wt) * 0.6);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // nodes
    for (let l = 0; l < this.layout.length; l++) {
      for (let i = 0; i < this.layout[l].length; i++) {
        const [x, y] = this.layout[l][i];
        const a = acts[l][i] || 0;
        const mag = Math.min(1, Math.abs(a));
        ctx.beginPath();
        ctx.arc(x, y, l === 1 ? 4.5 : 4, 0, Math.PI * 2);
        ctx.fillStyle = a >= 0 ? POS : NEG;
        ctx.globalAlpha = 0.15 + mag * 0.85;
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = 'rgba(255,255,255,0.18)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    // input labels (left column) and output labels (right column)
    ctx.font = '8px system-ui, sans-serif';
    ctx.fillStyle = '#898781';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    this.layout[0].forEach(([x, y], i) => {
      ctx.fillText(INPUT_LABELS[i] || '', x - 7, y);
    });
    ctx.textAlign = 'left';
    const outLabels = INPUT_LABELS.slice(0, 11);
    const last = this.layout[this.layout.length - 1];
    last.forEach(([x, y], i) => {
      ctx.fillText(outLabels[i] || '', x + 7, y);
    });
  }
}
