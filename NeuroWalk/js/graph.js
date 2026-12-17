// graph.js — live fitness-over-generations line chart on canvas.
// Colors validated for CVD + contrast on the dark HUD surface:
//   best  #3987e5 (blue, slot 1 dark)   mean  #199e70 (aqua, slot 2 dark)

const COL_BEST = '#3987e5';
const COL_MEAN = '#199e70';
const COL_GRID = '#2c2c2a';
const COL_AXIS = '#898781';
const COL_INK = '#e8e7e0';

export class FitnessGraph {
  constructor(canvas, tooltipEl) {
    this.canvas = canvas;
    this.tip = tooltipEl;
    this.ctx = canvas.getContext('2d');
    this.data = [];
    this.hoverIdx = -1;
    this.pad = { l: 34, r: 44, t: 8, b: 18 };

    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
    this.ctx.scale(dpr, dpr);
    this.w = canvas.clientWidth;
    this.h = canvas.clientHeight;

    canvas.addEventListener('mousemove', (e) => this.onMove(e));
    canvas.addEventListener('mouseleave', () => {
      this.hoverIdx = -1;
      this.tip.style.display = 'none';
      this.draw();
    });
  }

  setData(history) {
    this.data = history;
    this.draw();
  }

  xOf(i) {
    const n = Math.max(this.data.length - 1, 1);
    return this.pad.l + (i / n) * (this.w - this.pad.l - this.pad.r);
  }

  bounds() {
    let lo = 0, hi = 1;
    for (const d of this.data) {
      hi = Math.max(hi, d.best, d.mean);
      lo = Math.min(lo, d.mean, d.best);
    }
    const span = hi - lo || 1;
    return { lo: lo - span * 0.05, hi: hi + span * 0.08 };
  }

  yOf(v, b) {
    const t = (v - b.lo) / (b.hi - b.lo);
    return this.h - this.pad.b - t * (this.h - this.pad.t - this.pad.b);
  }

  onMove(e) {
    if (!this.data.length) return;
    const rect = this.canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const n = Math.max(this.data.length - 1, 1);
    const t = (x - this.pad.l) / (this.w - this.pad.l - this.pad.r);
    this.hoverIdx = Math.round(Math.max(0, Math.min(1, t)) * n);
    const d = this.data[this.hoverIdx];
    if (d) {
      this.tip.style.display = 'block';
      this.tip.style.left = Math.min(this.xOf(this.hoverIdx) + 12, this.w - 118) + 'px';
      this.tip.innerHTML =
        `<b>gen ${d.gen}</b><br>` +
        `<span style="color:${COL_BEST}">●</span> best ${d.best.toFixed(1)}<br>` +
        `<span style="color:${COL_MEAN}">●</span> mean ${d.mean.toFixed(1)}`;
    }
    this.draw();
  }

  draw() {
    const { ctx, w, h, pad } = this;
    ctx.clearRect(0, 0, w, h);
    if (!this.data.length) {
      ctx.fillStyle = COL_AXIS;
      ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('fitness appears after generation 1', w / 2, h / 2);
      return;
    }
    const b = this.bounds();

    // recessive grid: 4 horizontal hairlines with value labels
    ctx.font = '10px system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= 3; i++) {
      const v = b.lo + ((b.hi - b.lo) * i) / 3;
      const y = this.yOf(v, b);
      ctx.strokeStyle = COL_GRID;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillStyle = COL_AXIS;
      ctx.fillText(v.toFixed(0), pad.l - 5, y);
    }
    // x labels: first and last gen
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(String(this.data[0].gen), this.xOf(0), h - pad.b + 4);
    if (this.data.length > 1) {
      ctx.fillText(String(this.data[this.data.length - 1].gen), this.xOf(this.data.length - 1), h - pad.b + 4);
    }

    const line = (key, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      this.data.forEach((d, i) => {
        const x = this.xOf(i);
        const y = this.yOf(d[key], b);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });
      ctx.stroke();
      // direct label at the line's end — identity never rides on color alone
      const last = this.data[this.data.length - 1];
      ctx.fillStyle = color;
      ctx.font = 'bold 10px system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(key, this.xOf(this.data.length - 1) + 5, this.yOf(last[key], b));
    };
    line('mean', COL_MEAN);
    line('best', COL_BEST);

    // hover crosshair + markers
    if (this.hoverIdx >= 0 && this.hoverIdx < this.data.length) {
      const d = this.data[this.hoverIdx];
      const x = this.xOf(this.hoverIdx);
      ctx.strokeStyle = COL_AXIS;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, h - pad.b);
      ctx.stroke();
      ctx.setLineDash([]);
      for (const [key, color] of [['best', COL_BEST], ['mean', COL_MEAN]]) {
        ctx.fillStyle = color;
        ctx.strokeStyle = '#171a21';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, this.yOf(d[key], b), 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    ctx.fillStyle = COL_INK;
  }
}
