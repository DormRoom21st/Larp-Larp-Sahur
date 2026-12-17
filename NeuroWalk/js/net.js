// net.js — tiny fully-connected neural network with a flat genome,
// designed for neuroevolution (no backprop needed).
// Genome layout per layer: [bias(n), weights(n*prev)] repeated.

export class Brain {
  constructor(sizes, genes = null) {
    this.sizes = sizes;
    this.genomeLength = Brain.genomeLength(sizes);
    this.g = genes ? Float32Array.from(genes) : Brain.randomGenes(this.genomeLength);
    // activations kept per layer so the visualizer can read them live
    this.acts = sizes.map((s) => new Float32Array(s));
  }

  static genomeLength(sizes) {
    let n = 0;
    for (let l = 1; l < sizes.length; l++) n += sizes[l] + sizes[l] * sizes[l - 1];
    return n;
  }

  static randomGenes(n, amp = 0.3) {
    const g = new Float32Array(n);
    // modest amplitude: near-zero genomes stand upright (a stable basin), while
    // hot random weights saturate tanh and thrash themselves to death in ~2s
    for (let i = 0; i < n; i++) g[i] = (Math.random() * 2 - 1) * amp;
    return g;
  }

  forward(inputs) {
    const a0 = this.acts[0];
    for (let i = 0; i < a0.length; i++) a0[i] = inputs[i] || 0;
    let k = 0;
    for (let l = 1; l < this.sizes.length; l++) {
      const prev = this.acts[l - 1];
      const cur = this.acts[l];
      for (let j = 0; j < cur.length; j++) {
        let s = this.g[k++]; // bias
        for (let i = 0; i < prev.length; i++) s += this.g[k++] * prev[i];
        cur[j] = Math.tanh(s);
      }
    }
    return this.acts[this.sizes.length - 1];
  }

  clone() {
    return new Brain(this.sizes, this.g);
  }

  toJSON() {
    return { sizes: this.sizes, genes: Array.from(this.g) };
  }

  static fromJSON(obj) {
    return new Brain(obj.sizes, obj.genes);
  }
}

// --- genetic operators (work on raw gene arrays) ---

let spare = null;
export function gaussian() {
  if (spare !== null) {
    const v = spare;
    spare = null;
    return v;
  }
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  const mag = Math.sqrt(-2.0 * Math.log(u));
  spare = mag * Math.sin(2.0 * Math.PI * v);
  return mag * Math.cos(2.0 * Math.PI * v);
}

export function crossover(a, b) {
  const child = new Float32Array(a.length);
  // block crossover: swap parents at a few random cut points, which keeps
  // co-adapted weight groups together better than per-gene coin flips
  const cuts = 1 + Math.floor(Math.random() * 4);
  const points = [];
  for (let i = 0; i < cuts; i++) points.push(Math.floor(Math.random() * a.length));
  points.sort((x, y) => x - y);
  let src = Math.random() < 0.5 ? a : b;
  let p = 0;
  for (let i = 0; i < a.length; i++) {
    if (p < points.length && i >= points[p]) {
      src = src === a ? b : a;
      p++;
    }
    child[i] = src[i];
  }
  return child;
}

export function mutate(genes, rate, scale) {
  const g = Float32Array.from(genes);
  for (let i = 0; i < g.length; i++) {
    if (Math.random() < rate) {
      if (Math.random() < 0.06) {
        g[i] = (Math.random() * 2 - 1) * 0.8; // rare full reset of a gene
      } else {
        g[i] += gaussian() * scale;
      }
    }
  }
  return g;
}
