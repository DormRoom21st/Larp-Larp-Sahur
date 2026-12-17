// evolution.js — genetic algorithm over brain genomes.

import { Brain, crossover, mutate } from './net.js';
import { BRAIN_SIZES, gaitSeedGenes } from './walker.js';

export class Evolution {
  constructor({ popSize = 20, mutRate = 0.08, mutScale = 0.35, elite = 2 } = {}) {
    this.popSize = popSize;
    this.mutRate = mutRate;
    this.mutScale = mutScale;
    this.elite = elite;
    this.generation = 1;
    this.history = []; // {gen, best, mean}
    this.bestEver = { fitness: -Infinity, genes: null, generation: 0 };
  }

  randomGenomes() {
    const n = Brain.genomeLength(BRAIN_SIZES);
    const seed = gaitSeedGenes();
    const out = [];
    for (let i = 0; i < this.popSize; i++) {
      if (i % 3 === 0) {
        // every third genome descends from the hand-wired stepping scaffold,
        // so evolution starts with a gait to refine instead of having to
        // discover oscillation + balance by mutation alone
        out.push(i === 0 ? Float32Array.from(seed) : mutate(seed, 0.08, 0.15));
      } else {
        // amplitude ramp: cool genomes spawn near the stand-upright basin,
        // hot ones explore wilder behaviors
        const amp = 0.05 + 0.35 * (i / Math.max(this.popSize - 1, 1));
        out.push(Brain.randomGenes(n, amp));
      }
    }
    return out;
  }

  // results: [{genes, fitness}] -> next generation's genomes
  next(results) {
    const sorted = [...results].sort((a, b) => b.fitness - a.fitness);
    const best = sorted[0];
    const mean = results.reduce((s, r) => s + r.fitness, 0) / results.length;
    this.history.push({ gen: this.generation, best: best.fitness, mean });
    if (best.fitness > this.bestEver.fitness) {
      this.bestEver = {
        fitness: best.fitness,
        genes: Float32Array.from(best.genes),
        generation: this.generation,
      };
    }

    if (this.popSize === 1) {
      // single-walker mode: no population to select from, so run a (1+1)
      // hill climb — each generation tries a fresh mutant of the best
      // genome found so far, and bestEver keeps the record
      this.generation++;
      return [mutate(this.bestEver.genes, this.mutRate, this.mutScale)];
    }

    const out = [];
    for (let i = 0; i < Math.min(this.elite, sorted.length); i++) {
      out.push(Float32Array.from(sorted[i].genes)); // elites survive untouched
    }
    while (out.length < this.popSize) {
      const a = this.tournament(sorted);
      // 25% of children skip crossover — pure refinement of one parent
      const b = Math.random() < 0.25 ? a : this.tournament(sorted);
      let child = a === b ? Float32Array.from(a.genes) : crossover(a.genes, b.genes);
      // multi-scale mutation: a few bold explorers, mostly fine-tuners —
      // single-scale populations converge and camp on plateaus for dozens of gens
      const r = Math.random();
      const scale = this.mutScale * (r < 0.2 ? 2.5 : r < 0.6 ? 1 : 0.35);
      child = mutate(child, this.mutRate, scale);
      out.push(child);
    }
    this.generation++;
    return out;
  }

  tournament(sorted, k = 3) {
    let bestIdx = Infinity;
    for (let i = 0; i < k; i++) {
      const idx = Math.floor(Math.random() * sorted.length);
      if (idx < bestIdx) bestIdx = idx; // sorted desc, lower index = fitter
    }
    return sorted[bestIdx];
  }

  // Restart the population around a saved champion genome.
  seedFrom(genes) {
    const out = [Float32Array.from(genes)];
    while (out.length < this.popSize) {
      out.push(mutate(genes, Math.max(this.mutRate, 0.05), this.mutScale));
    }
    return out;
  }

  reset() {
    this.generation = 1;
    this.history = [];
    this.bestEver = { fitness: -Infinity, genes: null, generation: 0 };
  }
}
