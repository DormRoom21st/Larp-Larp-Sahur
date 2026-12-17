// Headless smoke test of the NeuroWalk simulation core.
import { pathToFileURL } from 'url';

const base = 'c:/zOsabaProjects/Python/Machine learning/AI/NeuroWalk/';
const u = (p) => pathToFileURL(base + p).href;

const { makeWorld, buildCourse, collectContacts } = await import(u('js/course.js'));
const { Walker, BRAIN_SIZES } = await import(u('js/walker.js'));
const { Evolution } = await import(u('js/evolution.js'));
const { Brain } = await import(u('js/net.js'));

const FIXED_DT = 1 / 60;
let failures = 0;
const check = (cond, msg) => {
  console.log((cond ? '  PASS  ' : '  FAIL  ') + msg);
  if (!cond) failures++;
};

// ---------- test 1: zero brain => neutral pose PD control => should stand ----------
{
  const { world, groundMaterial, walkerMaterial } = makeWorld();
  buildCourse(world, groundMaterial);
  const zeroGenes = new Float32Array(Brain.genomeLength(BRAIN_SIZES)); // all outputs 0
  const w = new Walker(world, walkerMaterial, 0, zeroGenes);
  const contacts = new Set();
  let minPelvis = Infinity;
  for (let i = 0; i < 60 * 4; i++) {
    world.step(FIXED_DT);
    collectContacts(world, contacts);
    w.step(FIXED_DT, contacts);
    minPelvis = Math.min(minPelvis, w.bodies.pelvis.position.y);
  }
  const p = w.bodies.pelvis.position;
  check(Number.isFinite(p.x + p.y + p.z), `physics stays finite (pelvis at ${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)})`);
  check(w.alive && minPelvis > 0.7, `zero-brain walker stands for 4s (min pelvis height ${minPelvis.toFixed(2)}m, alive=${w.alive})`);
}

// ---------- test 2: full population, 3 generations of evolution ----------
{
  const { world, groundMaterial, walkerMaterial } = makeWorld();
  buildCourse(world, groundMaterial);
  const evo = new Evolution({ popSize: 8, mutRate: 0.1 });
  let genomes = evo.randomGenomes();
  const walkers = genomes.map((g, i) => new Walker(world, walkerMaterial, (i - 3.5) * 1.5, g));
  const contacts = new Set();

  const t0 = Date.now();
  let stepsRun = 0;
  for (let gen = 0; gen < 3; gen++) {
    let t = 0;
    let anyAlive = true;
    while (t < 6 && anyAlive) {
      world.step(FIXED_DT);
      collectContacts(world, contacts);
      anyAlive = false;
      for (const w of walkers) {
        w.step(FIXED_DT, contacts);
        if (w.alive) anyAlive = true;
      }
      t += FIXED_DT;
      stepsRun++;
    }
    const results = walkers.map((w) => ({ genes: w.brain.g, fitness: w.finishEpisode() }));
    genomes = evo.next(results);
    walkers.forEach((w, i) => w.respawn(genomes[i]));
  }
  const ms = Date.now() - t0;
  const h = evo.history;
  check(h.length === 3, `3 generations completed (${h.length})`);
  check(h.every((d) => Number.isFinite(d.best) && Number.isFinite(d.mean)), `fitness finite: ${h.map((d) => d.best.toFixed(1)).join(', ')}`);
  check(evo.bestEver.genes !== null, `bestEver tracked (fitness ${evo.bestEver.fitness.toFixed(1)} @ gen ${evo.bestEver.generation})`);
  check(genomes.length === 8 && genomes[0].length === Brain.genomeLength(BRAIN_SIZES), 'offspring genomes have correct shape');
  const stepsPerSec = (stepsRun / ms) * 1000;
  check(stepsPerSec > 120, `perf: ${stepsPerSec.toFixed(0)} physics steps/sec with 8 walkers (need >120 for 2x realtime)`);
  // sensors sane
  const s = walkers[0].sensors;
  check([...s].every(Number.isFinite), 'all 24 sensor values finite');
}

// ---------- test 3: brain forward + genetic operators ----------
{
  const b = new Brain(BRAIN_SIZES);
  const out = b.forward(new Float32Array(24).fill(0.5));
  check(out.length === 11 && [...out].every((v) => v >= -1 && v <= 1), 'brain outputs 11 values in [-1,1]');
  const j = b.toJSON();
  const b2 = Brain.fromJSON(j);
  check(b2.g.length === b.g.length && b2.g[10] === b.g[10], 'brain JSON round-trip preserves genome');
}

console.log(failures === 0 ? '\nALL TESTS PASSED' : `\n${failures} FAILURES`);
process.exit(failures === 0 ? 0 : 1);
