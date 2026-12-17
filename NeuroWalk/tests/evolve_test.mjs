// Long-run learning verification: 30 generations, does fitness climb?
import { pathToFileURL } from 'url';
const base = 'c:/zOsabaProjects/Python/Machine learning/AI/NeuroWalk/';
const u = (p) => pathToFileURL(base + p).href;
const { makeWorld, buildCourse, collectContacts } = await import(u('js/course.js'));
const { Walker } = await import(u('js/walker.js'));
const { Evolution } = await import(u('js/evolution.js'));

const { world, groundMaterial, walkerMaterial } = makeWorld();
buildCourse(world, groundMaterial);
const POP = 16, EP_LEN = 12, GENS = +process.argv[2] || 30;
const evo = new Evolution({ popSize: POP, mutRate: 0.08 });
let genomes = evo.randomGenomes();
const walkers = genomes.map((g, i) => new Walker(world, walkerMaterial, (i - (POP - 1) / 2) * 1.5, g));
const contacts = new Set();

const t0 = Date.now();
for (let gen = 1; gen <= GENS; gen++) {
  let t = 0, anyAlive = true;
  while (t < EP_LEN && anyAlive) {
    world.step(1 / 60);
    collectContacts(world, contacts);
    anyAlive = false;
    for (const w of walkers) {
      w.step(1 / 60, contacts);
      if (w.alive) anyAlive = true;
    }
    t += 1 / 60;
  }
  const results = walkers.map((w) => ({ genes: w.brain.g, fitness: w.finishEpisode() }));
  const dists = walkers.map((w) => w.maxX);
  const bestDist = Math.max(...dists);
  const survivors = walkers.filter((w) => w.alive).length;
  genomes = evo.next(results);
  walkers.forEach((w, i) => w.respawn(genomes[i]));
  const h = evo.history[evo.history.length - 1];
  if (gen % 3 === 0 || gen === 1) {
    console.log(`gen ${String(gen).padStart(2)}  best=${h.best.toFixed(1).padStart(6)}  mean=${h.mean.toFixed(1).padStart(6)}  bestDist=${bestDist.toFixed(2)}m  survived=${survivors}/${POP}  epLen=${t.toFixed(1)}s`);
  }
}
console.log(`\n${GENS} generations in ${((Date.now() - t0) / 1000).toFixed(1)}s wall time`);
// The gait-scaffold seeding gives gen 1 a strong baseline, so relative-ratio
// checks no longer work — verify instead that selection keeps improving on it
// and lands in genuinely-walking territory.
const bestOf = (arr) => arr.reduce((m, h) => Math.max(m, h.best), -Infinity);
const early = bestOf(evo.history.slice(0, 5));
const final = bestOf(evo.history);
console.log(`champion fitness: best of first 5 gens ${early.toFixed(1)} -> best overall ${final.toFixed(1)}`);
console.log(final > early + 0.4 && final > 4 ? 'LEARNING CONFIRMED' : 'NO CLEAR LEARNING — needs tuning');
