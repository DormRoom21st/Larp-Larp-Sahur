// main.js — ties physics, evolution, rendering and UI together.

import * as THREE from 'three';
import * as CANNON from '../lib/cannon-es.js';
import { OrbitControls } from '../lib/OrbitControls.js';
import { makeWorld, buildCourse, makeCrate, collectContacts, COURSE_WIDTH } from './course.js';
import { Walker, GROUP_STATIC } from './walker.js';
import { Evolution } from './evolution.js';
import { mutate } from './net.js';
import { FitnessGraph } from './graph.js';
import { BrainViz } from './brainviz.js';

const FIXED_DT = 1 / 60;
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- three.js
const canvas = $('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d0f14);
scene.fog = new THREE.Fog(0x0d0f14, 30, 90);

const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 300);
camera.position.set(-6, 4.5, 9);

const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 1, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 2;
controls.maxDistance = 60;

scene.add(new THREE.HemisphereLight(0x8fb4dd, 0x1b2028, 0.85));
const sun = new THREE.DirectionalLight(0xfff2dd, 1.6);
sun.position.set(-8, 18, 10);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -30;
sun.shadow.camera.right = 50;
sun.shadow.camera.top = 30;
sun.shadow.camera.bottom = -30;
sun.shadow.camera.far = 80;
scene.add(sun);

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ---------------------------------------------------------------- physics
const { world, groundMaterial, walkerMaterial } = makeWorld();
const courseDefs = buildCourse(world, groundMaterial);

// course meshes
const OBSTACLE_COLORS = { ground: 0x1c2129, obstacle: 0x27547e, ramp: 0x24486b, plateau: 0x24486b, stair: 0x2a5c8a };
for (const def of courseDefs) {
  const geo = new THREE.BoxGeometry(def.size[0] * 2, def.size[1] * 2, def.size[2] * 2);
  const mat = new THREE.MeshStandardMaterial({
    color: OBSTACLE_COLORS[def.kind] || 0x27547e,
    roughness: 0.85,
    metalness: 0.1,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(def.body.position);
  mesh.quaternion.copy(def.body.quaternion);
  mesh.receiveShadow = true;
  mesh.castShadow = def.kind !== 'ground';
  if (def.kind !== 'ground') {
    const edge = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: 0x3987e5, transparent: true, opacity: 0.5 })
    );
    mesh.add(edge);
  }
  scene.add(mesh);
}

// grid + distance markers
const grid = new THREE.GridHelper(140, 140, 0x2c3442, 0x1a1f28);
grid.position.y = 0.005;
scene.add(grid);

function makeTextSprite(text, color = '#898781') {
  const c = document.createElement('canvas');
  c.width = 128; c.height = 64;
  const g = c.getContext('2d');
  g.font = 'bold 40px system-ui, sans-serif';
  g.fillStyle = color;
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText(text, 64, 32);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  sprite.scale.set(2, 1, 1);
  return sprite;
}
for (let m = 5; m <= 40; m += 5) {
  const s = makeTextSprite(`${m}m`);
  s.position.set(m, 0.6, -COURSE_WIDTH / 2 - 1.5);
  scene.add(s);
  const s2 = makeTextSprite(`${m}m`);
  s2.position.set(m, 0.6, COURSE_WIDTH / 2 + 1.5);
  scene.add(s2);
}

// ---------------------------------------------------------------- population
const evo = new Evolution({ popSize: 20, mutRate: 0.08, mutScale: 0.35, elite: 2 });
let walkers = [];
let walkerMeshes = []; // parallel: [{meshes:[...], mats:[...]}]
let episodeTime = 0;
let episodeLength = 15;
let paused = false;
let speed = 1;
let followCam = true;
let champion = null;
let pendingPopSize = null;

const PART_GEOS = new Map();
function partGeometry(size) {
  const key = size.join();
  if (!PART_GEOS.has(key)) PART_GEOS.set(key, new THREE.BoxGeometry(size[0] * 2, size[1] * 2, size[2] * 2));
  return PART_GEOS.get(key);
}

function laneZ(i, n) {
  return (i - (n - 1) / 2) * 1.5;
}

function walkerColor(i, n) {
  return new THREE.Color().setHSL(0.52 + (i / Math.max(n - 1, 1)) * 0.16, 0.65, 0.6);
}

function spawnPopulation(genomes) {
  for (const w of walkers) w.destroy();
  for (const wm of walkerMeshes) for (const m of wm.meshes) scene.remove(m);
  walkers = [];
  walkerMeshes = [];
  const n = genomes.length;
  for (let i = 0; i < n; i++) {
    const w = new Walker(world, walkerMaterial, laneZ(i, n), genomes[i]);
    walkers.push(w);
    const base = walkerColor(i, n);
    const meshes = [];
    const mats = [];
    for (const part of w.parts) {
      const mat = new THREE.MeshStandardMaterial({ color: base.clone(), roughness: 0.55, metalness: 0.15, transparent: true });
      const mesh = new THREE.Mesh(partGeometry(part.size), mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.userData.walkerIndex = i;
      mesh.userData.body = part.body;
      scene.add(mesh);
      meshes.push(mesh);
      mats.push(mat);
    }
    walkerMeshes.push({ meshes, mats, base });
  }
  episodeTime = 0;
  champion = null;
}

function respawnPopulation(genomes) {
  if (genomes.length !== walkers.length) {
    spawnPopulation(genomes); // population size changed — rebuild bodies
    return;
  }
  for (let i = 0; i < walkers.length; i++) walkers[i].respawn(genomes[i]);
  episodeTime = 0;
  champion = null;
}

function endGeneration() {
  const results = walkers.map((w) => ({ genes: w.brain.g, fitness: w.finishEpisode() }));
  if (pendingPopSize) {
    evo.popSize = pendingPopSize;
    pendingPopSize = null;
  }
  const genomes = evo.next(results);
  graph.setData(evo.history);
  updateStatPanel();
  respawnPopulation(genomes);
}

// ---------------------------------------------------------------- crates
const crates = [];
const crateGeoCache = new Map();
function dropCrate(point) {
  const size = 0.22 + Math.random() * 0.18;
  const body = makeCrate(world, { x: point.x, y: point.y + 2.5, z: point.z }, size, groundMaterial);
  const key = size.toFixed(3);
  if (!crateGeoCache.has(key)) crateGeoCache.set(key, new THREE.BoxGeometry(size * 2, size * 2, size * 2));
  const mesh = new THREE.Mesh(
    crateGeoCache.get(key),
    new THREE.MeshStandardMaterial({ color: 0xc98500, roughness: 0.6, metalness: 0.2 })
  );
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  scene.add(mesh);
  crates.push({ body, mesh });
  if (crates.length > 16) {
    const old = crates.shift();
    world.removeBody(old.body);
    scene.remove(old.mesh);
  }
  toast('crate deployed 📦');
}

function clearCrates() {
  for (const c of crates) {
    world.removeBody(c.body);
    scene.remove(c.mesh);
  }
  crates.length = 0;
}

// ---------------------------------------------------------------- interaction
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let downPos = null;

canvas.addEventListener('pointerdown', (e) => {
  downPos = [e.clientX, e.clientY];
});
canvas.addEventListener('pointerup', (e) => {
  if (!downPos) return;
  const moved = Math.hypot(e.clientX - downPos[0], e.clientY - downPos[1]);
  downPos = null;
  if (moved > 6) return; // that was a camera drag, not a click

  pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);

  // 1) did we click a walker? shove it.
  const bodyMeshes = walkerMeshes.flatMap((wm) => wm.meshes);
  const hits = raycaster.intersectObjects(bodyMeshes, false);
  if (hits.length) {
    const hit = hits[0];
    const body = hit.object.userData.body;
    const dir = raycaster.ray.direction.clone();
    dir.y = Math.max(dir.y, 0.15); // shove slightly upward — more dramatic
    dir.normalize();
    const punch = 6 * body.mass + 8; // scale with mass so feet don't get launched into orbit
    body.applyImpulse(new CANNON.Vec3(dir.x * punch, dir.y * punch, dir.z * punch));
    toast('shoved! 👊 watch it recover…');
    return;
  }

  // 2) otherwise, if we clicked the ground plane: drop a crate
  const groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  const pt = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(groundPlane, pt) && pt.x > -8 && pt.x < 45 && Math.abs(pt.z) < COURSE_WIDTH / 2 + 3) {
    dropCrate(pt);
  }
});

// ---------------------------------------------------------------- UI
const graph = new FitnessGraph($('graph'), $('graph-tip'));
const brainViz = new BrainViz($('brainviz'));
const contactSet = new Set();

function toast(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove('show'), 2200);
}

function updateStatPanel() {
  $('stat-gen').textContent = evo.generation;
  $('stat-fit').textContent = evo.bestEver.genes ? evo.bestEver.fitness.toFixed(1) : '—';
}

$('i-speed').addEventListener('input', (e) => {
  speed = +e.target.value;
  $('o-speed').textContent = speed + '×';
});
$('i-mut').addEventListener('input', (e) => {
  evo.mutRate = +e.target.value;
  $('o-mut').textContent = evo.mutRate.toFixed(2);
});
$('i-ep').addEventListener('input', (e) => {
  episodeLength = +e.target.value;
  $('o-ep').textContent = episodeLength + 's';
});
$('i-pop').addEventListener('change', (e) => {
  pendingPopSize = +e.target.value;
  toast(`population becomes ${pendingPopSize} on next reset`);
});
$('i-follow').addEventListener('change', (e) => (followCam = e.target.checked));
$('btn-pause').addEventListener('click', (e) => {
  paused = !paused;
  e.target.textContent = paused ? '▶ Resume' : '⏸ Pause';
});
$('btn-skip').addEventListener('click', () => (episodeTime = episodeLength));
$('btn-crates').addEventListener('click', () => {
  clearCrates();
  toast('crates cleared');
});
$('btn-reset').addEventListener('click', () => {
  evo.reset();
  if (pendingPopSize) evo.popSize = pendingPopSize;
  const genomes = evo.randomGenomes();
  spawnPopulation(genomes);
  pendingPopSize = null;
  graph.setData(evo.history);
  updateStatPanel();
  toast('evolution reset — fresh random brains');
});

$('btn-shake').addEventListener('click', () => {
  if (!champion || !champion.alive) return toast('no live champion to shake up yet');
  // heavy in-place mutation of the LIVE champion (bestEver stays untouched):
  // it drops whatever gait it was doing and improvises with the scrambled brain.
  // The new genome stays in the pool, so if the improvisation scores well it
  // survives selection at the end of the generation.
  champion.brain.g = mutate(champion.brain.g, 0.5, 0.6);
  champion.lastProgress = champion.time; // fresh 4s stagnation window for the new behavior
  brainViz.setBrain(champion.brain); // re-pick edges for the rewired weights
  toast('champion brain scrambled 🌀 — watch it improvise');
});

$('btn-save').addEventListener('click', async () => {
  if (!evo.bestEver.genes) return toast('nothing to save yet — let a generation finish');
  try {
    const res = await fetch('/api/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fitness: evo.bestEver.fitness,
        generation: evo.bestEver.generation,
        genes: Array.from(evo.bestEver.genes),
      }),
    });
    const data = await res.json();
    toast(`champion saved as ${data.name} 💾`);
  } catch {
    toast('save needs the python server — run: python server.py');
  }
});

$('btn-load').addEventListener('click', async () => {
  try {
    // brain filenames end in their unix save time, so the lexicographic
    // max of the trailing number is the most recently saved champion —
    // unlike the leaderboard, this can't miss a low-fitness recent save
    const res = await fetch('/api/brains');
    const names = await res.json();
    if (!names.length) return toast('no saved champions yet');
    const stamp = (n) => parseInt(n.split('_').pop(), 10) || 0;
    const latest = names.reduce((a, b) => (stamp(b) > stamp(a) ? b : a));
    const res2 = await fetch('/api/load?name=' + encodeURIComponent(latest));
    const brain = await res2.json();
    const genomes = evo.seedFrom(Float32Array.from(brain.genes));
    respawnPopulation(genomes);
    toast(`loaded ${latest} (fitness ${(+brain.fitness).toFixed(1)}) — population seeded from it`);
  } catch {
    toast('load needs the python server — run: python server.py');
  }
});

// ---------------------------------------------------------------- sim loop
spawnPopulation(evo.randomGenomes());
updateStatPanel();
$('loading').remove();

const CHAMP_EMISSIVE = new THREE.Color(0xeda100);
const camDelta = new THREE.Vector3();
let frame = 0;

function physicsStep() {
  world.step(FIXED_DT);
  collectContacts(world, contactSet);
  let anyAlive = false;
  for (const w of walkers) {
    w.step(FIXED_DT, contactSet);
    if (w.alive) anyAlive = true;
  }
  episodeTime += FIXED_DT;
  if (episodeTime >= episodeLength || !anyAlive) endGeneration();
}

function pickChampion() {
  let best = null;
  for (const w of walkers) {
    if (w.alive && (!best || w.maxX > best.maxX)) best = w;
  }
  if (!best) {
    for (const w of walkers) if (!best || w.maxX > best.maxX) best = w;
  }
  if (best !== champion) {
    champion = best;
    if (champion) brainViz.setBrain(champion.brain);
  }
}

function syncVisuals() {
  for (let i = 0; i < walkers.length; i++) {
    const w = walkers[i];
    const wm = walkerMeshes[i];
    const isChamp = w === champion && w.alive;
    for (let p = 0; p < w.parts.length; p++) {
      const mesh = wm.meshes[p];
      mesh.position.copy(w.parts[p].body.position);
      mesh.quaternion.copy(w.parts[p].body.quaternion);
      const mat = wm.mats[p];
      if (isChamp) {
        mat.emissive = CHAMP_EMISSIVE;
        mat.emissiveIntensity = 0.35;
        mat.opacity = 1;
      } else {
        mat.emissiveIntensity = 0;
        mat.opacity = w.alive ? 1 : 0.25;
      }
    }
  }
  for (const c of crates) {
    c.mesh.position.copy(c.body.position);
    c.mesh.quaternion.copy(c.body.quaternion);
  }
}

function updateHUD() {
  $('stat-alive').innerHTML = walkers.filter((w) => w.alive).length + `<small>/${walkers.length}</small>`;
  const d = champion ? champion.maxX : 0;
  $('stat-dist').textContent = d.toFixed(1) + 'm';
  $('b-gen').textContent = evo.generation;
  $('b-time').textContent = Math.max(0, episodeLength - episodeTime).toFixed(1);
  $('b-dist').textContent = d.toFixed(1) + 'm';
}

function animate() {
  requestAnimationFrame(animate);
  frame++;
  if (!paused) {
    for (let s = 0; s < speed; s++) physicsStep();
    pickChampion();
    syncVisuals();
    if (followCam && champion) {
      const p = champion.bodies.pelvis.position;
      camDelta.set(p.x, Math.max(p.y, 0.6), p.z).sub(controls.target);
      camDelta.multiplyScalar(0.06); // ease toward the champion
      controls.target.add(camDelta);
      camera.position.add(camDelta);
    }
    if (frame % 2 === 0) brainViz.draw();
    if (frame % 10 === 0) updateHUD();
  }
  controls.update();
  renderer.render(scene, camera);
}
animate();
