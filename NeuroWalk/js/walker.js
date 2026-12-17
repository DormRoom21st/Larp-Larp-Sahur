// walker.js — articulated humanoid ragdoll driven by a neural network.
// Pure physics + AI: no rendering here, so this module also runs headless in Node.

import * as CANNON from '../lib/cannon-es.js';
import { Brain } from './net.js';

export const GROUP_STATIC = 1; // ground + obstacles + crates
export const GROUP_WALKER = 2; // walker limbs (never collide with each other)

const FWD = 1; // walkers travel along +x

// Body plan: [name, halfExtents(x,y,z), mass, center position(x,y,z)]
// z is lateral; ±LEG_Z / ±ARM_Z mirror left/right parts.
const LEG_Z = 0.095;
const ARM_Z = 0.215;

// Spawn a hair above the ground so the contact solver settles gently
// instead of kicking the whole figure over on frame one.
const LIFT = 0.02;

const PARTS = [
  ['pelvis',   [0.15, 0.10, 0.10], 7.0, [0, 1.01, 0]],
  ['torso',    [0.16, 0.22, 0.09], 7.5, [0, 1.33, 0]],
  ['head',     [0.09, 0.10, 0.09], 1.5, [0, 1.66, 0]],
  ['thighL',   [0.055, 0.21, 0.055], 3.5, [0, 0.70, -LEG_Z]],
  ['thighR',   [0.055, 0.21, 0.055], 3.5, [0, 0.70, LEG_Z]],
  ['shinL',    [0.045, 0.21, 0.045], 2.0, [0, 0.28, -LEG_Z]],
  ['shinR',    [0.045, 0.21, 0.045], 2.0, [0, 0.28, LEG_Z]],
  ['footL',    [0.14, 0.035, 0.075], 1.4, [0.03, 0.035, -LEG_Z]],
  ['footR',    [0.14, 0.035, 0.075], 1.4, [0.03, 0.035, LEG_Z]],
  ['armUpL',   [0.04, 0.16, 0.04], 1.5, [0, 1.31, -ARM_Z]],
  ['armUpR',   [0.04, 0.16, 0.04], 1.5, [0, 1.31, ARM_Z]],
  ['armLoL',   [0.035, 0.15, 0.035], 1.0, [0, 1.00, -ARM_Z]],
  ['armLoR',   [0.035, 0.15, 0.035], 1.0, [0, 1.00, ARM_Z]],
];

// Motorized hinges: [name, partA, partB, worldPivot, maxTorque, angleLo, angleHi]
// All hinge axes are the lateral z axis (sagittal-plane pitch), which is where
// walking lives. Positive angle rotates B's lower end toward +x.
const JOINTS = [
  ['spine',     'pelvis', 'torso',  [0, 1.11, 0],       90, -0.6, 0.6],
  ['hipL',      'pelvis', 'thighL', [0, 0.91, -LEG_Z],  90, -1.3, 1.3],
  ['hipR',      'pelvis', 'thighR', [0, 0.91, LEG_Z],   90, -1.3, 1.3],
  ['kneeL',     'thighL', 'shinL',  [0, 0.49, -LEG_Z],  70, -2.3, 0.05],
  ['kneeR',     'thighR', 'shinR',  [0, 0.49, LEG_Z],   70, -2.3, 0.05],
  ['ankleL',    'shinL',  'footL',  [0, 0.07, -LEG_Z],  60, -0.7, 0.7],
  ['ankleR',    'shinR',  'footR',  [0, 0.07, LEG_Z],   60, -0.7, 0.7],
  ['shoulderL', 'torso',  'armUpL', [0, 1.47, -ARM_Z],  25, -1.6, 1.6],
  ['shoulderR', 'torso',  'armUpR', [0, 1.47, ARM_Z],   25, -1.6, 1.6],
  ['elbowL',    'armUpL', 'armLoL', [0, 1.15, -ARM_Z],  16, -0.05, 2.2],
  ['elbowR',    'armUpR', 'armLoR', [0, 1.15, ARM_Z],   16, -0.05, 2.2],
];

export const N_JOINTS = JOINTS.length; // 11
// inputs: 11 joint angles, torso up-vector (3), pelvis height (1),
// pelvis velocity x,y (2), foot contacts (2), gait clock sin/cos (2),
// obstacle rays (3)  => 24
export const N_INPUTS = 24;
export const BRAIN_SIZES = [N_INPUTS, 16, N_JOINTS];

// Joints are driven by the solver's implicit velocity motors (unconditionally
// stable, unlike explicit torque PD which blows up on low-inertia feet at 60Hz).
// The commanded speed is a P controller on angle error; the force budget must be
// generous or gravity out-torques the motor and every pose sags into collapse.
const PD_GAIN = 10.0;
const MAX_MOTOR_SPEED = 5.0;
const MOTOR_FORCE_SCALE = 15;
const CLOCK_HZ = 1.1;
const RAY_LENGTH = 4.0;
const RAY_HEIGHTS = [0.15, 0.45, 0.9];
const RAY_EVERY = 6; // physics steps between (expensive) raycast refreshes

// Hand-wired central-pattern-generator scaffold: the gait clock drives the
// legs in antiphase, with lean/velocity balance reflexes on hips, ankles and
// spine. It shuffles forward slowly but stays upright a full episode — it
// exists so the starting population contains *some* stepping gait, and
// evolution's job becomes speeding it up rather than discovering oscillation
// and balance from scratch (which a small population may never do).
export function gaitSeedGenes() {
  const [nIn, nHid] = BRAIN_SIZES;
  const g = new Float32Array(Brain.genomeLength(BRAIN_SIZES));
  const hid = (j) => j * (1 + nIn); // bias index of hidden unit j
  const out = (o) => nHid * (1 + nIn) + o * (1 + nHid); // bias index of output o
  const IN_UPX = 11, IN_VELX = 15, IN_SIN = 19, IN_COS = 20;
  g[hid(0) + 1 + IN_SIN] = 1.2;  // h0 ~ sin(gait clock)
  g[hid(1) + 1 + IN_COS] = 1.2;  // h1 ~ cos(gait clock)
  g[hid(2) + 1 + IN_UPX] = 1.5;  // h2 ~ forward torso lean
  g[hid(3) + 1 + IN_VELX] = 1.5; // h3 ~ forward velocity
  // per joint: [wSin, wCos, wLean, wVel, bias], legs mirrored in antiphase.
  // Constants found by random search + refinement against computeFitness().
  const set = (o, wSin, wCos, wLean, wVel, bias = 0) => {
    g[out(o)] = bias;
    g[out(o) + 1 + 0] = wSin;
    g[out(o) + 1 + 1] = wCos;
    g[out(o) + 1 + 2] = wLean;
    g[out(o) + 1 + 3] = wVel;
  };
  set(0, 0, 0, -0.269, 0, 0.044);         // spine
  set(1, -0.308, 0.211, -1.653, -0.707);  // hipL
  set(2, 0.308, -0.211, -1.653, -0.707);  // hipR
  set(3, 0.008, -0.095, 0, 0, 0);         // kneeL
  set(4, -0.008, 0.095, 0, 0, 0);         // kneeR
  set(5, -0.128, -0.034, -1.531, 0.033);  // ankleL
  set(6, 0.128, 0.034, -1.531, 0.033);    // ankleR
  return g;
}

// Signed twist of qA⁻¹·qB around the z axis — the hinge angle, given every
// body spawns unrotated so the rest pose relative rotation is identity.
const _qa = new CANNON.Quaternion();
const _qr = new CANNON.Quaternion();
const AXIS_Z = new CANNON.Vec3(0, 0, 1);
const _axisW = new CANNON.Vec3();
function hingeAngleZ(bodyA, bodyB) {
  bodyA.quaternion.conjugate(_qa);
  _qa.mult(bodyB.quaternion, _qr);
  // twist about z: angle = 2*atan2(z, w), wrapped to [-pi, pi]
  let ang = 2 * Math.atan2(_qr.z, _qr.w);
  if (ang > Math.PI) ang -= 2 * Math.PI;
  if (ang < -Math.PI) ang += 2 * Math.PI;
  return ang;
}

export class Walker {
  constructor(world, material, laneZ, genes = null) {
    this.world = world;
    this.laneZ = laneZ;
    this.brain = new Brain(BRAIN_SIZES, genes);
    this.bodies = {};
    this.parts = []; // [{name, body, size}] for the renderer
    this.joints = [];
    this.rayCache = [1, 1, 1];
    this.rayTick = Math.floor(Math.random() * RAY_EVERY);
    this._rayResult = new CANNON.RaycastResult();
    this._rayFrom = new CANNON.Vec3();
    this._rayTo = new CANNON.Vec3();

    for (const [name, half, mass, pos] of PARTS) {
      const body = new CANNON.Body({
        mass,
        shape: new CANNON.Box(new CANNON.Vec3(half[0], half[1], half[2])),
        position: new CANNON.Vec3(pos[0], pos[1] + LIFT, pos[2] + laneZ),
        material,
        collisionFilterGroup: GROUP_WALKER,
        collisionFilterMask: GROUP_STATIC, // never other walkers, never self
        linearDamping: 0.02,
        angularDamping: 0.09,
        allowSleep: false,
      });
      world.addBody(body);
      this.bodies[name] = body;
      this.parts.push({ name, body, size: half });
    }

    const axis = new CANNON.Vec3(0, 0, 1);
    for (const [name, aName, bName, pivot, torque, lo, hi] of JOINTS) {
      const bA = this.bodies[aName];
      const bB = this.bodies[bName];
      const pw = new CANNON.Vec3(pivot[0], pivot[1] + LIFT, pivot[2] + laneZ);
      const hinge = new CANNON.HingeConstraint(bA, bB, {
        pivotA: pw.vsub(bA.position),
        pivotB: pw.vsub(bB.position),
        axisA: axis.clone(),
        axisB: axis.clone(),
        maxForce: 1e6,
        collideConnected: false,
      });
      hinge.enableMotor();
      hinge.setMotorMaxForce(torque * MOTOR_FORCE_SCALE);
      // stiffen the joint: with default SPOOK params every constraint in the
      // foot→pelvis chain drifts a little under gravity, and the summed drift
      // reads as whole-body sag that no joint sensor can see
      for (const eq of hinge.equations) eq.setSpookParams(5e8, 3, 1 / 60);
      world.addConstraint(hinge);
      this.joints.push({
        name, hinge, bA, bB, lo, hi,
        maxAbs: Math.max(Math.abs(lo), Math.abs(hi)),
      });
    }
    // head is welded to the torso — one less thing evolution has to learn
    this.neck = new CANNON.LockConstraint(this.bodies.torso, this.bodies.head, { maxForce: 1e6 });
    this.world.addConstraint(this.neck);

    this.footIds = new Set([this.bodies.footL.id, this.bodies.footR.id]);
    // every body except the feet: any of these touching something means the
    // walker is crawling/leaning, no matter how "upright" the torso reads
    this.crawlIds = this.parts
      .filter((p) => !this.footIds.has(p.body.id))
      .map((p) => p.body.id);
    // core-on-ground (collapsed) is punished harder than a knee or hand brush
    this.coreIds = new Set([this.bodies.pelvis.id, this.bodies.torso.id, this.bodies.head.id]);
    this.resetState();
  }

  resetState() {
    this.alive = true;
    this.time = 0;
    this.maxX = 0;
    this.gaitDistance = 0; // posture-weighted meters, credited as they're earned
    this.aliveSum = 0; // posture-weighted survival pay, stops accruing when stagnant
    this.groundPenalty = 0; // weighted seconds of non-foot ground contact
    this.stallPenalty = 0; // seconds spent making no forward progress
    this.groundedTime = 0; // continuous non-foot contact — too long is lethal
    this.energy = 0;
    this.fitness = 0;
    this.progressMark = 0;
    this.lastProgress = 0;
    this.postureSum = 0;
    this.sensors = new Float32Array(N_INPUTS);
  }

  // Teleport back to the start line and load a new genome — cheaper than
  // destroying and rebuilding 13 bodies per walker per generation.
  respawn(genes) {
    this.brain = new Brain(BRAIN_SIZES, genes);
    for (const { name, body } of this.parts) {
      const def = PARTS.find((p) => p[0] === name);
      body.position.set(def[3][0], def[3][1] + LIFT, def[3][2] + this.laneZ);
      body.quaternion.set(0, 0, 0, 1);
      body.velocity.setZero();
      body.angularVelocity.setZero();
      body.force.setZero();
      body.torque.setZero();
      body.wakeUp();
    }
    this.resetState();
  }

  senseRays(staticMask) {
    const p = this.bodies.pelvis.position;
    for (let i = 0; i < RAY_HEIGHTS.length; i++) {
      this._rayFrom.set(p.x + 0.15, RAY_HEIGHTS[i], p.z);
      this._rayTo.set(p.x + 0.15 + RAY_LENGTH, RAY_HEIGHTS[i], p.z);
      this._rayResult.reset();
      this.world.raycastClosest(this._rayFrom, this._rayTo, { collisionFilterMask: staticMask, skipBackfaces: false }, this._rayResult);
      this.rayCache[i] = this._rayResult.hasHit
        ? this._rayResult.distance / RAY_LENGTH
        : 1.0;
    }
  }

  step(dt, contactSet) {
    if (!this.alive) return;
    this.time += dt;

    const pelvis = this.bodies.pelvis;
    const torso = this.bodies.torso;
    const head = this.bodies.head;

    // --- sensors ---
    const s = this.sensors;
    let k = 0;
    for (const j of this.joints) s[k++] = hingeAngleZ(j.bA, j.bB) / 2.5;
    const up = torso.quaternion.vmult(new CANNON.Vec3(0, 1, 0));
    s[k++] = up.x;
    s[k++] = up.y;
    s[k++] = up.z;
    s[k++] = pelvis.position.y / 1.2 - 0.8;
    s[k++] = Math.max(-1, Math.min(1, pelvis.velocity.x / 3));
    s[k++] = Math.max(-1, Math.min(1, pelvis.velocity.y / 3));
    s[k++] = contactSet.has(this.bodies.footL.id) ? 1 : 0;
    s[k++] = contactSet.has(this.bodies.footR.id) ? 1 : 0;
    const ph = 2 * Math.PI * CLOCK_HZ * this.time;
    s[k++] = Math.sin(ph);
    s[k++] = Math.cos(ph);
    if (++this.rayTick >= RAY_EVERY) {
      this.rayTick = 0;
      this.senseRays(GROUP_STATIC);
    }
    s[k++] = this.rayCache[0];
    s[k++] = this.rayCache[1];
    s[k++] = this.rayCache[2];

    // --- think ---
    const out = this.brain.forward(s);

    // --- act: implicit motors chase network-chosen joint targets ---
    for (let i = 0; i < this.joints.length; i++) {
      const j = this.joints[i];
      const target = Math.max(j.lo, Math.min(j.hi, out[i] * j.maxAbs));
      const angle = s[i] * 2.5; // reuse the sensed angle
      let speed = PD_GAIN * (target - angle);
      speed = Math.max(-MAX_MOTOR_SPEED, Math.min(MAX_MOTOR_SPEED, speed));
      // cannon's motor convention is opposite to our measured twist angle:
      // commanding +v decreases the angle (verified empirically), hence -speed
      j.hinge.setMotorSpeed(-speed);
      this.energy += (Math.abs(speed) / MAX_MOTOR_SPEED) * dt;
    }

    // --- score ---
    // posture credit: 1 when the torso is vertical AND the pelvis is at walking
    // height AND nothing but the feet touches the ground. The contact gate is
    // what actually kills crawl exploits — knee-walks and bear crawls can fake
    // a vertical torso, but they can't do it without grounding a shin or hand.
    const upright = Math.max(0, Math.min(1, (up.y - 0.4) / 0.5));
    const tall = Math.max(0, Math.min(1, (pelvis.position.y - 0.55) / 0.3));
    let coreTouch = false, limbTouch = false;
    for (const id of this.crawlIds) {
      if (contactSet.has(id)) {
        if (this.coreIds.has(id)) coreTouch = true;
        else limbTouch = true;
      }
    }
    const grounded = coreTouch || limbTouch;
    const credit = grounded ? 0 : upright * tall;
    this.postureSum += credit * dt;
    // brutal punishment for dragging anything but feet along the ground — a
    // knee is nearly as bad as a collapsed torso, and staying down kills
    if (grounded) {
      this.groundPenalty += (coreTouch ? 1.5 : 1.0) * dt;
      this.groundedTime += dt;
    } else {
      this.groundedTime = 0;
    }

    if (pelvis.position.x > this.maxX) {
      // meters pay at the posture they were earned with, not an episode
      // average — crawled meters can't ride on an upright stretch elsewhere.
      // The feet-only bonus pays regardless of posture (running and hopping
      // are welcome); full upright posture still pays the most, so fast
      // upright walking stays the end goal. Per meter: crawl 0.25,
      // feet-only crouch/hop 1.25, fully upright 2.0.
      const feetOnly = grounded ? 0 : 1;
      this.gaitDistance += (pelvis.position.x - this.maxX) * (0.25 + 1.0 * feetOnly + 0.75 * credit);
      this.maxX = pelvis.position.x;
      if (this.maxX > this.progressMark + 0.15) {
        this.progressMark = this.maxX;
        this.lastProgress = this.time;
      }
    }

    // survival pays in full while progress is fresh, then fades over the next
    // 8s of stagnation: standing stays a safe base camp that beats lunge-and-die,
    // but a statue's income dries up unless it keeps inching forward — which is
    // exactly the behavior walking grows out of. Beyond fading income, loitering
    // is actively punished: not moving much means bleeding fitness.
    // Staying alive only really pays on two feet — grounded survival is worth
    // almost nothing.
    const stale = this.time - this.lastProgress;
    const fade = Math.max(0, Math.min(1, (12 - stale) / 8));
    this.aliveSum += fade * (grounded ? 0.1 : 0.4 + 0.6 * credit) * dt;
    if (stale > 1.5) this.stallPenalty += dt;

    // --- death: stumbling and crawling are allowed (that's how gait evolves) —
    // only face-on-the-floor kills, plus a stagnation cull so slumped heaps and
    // twitchers don't burn the whole episode. Upright standers are exempt from
    // the cull: standing is the stepping stone walking evolves from, and their
    // survival pay is posture-scaled, so letting them live orders the fitness
    // landscape as crawl < stand < walk.
    const stagnant = this.time - this.lastProgress > 4 && credit < 0.5;
    if (head.position.y < 0.35 || pelvis.position.y > 4 || stagnant || this.groundedTime > 2) {
      this.die();
    }
  }

  die() {
    this.alive = false;
    this.fitness = this.computeFitness();
    for (const j of this.joints) {
      j.hinge.setMotorSpeed(0);
      j.hinge.setMotorMaxForce(2); // go limp
    }
  }

  finishEpisode() {
    if (this.alive) this.fitness = this.computeFitness();
    // restore motor strength for the next life
    for (let i = 0; i < this.joints.length; i++) {
      this.joints[i].hinge.setMotorMaxForce(JOINTS[i][4] * MOTOR_FORCE_SCALE);
    }
    return this.fitness;
  }

  computeFitness() {
    // survival weighted so "learn to stand" beats "lunge and die" — stability
    // first, then the distance term dominates once they actually move.
    // gaitDistance is already posture-weighted per meter; aliveSum is already
    // posture-scaled, feet-gated and progress-gated, so neither an immortal
    // crawler nor a permanent statue can out-earn a wobbly upright walker.
    // Distance still dominates (an upright feet-only meter pays 5) but surviving
    // longer on two feet pays notably more, the energy tax is deliberately mild
    // so running and hopping are affordable, and both ground contact and
    // loitering bleed fitness hard — crawling and standing still net negative.
    return 2.5 * this.gaitDistance + 0.8 * this.aliveSum - 0.0005 * this.energy
      - 2.0 * this.groundPenalty - 0.6 * this.stallPenalty;
  }

  destroy() {
    this.world.removeConstraint(this.neck);
    for (const j of this.joints) this.world.removeConstraint(j.hinge);
    for (const { body } of this.parts) this.world.removeBody(body);
  }
}
