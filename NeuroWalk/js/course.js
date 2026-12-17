// course.js — the obstacle gauntlet. Static physics bodies + render metadata.
// No three.js here so it can run headless in Node.

import * as CANNON from '../lib/cannon-es.js';
import { GROUP_STATIC, GROUP_WALKER } from './walker.js';

export const COURSE_WIDTH = 46; // lateral z span covered by every obstacle
const W = COURSE_WIDTH / 2;

export function buildCourse(world, groundMaterial) {
  const defs = []; // {size:[hx,hy,hz], pos:[x,y,z], rotZ, kind}

  const add = (size, pos, rotZ = 0, kind = 'obstacle') => {
    const body = new CANNON.Body({
      mass: 0,
      shape: new CANNON.Box(new CANNON.Vec3(size[0], size[1], size[2])),
      position: new CANNON.Vec3(pos[0], pos[1], pos[2]),
      material: groundMaterial,
      collisionFilterGroup: GROUP_STATIC,
      collisionFilterMask: GROUP_STATIC | GROUP_WALKER,
    });
    if (rotZ) body.quaternion.setFromAxisAngle(new CANNON.Vec3(0, 0, 1), rotZ);
    world.addBody(body);
    defs.push({ size, pos, rotZ, kind, body });
    return body;
  };

  // ground: top surface exactly at y = 0
  add([40, 0.5, W + 6], [14, -0.5, 0], 0, 'ground');

  // four hurdles of increasing height
  add([0.15, 0.05, W], [5, 0.05, 0]);
  add([0.15, 0.08, W], [9, 0.08, 0]);
  add([0.15, 0.11, W], [13, 0.11, 0]);
  add([0.15, 0.14, W], [17, 0.14, 0]);

  // ramp up -> plateau -> ramp down (7 degrees)
  const a = (7 * Math.PI) / 180;
  add([2.3, 0.06, W], [22.0, 2.3 * Math.sin(a), 0], a, 'ramp');
  add([1.5, 0.28, W], [25.7, 0.28, 0], 0, 'plateau');
  add([2.3, 0.06, W], [29.4, 2.3 * Math.sin(a), 0], -a, 'ramp');

  // staircase up and down
  const steps = [
    [34.0, 0.14], [34.7, 0.28], [35.4, 0.42], [36.1, 0.28], [36.8, 0.14],
  ];
  for (const [x, top] of steps) add([0.35, top / 2, W], [x, top / 2, 0], 0, 'stair');

  return defs;
}

// Player-dropped crates: dynamic, collide with walkers AND ground.
export function makeCrate(world, pos, size, crateMaterial) {
  const body = new CANNON.Body({
    mass: 6,
    shape: new CANNON.Box(new CANNON.Vec3(size, size, size)),
    position: new CANNON.Vec3(pos.x, pos.y, pos.z),
    material: crateMaterial,
    collisionFilterGroup: GROUP_STATIC,
    collisionFilterMask: GROUP_STATIC | GROUP_WALKER,
    angularDamping: 0.2,
  });
  body.quaternion.setFromEuler(0, Math.random() * Math.PI, 0);
  world.addBody(body);
  return body;
}

export function makeWorld() {
  const world = new CANNON.World({ gravity: new CANNON.Vec3(0, -9.82, 0) });
  world.broadphase = new CANNON.SAPBroadphase(world);
  world.allowSleep = true;
  world.solver.iterations = 20;
  world.solver.tolerance = 0.001;
  world.defaultContactMaterial.friction = 0.6;
  world.defaultContactMaterial.restitution = 0;

  const groundMaterial = new CANNON.Material('ground');
  const walkerMaterial = new CANNON.Material('walker');
  world.addContactMaterial(
    new CANNON.ContactMaterial(groundMaterial, walkerMaterial, {
      friction: 0.9,
      restitution: 0.0,
    })
  );
  return { world, groundMaterial, walkerMaterial };
}

// One shared pass over the contact list per step: which walker feet touch ground?
export function collectContacts(world, out) {
  out.clear();
  for (const c of world.contacts) {
    out.add(c.bi.id);
    out.add(c.bj.id);
  }
  return out;
}
