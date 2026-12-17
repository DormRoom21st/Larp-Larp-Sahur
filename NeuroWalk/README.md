# NeuroWalk — embodied AI evolution gym

A 3D browser simulation where a population of physics-driven humanoid ragdolls
**learns to walk from scratch** via neuroevolution, on an obstacle course, in
front of you. No pre-baked animation: every movement comes from a neural network
controlling 11 joint motors on a 13-part articulated body.

## Run it

```
python server.py        # serves the app + persists champion brains, opens browser
```

or just open `index.html` directly (everything works except save/load).

## What you'll see

- **Gen 1:** random brains — everyone flops over. Normal and expected.
- **Gen ~10-30:** lurching, shuffling, first real steps (crank Simulation speed to 8×).
- **Later:** walking, then hurdle/ramp/stair negotiation (rays let them "see" ahead).

## Interactions

- **Click a walker** — shove it, test its balance recovery
- **Click the ground** — drop a crate obstacle in its path
- **Shake champion** — heavily mutates the *live* champion's brain mid-episode
  (best-ever saved genome is untouched): it abandons its current gait and
  improvises with the rewired weights. The scrambled genome stays in the pool,
  so a lucky improvisation can win selection at generation end.
- **Drag / scroll** — orbit & zoom camera; toggle "Follow champion"
- Sliders: sim speed (1–8×), mutation rate, episode length, population size
- **Save champion** persists the best genome ever to `brains/` (needs server.py);
  **Load best** re-seeds the population from the saved leaderboard's top brain
- Right panel shows the champion's brain firing live (blue +, red −)

## Architecture

| File | Role |
|---|---|
| `js/walker.js` | 13-box ragdoll, 11 motorized hinges, 24 sensors, PD motor control |
| `js/net.js` | tiny tanh MLP (24→16→11) + genetic operators (crossover/mutation) |
| `js/evolution.js` | GA: elitism 2, tournament selection, history, best-ever tracking |
| `js/course.js` | physics world, obstacle course (hurdles/ramp/stairs), crates |
| `js/main.js` | three.js rendering, sim loop, camera, interactions, UI |
| `js/graph.js` | fitness-by-generation chart (best/mean, hover tooltip) |
| `js/brainviz.js` | live neural activation visualizer |
| `server.py` | stdlib HTTP server + save/load/leaderboard API (no pip installs) |
| `lib/` | vendored three.js r160 + cannon-es 0.20 (works offline) |

Physics: cannon-es, 60 Hz fixed step. Walkers don't collide with each other or
themselves (collision groups), so the whole population trains in one world.

Fitness = 2·distance + 0.5·time-alive − small energy penalty. Stumbling and
crawling are allowed (that's how gait evolves): a walker only dies when its head
is near the floor (< 0.35m), it gets launched, or it makes no forward progress
for 4s (stagnation cull). Dead walkers go limp and turn translucent.

## Hard-won tuning notes (do not "simplify" these away)

- `hinge.setMotorSpeed(-speed)` in walker.js: cannon-es motors drive the joint
  in the **opposite** direction to the qA⁻¹qB twist angle — verified empirically.
  Removing the minus sign makes the PD loop positive-feedback: every walker
  violently face-plants within ~1s no matter what the brain outputs.
- `setSpookParams(5e8, 3, 1/60)` on hinge equations + solver iterations 20:
  with defaults, constraint drift across the 6-joint foot→pelvis chain lets the
  body sag/fold invisibly (joint sensors read ~0 while the body collapses).
- Implicit velocity motors, not explicit torque PD: explicit torques blow up on
  the low-inertia feet at 60 Hz integration.
- Zero-brain (all-zero genome) walker must stand ≥4s — that's the regression
  test for physics health (`smoke_test.mjs`, see below).
- Weight init amplitude 0.3 (net.js): hotter random genomes saturate tanh and
  thrash themselves to death in ~2s, giving evolution a worse starting gradient.
- Multi-scale mutation + 25% crossover-free children (evolution.js): with a
  single mutation scale the population camped on fitness plateaus for 40+ gens
  (measured: stuck at 1.74m from gen 24 to 66).

## Headless tests (Node)

The sim core is renderer-free and runs in Node. Test scripts live in the session
scratchpad; to recreate the key check: import `js/course.js` + `js/walker.js`,
build a world, step a zero-genome walker 240 steps, assert it stays alive with
pelvis ≥ 0.9. Last full run: **10/10 tests passed**, ~580 physics steps/sec with
8 walkers (Node).

## Status / remaining

- [x] Physics, controller, GA, rendering, UI, chart, brain viz, server, save/load
- [x] Headless smoke tests pass (10/10); zero-brain standing verified
- [x] Learning verified headless over 100 generations: best fitness 3.3 → 5.7,
      best distance 1.0m → 2.1m (`node tests/evolve_test.mjs 100`, ~70s)
- [x] Re-run after multi-scale mutation: `node tests/evolve_test.mjs 100` —
      best fitness 3.1 → 6.8 (was 3.3 → 5.7 single-scale), LEARNING CONFIRMED.
      Note: still plateaued gens ~18–75 at 5.8 before breaking out to 8.9.
- [x] Shake-champion control (mid-episode heavy mutation of the live leader)
- [ ] First real browser open (rendering path untested — sim core is tested).
      Run `python server.py`, watch a few generations, check console (F12).
