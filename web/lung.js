// Illustrative 3D lung for the dashboard hero.
// Everything here is procedural decoration: no scan, no patient data, no model output. Two lungs with fissures and a
// cardiac notch, a bronchial tree, alveolar particles and one glowing lesion, drawn as a holographic object.
// Interaction: the surface dents and ripples where the pointer touches it, the model tilts toward the pointer,
// dragging rotates it with inertia, a click makes it "breathe" with a pulse.
// Export: mountLung(stage, { reduced }) -> { setMode("holo" | "pixel"), setActive(bool), dispose() }
import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RenderPixelatedPass } from "three/addons/postprocessing/RenderPixelatedPass.js";

const V3 = THREE.Vector3;
const BG = 0x080a07;
const LIME = new THREE.Color("#b4ff6b"), MINT = new THREE.Color("#4dffa6"), CYAN = new THREE.Color("#3ee8d8"), HOT = new THREE.Color("#ff3d6e");

function rng(seed) {  // mulberry32: the same lung on every visit
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;

// ------------------------------------------------------------------------------------------- lung shape
// Maps a point of the unit ball to a lung (side -1 = patient's right, drawn on the viewer's left).
function shape(x, y, z, side, out) {
  const mdir = -side, isLeft = side > 0;
  const t = (y + 1) / 2;                                   // 0 at the base, 1 at the apex
  const taper = lerp(1.0, 0.36, Math.pow(t, 1.7));
  let X = x * 0.8 * taper, Y = y * 1.28, Z = z * 0.66 * taper;
  const med = x * mdir;                                    // > 0 on the mediastinal half
  if (med > 0) X -= mdir * med * 0.8 * taper * 0.6;        // flat mediastinal face
  if (z < 0) Z *= 1.15;                                    // deeper posteriorly
  const base = smooth(-0.2, -1.0, y), hr = x * x + z * z;
  Y += base * 0.85 * Math.max(0, 1 - hr * 1.15);           // diaphragmatic dome: concave base
  Y -= 0.2 * base * smooth(0, -1, z);                      // recess reaches lower at the back
  if (isLeft) {                                            // cardiac notch
    const g = Math.exp(-((med - 0.55) ** 2 / 0.08 + (y + 0.3) ** 2 / 0.16 + (z - 0.45) ** 2 / 0.25));
    X -= mdir * 0.32 * g;
  }
  const d1 = y + 0.55 * z + 0.12;                          // oblique fissure
  let groove = Math.exp(-((d1 / 0.045) ** 2));
  if (!isLeft && d1 > 0) groove = Math.max(groove, Math.exp(-(((y - 0.18) / 0.04) ** 2)) * smooth(0, 0.15, d1) * smooth(-0.3, 0.2, z)); // horizontal fissure
  const n = 0.5 * Math.sin(5.1 * x + 1.3) * Math.sin(4.3 * y + 0.7) * Math.sin(4.7 * z + 2.1)
    + 0.25 * Math.sin(11 * x + 3) * Math.sin(13 * y) * Math.sin(12 * z + 1) + 0.1 * Math.sin(23 * x + 19 * y + 21 * z);
  const r = Math.min(1, Math.sqrt(x * x + y * y + z * z)); // interior points get proportionally less surface detail
  const k = 1 + r * (0.03 * n - 0.06 * groove);
  return out.set(X * k, Y * k, Z * k);
}

function lungGeometry(side, ws, hs) {
  const g = new THREE.SphereGeometry(1, ws, hs);
  if (side < 0) g.rotateY(Math.PI);                       // keep the UV seam on the hidden medial face
  const p = g.attributes.position, v = new V3();
  for (let i = 0; i < p.count; i++) { shape(p.getX(i), p.getY(i), p.getZ(i), side, v); p.setXYZ(i, v.x, v.y, v.z); }
  g.computeVertexNormals();
  return g;
}

// ------------------------------------------------------------------------------------------- bronchial tree
function bronchialTree(rand, lungs) {
  const segs = [];
  const jitter = (s) => new V3((rand() - 0.5) * s, (rand() - 0.5) * s, (rand() - 0.5) * s);
  const ell = (p, L) => { const q = p.clone().sub(L.c); return (q.x / 0.52) ** 2 + (q.y / 1.08) ** 2 + (q.z / 0.46) ** 2; };
  function seg(start, dir, len, r, gen, L) {
    const d = dir.clone().normalize();
    let end = start.clone().addScaledVector(d, len);
    for (let k = 0; k < 6 && ell(end, L) > 0.82; k++) {   // stay inside the lung
      d.lerp(L.c.clone().sub(start).normalize(), 0.4).normalize(); len *= 0.85; end = start.clone().addScaledVector(d, len);
    }
    segs.push({ pts: [start.clone(), start.clone().lerp(end, 0.5).add(jitter(len * 0.12)), end], r, gen });
    if (gen >= 7) return;
    let axis = new V3(rand() - 0.5, rand() - 0.5, rand() - 0.5).cross(d);
    if (axis.lengthSq() < 1e-6) axis = new V3(0, 0, 1);
    axis.normalize();
    for (let i = 0; i < 2; i++) {                          // planar bifurcation
      const nd = d.clone().applyAxisAngle(axis, (i ? 1 : -1) * (0.3 + rand() * 0.4));
      nd.y -= 0.12; nd.x += L.side * 0.06;
      seg(end, nd, len * (0.72 + rand() * 0.12), r * 0.7, gen + 1, L);
    }
  }
  const top = new V3(0, 2.0, 0.06), carina = new V3(0, 0.56, 0.02);
  segs.push({ pts: [top, new V3(0, 1.3, 0.05), carina], r: 0.085, gen: 0 });
  for (const L of lungs) {
    const hilum = new V3(L.side * 0.58, L.side < 0 ? 0.3 : 0.24, 0);
    segs.push({ pts: [carina, carina.clone().lerp(hilum, 0.5).add(new V3(0, 0.03, 0)), hilum], r: 0.06, gen: 1 });
    seg(hilum, new V3(L.side * 0.5, 0.85, 0.1), 0.42, 0.045, 2, L);       // upper lobe
    seg(hilum, new V3(L.side * 0.25, -0.95, -0.15), 0.5, 0.045, 2, L);    // lower lobe
    if (L.side < 0) seg(hilum, new V3(L.side * 0.55, -0.35, 0.75), 0.36, 0.04, 2, L); // right middle lobe
  }
  return segs;
}

function mergeTubes(segs) {  // one draw call; aFlow = generation + position along the branch, for the light pulses
  const pos = [], nor = [], flow = [], idx = [];
  let off = 0;
  for (const s of segs) {
    const g = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(s.pts), s.gen < 2 ? 24 : 8, s.r, s.gen < 2 ? 12 : 6, false);
    const P = g.attributes.position, N = g.attributes.normal, UV = g.attributes.uv, I = g.index;
    for (let i = 0; i < P.count; i++) { pos.push(P.getX(i), P.getY(i), P.getZ(i)); nor.push(N.getX(i), N.getY(i), N.getZ(i)); flow.push(s.gen + UV.getX(i)); }
    for (let i = 0; i < I.count; i++) idx.push(I.getX(i) + off);
    off += P.count;
    g.dispose();
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  out.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  out.setAttribute("aFlow", new THREE.Float32BufferAttribute(flow, 1));
  out.setIndex(idx);
  return out;
}

// ------------------------------------------------------------------------------------------- materials
function lungMaterial(U) {
  const m = new THREE.MeshPhysicalMaterial({
    color: 0x0f3a20, emissive: 0x05140a, roughness: 0.32, metalness: 0.05, clearcoat: 1, clearcoatRoughness: 0.2,
    sheen: 0.6, sheenColor: new THREE.Color("#7dff7a"), sheenRoughness: 0.5, transparent: true, opacity: 0.3, depthWrite: false,
  });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, U);
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nuniform float uTime; uniform vec3 uPointer; uniform float uHover; uniform float uPress;\nvarying vec3 vWPos; varying float vTouch;")
      .replace("#include <begin_vertex>", `#include <begin_vertex>
        vec3 wp0 = (modelMatrix * vec4(transformed, 1.0)).xyz;
        float dd = distance(wp0, uPointer);
        float fall = exp(-dd * dd / 0.22);
        vTouch = fall * uHover;
        transformed += objectNormal * fall * (uHover * 0.035 * sin(dd * 22.0 - uTime * 7.0) - uPress * 0.22);
        transformed += objectNormal * 0.01 * sin(uTime * 1.3 + position.y * 3.0);`)
      .replace("#include <worldpos_vertex>", "#include <worldpos_vertex>\nvWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", "#include <common>\nuniform float uTime; uniform vec3 uRim;\nvarying vec3 vWPos; varying float vTouch;")
      .replace("#include <opaque_fragment>", `
        float fres = pow(1.0 - clamp(abs(dot(normal, normalize(vViewPosition))), 0.0, 1.0), 2.4);
        float scan = smoothstep(0.035, 0.0, abs(fract(vWPos.y * 0.6 - uTime * 0.12) - 0.5));
        outgoingLight += uRim * (fres * 0.8 + scan * 0.3 + vTouch * 1.6);
        diffuseColor.a = clamp(diffuseColor.a + fres * 0.5 + vTouch * 0.35 + scan * 0.12, 0.0, 1.0);
        #include <opaque_fragment>`);
  };
  return m;
}

function treeMaterial(U) {
  const m = new THREE.MeshStandardMaterial({ color: 0x1c4d2a, emissive: LIME, emissiveIntensity: 1, roughness: 0.4, metalness: 0.2 });
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uTime = U.uTime;
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nattribute float aFlow; varying float vFlow;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvFlow = aFlow;");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", "#include <common>\nuniform float uTime; varying float vFlow;")
      .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\ntotalEmissiveRadiance *= 0.4 + 2.4 * pow(0.5 + 0.5 * sin(vFlow * 2.4 - uTime * 2.6), 10.0);");
  };
  return m;
}

function pointsMaterial(U, color, size, rise) {
  return new THREE.ShaderMaterial({
    uniforms: { uTime: U.uTime, uColor: { value: new THREE.Color(color) }, uSize: { value: size } },
    vertexShader: `attribute float aSeed; uniform float uTime; uniform float uSize; varying float vA;
      void main() {
        vec3 p = position;
        ${rise ? "p.y = mod(p.y + 3.0 + uTime * (0.05 + 0.1 * aSeed), 6.0) - 3.0;" : ""}
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        float tw = 0.5 + 0.5 * sin(uTime * (1.0 + 2.0 * aSeed) + aSeed * 40.0);
        vA = 0.2 + 0.8 * tw * tw;
        gl_PointSize = uSize * (0.6 + tw) * (8.0 / -mv.z);
      }`,
    fragmentShader: "uniform vec3 uColor; varying float vA; void main() { gl_FragColor = vec4(uColor * vA, vA); }",
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
}

function glowTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d"), grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, "rgba(255,255,255,1)"); grad.addColorStop(0.25, "rgba(255,255,255,.45)"); grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

// ------------------------------------------------------------------------------------------- scene
export function mountLung(stage, opts = {}) {
  const canvas = stage.querySelector("canvas");
  const reduced = !!opts.reduced;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  const DPR = Math.min(window.devicePixelRatio || 1, 1.75);
  renderer.setPixelRatio(DPR);
  renderer.setClearColor(BG, 1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(BG, 0.045);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 60);
  camera.position.set(0, 0.25, 8.2);
  camera.lookAt(0, -0.05, 0);

  const U = {
    uTime: { value: 0 }, uPointer: { value: new V3(0, 99, 0) }, uHover: { value: 0 }, uPress: { value: 0 },
    uRim: { value: new THREE.Color("#8dff57") },
  };
  const rand = rng(434);

  scene.add(new THREE.AmbientLight(0x1a2a1a, 0.7));
  scene.add(new THREE.HemisphereLight(0xb4ff6b, 0x05080a, 0.35));
  const key = new THREE.DirectionalLight(0xe8ffe0, 1.7); key.position.set(3, 4, 5); scene.add(key);
  const rim = new THREE.DirectionalLight(CYAN, 1.3); rim.position.set(-4, 1, -4); scene.add(rim);

  const root = new THREE.Group(); scene.add(root);           // rotates with the pointer and drag
  const body = new THREE.Group(); root.add(body);            // breathes

  // lungs
  const lungs = [{ side: -1, x: -0.92, c: new V3(-1.04, -0.1, 0) }, { side: 1, x: 0.92, c: new V3(1.04, -0.1, 0) }];
  const lungMat = lungMaterial(U);
  const backMat = new THREE.MeshBasicMaterial({ color: 0x1f5c2e, side: THREE.BackSide, transparent: true, opacity: 0.12, blending: THREE.AdditiveBlending, depthWrite: false });
  const pickables = [];
  for (const L of lungs) {
    const g = lungGeometry(L.side, 170, 128);
    const mesh = new THREE.Mesh(g, lungMat);
    const back = new THREE.Mesh(g, backMat);
    const grp = new THREE.Group(); grp.position.set(L.x, -0.1, 0); if (L.side > 0) grp.scale.x = 0.93;
    grp.add(back, mesh); body.add(grp);
    mesh.renderOrder = 2; pickables.push(mesh);
    // alveolar particles inside the lung
    const n = 2200, pts = new Float32Array(n * 3), seeds = new Float32Array(n), v = new V3();
    for (let i = 0; i < n; i++) {
      let x, y, z; do { x = rand() * 2 - 1; y = rand() * 2 - 1; z = rand() * 2 - 1; } while (x * x + y * y + z * z > 0.9);
      shape(x, y, z, L.side, v); pts.set([v.x, v.y, v.z], i * 3); seeds[i] = rand();
    }
    const pg = new THREE.BufferGeometry();
    pg.setAttribute("position", new THREE.BufferAttribute(pts, 3)); pg.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
    grp.add(new THREE.Points(pg, pointsMaterial(U, MINT, 2.2 * DPR, false)));
  }

  // bronchial tree + tracheal rings
  const tree = new THREE.Mesh(mergeTubes(bronchialTree(rand, lungs)), treeMaterial(U));
  tree.renderOrder = 1; body.add(tree);
  const ringMat = new THREE.MeshStandardMaterial({ color: 0x24502c, emissive: LIME, emissiveIntensity: 0.22, roughness: 0.5 });
  const ringGeo = new THREE.TorusGeometry(0.094, 0.011, 6, 28);
  for (let y = 0.78; y < 1.95; y += 0.095) { const r = new THREE.Mesh(ringGeo, ringMat); r.rotation.x = Math.PI / 2; r.position.set(0, y, 0.05 + (y - 0.56) * 0.008); body.add(r); }

  // lesion (illustrative): spiculated mass in the right upper lobe
  const tumorPos = shape(-0.5, 0.45, 0.55, -1, new V3()).add(new V3(-0.92, -0.1, 0));
  const tg = new THREE.SphereGeometry(0.17, 64, 48), tp = tg.attributes.position, nv = new V3();
  const spikes = Array.from({ length: 11 }, () => new V3(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize());
  for (let i = 0; i < tp.count; i++) {
    nv.set(tp.getX(i), tp.getY(i), tp.getZ(i)).normalize();
    let b = 0; for (const s of spikes) b += Math.pow(Math.max(0, nv.dot(s)), 6);
    const r = 0.17 * (0.92 + 0.22 * b + 0.06 * Math.sin(9 * nv.x + 7 * nv.y) * Math.sin(8 * nv.z));  // rounded nodule, a few soft bumps
    tp.setXYZ(i, nv.x * r, nv.y * r, nv.z * r);
  }
  tg.computeVertexNormals();
  const tumorMat = new THREE.MeshPhysicalMaterial({ color: 0x8a1030, emissive: HOT, emissiveIntensity: 0.5, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.3 });
  const tumor = new THREE.Mesh(tg, tumorMat); tumor.position.copy(tumorPos); tumor.renderOrder = 1; body.add(tumor);
  const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), color: HOT, transparent: true, opacity: 0.75, blending: THREE.AdditiveBlending, depthWrite: false }));
  halo.scale.setScalar(1.15); halo.position.copy(tumorPos); body.add(halo);
  const hotLight = new THREE.PointLight(HOT, 2.2, 2.4); hotLight.position.copy(tumorPos); body.add(hotLight);

  // one thin pedestal ring
  const pad1 = new THREE.Mesh(new THREE.RingGeometry(1.75, 1.765, 128), new THREE.MeshBasicMaterial({ color: LIME, transparent: true, opacity: 0.35, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
  pad1.rotation.x = -Math.PI / 2; pad1.position.y = -1.76; scene.add(pad1);

  // post-processing: bloom; "pixel" mode swaps the render pass for a pixelated one
  const composer = new EffectComposer(renderer);
  const renderPass = new RenderPass(scene, camera);
  let pixelPass = null, mode = "holo";
  const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.45, 0.45, 0.3);
  composer.addPass(renderPass); composer.addPass(bloom); composer.addPass(new OutputPass());

  // ----------------------------------------------------------------------------------------- interaction
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const ptr = { in: false, dirty: false }, drag = { on: false, x: 0, yaw: 0, vel: 0, moved: 0 }, tilt = { x: 0, y: 0, tx: 0, ty: 0 };
  const press = { x: 0, v: 0, target: 0 }, kick = { x: 0, v: 0 };
  let hoverTarget = 0, tumorHover = false;
  const shocks = [];

  const setNdc = (e) => { const r = canvas.getBoundingClientRect(); ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); };
  canvas.addEventListener("pointermove", (e) => {
    setNdc(e); ptr.in = true; ptr.dirty = true;
    tilt.tx = ndc.y; tilt.ty = ndc.x;
    if (drag.on) { const dx = e.clientX - drag.x; drag.x = e.clientX; drag.vel = dx * 0.006; drag.yaw += drag.vel; drag.moved += Math.abs(dx); }
  });
  canvas.addEventListener("pointerleave", () => { ptr.in = false; hoverTarget = 0; tilt.tx = tilt.ty = 0; tumorHover = false; });
  canvas.addEventListener("pointerdown", (e) => {
    setNdc(e); drag.on = true; drag.x = e.clientX; drag.moved = 0; drag.vel = 0;
    canvas.setPointerCapture(e.pointerId);
    pick(); if (hoverTarget) press.target = 1;
  });
  const release = () => {
    if (!drag.on) return;
    drag.on = false; press.target = 0;
    if (drag.moved < 6 && hoverTarget) { kick.v += 2.6; shock(U.uPointer.value); }  // a click, not a drag
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);

  function pick() {
    ray.setFromCamera(ndc, camera);
    tumorHover = ray.intersectObject(tumor, false).length > 0;
    const hit = ray.intersectObjects(pickables, false)[0];
    if (hit) { U.uPointer.value.copy(hit.point); hoverTarget = 1; } else hoverTarget = tumorHover ? 1 : 0;
  }

  const shockGeo = new THREE.RingGeometry(0.9, 1, 48);
  function shock(at) {
    const m = new THREE.Mesh(shockGeo, new THREE.MeshBasicMaterial({ color: LIME, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
    m.position.copy(at); m.quaternion.copy(camera.quaternion); m.scale.setScalar(0.05); scene.add(m); shocks.push({ m, t: 0 });
  }

  // ----------------------------------------------------------------------------------------- loop
  let raf = 0, last = 0, t = 0, active = false, visible = true;
  function frame(now) {
    raf = requestAnimationFrame(frame);
    const dt = Math.min(0.05, (now - (last || now)) / 1000); last = now; t += dt;
    U.uTime.value = t;
    if (ptr.dirty && ptr.in) { pick(); ptr.dirty = false; }
    U.uHover.value += (hoverTarget - U.uHover.value) * Math.min(1, dt * 8);
    // springs: the touch dent wobbles back, the click pulse overshoots and settles
    press.v += (press.target - press.x) * 180 * dt; press.v *= Math.exp(-10 * dt); press.x += press.v * dt;
    kick.v += -kick.x * 60 * dt; kick.v *= Math.exp(-4 * dt); kick.x += kick.v * dt;
    U.uPress.value = press.x;
    const breath = 1 + (reduced ? 0.008 : 0.02) * Math.sin(t * 1.55) + kick.x * 0.06;
    body.scale.set(breath, 1 + (breath - 1) * 0.5, breath);
    if (!drag.on) { drag.yaw += drag.vel; drag.vel *= Math.pow(0.05, dt); }
    tilt.x += (tilt.tx - tilt.x) * Math.min(1, dt * 3); tilt.y += (tilt.ty - tilt.y) * Math.min(1, dt * 3);
    root.rotation.set(0.06 - tilt.x * 0.22, (reduced ? 0 : Math.sin(t * 0.22) * 0.5) + drag.yaw + tilt.y * 0.4, 0);
    // lesion
    const beat = 0.5 + 0.5 * Math.sin(t * 3.2);
    tumorMat.emissiveIntensity = 0.35 + 0.35 * beat + (tumorHover ? 0.6 : 0);  // low enough to keep its shading
    halo.material.opacity = 0.3 + 0.25 * beat + (tumorHover ? 0.3 : 0);
    hotLight.intensity = 1.6 + 1.4 * beat;
    for (let i = shocks.length - 1; i >= 0; i--) {
      const s = shocks[i]; s.t += dt; const p = s.t / 0.9;
      s.m.scale.setScalar(0.05 + p * 1.3); s.m.material.opacity = 0.9 * (1 - p);
      if (p >= 1) { scene.remove(s.m); s.m.material.dispose(); shocks.splice(i, 1); }
    }
    composer.render(dt);
  }

  function resize() {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); composer.setSize(w, h); bloom.resolution.set(w, h);
    camera.aspect = w / h;
    camera.position.z = w / h < 0.9 ? 10 : w / h < 1.3 ? 8.2 : 6.9;
    const off = w > 1000 ? w * 0.2 : 0;                   // leave room for the text panel on wide screens
    camera.setViewOffset(w, h, -off, 0, w, h);
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize); ro.observe(stage); resize();

  const run = () => { const go = active && visible && !document.hidden; if (go && !raf) { last = 0; raf = requestAnimationFrame(frame); } else if (!go && raf) { cancelAnimationFrame(raf); raf = 0; } };
  const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; run(); }); io.observe(stage);
  document.addEventListener("visibilitychange", run);

  return {
    setActive(on) { active = !!on; run(); },
    setMode(m) {
      if (m === mode) return;
      mode = m;
      if (m === "pixel") {
        pixelPass = pixelPass || new RenderPixelatedPass(4, scene, camera, { normalEdgeStrength: 0.35, depthEdgeStrength: 0.45 });
        composer.removePass(renderPass); composer.insertPass(pixelPass, 0);
      } else { composer.removePass(pixelPass); composer.insertPass(renderPass, 0); }
      resize();
    },
    dispose() { cancelAnimationFrame(raf); raf = 0; ro.disconnect(); io.disconnect(); document.removeEventListener("visibilitychange", run); composer.dispose(); renderer.dispose(); },
  };
}
