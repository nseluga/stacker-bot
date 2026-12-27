// The reward crate in 3D, for the crate-opening screen (crate3d.js loads this and three.js only when that opens).
// It is crate-art.js's chest in the round: the same colours, straps, rivets, gems, crown and stars, flat cartoon shading,
// and an ink line drawn wherever two parts meet. Units are crate-art's (viewBox 64 x 56): X = x - 32, Y = 50 - y; the
// front is +z.
import * as THREE from "./vendor/three-0.188.0.min.js";
import { T } from "./crate-art.js";
THREE.ColorManagement.enabled = false;
const INK = "#2e2c33", V3 = THREE.Vector3;
const LOOT = { common: ["#ffd23f", "#e8b84a"], rare: ["#5ff0ff", "#a8ecff"], epic: ["#ff7ab8", "#5ff0ff"], legendary: ["#ff4d5e", "#fff3a8"] };
// The box's half width, half depth and height, the lid's height, and how far the straps and the band stand out.
const HW = 25.5, HD = 17, BOX = 23, LID = 19, STRAP = 1.2, BAND = 1.6, RIM = BOX + 2.5, L0 = RIM - 1;
const mix = (a, b, k) => "#" + new THREE.Color(a).lerp(new THREE.Color(b), k).getHexString();

// ---- geometry: grids whose normal is d/du x d/dv
function grids(list, tris = []) {
  const pos = [], idx = [];
  for (const [fn, nu, nv] of list) {
    const o = pos.length / 3;
    for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) pos.push(...fn(i / nu, j / nv));
    for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = o + i * (nv + 1) + j, b = a + nv + 1; idx.push(a, b, a + 1, b, b + 1, a + 1); }
  }
  for (const t of tris) { const o = pos.length / 3; for (const p of t) pos.push(...p); idx.push(o, o + 1, o + 2); }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx); g.computeVertexNormals();
  return g;
}
const sp = (c, p) => Math.abs(c) < 1e-9 ? 0 : Math.sign(c) * Math.abs(c) ** p;
const shape = (pts) => new THREE.Shape(pts.map(([x, y]) => new THREE.Vector2(x, y)));
const slab = (s, z0, z1) => { const g = new THREE.ExtrudeGeometry(s, { depth: z1 - z0, bevelEnabled: false, curveSegments: 10 }); g.translate(0, 0, z0); return g; };
const rrect = (w, h, r) => { const s = new THREE.Shape(), x = -w / 2, y = -h / 2; s.moveTo(x + r, y); s.lineTo(x + w - r, y); s.quadraticCurveTo(x + w, y, x + w, y + r); s.lineTo(x + w, y + h - r); s.quadraticCurveTo(x + w, y + h, x + w - r, y + h); s.lineTo(x + r, y + h); s.quadraticCurveTo(x, y + h, x, y + h - r); s.lineTo(x, y + r); s.quadraticCurveTo(x, y, x + r, y); return s; };
const kite = (r) => [[0, r], [-0.9 * r, 0.1 * r], [0, -r], [0.9 * r, 0.1 * r]];
const starShape = (r) => { const s = new THREE.Shape(); s.moveTo(0, r); s.quadraticCurveTo(0, 0, r, 0); s.quadraticCurveTo(0, 0, 0, -r); s.quadraticCurveTo(0, 0, -r, 0); s.quadraticCurveTo(0, 0, 0, r); return s; };

// ---- materials: one for colour, one that writes "which part am I" for the ink pass
const VERT = `varying vec3 vN; varying vec3 vP; varying vec3 vL; void main(){ vN = mat3(modelMatrix)*normal; vL = position; vec4 w = modelMatrix*vec4(position,1.); vP = w.xyz; gl_Position = projectionMatrix*viewMatrix*w; }`;
const FRAG = `varying vec3 vN; varying vec3 vP; varying vec3 vL; uniform vec3 hi, lo; uniform vec2 yr, planks; uniform int mode; uniform float shine, bulb;
void main(){
  vec3 n = normalize(vN)*(gl_FrontFacing?1.:-1.), L = normalize(vec3(-.42,.66,.62)), E = normalize(cameraPosition-vP), H = normalize(L+E);
  float k = clamp((vL.y-yr.x)/max(yr.y-yr.x,.001),0.,1.), d = dot(n,L), s = dot(n,H); vec3 c = mix(lo,hi,k), sh = vec3(.66,.58,.78);
  if (bulb > .5) { gl_FragColor = vec4(c,1.); return; }
  if (mode==0) { c *= mix(sh, vec3(1.), smoothstep(.17,.2,d)); c *= mix(vec3(.82,.78,.9), vec3(1.), smoothstep(-.34,-.31,d)); c = mix(c, vec3(1.), .5*shine*smoothstep(.965,.972,s)); }
  if (mode==1) { c *= mix(sh, vec3(1.06), smoothstep(-.45,.6,d)); c = mix(c, vec3(1.), .16*smoothstep(.55,1.,n.y)); c = mix(c, vec3(1.), .62*shine*smoothstep(.972,.984,s)); }
  if (mode==2) { c *= .62+.56*clamp(d*1.1,-.2,1.); c = mix(c, vec3(1.), .55*smoothstep(.93,.99,s)); }
  if (planks.x>0.) for (int i=0;i<2;i++) { float y = i==0?planks.x:planks.y; c = mix(c, vec3(.18,.172,.2), .28*(1.-smoothstep(.45,.7,abs(vL.y-y)))); }
  gl_FragColor = vec4(c,1.);
}`;
const IDF = `varying vec3 vN; uniform float id; void main(){ vec3 n = normalize(vN)*(gl_FrontFacing?1.:-1.); gl_FragColor = vec4(n*.5+.5, id/255.); }`;
const col = (c) => new THREE.Color(c);

// ---- one chest: { root, set(open 0..1, seconds) }
function makeChest(tier) {
  const p = T[tier], loot = LOOT[tier];
  const root = new THREE.Group(), lid = new THREE.Group(), inLid = new THREE.Group(), sky = new THREE.Group(), front = new THREE.Group(), floaters = [];
  lid.position.set(0, L0, -HD); inLid.position.set(0, -L0, HD); lid.add(inLid); root.add(lid, sky); // the lid turns about its back edge
  let n = 1;
  // cls: ink weight. 0 none, 1 jewel (1.3), 2 fittings (1.7), 3 the chest itself (2)
  function add(parent, geo, hi, lo, cls, o = {}) {
    geo.computeBoundingBox(); const b = geo.boundingBox, side = THREE.DoubleSide;
    const mat = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, side, uniforms: { hi: { value: col(hi) }, lo: { value: col(lo) }, yr: { value: new THREE.Vector2(...(o.yr ?? [b.min.y, b.max.y])) }, planks: { value: new THREE.Vector2(...(o.planks ?? [0, 0])) }, mode: { value: o.mode ?? 0 }, shine: { value: o.shine ?? 1 }, bulb: { value: o.bulb ? 1 : 0 } } });
    const idm = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: IDF, side, blending: THREE.NoBlending, uniforms: { id: { value: cls * 64 + (n = n % 62 + 1) } } });
    const g = new THREE.Group(), m = new THREE.Mesh(geo, mat), i = new THREE.Mesh(geo, idm); i.layers.set(1); g.add(m); if (cls || o.star) g.add(i); parent.add(g); return g;
  }
  const metal = (parent, geo, o) => add(parent, geo, p.m1, p.m2, 2, o);

  // the box: a rounded-rectangle loop, swept along a profile
  const loop = (o, y, a) => [(HW + o) * sp(Math.cos(a), 0.085), y, (HD + o) * sp(Math.sin(a), 0.085)];
  const sweep = (prof, seg = 1) => grids(prof.slice(1).map((q, i) => { const a = prof[i]; return [(u, w) => loop(a[0] + (q[0] - a[0]) * u, a[1] + (q[1] - a[1]) * u, w * Math.PI * 2), seg, 160]; }));
  add(root, sweep([[-10, 0], [-1, 0], [0, 1], [0, BOX]], 12), p.hi, p.lo, 3, { planks: [11.5, 5.5], yr: [0, BOX] });
  metal(root, sweep([[-1, BOX - 3], [BAND, BOX - 3], [BAND, RIM], [-3, RIM]]));
  add(root, sweep([[-3, RIM], [-3, BOX - 5]]), p.lining, p.lining, 2, { shine: 0 });
  add(root, grids([[(u, w) => loop(-3 - (HD - 3.5) * u, BOX - 4, w * Math.PI * 2), 1, 80]]), p.light, p.light, 2, { bulb: true });
  for (const [x, r, c] of [[-10, 3.2, 0], [0, 3.6, 1], [10, 3.2, 0]]) { const g = new THREE.SphereGeometry(r * 1.25, 24, 16); g.translate(x, BOX - 1.6, c ? -2 : 2); add(root, g, loot[c], loot[c], 1); }

  // the lid: its height over x is crate-art's own curve, and it domes front to back too
  const hTop = (x) => { const t = Math.sqrt(Math.max(0, 1 - Math.min(1, Math.abs(x) / HW))); return BOX + 7 + 12 * (2 * t - t * t) - L0; };
  const surf = (x, a) => [x, L0 + hTop(x) * sp(Math.sin(a), 0.72), HD * sp(Math.cos(a), 0.62)];
  const inside = (x, a, o = 0) => { const [, y, z] = surf(x, a); return [x * 0.9, L0 + (y - L0) * 0.86 - o * Math.sin(a), z * 0.86 - o * Math.cos(a)]; };
  const nrm = (x, a) => { const e = 0.01, d = (f, g) => new V3(...f).sub(new V3(...g)); const N = d(surf(x + e, a), surf(x - e, a)).cross(d(surf(x, a + e), surf(x, a - e))); return N.lengthSq() ? N.normalize() : new V3(0, 1, 0); };
  const onto = (x, a, o) => new V3(...surf(x, a)).addScaledVector(nrm(x, Math.min(Math.PI - 0.02, Math.max(0.02, a))), o).toArray();
  const ribbon = (Q, x1, x2, o, a0, a1, seg) => { const A = (w) => a0 + (a1 - a0) * w, X = (u) => x1 + (x2 - x1) * u;
    return grids([[(u, w) => Q(X(u), A(w), o), 4, seg], [(u, w) => Q(x1, A(w), -1 + (o + 1) * u), 1, seg], [(u, w) => Q(x2, A(u), -1 + (o + 1) * w), seg, 1]]); };
  const caps = [], lidYr = [L0, BOX + LID];
  for (const s of [1, -1]) for (let i = 0; i < 60; i++) { const a = surf(s * HW, i / 60 * Math.PI), b = surf(s * HW, (i + 1) / 60 * Math.PI), c = [s * HW, L0, 0]; caps.push(s > 0 ? [c, b, a] : [c, a, b]); }
  const X = (u) => -HW * Math.cos(u * Math.PI);
  add(inLid, grids([[(u, w) => surf(X(u), w * Math.PI), 60, 60]], caps), p.hi, p.lo, 3, { yr: lidYr });
  add(inLid, grids([[(u, w) => inside(X(u), w * Math.PI), 60, 60]]), mix(p.hi, p.lining, 0.3), mix(p.lo, p.lining, 0.3), 2, { shine: 0 });
  add(inLid, grids([[(u, w) => { const k = 1 - 0.13 * u, q = loop(0, 0, w * Math.PI * 2); return [q[0] * k, L0, q[2] * k]; }, 1, 160]]), p.lining, p.lining, 2, { shine: 0 }); // the rim, between the shell's two skins
  // straps: over the lid, down the front of the box (its back is a copy), and inside the lid
  for (const [x1, x2] of [[-19, -12], [12, 19]]) {
    metal(inLid, ribbon(onto, x1, x2, STRAP, 0, Math.PI, 60));
    metal(front, ribbon((x, y, o) => [x, y, HD + o], x1, x2, STRAP, 0.2, BOX - 2.5, 16));
    metal(inLid, ribbon(inside, x1, x2, 0.7, 0.05, Math.PI - 0.05, 40), { shine: 0 });
  }
  // rivets: crate-art's four on the straps, plus the tier's corner ones
  const riv = (x, y, on) => { const g = new THREE.SphereGeometry(1.15, 14, 10), c = on ? p.m2 : p.lo; g.scale(1, 1, 0.6); g.translate(x, y, HD + (on ? STRAP : 0.1)); add(front, g, mix(c, INK, 0.5), mix(c, INK, 0.62), 0); };
  for (const x of [-15.5, 15.5]) for (const y of [17, 6]) riv(x, y, true);
  const corners = { common: [], rare: [18, 4.5], epic: [4.5], legendary: [4.5, 18] }[tier];
  for (const y of corners) for (const x of [-21.5, 21.5]) riv(x, y, false);
  root.add(front); const back = front.clone(); back.rotation.y = Math.PI; root.add(back);

  // things that sit on the lid's face: find where crate-art's (x, Y) lands on the curved front
  function onLid(x, Y) { let a = 0.02, b = Math.PI / 2; for (let i = 0; i < 30; i++) { const m = (a + b) / 2; if (surf(x, m)[1] < Y) a = m; else b = m; } return { P: new V3(...surf(x, a)), N: nrm(x, a) }; }
  const mount = (x, Y) => { const g = new THREE.Group(), { P, N } = onLid(x, Y); g.position.copy(P); g.quaternion.setFromUnitVectors(new V3(0, 0, 1), N); inLid.add(g); return g; };
  function jewel(g, r, c) { // the diamond, with cut facets and a glint
    const z = r * 0.62, K = kite(r), top = K.map(([x, y]) => [x * 0.52, y * 0.52, z]), base = K.map(([x, y]) => [x, y, r * 0.12]), low = K.map(([x, y]) => [x, y, -1]), tris = [[top[0], top[1], top[2]], [top[0], top[2], top[3]]];
    for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; tris.push([base[i], base[j], top[i]], [base[j], top[j], top[i]], [low[i], low[j], base[i]], [low[j], base[j], base[i]]); }
    add(g, grids([], tris), mix(c, "#ffffff", 0.12), c, 1, { mode: 2 });
    const s = slab(rrect(r * 0.5 + 1, Math.max(0.9, r * 0.24), 0.4), 0, 0.15); s.rotateZ(0.93); s.translate(-r * 0.15, r * 0.285, z + 0.05); add(g, s, "#ffffff", "#ffffff", 0, { bulb: true });
  }
  const round = (g, r, c) => { const s = new THREE.SphereGeometry(r, 24, 16); s.scale(1, 1, 0.8); add(g, s, c, c, 1, { mode: 1 }); };
  const stroke = (pts, w, k) => { // a painted shine mark, lying on the lid
    const line = new THREE.CatmullRomCurve3(pts.map(([x, Y]) => { const { P, N } = onLid(x, Y); return P.addScaledVector(N, -0.15); })), c = mix(p.hi, "#ffffff", k), ends = [0, 1].map((e) => { const s = new THREE.SphereGeometry(w / 2, 10, 8); s.translate(...line.getPoint(e).toArray()); return s; });
    for (const g of [new THREE.TubeGeometry(line, 30, w / 2, 8), ...ends]) add(inLid, g, c, c, 0, { bulb: true });
  };
  const quad = (a, c, b) => Array.from({ length: 9 }, (_, i) => { const t = i / 8, s = 1 - t; return [s * s * a[0] + 2 * s * t * c[0] + t * t * b[0], s * s * a[1] + 2 * s * t * c[1] + t * t * b[1]]; });
  stroke(quad([-9.5, 34.4], [-7, 38.4], [-1, 39.6]), 2, 0.55);
  if (tier === "rare") stroke(quad([-8, 36], [0, 39], [8, 36]), 1.7, 0.75);
  const starAt = (x, y, r, c, z = 0, open = false) => { const g = add(sky, slab(starShape(r), -0.15, 0.15), c, c, 0, { bulb: true, star: true }); g.position.set(x - 32, 50 - y, z); floaters.push({ g, open, k: x * 7 + y }); };
  if (tier === "epic" || tier === "legendary") {
    const gy = tier === "legendary" ? 33.4 : 34;
    jewel(mount(0, gy), 5.15, tier === "epic" ? "#ff7ab8" : "#ff4d5e"); round(mount(-7.6, gy - 2), 2.45, "#5ff0ff"); round(mount(7.6, gy - 2), 2.45, "#ffd23f");
  }
  if (tier === "epic") { starAt(63, 6, 4.4, "#e9d2ff", -4); starAt(1, 10, 3.4, "#e9d2ff", 8); }
  if (tier === "legendary") {
    starAt(64, 5, 5, "#fff", -4); starAt(0, 9, 3.8, "#fff", 8); starAt(67, 42, 3.2, "#fff3a8", 12); starAt(-3, 38, 2.9, "#fff3a8", 12);
    // the crown: a ring of six points, the tall ones front and back; its back never dips below the front's valleys
    const y0 = BOX + LID - 1, hAt = (w) => { const q = (w * 6) % 1, tall = (Math.round(w * 6) % 6) % 3 === 0 ? 8 : 6, dip = w > 0.2 && w < 0.8 ? 4.6 : 2.6; return dip + (tall - dip) * Math.abs(1 - 2 * q); };
    const wall = (r) => (u, w) => { const a = w * Math.PI * 2 + Math.PI / 2, h = u * hAt(w), R = r + 0.12 * h; return [R * Math.cos(a), y0 + h, R * Math.sin(a) * 0.85]; };
    add(inLid, grids([[(u, w) => wall(6.9)(1 - u, w), 1, 48]]), mix(p.m2, p.lining, 0.35), mix(p.m2, p.lining, 0.6), 1, { shine: 0 });
    add(inLid, grids([[wall(7.9), 1, 48], [(u, w) => { const a = wall(7.9)(1, w), b = wall(6.9)(1, w); return a.map((q, i) => q + (b[i] - q) * u); }, 1, 48]]), p.m1, p.m2, 1);
  }
  // the lock, fixed to the box
  const lk = new THREE.Group(); lk.position.set(0, BOX - 5.2, HD + BAND - 0.6); lk.scale.setScalar(1.05); root.add(lk);
  metal(lk, slab(rrect(12, 13.4, 2.6), 0, 2));
  const face = new THREE.Group(); face.position.set(0, tier === "common" ? 1.7 : -0.3, 2); lk.add(face);
  if (tier === "common") { const c = new THREE.CircleGeometry(1.9, 24); c.translate(0, 0, 0.1); add(face, c, INK, INK, 0, { bulb: true }); add(face, slab(shape([[-1, -1], [1, -1], [1.8, -5], [-1.8, -5]]), 0, 0.1), INK, INK, 0, { bulb: true }); }
  else jewel(face, tier === "legendary" ? 4.4 : 3.6, tier === "legendary" ? "#ff4d5e" : "#5ff0ff");

  // open: rays and white stars
  const rays = new THREE.Group(); rays.position.set(0, BOX - 2, 0); root.add(rays);
  const rm = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, uniforms: { c: { value: col(p.light) }, k: { value: 0 } }, vertexShader: `varying float y; void main(){ y = position.y/34.; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }`, fragmentShader: `varying float y; uniform vec3 c; uniform float k; void main(){ gl_FragColor = vec4(c, .72*k*(1.-smoothstep(0.,1.,y))); }` });
  for (const [a, b] of [[-5, 5], [-21, -10], [10, 21], [-36, -28], [28, 36]]) rays.add(new THREE.Mesh(new THREE.ShapeGeometry(shape([[a * 0.35 - 1, 0], [b * 0.35 + 1, 0], [b, 34], [a, 34]])), rm));
  for (const [x, y, r] of [[14, 10, 3.4], [50, 6, 4], [33, -4, 2.8], [66, 16, 3], [-2, 16, 3]]) starAt(x, y, r, "#fff", 12, true);
  // ground shadow
  const sh = new THREE.Mesh(new THREE.PlaneGeometry(HW * 3, HD * 3.4), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, vertexShader: `varying vec2 u; void main(){ u = uv*2.-1.; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }`, fragmentShader: `varying vec2 u; void main(){ gl_FragColor = vec4(.05,.04,.08,.5*(1.-smoothstep(.45,.95,length(u)))); }` }));
  sh.rotation.x = -Math.PI / 2; sh.position.y = -0.4; root.add(sh);
  return { root, set(open, t) {
    lid.rotation.x = -1.85 * open; rays.visible = open > 0.05; rm.uniforms.k.value = Math.min(1, open) * (0.85 + 0.15 * Math.sin(t * 3)); rays.quaternion.copy(root.quaternion).invert();
    for (const f of floaters) { const on = f.open ? Math.min(1, Math.max(0, open * 1.6 - 0.6)) : 1; f.g.visible = on > 0; f.g.scale.setScalar(Math.max(0.01, on * (0.85 + 0.2 * Math.sin(t * 2.2 + f.k)))); } sky.quaternion.copy(root.quaternion).invert();
  } };
}

// ---- drawing: colour, part ids, then an ink line of the right weight wherever two parts meet
const DIST = 208, FOV = 25;
const PX = (h) => h / (2 * DIST * Math.tan(FOV * Math.PI / 360)); // pixels per crate-art unit
function makePainter() {
  const r = new THREE.WebGLRenderer({ alpha: true, antialias: false, premultipliedAlpha: true }); r.outputColorSpace = THREE.LinearSRGBColorSpace; r.setPixelRatio(1); r.autoClear = true; r.setClearColor(0, 0);
  const cam = new THREE.PerspectiveCamera(FOV, 1, 10, 400), scene = new THREE.Scene(), near = { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter };
  const cRT = new THREE.WebGLRenderTarget(8, 8, { samples: 4 }), iRT = new THREE.WebGLRenderTarget(8, 8, near), eRT = new THREE.WebGLRenderTarget(8, 8, { ...near, depthBuffer: false }), hRT = new THREE.WebGLRenderTarget(8, 8, { ...near, depthBuffer: false });
  const fs = new THREE.Scene(), quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)); quad.frustumCulled = false; fs.add(quad); const fc = new THREE.Camera();
  const pass = (frag, uniforms) => new THREE.ShaderMaterial({ vertexShader: `void main(){ gl_Position = vec4(position.xy,0.,1.); }`, fragmentShader: frag, uniforms, blending: THREE.NoBlending, depthTest: false, depthWrite: false });
  const u = { ids: { value: iRT.texture }, edge: { value: eRT.texture }, hz: { value: hRT.texture }, colr: { value: cRT.texture }, px: { value: 1 } };
  const E = pass(`uniform sampler2D ids; float W(float c){ return c<.5?0.:c<1.5?1.15:c<2.5?1.4:1.8; }
    float ed(vec4 a, vec4 b){ float ia=floor(a.a*255.+.5), ib=floor(b.a*255.+.5), ca=floor(ia/64.), cb=floor(ib/64.);
      if (ia==ib) return ia>.5 && ca>1.5 && ca<2.5 && dot(a.rgb*2.-1.,b.rgb*2.-1.)<.5 ? 1.5 : 0.;
      if (ia<.5) return W(cb); if (ib<.5) return W(ca); return min(W(ca),W(cb)); }
    void main(){ ivec2 p=ivec2(gl_FragCoord.xy); vec4 a=texelFetch(ids,p,0); gl_FragColor=vec4(max(ed(a,texelFetch(ids,p+ivec2(1,0),0)),ed(a,texelFetch(ids,p+ivec2(0,1),0)))/4.,0.,0.,1.); }`, { ids: u.ids });
  const Hz = pass(`uniform sampler2D edge; uniform float px; void main(){ ivec2 p=ivec2(gl_FragCoord.xy); float best=99.; vec2 o=vec2(1.,0.); for(int i=-16;i<=16;i++){ float w=texelFetch(edge,p+ivec2(i,0),0).r*4.; if(w>0.){ float d=abs(float(i))-w*.5*px; if(d<best){best=d;o=vec2(abs(float(i))/255.,w/4.);} } } gl_FragColor=vec4(o,0.,1.); }`, { edge: u.edge, px: u.px });
  const Vt = pass(`uniform sampler2D hz, colr; uniform float px; void main(){ ivec2 p=ivec2(gl_FragCoord.xy); float best=99.; for(int i=-16;i<=16;i++){ vec2 s=texelFetch(hz,p+ivec2(0,i),0).rg; if(s.g>0.) best=min(best,length(vec2(s.r*255.,float(i)))-s.g*4.*.5*px); } float k=1.-smoothstep(-.8,.8,best); vec4 c=texelFetch(colr,p,0); gl_FragColor=mix(c,vec4(.18,.172,.2,1.),k); }`, { hz: u.hz, colr: u.colr, px: u.px });
  const draw = (m, t) => { quad.material = m; r.setRenderTarget(t); r.render(fs, fc); };
  // draw a chest onto a 2D canvas, turned by yaw and pitch
  const paint = (canvas, chest, { yaw, pitch, open, t, squash = 0 }) => {
    const CY = 21 + 4 * open; // looks a little higher once the lid is up
    const w = canvas.width, h = canvas.height; if (r.getContext().isContextLost()) throw new Error("WebGL context lost"); const s = r.getSize(new THREE.Vector2());
    if (s.x !== w || s.y !== h) { r.setSize(w, h, false); for (const x of [cRT, iRT, eRT, hRT]) x.setSize(w, h); }
    cam.aspect = w / h; cam.position.set(0, CY + DIST * Math.sin(pitch), DIST * Math.cos(pitch)); cam.lookAt(0, CY, 0); cam.updateProjectionMatrix(); u.px.value = Math.min(16, PX(h));
    chest.root.rotation.y = yaw; chest.root.scale.set(1 + squash * 0.5, 1 - squash, 1 + squash * 0.5); chest.set(open, t);
    scene.clear(); scene.add(chest.root);
    cam.layers.set(0); r.setRenderTarget(cRT); r.render(scene, cam); cam.layers.set(1); r.setRenderTarget(iRT); r.render(scene, cam);
    draw(E, eRT); draw(Hz, hRT); draw(Vt, null);
    canvas.getContext("2d").drawImage(r.domElement, 0, 0);
  };
  return Object.assign(paint, { lost: () => r.getContext().isContextLost() });
}

// ---- on the page: a canvas over the flat crate in `box` (.cvcrate), which stays underneath to hold the space
const chests = {}, calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
let painter;
const drop = () => { painter = null; for (const k in chests) delete chests[k]; };
export function mount(box, tier) {
  if (painter?.lost()) drop(); // the phone took the graphics back since the last crate: start over, or every crate from here on is flat
  painter ??= makePainter();
  const chest = (chests[tier] ??= makeChest(tier)), c = document.createElement("canvas"), g = c.getContext("2d"), S = (c.width = c.height = Math.round(400 * Math.min(devicePixelRatio, 2)));
  let o = 0, vel = 0, open = false, yaw = calm() ? -0.45 : null, pitch = 0.3, last = performance.now(), now = 0, drag = null, turned = false;
  const done = new AbortController(), on = (k, fn) => box.addEventListener(k, fn, { signal: done.signal });
  function draw(ms) {
    const dt = Math.min(0.033, (ms - last) / 1000), t = calm() ? 0 : ms / 1000; last = ms;
    if (calm()) o = open ? 1 : 0;
    else { vel += ((open ? 1 : 0) - o) * 170 * dt - vel * 13 * dt; o += vel * dt; }
    if (open && yaw !== null) { const f = calm() ? 1 : 1 - Math.exp(-14 * dt); yaw = Math.atan2(Math.sin(yaw), Math.cos(yaw)); yaw += (Math.max(-0.5, Math.min(0.5, yaw)) - yaw) * f; pitch += (0.3 - pitch) * f; } // turned by hand: it faces you to open, so the lid has room
    now = yaw ?? 0.55 * Math.sin(ms * 0.0007 - 0.9);
    g.clearRect(0, 0, S, S);
    const glow = tier === "legendary" ? 1 : Math.min(1, o), L = T[tier].light;
    if (glow > 0) { const G = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, Math.min(S / 2, 40 * PX(S))); G.addColorStop(0, L + "f2"); G.addColorStop(0.55, L + "66"); G.addColorStop(1, L + "00"); g.globalAlpha = glow; g.fillStyle = G; g.fillRect(0, 0, S, S); g.globalAlpha = 1; }
    painter(c, chest, { yaw: now, pitch, open: o, t, squash: Math.max(-0.08, Math.min(0.08, -vel * 0.012)) });
  }
  function frame(ms) {
    if (!c.isConnected || box.closest("[hidden]")) return done.abort(); // the reel has taken its place, or the screen closed
    try { draw(ms); } catch { drop(); box.classList.remove("in3d"); done.abort(); return c.remove(); } // the phone took the graphics back: the flat crate again
    requestAnimationFrame(frame);
  }
  draw(last); // before it shows, so a phone that cannot draw it keeps the flat crate
  box.append(c); box.classList.add("in3d"); requestAnimationFrame(frame);
  // Drag to turn it. A drag is not a tap, so it does not open the crate. The crate button hears it, not the canvas, which is
  // wider than the button (room for the lid) and lets every tap through (locker.css).
  if (box.tabIndex < 0) return () => { open = true; }; // a friend's crate, only watched
  on("pointerdown", (e) => { if (open) return; drag = { x: e.clientX, y: e.clientY }; turned = false; box.setPointerCapture(e.pointerId); });
  on("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!turned && Math.hypot(dx, dy) < 8) return;
    yaw = (turned ? yaw : now) + dx * 0.011; pitch = Math.min(0.85, Math.max(0, pitch + dy * 0.006)); turned = true; drag = { x: e.clientX, y: e.clientY };
  });
  for (const k of ["pointerup", "pointercancel"]) on(k, () => { drag = null; });
  on("click", (e) => { if (turned && e.detail) e.stopPropagation(); turned = false; });
  return () => { open = true; };
}
