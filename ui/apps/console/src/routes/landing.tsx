import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import * as THREE from "three";

/* ── Heterogeneous device list (Act 1/2 + mobile SVG) ── */
interface DeviceSpec {
  label: string;
  // Target mesh position on a sphere (Act 2 end-state), in normalized [-1, 1] units.
  tx: number;
  ty: number;
  tz: number;
  // Scattered start position (Act 1), normalized.
  sx: number;
  sy: number;
  sz: number;
}

const DEVICES: DeviceSpec[] = [
  { label: "A100",       tx:  1.6, ty:  0.4, tz:  0.2, sx: -2.8, sy:  1.2, sz: -1.4 },
  { label: "RTX 4090",   tx: -1.5, ty:  0.6, tz:  0.5, sx:  2.4, sy:  1.5, sz:  0.8 },
  { label: "MacBook",    tx:  0.2, ty:  1.5, tz: -0.3, sx: -1.6, sy: -2.1, sz:  1.2 },
  { label: "M2 Ultra",   tx: -0.3, ty: -1.5, tz:  0.4, sx:  2.9, sy: -1.4, sz: -0.7 },
  { label: "RTX 3090",   tx:  1.2, ty: -0.8, tz: -0.7, sx: -2.3, sy:  0.2, sz:  1.6 },
  { label: "M4 Max",     tx: -1.3, ty: -0.7, tz: -0.4, sx:  1.8, sy:  2.3, sz: -1.5 },
  { label: "V100",       tx:  0.6, ty:  0.9, tz:  1.2, sx: -2.6, sy: -1.8, sz:  0.4 },
  { label: "H100",       tx: -0.5, ty:  1.1, tz:  1.0, sx:  2.1, sy: -0.9, sz:  1.8 },
  { label: "RX 7900",    tx:  0.8, ty: -1.1, tz:  0.9, sx: -1.4, sy:  2.6, sz: -0.3 },
  { label: "Gaming Rig", tx: -0.9, ty: -0.3, tz:  1.4, sx:  2.7, sy:  0.6, sz:  1.1 },
  { label: "iPhone",     tx:  1.1, ty:  0.2, tz: -1.2, sx: -2.0, sy: -2.2, sz: -1.7 },
  { label: "Android",    tx: -1.1, ty:  0.3, tz: -1.1, sx:  1.3, sy:  0.8, sz: -2.0 },
];

// Links between target node indices — edges of the assembled mesh.
const MESH_EDGES: [number, number][] = [
  [0, 1], [0, 2], [0, 4], [0, 6],
  [1, 3], [1, 5], [1, 7], [1, 9],
  [2, 7], [2, 10], [3, 4], [3, 5],
  [4, 6], [5, 8], [6, 9], [7, 11],
  [8, 10], [9, 11], [10, 11], [2, 6],
];

/* ── Three.js hero scene for Acts 1 & 2 ── */
function useHeroScene(
  canvasRef: React.RefObject<HTMLCanvasElement>,
  progressRef: React.MutableRefObject<number>,
  enabled: boolean,
) {
  useEffect(() => {
    if (!enabled) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      55,
      window.innerWidth / window.innerHeight,
      0.1,
      120,
    );
    camera.position.set(0, 0, 7);

    const renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    renderer.setClearColor(0x000000, 0);

    const ACCENT = new THREE.Color("#5ce0c8");
    const ACCENT_BRIGHT = new THREE.Color("#7af2dc");
    const EDGE_COL = new THREE.Color("#36b5a0");

    // Nodes — bright teal spheres.
    const nodeGeom = new THREE.SphereGeometry(0.075, 18, 18);
    const nodes: THREE.Mesh[] = DEVICES.map(() => {
      const m = new THREE.Mesh(
        nodeGeom,
        new THREE.MeshBasicMaterial({
          color: ACCENT.clone(),
          transparent: true,
          opacity: 0.95,
        }),
      );
      scene.add(m);
      return m;
    });

    // Halos — soft additive glow around each node.
    const haloGeom = new THREE.SphereGeometry(0.26, 16, 16);
    const halos: THREE.Mesh[] = DEVICES.map(() => {
      const m = new THREE.Mesh(
        haloGeom,
        new THREE.MeshBasicMaterial({
          color: EDGE_COL.clone(),
          transparent: true,
          opacity: 0.14,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      scene.add(m);
      return m;
    });

    // Per-node activation (firing events bump this; it decays each frame).
    const activations: number[] = DEVICES.map(() => 0);

    // Per-node orbital float parameters (organic drift instead of raw sin noise).
    const orbit = DEVICES.map((_, i) => ({
      rx: 0.03 + (i % 3) * 0.018,
      ry: 0.035 + ((i + 1) % 3) * 0.02,
      rz: 0.022 + ((i + 2) % 3) * 0.014,
      wx: 0.4 + ((i * 0.13) % 0.6),
      wy: 0.35 + ((i * 0.17) % 0.7),
      wz: 0.28 + ((i * 0.11) % 0.5),
      px: i * 0.7,
      py: i * 1.1,
      pz: i * 0.5,
    }));

    // Hub — bright core + expanding ring pulses.
    const hub = new THREE.Mesh(
      new THREE.SphereGeometry(0.13, 18, 18),
      new THREE.MeshBasicMaterial({
        color: ACCENT_BRIGHT.clone(),
        transparent: true,
        opacity: 0,
      }),
    );
    scene.add(hub);

    // Curved edges — each drawn as a quadratic Bézier sampled at EDGE_SEGMENTS.
    const EDGE_SEGMENTS = 28;
    interface EdgeState {
      line: THREE.Line;
      a: number;
      b: number;
      offsetDir: THREE.Vector3;
      phase: number;
      speed: number;
      flash: number;
      curve: THREE.Vector3[];
    }
    const edges: EdgeState[] = MESH_EDGES.map(([a, b], i) => {
      const g = new THREE.BufferGeometry();
      const positions = new Float32Array(EDGE_SEGMENTS * 3);
      g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const line = new THREE.Line(
        g,
        new THREE.LineBasicMaterial({
          color: EDGE_COL.clone(),
          transparent: true,
          opacity: 0.2,
        }),
      );
      scene.add(line);
      const ang = (i * 1.71) % (Math.PI * 2);
      const offsetDir = new THREE.Vector3(
        Math.cos(ang) * 0.28,
        Math.sin(ang) * 0.28,
        Math.sin(ang * 2.0) * 0.18,
      );
      const curve: THREE.Vector3[] = [];
      for (let s = 0; s < EDGE_SEGMENTS; s++) curve.push(new THREE.Vector3());
      return {
        line,
        a,
        b,
        offsetDir,
        phase: (i * 0.31) % 1,
        speed: 0.14 + (i % 7) * 0.022,
        flash: 0,
        curve,
      };
    });

    // Packet comet trails — TRAIL_LEN points per edge, brightest at the head.
    const TRAIL_LEN = 7;
    const totalTrail = MESH_EDGES.length * TRAIL_LEN;
    const trailGeom = new THREE.BufferGeometry();
    const trailPos = new Float32Array(totalTrail * 3);
    const trailCol = new Float32Array(totalTrail * 3);
    trailGeom.setAttribute("position", new THREE.BufferAttribute(trailPos, 3));
    trailGeom.setAttribute("color", new THREE.BufferAttribute(trailCol, 3));
    const trailMat = new THREE.PointsMaterial({
      size: 0.1,
      sizeAttenuation: true,
      transparent: true,
      opacity: 1,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const trails = new THREE.Points(trailGeom, trailMat);
    scene.add(trails);

    // Background star field — distant twinkle for depth.
    const STAR_COUNT = 480;
    const starGeom = new THREE.BufferGeometry();
    const starPos = new Float32Array(STAR_COUNT * 3);
    for (let i = 0; i < STAR_COUNT; i++) {
      const r = 14 + Math.random() * 10;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      starPos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta) * 0.65;
      starPos[i * 3 + 2] = r * Math.cos(phi) - 6;
    }
    starGeom.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({
      color: ACCENT.clone(),
      size: 0.017,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.45,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const stars = new THREE.Points(starGeom, starMat);
    scene.add(stars);

    // Dust — mid-field drift.
    const dustCount = 140;
    const dustGeom = new THREE.BufferGeometry();
    const dustPos = new Float32Array(dustCount * 3);
    for (let i = 0; i < dustCount; i++) {
      dustPos[i * 3] = (Math.random() - 0.5) * 10;
      dustPos[i * 3 + 1] = (Math.random() - 0.5) * 6;
      dustPos[i * 3 + 2] = (Math.random() - 0.5) * 6;
    }
    dustGeom.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
    const dust = new THREE.Points(
      dustGeom,
      new THREE.PointsMaterial({
        color: EDGE_COL.clone(),
        size: 0.02,
        sizeAttenuation: true,
        transparent: true,
        opacity: 0.3,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    scene.add(dust);

    // Event scheduler.
    let nextFire = 1.0;

    function onResize() {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight, false);
    }
    window.addEventListener("resize", onResize);

    const curA = new THREE.Vector3();
    const curB = new THREE.Vector3();
    const curC = new THREE.Vector3();
    const curMid = new THREE.Vector3();
    const curOut = new THREE.Vector3();
    let raf = 0;
    const start = performance.now();

    function evalBezier(
      a: THREE.Vector3,
      b: THREE.Vector3,
      c: THREE.Vector3,
      u: number,
      out: THREE.Vector3,
    ): void {
      const mu = 1 - u;
      out.x = mu * mu * a.x + 2 * mu * u * c.x + u * u * b.x;
      out.y = mu * mu * a.y + 2 * mu * u * c.y + u * u * b.y;
      out.z = mu * mu * a.z + 2 * mu * u * c.z + u * u * b.z;
    }

    function frame(now: number) {
      const t = (now - start) / 1000;
      const p = Math.max(0, Math.min(1, progressRef.current));
      // Keep nodes mostly in their wide "scatter" positions so the mesh spans
      // the viewport; scroll gently tightens it toward the hub.
      const baseline = 0.3;
      const settled = baseline + (1 - baseline) * (p * p * (3 - 2 * p));
      const SPREAD = 1.55;

      // Firing events — random node activates, connected edges flash.
      if (t > nextFire) {
        const idx = Math.floor(Math.random() * DEVICES.length);
        activations[idx] = Math.max(activations[idx], 1);
        for (const e of edges) {
          if (e.a === idx || e.b === idx) e.flash = Math.max(e.flash, 1);
        }
        nextFire = t + 0.8 + Math.random() * 1.4;
      }
      for (let i = 0; i < activations.length; i++) activations[i] *= 0.94;
      for (const e of edges) e.flash *= 0.93;

      // Node positions — scatter → target lerp + orbital drift + activation bloom.
      DEVICES.forEach((d, i) => {
        const o = orbit[i];
        const ox = Math.cos(t * o.wx + o.px) * o.rx;
        const oy = Math.sin(t * o.wy + o.py) * o.ry;
        const oz = Math.cos(t * o.wz + o.pz) * o.rz;
        const x = (d.sx + (d.tx - d.sx) * settled) * SPREAD + ox;
        const y = (d.sy + (d.ty - d.sy) * settled) * SPREAD + oy;
        const z = (d.sz + (d.tz - d.sz) * settled) + oz;
        nodes[i].position.set(x, y, z);
        halos[i].position.set(x, y, z);

        const act = activations[i];
        const nMat = nodes[i].material as THREE.MeshBasicMaterial;
        nMat.opacity = Math.min(
          1,
          0.85 + 0.1 * Math.sin(t * 1.3 + i * 0.6) + 0.3 * act,
        );
        nMat.color.copy(ACCENT).lerp(ACCENT_BRIGHT, act);
        nodes[i].scale.setScalar(1 + 0.5 * act);

        const haloScale = 1 + 0.22 * Math.sin(t * 1.0 + i * 0.9) + 0.9 * act;
        halos[i].scale.setScalar(haloScale);
        const hMat = halos[i].material as THREE.MeshBasicMaterial;
        hMat.opacity =
          0.09 + 0.07 * (0.5 + 0.5 * Math.sin(t * 1.0 + i * 0.9)) + 0.45 * act;
      });

      // Edges — sample Bézier curves, modulate with flash.
      for (const e of edges) {
        const a = nodes[e.a].position;
        const b = nodes[e.b].position;
        curA.copy(a);
        curB.copy(b);
        curMid.addVectors(a, b).multiplyScalar(0.5);
        curC.copy(curMid).add(e.offsetDir);
        curC.x += Math.sin(t * 0.7 + e.phase * 6) * 0.04;
        curC.y += Math.cos(t * 0.6 + e.phase * 4) * 0.04;

        const positions = e.line.geometry.attributes
          .position as THREE.BufferAttribute;
        for (let s = 0; s < EDGE_SEGMENTS; s++) {
          const u = s / (EDGE_SEGMENTS - 1);
          evalBezier(curA, curB, curC, u, curOut);
          positions.setXYZ(s, curOut.x, curOut.y, curOut.z);
          e.curve[s].copy(curOut);
        }
        positions.needsUpdate = true;

        const mat = e.line.material as THREE.LineBasicMaterial;
        mat.opacity = Math.min(1, 0.14 + 0.1 * settled + 0.7 * e.flash);
        mat.color.copy(EDGE_COL).lerp(ACCENT_BRIGHT, e.flash);
      }

      // Packet comet trails — head at u=frac, tail trailing behind along the curve.
      const TRAIL_SPACING = 0.05;
      for (let ei = 0; ei < edges.length; ei++) {
        const e = edges[ei];
        const headU = (t * e.speed + e.phase) % 1;
        for (let k = 0; k < TRAIL_LEN; k++) {
          const u = headU - k * TRAIL_SPACING;
          const base = (ei * TRAIL_LEN + k) * 3;
          if (u < 0 || u > 1) {
            trailPos[base] = 999;
            trailPos[base + 1] = 999;
            trailPos[base + 2] = 999;
            trailCol[base] = 0;
            trailCol[base + 1] = 0;
            trailCol[base + 2] = 0;
            continue;
          }
          const segF = u * (EDGE_SEGMENTS - 1);
          const s0 = Math.floor(segF);
          const s1 = Math.min(EDGE_SEGMENTS - 1, s0 + 1);
          const f = segF - s0;
          const p0 = e.curve[s0];
          const p1 = e.curve[s1];
          trailPos[base] = p0.x + (p1.x - p0.x) * f;
          trailPos[base + 1] = p0.y + (p1.y - p0.y) * f;
          trailPos[base + 2] = p0.z + (p1.z - p0.z) * f;
          const decay = Math.pow(1 - k / TRAIL_LEN, 2);
          const boost = 0.55 + 0.45 * e.flash;
          const br = decay * boost * (0.55 + 0.45 * settled);
          trailCol[base] = br * 0.65;
          trailCol[base + 1] = br * 1.0;
          trailCol[base + 2] = br * 0.92;
        }
      }
      (trailGeom.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      (trailGeom.attributes.color as THREE.BufferAttribute).needsUpdate = true;

      // Hub core.
      (hub.material as THREE.MeshBasicMaterial).opacity = 0.85 * settled;
      hub.scale.setScalar(0.85 + 0.18 * Math.sin(t * 1.9));

      // Background ambience.
      stars.rotation.y = t * 0.012;
      stars.rotation.x = Math.sin(t * 0.05) * 0.04;
      starMat.opacity = 0.38 + 0.12 * Math.sin(t * 0.6);
      dust.rotation.y = t * 0.02;

      // Camera + scene motion (kept identical to prior behavior).
      camera.position.z = 6 - settled * 0.6;
      scene.rotation.y = Math.sin(t * 0.12) * 0.2 + settled * t * 0.03;
      scene.rotation.x = Math.sin(t * 0.16) * 0.06;

      renderer.render(scene, camera);
      raf = requestAnimationFrame(frame);
    }
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      nodes.forEach((n) => (n.material as THREE.Material).dispose());
      halos.forEach((h) => (h.material as THREE.Material).dispose());
      nodeGeom.dispose();
      haloGeom.dispose();
      edges.forEach((e) => {
        e.line.geometry.dispose();
        (e.line.material as THREE.Material).dispose();
      });
      dustGeom.dispose();
      (dust.material as THREE.Material).dispose();
      trailGeom.dispose();
      trailMat.dispose();
      starGeom.dispose();
      starMat.dispose();
      hub.geometry.dispose();
      (hub.material as THREE.Material).dispose();
      renderer.dispose();
    };
  }, [canvasRef, progressRef, enabled]);
}

/* ── Static SVG mesh for mobile fallback ── */
function StaticMeshSvg() {
  const cx = 200;
  const cy = 200;
  const pts = DEVICES.map((d) => ({
    x: cx + d.tx * 90,
    y: cy + d.ty * 90,
    label: d.label,
  }));
  return (
    <svg viewBox="0 0 400 400" className="mesh-static">
      {MESH_EDGES.map(([a, b], i) => (
        <line
          key={`ms-e${i}`}
          x1={pts[a].x}
          y1={pts[a].y}
          x2={pts[b].x}
          y2={pts[b].y}
          className="mesh-static-edge"
        />
      ))}
      <circle cx={cx} cy={cy} r={6} className="mesh-static-hub" />
      {pts.map((p, i) => (
        <g key={`ms-n${i}`}>
          <circle cx={p.x} cy={p.y} r={4} className="mesh-static-node" />
          <text x={p.x} y={p.y + 14} textAnchor="middle" className="mesh-static-label">
            {p.label}
          </text>
        </g>
      ))}
    </svg>
  );
}

/* ── Animated count-up ── */
function CountUp({ target, suffix = "" }: { target: number; suffix?: string }) {
  const [value, setValue] = useState(0);
  const ref = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const obs = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        obs.disconnect();
        const start = performance.now();
        const dur = 1500;
        function tick(now: number) {
          const t = Math.min(1, (now - start) / dur);
          const eased = 1 - Math.pow(1 - t, 3);
          setValue(Math.round(eased * target));
          if (t < 1) requestAnimationFrame(tick);
        }
        requestAnimationFrame(tick);
      },
      { threshold: 0.5 },
    );
    if (ref.current) obs.observe(ref.current);
    return () => obs.disconnect();
  }, [target]);

  return (
    <span ref={ref}>
      {value.toLocaleString()}
      {suffix}
    </span>
  );
}

/* ── Scroll-reveal hook ── */
function useReveal<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          el.classList.add("visible");
          obs.disconnect();
        }
      },
      { threshold: 0.15 },
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);
  return ref;
}

/* ── Computation graph: code → shard → mesh animation (Act 3) ── */
type RunPhase = "fwd" | "bwd" | "tp" | "idle";
type AnimPhase = "parse" | "detect" | "shard" | "run" | "reset";

interface FlightTile {
  id: string;
  stage: number;
  tp: 0 | 1;
  launched: boolean;
}

const MODEL_SRC: string[] = [
  "class TinyTransformer(nn.Module):",
  "    def __init__(self, cfg):",
  "        super().__init__()",
  "        self.embed = nn.Embedding(",
  "            cfg.vocab, cfg.dim)",
  "        self.layers = nn.ModuleList([",
  "            Block(cfg) for _ in range(6)",
  "        ])",
  "        self.norm = nn.LayerNorm(cfg.dim)",
  "        self.lm_head = nn.Linear(",
  "            cfg.dim, cfg.vocab)",
];

interface StageDef {
  label: string;
  short: string;
  range: [number, number];
}

const STAGES: StageDef[] = [
  { label: "embed",          short: "embed",  range: [3, 4]  },
  { label: "layers[0:3]",    short: "L[0:3]", range: [5, 7]  },
  { label: "layers[3:6]",    short: "L[3:6]", range: [5, 7]  },
  { label: "norm · lm_head", short: "head",   range: [8, 10] },
];

const VB_W = 960;
const VB_H = 560;
const CODE_X = 24;
const CODE_Y = 24;
const CODE_W = 380;
const CODE_H = 328;
const LINE_H = 22;
const LINE_Y0 = 60;
const CODE_CX = CODE_X + CODE_W / 2;

const HUB = { x: 720, y: 86 };
const STAGE_Y = [180, 270, 360, 450];
const STAGE_SPREAD = [100, 180, 260, 340];

function codeOriginY(s: number): number {
  const [a, b] = STAGES[s].range;
  const jitter = s === 1 ? -6 : s === 2 ? 6 : 0;
  return LINE_Y0 + ((a + b) / 2) * LINE_H + jitter;
}

function nodePos(stage: number, tp: 0 | 1): { x: number; y: number } {
  const half = STAGE_SPREAD[stage] / 2;
  return { x: HUB.x + (tp === 0 ? -half : half), y: STAGE_Y[stage] };
}

interface CodeTok { text: string; type?: string }
function tokenize(line: string): CodeTok[] {
  const out: CodeTok[] = [];
  const re =
    /(\bclass\b|\bdef\b|\bsuper\b|\bself\b|\bfor\b|\bin\b|\brange\b|\bimport\b|\bfrom\b)|(nn\.[A-Za-z_]\w*)|(cfg\.[A-Za-z_]\w*)|(Block)|(\b\d+\b)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(line)) !== null) {
    if (m.index > last) out.push({ text: line.slice(last, m.index) });
    if (m[1]) out.push({ text: m[0], type: "kw" });
    else if (m[2]) out.push({ text: m[0], type: "fn" });
    else if (m[3]) out.push({ text: m[0], type: "var" });
    else if (m[4]) out.push({ text: m[0], type: "fn" });
    else if (m[5]) out.push({ text: m[0], type: "num" });
    last = m.index + m[0].length;
  }
  if (last < line.length) out.push({ text: line.slice(last) });
  return out;
}

function ComputationGraphAnim() {
  const [anim, setAnim] = useState<AnimPhase>("parse");
  const [typed, setTyped] = useState(0);
  const [detectIdx, setDetectIdx] = useState(-1);
  const [sharded, setSharded] = useState<boolean[]>([false, false, false, false]);
  const [tiles, setTiles] = useState<FlightTile[]>([]);
  const [runPhase, setRunPhase] = useState<RunPhase>("idle");
  const [runStage, setRunStage] = useState(-1);
  const ref = useReveal<HTMLDivElement>();

  useEffect(() => {
    const timers: ReturnType<typeof setTimeout>[] = [];
    const at = (ms: number, fn: () => void) => timers.push(setTimeout(fn, ms));

    function loop() {
      setAnim("parse");
      setTyped(0);
      setDetectIdx(-1);
      setSharded([false, false, false, false]);
      setTiles([]);
      setRunPhase("idle");
      setRunStage(-1);

      let t = 300;
      MODEL_SRC.forEach((_, i) => {
        at(t, () => setTyped(i + 1));
        t += 85;
      });
      t += 300;

      at(t, () => setAnim("detect"));
      for (let s = 0; s < STAGES.length; s++) {
        const sc = s;
        at(t, () => setDetectIdx(sc));
        t += 550;
      }
      at(t, () => setDetectIdx(-1));
      t += 200;

      at(t, () => setAnim("shard"));
      for (let s = 0; s < STAGES.length; s++) {
        const sc = s;
        at(t, () => {
          const seed = Date.now() + sc;
          setTiles((prev) => [
            ...prev,
            { id: `t-${sc}-0-${seed}`, stage: sc, tp: 0, launched: false },
            { id: `t-${sc}-1-${seed}`, stage: sc, tp: 1, launched: false },
          ]);
          requestAnimationFrame(() =>
            requestAnimationFrame(() => {
              setTiles((prev) =>
                prev.map((x) =>
                  x.stage === sc ? { ...x, launched: true } : x,
                ),
              );
            }),
          );
        });
        at(t + 820, () => {
          setSharded((prev) => prev.map((v, i) => (i === sc ? true : v)));
          setTiles((prev) => prev.filter((x) => x.stage !== sc));
        });
        t += 950;
      }
      t += 500;

      at(t, () => setAnim("run"));
      const seq: { p: RunPhase; s: number }[] = [
        { p: "fwd", s: 0 }, { p: "fwd", s: 1 }, { p: "fwd", s: 2 }, { p: "fwd", s: 3 },
        { p: "tp",  s: -1 },
        { p: "bwd", s: 3 }, { p: "bwd", s: 2 }, { p: "bwd", s: 1 }, { p: "bwd", s: 0 },
        { p: "tp",  s: -1 },
      ];
      seq.forEach((step) => {
        at(t, () => {
          setRunPhase(step.p);
          setRunStage(step.s);
        });
        t += 550;
      });
      at(t, () => {
        setRunPhase("idle");
        setRunStage(-1);
      });
      t += 1400;

      at(t, () => setAnim("reset"));
      at(t + 1000, loop);
    }
    loop();
    return () => {
      timers.forEach(clearTimeout);
    };
  }, []);

  function statusText(): string {
    if (anim === "parse") return "parsing model.py…";
    if (anim === "detect" && detectIdx >= 0)
      return `detecting shard · ${STAGES[detectIdx].label}`;
    if (anim === "detect") return "scanning model";
    if (anim === "shard") {
      const n = sharded.filter(Boolean).length;
      return `sharding across mesh · ${n}/${STAGES.length} placed`;
    }
    if (anim === "run") {
      if (runPhase === "fwd") return `forward pass  →  stage ${runStage}`;
      if (runPhase === "bwd") return `backward pass  ←  stage ${runStage}`;
      if (runPhase === "tp") return "TP AllReduce  ↕  syncing partials";
      return "idle · awaiting next batch";
    }
    return "resetting…";
  }

  return (
    <div ref={ref} className="topo cg reveal">
      <div className="topo-header">
        <span className="topo-title">[ computation graph ]</span>
        <span className="topo-status">{statusText()}</span>
      </div>

      <div className="topo-stage3d cg-stage">
        <svg viewBox={`0 0 ${VB_W} ${VB_H}`} className="topo-svg cg-svg">
          <rect
            x={CODE_X}
            y={CODE_Y}
            width={CODE_W}
            height={CODE_H}
            rx={4}
            className="cg-code-bg"
          />
          <text x={CODE_X + 14} y={CODE_Y + 22} className="cg-code-filename">
            model.py
          </text>
          <line
            x1={CODE_X}
            y1={CODE_Y + 34}
            x2={CODE_X + CODE_W}
            y2={CODE_Y + 34}
            className="cg-code-sep"
          />

          {STAGES.map((st, s) => {
            const isDetect = anim === "detect" && detectIdx === s;
            const isPlaced =
              (anim === "shard" && sharded[s]) || anim === "run";
            if (!isDetect && !isPlaced) return null;
            const [a, b] = st.range;
            const y = LINE_Y0 + a * LINE_H - 14;
            const h = (b - a + 1) * LINE_H + 2;
            return (
              <rect
                key={`rg-${s}`}
                x={CODE_X + 6}
                y={y}
                width={CODE_W - 12}
                height={h}
                rx={2}
                className={`cg-region cg-region-${s} ${isDetect ? "strong" : ""}`}
              />
            );
          })}

          {MODEL_SRC.map((line, i) => {
            const visible = i < typed;
            const tokens = tokenize(line);
            return (
              <g key={`ln-${i}`} className={`cg-line ${visible ? "on" : ""}`}>
                <text
                  x={CODE_X + 16}
                  y={LINE_Y0 + i * LINE_H}
                  className="cg-code-ln"
                >
                  {(i + 1).toString().padStart(2, " ")}
                </text>
                <text
                  x={CODE_X + 40}
                  y={LINE_Y0 + i * LINE_H}
                  className="cg-code-line"
                >
                  {tokens.map((tk, ti) => (
                    <tspan
                      key={ti}
                      className={tk.type ? `cg-tok-${tk.type}` : undefined}
                    >
                      {tk.text}
                    </tspan>
                  ))}
                </text>
              </g>
            );
          })}

          {[0, 1].map((tp) => {
            const d = nodePos(0, tp as 0 | 1);
            const midY = (HUB.y + d.y) / 2;
            const path = `M ${HUB.x} ${HUB.y + 14} C ${HUB.x} ${midY}, ${d.x} ${midY}, ${d.x} ${d.y - 24}`;
            const active =
              anim === "run" &&
              (runPhase === "fwd" || runPhase === "bwd") &&
              runStage === 0;
            return (
              <path
                key={`bhub-${tp}`}
                d={path}
                className={`topo-branch ${active ? "branch-active" : ""}`}
              />
            );
          })}

          {[0, 1, 2].flatMap((s) =>
            [0, 1].map((tp) => {
              const a = nodePos(s, tp as 0 | 1);
              const b = nodePos(s + 1, tp as 0 | 1);
              const midY = (a.y + b.y) / 2;
              const path = `M ${a.x} ${a.y + 24} C ${a.x} ${midY}, ${b.x} ${midY}, ${b.x} ${b.y - 24}`;
              const isFwd =
                anim === "run" && runPhase === "fwd" && runStage === s + 1;
              const isBwd =
                anim === "run" && runPhase === "bwd" && runStage === s;
              return (
                <g key={`b-${s}-${tp}`}>
                  <path
                    d={path}
                    className={`topo-branch ${isFwd ? "branch-fwd" : ""} ${isBwd ? "branch-bwd" : ""}`}
                  />
                  {(isFwd || isBwd) && (
                    <circle
                      r={3}
                      className={`flow-dot ${isFwd ? "flow-fwd" : "flow-bwd"}`}
                    >
                      <animateMotion
                        dur="0.55s"
                        repeatCount="indefinite"
                        path={path}
                      />
                    </circle>
                  )}
                </g>
              );
            }),
          )}

          {[0, 1, 2, 3].map((s) => {
            const l = nodePos(s, 0);
            const r = nodePos(s, 1);
            const active =
              anim === "run" && runPhase === "tp" && sharded[s];
            return (
              <line
                key={`tp-${s}`}
                x1={l.x + 24}
                y1={l.y}
                x2={r.x - 24}
                y2={l.y}
                className={`topo-tp-line ${active ? "tp-active" : ""}`}
              />
            );
          })}

          <g>
            <circle cx={HUB.x} cy={HUB.y} r={18} className="topo-hub-halo" />
            <circle cx={HUB.x} cy={HUB.y} r={10} className="topo-hub" />
            <text
              x={HUB.x}
              y={HUB.y - 22}
              textAnchor="middle"
              className="topo-hub-label"
            >
              hub
            </text>
          </g>

          {[0, 1, 2, 3].flatMap((s) =>
            [0, 1].map((tp) => {
              const pos = nodePos(s, tp as 0 | 1);
              const placed = sharded[s];
              const active =
                anim === "run" &&
                (((runPhase === "fwd" || runPhase === "bwd") &&
                  runStage === s) ||
                  runPhase === "tp");
              return (
                <g
                  key={`n-${s}-${tp}`}
                  className={`cg-node ${placed ? "placed" : ""} ${active ? "active" : ""}`}
                >
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r={22}
                    className="cg-node-ring"
                  />
                  <text
                    x={pos.x}
                    y={pos.y - 1}
                    textAnchor="middle"
                    className="cg-node-label"
                  >
                    {placed ? STAGES[s].short : "·"}
                  </text>
                  <text
                    x={pos.x}
                    y={pos.y + 11}
                    textAnchor="middle"
                    className="cg-node-sub"
                  >
                    tp:{tp}
                  </text>
                </g>
              );
            }),
          )}
        </svg>

        <div className="cg-tile-layer" aria-hidden="true">
          {tiles.map((tile) => {
            const dest = nodePos(tile.stage, tile.tp);
            const x0p = (CODE_CX / VB_W) * 100;
            const y0p = (codeOriginY(tile.stage) / VB_H) * 100;
            const x1p = (dest.x / VB_W) * 100;
            const y1p = (dest.y / VB_H) * 100;
            const xm = (x0p + x1p) / 2;
            const ym = Math.min(y0p, y1p) - 6;
            return (
              <div
                key={tile.id}
                className={`cg-tile ${tile.launched ? "in-flight" : ""}`}
                style={
                  {
                    left: tile.launched ? `${x1p}%` : `${x0p}%`,
                    top: tile.launched ? `${y1p}%` : `${y0p}%`,
                    "--x0": `${x0p}%`,
                    "--y0": `${y0p}%`,
                    "--x1": `${x1p}%`,
                    "--y1": `${y1p}%`,
                    "--xm": `${xm}%`,
                    "--ym": `${ym}%`,
                  } as React.CSSProperties
                }
              >
                {STAGES[tile.stage].short} · tp:{tile.tp}
              </div>
            );
          })}
        </div>
      </div>

      <div className="topo-legend">
        <span><span className="dot fwd-dot" /> forward</span>
        <span><span className="dot bwd-dot" /> backward</span>
        <span><span className="dot tp-dot" /> TP sync</span>
        <span className="topo-legend-sep">|</span>
        <span><span className="dot tp0-dot" /> tp:0</span>
        <span><span className="dot tp1-dot" /> tp:1</span>
      </div>
    </div>
  );
}

/* ── Install snippet with copy ── */
function InstallBlock() {
  const [copied, setCopied] = useState(false);
  const cmd = "pip install distensor";

  const copy = useCallback(() => {
    navigator.clipboard?.writeText(cmd).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  }, []);

  return (
    <div className="install-wrap">
      <pre className="code-block install-code">
        <code>
          <span className="sh-prompt">$</span>
          <span className="sh-cmd"> {cmd}</span>
        </code>
        <button type="button" className="copy-btn" onClick={copy} aria-label="Copy">
          {copied ? "copied" : "copy"}
        </button>
      </pre>
    </div>
  );
}

/* ── Animated brand logo ── */
function AnimatedLogo({ className = "" }: { className?: string }) {
  const text = "disTensor";
  return (
    <span className={`logo-animated ${className}`}>
      {text.split("").map((char, i) => (
        <span
          key={i}
          className={`logo-char${char === "T" ? " t-char" : ""}`}
          style={{ animationDelay: `${0.05 * i}s` }}
        >
          {char}
        </span>
      ))}
    </span>
  );
}

function Logo({ className = "" }: { className?: string }) {
  return (
    <span className={className}>
      dis<span className="t">T</span>ensor
    </span>
  );
}

/* ── Main landing route ── */
export default function LandingRoute() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const progressRef = useRef(0);
  const [navState, setNavState] = useState<"transparent" | "blurred">("transparent");
  const [isMobile, setIsMobile] = useState(false);

  useEffect(() => {
    const check = () =>
      setIsMobile(
        window.innerWidth < 768 ||
          (navigator.maxTouchPoints > 0 && window.innerWidth < 900),
      );
    check();
    window.addEventListener("resize", check);
    return () => window.removeEventListener("resize", check);
  }, []);

  // Scroll driver: Acts 1+2 together span ~250vh. Update progressRef and nav state.
  useEffect(() => {
    let raf = 0;
    function tick() {
      const vh = window.innerHeight;
      const heroSpan = vh * 2.5;
      const scroll = window.scrollY;
      progressRef.current = Math.max(0, Math.min(1, scroll / heroSpan));
      setNavState(scroll > heroSpan * 0.85 ? "blurred" : "transparent");
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  useHeroScene(canvasRef, progressRef, !isMobile);

  // Copy gate for Act 2 message.
  const [meshCopyVisible, setMeshCopyVisible] = useState(false);
  useEffect(() => {
    let raf = 0;
    function tick() {
      setMeshCopyVisible(progressRef.current > 0.78);
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <div className="landing">
      {/* Nav */}
      <nav className={`landing-nav ${navState}`}>
        <AnimatedLogo className="nav-brand" />
        <div className="nav-links">
          <a href="#act3">How it works</a>
          <a href="/docs/">Docs</a>
          <a href="https://github.com/distensor/distensor">GitHub</a>
          <Link to="/login" className="nav-cta">Console</Link>
        </div>
      </nav>

      {/* Acts 1+2 — fixed Three.js canvas + scrolling overlay copy */}
      {!isMobile && (
        <div className="hero-scene-wrap">
          <canvas ref={canvasRef} className="hero-canvas" />
        </div>
      )}

      <section className="act act-1">
        <div className="act-copy">
          <div className="version-badge">v0.1.0 · decentralized compute grid</div>
          <h1 className="hero-title">
            <span className="hero-line-a">Compute is everywhere.</span>
            <span className="hero-line-b">Training isn't.</span>
          </h1>
          <div className="hero-actions">
            <a href="/docs/" className="btn-primary">Read the docs</a>
            <Link to="/login" className="btn-secondary">Open console</Link>
          </div>
          <div className="scroll-hint" aria-hidden="true">
            <span>scroll</span>
            <span className="scroll-arrow">↓</span>
          </div>
        </div>
      </section>

      {isMobile && (
        <section className="act act-mobile-mesh">
          <StaticMeshSvg />
          <p className="mesh-caption">disTensor stitches them into a mesh.</p>
        </section>
      )}

      {!isMobile && (
        <section className="act act-2">
          <p className={`mesh-caption ${meshCopyVisible ? "visible" : ""}`}>
            disTensor stitches them into a mesh.
          </p>
        </section>
      )}

      {/* Act 3 */}
      <section id="act3" className="act act-3">
        <div className="section-head">
          <h2>[ You control the topology ]</h2>
          <p className="section-sub">
            No magic auto-sharding. You define exactly how the model distributes
            — pipeline stages, tensor shards, replication.
          </p>
        </div>

        <ComputationGraphAnim />
      </section>

      {/* Act 4 */}
      <section className="act act-4">
        <div className="install-row">
          <InstallBlock />
        </div>
        <div className="stats-bar">
          <div className="stat-item">
            <div className="stat-value">4D</div>
            <div className="stat-label">Parallelism</div>
          </div>
          <div className="stat-item">
            <div className="stat-value">
              &lt;<CountUp target={1} />ms
            </div>
            <div className="stat-label">TP AllReduce</div>
          </div>
          <div className="stat-item">
            <div className="stat-value">
              <CountUp target={5} />
            </div>
            <div className="stat-label">Backends</div>
          </div>
          <div className="stat-item">
            <div className="stat-value">MIT</div>
            <div className="stat-label">License</div>
          </div>
        </div>

        <div className="cta-block">
          <h2 className="cta-title">Start training across the mesh</h2>
          <div className="cta-actions">
            <a href="/docs/" className="btn-primary">Read the docs</a>
            <a
              href="https://github.com/distensor/distensor"
              className="btn-secondary"
            >
              View on GitHub
            </a>
          </div>
        </div>
      </section>

      <footer className="landing-footer">
        <Logo className="footer-brand" />
        <div className="footer-links">
          <a href="https://github.com/distensor/distensor">GitHub</a>
          <a href="/docs/">Docs</a>
        </div>
        <span className="footer-copy">MIT License</span>
      </footer>
    </div>
  );
}
