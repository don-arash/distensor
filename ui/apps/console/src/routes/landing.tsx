import { useEffect, useRef, useState, useCallback } from "react";
import { Link } from "react-router-dom";

/* ── Intersection Observer hook for scroll reveals ── */
function useReveal() {
  const ref = useRef<HTMLDivElement>(null);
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

/* ── Globe with heterogeneous devices ── */

interface Device {
  icon: string;    // emoji/symbol
  label: string;
  angle: number;   // degrees around the circle
  dist: number;    // 0–1, how far from center (1 = edge)
  size: number;    // font-size multiplier
}

const DEVICES: Device[] = [
  { icon: "⬢", label: "RTX 4090",  angle: 15,  dist: 0.85, size: 1.2 },
  { icon: "◇", label: "MacBook",   angle: 55,  dist: 0.78, size: 1.0 },
  { icon: "⬡", label: "Gaming Rig",angle: 95,  dist: 0.92, size: 1.2 },
  { icon: "·", label: "iPhone",    angle: 140, dist: 0.7,  size: 1.4 },
  { icon: "⬢", label: "A100",      angle: 175, dist: 0.88, size: 1.4 },
  { icon: "◇", label: "M2 Ultra",  angle: 220, dist: 0.82, size: 1.1 },
  { icon: "⬡", label: "RTX 3090",  angle: 260, dist: 0.9,  size: 1.2 },
  { icon: "·", label: "Android",   angle: 300, dist: 0.65, size: 1.4 },
  { icon: "⬢", label: "V100",      angle: 335, dist: 0.75, size: 1.0 },
  { icon: "◇", label: "M4 Max",    angle: 200, dist: 0.6,  size: 1.0 },
  { icon: "⬡", label: "RX 7900",   angle: 40,  dist: 0.65, size: 1.0 },
  { icon: "⬢", label: "H100",      angle: 120, dist: 0.55, size: 1.1 },
];

// Connections between devices (indices)
const MESH_LINKS = [
  [0, 1], [1, 2], [2, 4], [4, 5], [5, 6], [6, 0],
  [0, 4], [1, 5], [2, 6], [3, 7], [7, 8], [8, 0],
  [3, 5], [7, 9], [9, 11], [10, 2], [10, 11], [11, 4],
];

function Globe() {
  const [pulse, setPulse] = useState(0);

  useEffect(() => {
    const iv = setInterval(() => {
      setPulse((p) => (p + 1) % MESH_LINKS.length);
    }, 300);
    return () => clearInterval(iv);
  }, []);

  const R = 160; // globe radius
  const cx = 200;
  const cy = 200;
  const svgSize = 400;

  function devicePos(d: Device) {
    const rad = (d.angle * Math.PI) / 180;
    return {
      x: cx + Math.cos(rad) * R * d.dist,
      y: cy + Math.sin(rad) * R * d.dist,
    };
  }

  return (
    <div className="globe-container">
      <svg viewBox={`0 0 ${svgSize} ${svgSize}`} className="globe-svg">
        {/* Globe outline */}
        <circle cx={cx} cy={cy} r={R} className="globe-outline" />
        {/* Latitude lines */}
        {[-0.5, 0, 0.5].map((f, i) => (
          <ellipse
            key={`lat${i}`}
            cx={cx}
            cy={cy + f * R * 0.8}
            rx={R * Math.cos(Math.asin(Math.abs(f) * 0.8))}
            ry={R * 0.12}
            className="globe-grid"
          />
        ))}
        {/* Longitude lines */}
        {[0, 45, 90, 135].map((a, i) => {
          const rad = (a * Math.PI) / 180;
          return (
            <ellipse
              key={`lon${i}`}
              cx={cx}
              cy={cy}
              rx={R * Math.abs(Math.sin(rad)) + 1}
              ry={R}
              className="globe-grid"
              transform={`rotate(0, ${cx}, ${cy})`}
            />
          );
        })}

        {/* Mesh connections */}
        {MESH_LINKS.map(([a, b], i) => {
          const pa = devicePos(DEVICES[a]);
          const pb = devicePos(DEVICES[b]);
          const isActive = i === pulse || i === (pulse + 1) % MESH_LINKS.length || i === (pulse + 2) % MESH_LINKS.length;
          return (
            <line
              key={`link${i}`}
              x1={pa.x} y1={pa.y} x2={pb.x} y2={pb.y}
              className={`mesh-link ${isActive ? "mesh-active" : ""}`}
            />
          );
        })}

        {/* Device nodes */}
        {DEVICES.map((d, i) => {
          const p = devicePos(d);
          const isConnected = MESH_LINKS.some(
            ([a, b], li) =>
              (a === i || b === i) &&
              Math.abs(li - pulse) <= 2
          );
          return (
            <g key={d.label + i}>
              {/* Glow circle behind active devices */}
              <circle
                cx={p.x} cy={p.y} r={14}
                className={`device-glow ${isConnected ? "glow-on" : ""}`}
              />
              {/* Device icon */}
              <text
                x={p.x} y={p.y + 1}
                textAnchor="middle"
                dominantBaseline="central"
                className="device-icon"
                style={{ fontSize: `${d.size * 14}px` }}
              >
                {d.icon}
              </text>
              {/* Label */}
              <text
                x={p.x} y={p.y + 18}
                textAnchor="middle"
                className="device-label"
              >
                {d.label}
              </text>
            </g>
          );
        })}

        {/* Center hub indicator */}
        <circle cx={cx} cy={cy} r={4} className="hub-dot" />
        <text x={cx} y={cy + 14} textAnchor="middle" className="hub-label">hub</text>
      </svg>
    </div>
  );
}

/* ── Computation graph: heterogeneous workers with fwd/bwd flow ── */

interface GNode {
  id: string;
  gpu: string;
  vram: number;
  backend: string;
  stage: number;
  tpRank: number;
  layers: string;
  row: number; // 0=top (tp:0), 1=bottom (tp:1)
  col: number; // pipeline stage position
}

// 4 PP stages × 2 TP ranks = 8 heterogeneous workers
const NODES: GNode[] = [
  { id: "n0", gpu: "A100",     vram: 80, backend: "cuda", stage: 0, tpRank: 0, layers: "embed",       row: 0, col: 0 },
  { id: "n1", gpu: "RTX 4090", vram: 24, backend: "cuda", stage: 1, tpRank: 0, layers: "layers.0-5",  row: 0, col: 1 },
  { id: "n2", gpu: "M2 Ultra", vram: 64, backend: "mps",  stage: 2, tpRank: 0, layers: "layers.6-11", row: 0, col: 2 },
  { id: "n3", gpu: "RTX 3090", vram: 24, backend: "cuda", stage: 3, tpRank: 0, layers: "norm, head",  row: 0, col: 3 },
  { id: "n4", gpu: "A100",     vram: 80, backend: "cuda", stage: 0, tpRank: 1, layers: "embed",       row: 1, col: 0 },
  { id: "n5", gpu: "RTX 4090", vram: 24, backend: "cuda", stage: 1, tpRank: 1, layers: "layers.0-5",  row: 1, col: 1 },
  { id: "n6", gpu: "M4 Max",   vram: 48, backend: "mlx",  stage: 2, tpRank: 1, layers: "layers.6-11", row: 1, col: 2 },
  { id: "n7", gpu: "RTX 3090", vram: 24, backend: "cuda", stage: 3, tpRank: 1, layers: "norm, head",  row: 1, col: 3 },
];

// Pipeline edges: forward (left→right) and backward (right→left)
const PP_EDGES = [
  [0, 1], [1, 2], [2, 3], // top row fwd
  [4, 5], [5, 6], [6, 7], // bottom row fwd
];
// TP edges: vertical between TP partners at each stage
const TP_EDGES = [
  [0, 4], [1, 5], [2, 6], [3, 7],
];

type Phase = "fwd" | "bwd" | "tp" | "idle";

function TopologyViz() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [activeStage, setActiveStage] = useState(-1);

  useEffect(() => {
    // Cycle: fwd S0→S3, tp sync, bwd S3→S0, tp sync, pause
    const seq: { phase: Phase; stage: number }[] = [
      // Forward pass
      { phase: "fwd", stage: 0 },
      { phase: "fwd", stage: 1 },
      { phase: "fwd", stage: 2 },
      { phase: "fwd", stage: 3 },
      // TP sync at output
      { phase: "tp", stage: -1 },
      // Backward pass
      { phase: "bwd", stage: 3 },
      { phase: "bwd", stage: 2 },
      { phase: "bwd", stage: 1 },
      { phase: "bwd", stage: 0 },
      // TP sync gradients
      { phase: "tp", stage: -1 },
      // Idle pause
      { phase: "idle", stage: -1 },
    ];
    let i = 0;
    const iv = setInterval(() => {
      const s = seq[i % seq.length];
      setPhase(s.phase);
      setActiveStage(s.stage);
      i++;
    }, 600);
    return () => clearInterval(iv);
  }, []);

  // Layout constants
  const nodeW = 130;
  const nodeH = 56;
  const gapX = 36;
  const gapY = 28;
  const padX = 52;
  const padTop = 48;
  const svgW = padX + 4 * (nodeW + gapX);
  const svgH = padTop + 2 * nodeH + gapY + 40;

  function nx(col: number) { return padX + col * (nodeW + gapX); }
  function ny(row: number) { return padTop + row * (nodeH + gapY); }

  return (
    <div className="topology">
      <div className="topo-header">
        <span className="topo-title">[ computation graph ]</span>
        <span className="topo-status">
          {phase === "fwd" && `forward pass  →  stage ${activeStage}`}
          {phase === "bwd" && `backward pass  ←  stage ${activeStage}`}
          {phase === "tp" && "TP AllReduce  ↕  syncing partials"}
          {phase === "idle" && "waiting..."}
        </span>
      </div>

      <div className="topo-graph">
        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          width="100%"
          style={{ display: "block" }}
        >
          {/* Stage labels */}
          {[0, 1, 2, 3].map((s) => (
            <text
              key={`sl${s}`}
              x={nx(s) + nodeW / 2}
              y={padTop - 14}
              textAnchor="middle"
              className="graph-stage-label"
            >
              stage {s}
            </text>
          ))}

          {/* PP edges — horizontal arrows */}
          {PP_EDGES.map(([from, to]) => {
            const fn = NODES[from];
            const tn = NODES[to];
            const x1 = nx(fn.col) + nodeW;
            const y1 = ny(fn.row) + nodeH / 2;
            const x2 = nx(tn.col);
            const y2 = ny(tn.row) + nodeH / 2;

            const isFwdActive = phase === "fwd" && fn.stage === activeStage;
            const isBwdActive = phase === "bwd" && tn.stage === activeStage;
            const isActive = isFwdActive || isBwdActive;

            return (
              <g key={`pp-${from}-${to}`}>
                <line
                  x1={x1 + 4} y1={y1} x2={x2 - 4} y2={y2}
                  className={`graph-edge ${isActive ? (isFwdActive ? "edge-fwd" : "edge-bwd") : ""}`}
                />
                {/* Arrowhead */}
                {isFwdActive && (
                  <polygon
                    points={`${x2 - 4},${y2} ${x2 - 12},${y2 - 4} ${x2 - 12},${y2 + 4}`}
                    className="arrow-fwd"
                  />
                )}
                {isBwdActive && (
                  <polygon
                    points={`${x1 + 4},${y1} ${x1 + 12},${y1 - 4} ${x1 + 12},${y1 + 4}`}
                    className="arrow-bwd"
                  />
                )}
              </g>
            );
          })}

          {/* TP edges — vertical dashed lines */}
          {TP_EDGES.map(([top, bot]) => {
            const tn = NODES[top];
            void NODES[bot]; // bottom node shares col with top
            const x = nx(tn.col) + nodeW / 2;
            const y1 = ny(0) + nodeH;
            const y2 = ny(1);
            const isActive = phase === "tp";

            return (
              <line
                key={`tp-${top}-${bot}`}
                x1={x} y1={y1 + 4} x2={x} y2={y2 - 4}
                className={`graph-edge graph-edge-tp ${isActive ? "edge-tp-active" : ""}`}
              />
            );
          })}

          {/* Worker nodes */}
          {NODES.map((n) => {
            const x = nx(n.col);
            const y = ny(n.row);
            const isActive =
              (phase === "fwd" && n.stage === activeStage) ||
              (phase === "bwd" && n.stage === activeStage) ||
              phase === "tp";

            let nodeClass = "graph-node";
            if (phase === "fwd" && n.stage === activeStage) nodeClass += " node-fwd";
            if (phase === "bwd" && n.stage === activeStage) nodeClass += " node-bwd";
            if (phase === "tp") nodeClass += " node-tp";

            return (
              <g key={n.id}>
                <rect
                  x={x} y={y}
                  width={nodeW} height={nodeH}
                  rx={2}
                  className={nodeClass}
                />
                {/* GPU name */}
                <text x={x + 8} y={y + 16} className="graph-gpu">
                  {n.gpu}
                </text>
                {/* VRAM + backend */}
                <text x={x + 8} y={y + 28} className="graph-meta">
                  {n.vram}GB · {n.backend}
                </text>
                {/* Shard info */}
                <text x={x + 8} y={y + 42} className={`graph-shard ${isActive ? "shard-active" : ""}`}>
                  {n.layers}
                </text>
                {/* TP rank badge */}
                <text x={x + nodeW - 8} y={y + 16} textAnchor="end" className="graph-rank">
                  tp:{n.tpRank}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="topo-legend">
        <span><span className="dot fwd-dot" /> forward</span>
        <span><span className="dot bwd-dot" /> backward</span>
        <span><span className="dot tp-dot" /> TP sync</span>
        <span className="topo-legend-sep">|</span>
        <span>4 stages × 2 TP ranks = 8 heterogeneous workers</span>
      </div>
    </div>
  );
}

/* ── Features data ── */
const FEATURES = [
  {
    icon: "⊞",
    title: "Data Parallel",
    desc: "Replicate your model across nodes. Gradient sync via Ring AllReduce — classic DP, ZeRO 1/2/3.",
  },
  {
    icon: "⊟",
    title: "Tensor Parallel",
    desc: "Shard attention heads and MLP layers across devices. Sub-millisecond AllReduce on the critical path.",
  },
  {
    icon: "▥",
    title: "Pipeline Parallel",
    desc: "Split model into stages with GPipe or 1F1B schedules. Minimize the pipeline bubble.",
  },
  {
    icon: "≡",
    title: "Sequence Parallel",
    desc: "Distribute long-context workloads. LayerNorm and dropout operate on sequence-sharded activations.",
  },
  {
    icon: "◇",
    title: "PyTorch Native",
    desc: "Wrap any nn.Module. Define StageMapping and ShardingSpec — keep your existing training loop.",
  },
  {
    icon: "⌘",
    title: "Open Source",
    desc: "MIT licensed. Run your own hub or join the public mesh. Full control over your training infrastructure.",
  },
];

/* ── Code snippets with syntax coloring ── */
function CodeBlock({ lang, children }: { lang: "python" | "shell" | "output"; children: string }) {
  if (lang === "python") {
    // Simple Python syntax highlighting
    const highlighted = children
      .replace(/\b(from|import|def|return|class|if|else|for|in|with|as)\b/g, '<span class="kw">$1</span>')
      .replace(/(#.*$)/gm, '<span class="cm">$1</span>')
      .replace(/(&quot;[^&]*&quot;|"[^"]*")/g, '<span class="st">$1</span>');
    return (
      <pre className="code-block">
        <code dangerouslySetInnerHTML={{ __html: highlighted }} />
      </pre>
    );
  }
  if (lang === "shell") {
    const lines = children.split("\n").map((line) => {
      if (line.startsWith("$")) {
        return `<span class="sh-prompt">$</span><span class="sh-cmd">${line.slice(1)}</span>`;
      }
      if (line.startsWith("✓") || line.startsWith("[+]")) {
        return `<span class="sh-ok">${line}</span>`;
      }
      return `<span class="sh-out">${line}</span>`;
    });
    return (
      <pre className="code-block">
        <code dangerouslySetInnerHTML={{ __html: lines.join("\n") }} />
      </pre>
    );
  }
  // output
  const lines = children.split("\n").map((line) => {
    if (line.includes("▓")) {
      return `<span class="sh-ok">${line}</span>`;
    }
    return line;
  });
  return (
    <pre className="code-block">
      <code dangerouslySetInnerHTML={{ __html: lines.join("\n") }} />
    </pre>
  );
}

/* ── Steps data ── */
const STEPS = [
  {
    num: "01",
    title: "Define",
    desc: "Annotate your model with StageMapping and ShardingSpec. You decide what shards where.",
    code: `stage_mapping = StageMapping([
  ["model.embed"],
  ["model.layers.[0-5]"],
  ["model.layers.[6-11]"],
  ["model.norm", "lm_head"],
])`,
    lang: "python" as const,
  },
  {
    num: "02",
    title: "Discover",
    desc: "Mesh queries the network for available GPUs matching your parallel config and VRAM requirements.",
    code: `$ distensor mesh query
✓ 8 workers matched
✓ 48 GB total VRAM
✓ topology feasible
✓ latency within budget`,
    lang: "shell" as const,
  },
  {
    num: "03",
    title: "Train",
    desc: "Workers coordinate via P2P. Loss and metrics stream back to your process in real time.",
    code: `step 1/5000  loss=4.2134  lr=3e-4
step 2/5000  loss=4.1891  lr=3e-4
step 3/5000  loss=4.0247  lr=3e-4
step 4/5000  loss=3.8710  lr=3e-4
▓▓░░░░░░░░ 0.08%`,
    lang: "output" as const,
  },
];

/* ── Animated logo component ── */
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
      <span className="logo-cursor" />
    </span>
  );
}

/* ── Static logo (sidebar, footer) ── */
function Logo({ className = "" }: { className?: string }) {
  return (
    <span className={className}>
      dis<span className="t">T</span>ensor<span className="logo-cursor" />
    </span>
  );
}

/* ── Install snippet ── */
function InstallSnippet() {
  return (
    <div className="install-block">
      <div className="install-label">Get started</div>
      <pre className="code-block" style={{ display: "inline-block", margin: 0, padding: "12px 32px", fontSize: 14 }}>
        <code>
          <span className="sh-prompt">$</span>
          <span className="sh-cmd"> pip install distensor</span>
        </code>
      </pre>
    </div>
  );
}

/* ── Main Component ── */
export default function LandingRoute() {
  const [scrolled, setScrolled] = useState(false);

  const handleScroll = useCallback(() => {
    setScrolled(window.scrollY > 40);
  }, []);

  useEffect(() => {
    window.addEventListener("scroll", handleScroll, { passive: true });
    return () => window.removeEventListener("scroll", handleScroll);
  }, [handleScroll]);

  const featuresRef = useReveal();
  const stepsRef = useReveal();

  return (
    <div className="landing">
      <div className="landing-bg" />

      {/* ── Nav ── */}
      <nav className={`landing-nav${scrolled ? " scrolled" : ""}`}>
        <AnimatedLogo className="nav-brand" />
        <div className="nav-links">
          <a href="#features">Features</a>
          <a href="#how-it-works">How it works</a>
          <a href="/docs/">Docs</a>
          <a href="https://github.com/distensor/distensor">GitHub</a>
          <Link to="/login" className="nav-cta">
            Console
          </Link>
        </div>
      </nav>

      {/* ── Hero ── */}
      <section className="hero hero-split">
        <div className="hero-text">
          <div className="hero-enter" style={{
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: "var(--text-faint)",
            letterSpacing: "0.06em",
            textTransform: "uppercase",
            marginBottom: 24,
          }}>
            v0.1.0 | decentralized compute grid
          </div>
          <h1 className="hero-enter">
            Distributed training
            <br />
            for <span className="accent">the rest of us</span>.
          </h1>
          <p className="hero-sub hero-enter">
            Bring your device. Join the grid. Train models without limits.
            <br />
            Explicit 4D parallelism. PyTorch-native. You control the topology.
          </p>
          <div className="hero-actions hero-enter">
            <a href="/docs/" className="btn-primary">
              Read the docs
            </a>
            <Link to="/login" className="btn-secondary">
              Open console
            </Link>
          </div>
        </div>
        <div className="hero-globe hero-enter">
          <Globe />
        </div>
      </section>

      {/* ── Computation Graph — immediately visible below hero ── */}
      <section style={{ position: "relative", zIndex: 1, maxWidth: 1200, margin: "0 auto", padding: "0 40px 48px" }}>
        <TopologyViz />
      </section>

      {/* ── Install + Stats ── */}
      <div className="stats-bar">
        <div className="stat-item" style={{ gridColumn: "1 / -1" }}>
          <InstallSnippet />
        </div>
      </div>

      <div className="stats-bar" style={{ marginTop: 0 }}>
        <div className="stat-item">
          <div className="stat-value">4D</div>
          <div className="stat-label">Parallelism dimensions</div>
        </div>
        <div className="stat-item">
          <div className="stat-value">
            &lt;<CountUp target={1} />ms
          </div>
          <div className="stat-label">TP AllReduce latency</div>
        </div>
        <div className="stat-item">
          <div className="stat-value">
            <CountUp target={5} />
          </div>
          <div className="stat-label">Compute backends</div>
        </div>
        <div className="stat-item">
          <div className="stat-value">MIT</div>
          <div className="stat-label">License</div>
        </div>
      </div>

      {/* ── Features ── */}
      <section id="features" className="landing-section">
        <div ref={featuresRef} className="reveal">
          <h2>Explicit 4D parallelism</h2>
          <p className="section-sub">
            No magic auto-sharding. You define exactly how your model
            distributes — StageMapping for pipeline stages, ShardingSpec for
            tensor splits.
          </p>
          <div className="features-grid">
            {FEATURES.map((f) => (
              <div key={f.title} className="feature-card">
                <div className="feature-icon">{f.icon}</div>
                <h3>{f.title}</h3>
                <p>{f.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── How It Works ── */}
      <section id="how-it-works" className="landing-section">
        <div ref={stepsRef} className="reveal">
          <h2>Define. Discover. Train.</h2>
          <p className="section-sub">
            From model annotation to converging loss — three steps, no
            infrastructure to manage.
          </p>
          <div className="steps">
            {STEPS.map((s) => (
              <div key={s.num} className="step">
                <div className="step-num">{s.num}</div>
                <h3>{s.title}</h3>
                <p>{s.desc}</p>
                <CodeBlock lang={s.lang}>{s.code}</CodeBlock>
              </div>
            ))}
          </div>

        </div>
      </section>

      {/* ── CTA ── */}
      <section className="landing-section" style={{ textAlign: "center" }}>
        <h2
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 18,
            textTransform: "none",
            color: "var(--text)",
            marginBottom: 16,
          }}
        >
          Start training across the mesh
        </h2>
        <p
          style={{
            color: "var(--text-muted)",
            fontSize: 14,
            maxWidth: 420,
            margin: "0 auto 32px",
          }}
        >
          Read the getting-started guide, spin up a local sandbox, or connect to
          the public mesh.
        </p>
        <div style={{ display: "flex", justifyContent: "center", gap: 16 }}>
          <a href="/docs/" className="btn-primary" style={{
            fontFamily: "var(--font-mono)",
            fontSize: 13,
            fontWeight: 600,
            color: "var(--bg)",
            background: "var(--accent)",
            padding: "12px 28px",
            borderRadius: 4,
            textTransform: "uppercase",
            letterSpacing: "0.06em",
            textDecoration: "none",
            display: "inline-block",
          }}>
            Getting started guide
          </a>
          <a
            href="https://github.com/distensor/distensor"
            className="btn-secondary"
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: 13,
              fontWeight: 500,
              color: "var(--text-muted)",
              border: "1px solid var(--border)",
              padding: "12px 28px",
              borderRadius: 4,
              textTransform: "uppercase",
              letterSpacing: "0.06em",
              textDecoration: "none",
              display: "inline-block",
            }}
          >
            View on GitHub
          </a>
        </div>
      </section>

      {/* ── Footer ── */}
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
