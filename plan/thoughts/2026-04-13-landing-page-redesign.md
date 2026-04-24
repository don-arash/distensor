# Landing Page Redesign

**Date:** 2026-04-13
**Status:** Draft
**Scope:** `ui/apps/console/src/routes/landing.tsx`, `ui/apps/console/src/styles.css` (landing sections)

## Problem

The current landing page reads as "developer tool documentation" — flat layout, basic scroll reveals, a 2D grid topology viz, and no narrative arc. It doesn't communicate technical depth or create a memorable first impression. The new teal palette is in place but the design and layout haven't caught up.

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Narrative structure | 4-act scroll story: Problem → Mesh → Topology → Get Started | Guides the viewer through a story rather than listing features |
| Emotional target | "These people get distributed systems" — technical depth | Matches the audience (ML engineers who understand distributed training) |
| Hero visual | Three.js WebGL particle mesh (Acts 1-2) | Cinematic, GPU-accelerated, shows the product concept visually |
| Topology viz | 3D tree with round nodes, hub root on left, branching rightward | More compelling than flat grid; circular nodes feel like a real graph |
| Features grid | Dropped | Redundant — the topology viz + code snippets communicate the same information |
| Motion level | Cinematic — parallax, particles, scroll-driven assembly, flow animations | First impression matters; ML engineers have capable hardware |
| 3D library | Three.js (full library, tree-shaken) | Rich effects, fast iteration, wide ecosystem. Worth the bundle tradeoff. |
| Mobile fallback | Static SVG for Acts 1-2, no Three.js. Acts 3-4 render normally. | WebGL on mobile is unreliable; graceful degradation. |

## Page Structure

### Nav (persistent)

- Fixed top bar, transparent over Acts 1-2 (Three.js scene shows through)
- Gains `--bg` background + `backdrop-filter: blur(12px)` once user scrolls into Act 3
- Links: Features (→ Act 3), How it works (→ Act 3 code section), Docs, GitHub, Console (teal CTA button)
- Logo: `disTensor` animated character entrance on load

### Act 1 — The Problem

**Viewport:** 100vh fixed. ~150vh of scroll distance (nodes begin drifting inward at the end, hinting at Act 2).

**Three.js scene:**
- ~12 device nodes (same heterogeneous set: A100, RTX 4090, MacBook, M2 Ultra, RTX 3090, M4 Max, V100, H100, RX 7900, Gaming Rig, etc.)
- Nodes are small glowing teal points with JetBrains Mono labels floating beneath
- Scattered randomly at different Z-depths — parallax as scroll progresses
- Faint connection lines between nearby nodes flicker and break (try to connect but can't hold)
- Subtle particle dust drifts through the scene (very low opacity, teal-tinted)
- Background is `--bg` (#0e0e11), no dot grid — the Three.js scene IS the background

**Copy overlaid (HTML, not part of Three.js):**
- Top: version badge `v0.1.0 · decentralized compute grid` — mono, `--text-faint`, uppercase
- Center: `Compute is everywhere.` (large, `--text`) then `Training isn't.` (`--text-muted`) — JetBrains Mono, tight letter-spacing
- Bottom: Two CTA buttons — "Read the docs" (primary teal fill), "Open console" (outline)
- Very bottom: scroll hint arrow

**Scroll behavior (0-100% of Act 1 range):**
- 0-70%: scene is mostly static, subtle particle drift
- 70-100%: nodes begin drifting inward slowly, connection lines stabilize slightly

### Act 2 — The Mesh

**Scroll distance:** ~100vh. Same Three.js canvas continues — no scene change, smooth transition.

**Visual transition (scroll-driven, 0→1):**
- 12 scattered nodes pull inward along curved paths toward their globe positions
- Connection lines solidify — opacity from flickering 0.1-0.3 to steady 0.7
- As connections lock in, a teal light pulse travels along each line (staggered)
- Central hub dot (brighter teal, `#5ce0c8`) fades in at the origin
- Subtle bloom/glow intensifies on connected nodes
- Camera slowly pulls back as the mesh forms, revealing the full structure

**Copy:** One line fades in at ~80% assembly progress:
> "disTensor stitches them into a mesh."

JetBrains Mono, `--text-muted`, centered below scene. No buttons, no badges.

**End state:** Mesh fully assembled, gently rotating. Holds for a beat, then the Three.js scene fades out (opacity → 0 over ~200ms) as Act 3 scrolls up naturally.

### Act 3 — The Topology

**Layout:** Scrolls normally (no fixed positioning). Two sub-sections.

**Sub-section A — 3D Tree Topology Viz:**
- Full-width container, ~70vh height
- 3D tree structure with circular worker nodes:
  - Hub root (glowing teal circle, `#5ce0c8`) on the far left
  - Pipeline stages branch rightward (stage 0 → 1 → 2 → 3)
  - TP rank 0 nodes in front (`translateZ(28px)`, full opacity)
  - TP rank 1 nodes recede behind (`translateZ(-28px)`, ~55% opacity)
  - Leaf nodes (stage 3) slightly smaller than earlier stages
- Circular nodes: 72px diameter, `--surface` background, `--border` border
  - GPU name centered (e.g., "A100", "4090")
  - VRAM below name (e.g., "80GB")
  - Shard + backend label beneath the circle (e.g., "embed · cuda")
  - Active nodes: teal border, teal glow, inner shadow
- Curved SVG bezier branches connecting nodes, with glow on active paths
- Dashed vertical lines between TP pairs (amber `#fbbf24`)
- Animated flow particles (small teal dots) travel along active branches during fwd/bwd pass
- Animation cycle: forward pass (stage 0→3) → TP sync → backward pass (stage 3→0) → TP sync → idle → repeat
- CSS `perspective: 900px` + `rotateX(6deg) rotateY(-10deg)` on the tree container
- Header bar: `[ computation graph ]` title + current phase status
- Legend: forward, backward, TP sync, tp:0 (front), tp:1 (back)
- Entrance animation: scales up from 0.95 → 1.0 with blur-to-sharp as it scrolls into view

**Sub-section B — Code + Explanation (side by side):**
- Left column (60%): two code blocks stacked
  - `StageMapping` definition with regex patterns
  - `ShardingSpec` definition with `Shard(dim=0)`, `Shard(dim=1)`, `Replicate()`
  - Syntax highlighting: teal for keywords/functions, amber for strings, `--text-muted` for comments
- Right column (40%): prose explanations aligned with each code block
  - "Split your model into pipeline stages with regex patterns."
  - "Define how parameters split across TP ranks. Attention heads shard on dim 0, output projections on dim 1, norms replicate."
  - Inter font for prose, `--text-muted`, 12-13px
- Staggered entrance: left slides in, right fades in 200ms later

**Section header:** `[ You control the topology ]` — bracketed style, JetBrains Mono

### Act 4 — Get Started

**Sub-section A — Install + Stats:**
- Install command centered: `$ pip install distensor` in code block
  - Copy-to-clipboard button (subtle, appears on hover)
- Stats bar: 4 items in a row
  - `4D` — Parallelism
  - `<1ms` — TP AllReduce
  - `5` — Backends
  - `MIT` — License
  - Count-up animation triggered on scroll-into-view (existing `CountUp` component)

**Sub-section B — CTA:**
- Headline: "Start training across the mesh" — JetBrains Mono, `--text`
- Two buttons: "Read the docs" (primary), "View on GitHub" (outline)

**Footer:**
- Logo left, links center (GitHub, Docs), "MIT License" right
- Top border `--border`

## Animation & Performance

**Scroll tracking:**
- `IntersectionObserver` to detect which act is in view
- `requestAnimationFrame` loop reads `window.scrollY` and normalizes to 0-1 per act
- No scroll hijacking — the page scrolls normally, Three.js responds to position
- `will-change: transform` on animated elements

**Three.js specifics:**
- Single `WebGLRenderer` instance, single `Scene`, single `PerspectiveCamera`
- Nodes as `Points` or small `SphereGeometry` with `MeshBasicMaterial` (no complex lighting)
- Connection lines as `LineSegments` with custom `ShaderMaterial` for animated opacity
- Bloom via `UnrealBloomPass` from Three.js postprocessing (optional — test performance)
- Dispose renderer, geometries, materials on component unmount
- Target 60fps; skip bloom if frame budget exceeded

**Mobile:**
- Detect via `window.innerWidth < 768` or `navigator.maxTouchPoints > 0`
- Replace Three.js canvas with a static SVG showing the assembled mesh (the Act 2 end state)
- Skip Act 1 → Act 2 transition; start with the mesh already formed
- Single headline + buttons, then directly into Act 3

## Files Changed

| File | Change |
|------|--------|
| `ui/apps/console/src/routes/landing.tsx` | Full rewrite. New 4-act structure, Three.js integration, 3D tree topology component. |
| `ui/apps/console/src/styles.css` | Replace landing-page CSS sections (~lines 782-1562) with new styles for acts, 3D tree, round nodes. |
| `ui/apps/console/package.json` | Add `three` dependency and `@types/three` dev dependency. |
| `ui/pnpm-lock.yaml` | Updated by pnpm install. |

## What Gets Removed

- `Globe` component (replaced by Three.js particle mesh)
- `TopologyViz` component (replaced by 3D tree)
- `CodeBlock` component (simplified inline, same syntax highlighting logic)
- `FEATURES` array and features grid section
- `STEPS` array and steps section
- `InstallSnippet` component (inlined into Act 4)
- All landing CSS classes for removed components (`.globe-*`, `.topo-*`, `.features-grid`, `.feature-card`, `.steps`, `.step`, etc.)

## What Gets Kept/Adapted

- `AnimatedLogo` component (nav)
- `Logo` component (footer)
- `CountUp` component (stats bar)
- `useReveal` hook (adapted for Act 3 entrance)
- Scroll-detection pattern (adapted from current `handleScroll` for nav)
- Responsive media queries (updated for new layout)
