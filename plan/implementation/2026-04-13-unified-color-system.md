# Unified Color System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the duplicated Terminal Noir color system with a single-source two-tier design token system (teal accent, warm charcoal surfaces, monospace-forward typography) shared between the console and docs.

**Architecture:** A new `@distensor/design-tokens` package in the pnpm monorepo holds all CSS custom properties (primitives + semantics). The console imports it directly. The docs build syncs primitive values into `custom.css` via a Makefile step before Sphinx runs.

**Tech Stack:** CSS custom properties, pnpm workspace, Make, Sphinx/pydata-sphinx-theme

---

### Task 1: Create the design-tokens package

**Files:**
- Create: `ui/packages/design-tokens/package.json`
- Create: `ui/packages/design-tokens/tokens.css`

- [ ] **Step 1: Create package.json**

```json
{
  "name": "@distensor/design-tokens",
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "exports": {
    "./tokens.css": "./tokens.css"
  }
}
```

- [ ] **Step 2: Create tokens.css with all primitives and semantics**

```css
/* ============================================================================
   disTensor Design Tokens — Single source of truth
   ============================================================================
   Tier 1: Primitives (raw values, named by hue/shade)
   Tier 2: Semantics (purpose-driven, reference primitives)
   Components ONLY use semantic tokens.
   ============================================================================ */

:root {
  /* ── Tier 1: Primitives ── */

  /* Teal */
  --teal-900: #0d3d35;
  --teal-800: #145c52;
  --teal-700: #1e8a7a;
  --teal-600: #28a594;
  --teal-500: #36b5a0;
  --teal-400: #5ce0c8;
  --teal-300: #a0f0e0;

  /* Gray (warm-cool) */
  --gray-950: #0e0e11;
  --gray-900: #131316;
  --gray-800: #1b1b1f;
  --gray-700: #242428;
  --gray-600: #2e2e33;
  --gray-500: #555555;
  --gray-400: #888888;
  --gray-300: #b0b0b0;
  --gray-200: #d4d4d4;
  --gray-100: #ececec;

  /* Green */
  --green-400: #4ade80;
  --green-600: #16a34a;

  /* Amber */
  --amber-400: #fbbf24;
  --amber-600: #d97706;

  /* Red */
  --red-400: #f87171;
  --red-600: #dc2626;

  /* Syntax highlighting (docs + code blocks) */
  --purple-400: #c084fc;
  --sky-400: #38bdf8;
  --pink-400: #f472b6;

  /* ── Tier 2: Semantic Tokens ── */

  /* Accent */
  --accent: var(--teal-500);
  --accent-bright: var(--teal-400);
  --accent-dim: rgba(54, 181, 160, 0.12);
  --accent-glow: rgba(54, 181, 160, 0.25);

  /* Surfaces */
  --bg: var(--gray-950);
  --surface: var(--gray-900);
  --surface-raised: var(--gray-800);
  --surface-overlay: var(--gray-700);

  /* Borders */
  --border: var(--gray-700);
  --border-bright: var(--gray-600);

  /* Text */
  --text-heading: var(--gray-100);
  --text: var(--gray-200);
  --text-muted: var(--gray-400);
  --text-faint: var(--gray-500);

  /* Status */
  --status-active: var(--teal-500);
  --status-success: var(--green-400);
  --status-warning: var(--amber-400);
  --status-error: var(--red-400);

  /* Typography */
  --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  --font-body: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;

  /* Dot grid */
  --grid-size: 24px;
  --dot-color: rgba(54, 181, 160, 0.06);
}
```

- [ ] **Step 3: Commit**

```bash
git add ui/packages/design-tokens/package.json ui/packages/design-tokens/tokens.css
git commit -m "feat(ui): add @distensor/design-tokens package with two-tier token system"
```

---

### Task 2: Wire the console to import design tokens

**Files:**
- Modify: `ui/apps/console/package.json`
- Modify: `ui/apps/console/src/main.tsx:10`
- Modify: `ui/apps/console/index.html:9-12`

- [ ] **Step 1: Add design-tokens dependency to console package.json**

Add to `dependencies`:
```json
"@distensor/design-tokens": "workspace:*"
```

- [ ] **Step 2: Import tokens before styles in main.tsx**

Change line 10 from:
```tsx
import "./styles.css";
```
to:
```tsx
import "@distensor/design-tokens/tokens.css";
import "./styles.css";
```

- [ ] **Step 3: Update Google Fonts in index.html**

Replace the font link (line 10-12):
```html
<link
  href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600;700&display=swap"
  rel="stylesheet"
/>
```

- [ ] **Step 4: Run pnpm install to link the workspace dependency**

Run: `cd ui && pnpm install`
Expected: lockfile updates, `@distensor/design-tokens` linked

- [ ] **Step 5: Commit**

```bash
git add ui/apps/console/package.json ui/apps/console/src/main.tsx ui/apps/console/index.html ui/pnpm-lock.yaml
git commit -m "feat(console): wire design-tokens package import and switch fonts to Inter"
```

---

### Task 3: Migrate console styles.css to new tokens

**Files:**
- Modify: `ui/apps/console/src/styles.css` (entire file)

This is the largest task — delete the `:root` block and replace all old variable names and hardcoded hex values throughout the 1,562-line file.

- [ ] **Step 1: Delete the `:root` block (lines 5-45)**

Remove the entire `:root { ... }` block. The tokens now come from `@distensor/design-tokens/tokens.css`.

- [ ] **Step 2: Update the file header comment**

Replace:
```css
/* ============================================================================
   disTensor Design System — "Mission Control × Terminal Noir"
   ============================================================================ */
```
with:
```css
/* ============================================================================
   disTensor Console — Component Styles
   Tokens imported from @distensor/design-tokens
   ============================================================================ */
```

- [ ] **Step 3: Global find/replace of renamed CSS variables**

Apply these replacements throughout the file (exact variable names, case-sensitive):

| Find | Replace |
|------|---------|
| `var(--void)` | `var(--bg)` |
| `var(--surface-2)` | `var(--surface-raised)` |
| `var(--surface-3)` | `var(--surface-overlay)` |
| `var(--text-dim)` | `var(--text-muted)` |
| `var(--text-muted)` (the OLD text-muted, now `--text-faint`) | `var(--text-faint)` |
| `var(--font-display)` | `var(--font-body)` |
| `var(--blue)` | `var(--accent)` |
| `var(--blue-dim)` | `var(--accent-dim)` |
| `var(--green)` | `var(--status-success)` |
| `var(--green-dim)` | `rgba(74, 222, 128, 0.1)` |
| `var(--amber)` | `var(--status-warning)` |
| `var(--amber-dim)` | `rgba(251, 191, 36, 0.1)` |
| `var(--red)` | `var(--status-error)` |
| `var(--red-dim)` | `rgba(248, 113, 113, 0.1)` |
| `var(--accent-mid)` | `var(--accent-dim)` |

**IMPORTANT ordering:** The old `--text-muted` (value `#555555`) maps to new `--text-faint`. The old `--text-dim` (value `#888888`) maps to new `--text-muted`. Process `--text-muted` → `--text-faint` FIRST, then `--text-dim` → `--text-muted`, to avoid double-replacement.

Similarly for `--blue` which was a status color (running/busy): it becomes `--accent` since the accent IS the active/running state in the new system.

- [ ] **Step 4: Replace hardcoded hex hover colors**

These hardcoded hex values appear in hover/glow states and need updating:

| Find | Replace | Context |
|------|---------|---------|
| `#5fff3a` | `var(--accent-bright)` | Link hover, button hover, nav CTA hover |
| `rgba(57, 255, 20, 0.1)` | `rgba(54, 181, 160, 0.1)` | CTA glow keyframe |
| `rgba(57, 255, 20, 0.2)` | `rgba(54, 181, 160, 0.2)` | CTA glow keyframe |
| `rgba(57, 255, 20, 0.05)` | `rgba(54, 181, 160, 0.05)` | Globe SVG filter |
| `rgba(5, 7, 10, 0.85)` | `rgba(14, 14, 17, 0.85)` | Scrolled nav background (match --bg) |

- [ ] **Step 5: Update font-family on body reset**

Change line 63:
```css
font-family: var(--font-body);
```
to:
```css
font-family: var(--font-mono);
```

This makes monospace the default. Components needing the sans body font explicitly use `var(--font-body)`.

- [ ] **Step 6: Update button base font-family**

Change line 84:
```css
font-family: var(--font-body);
```
to:
```css
font-family: var(--font-mono);
```

- [ ] **Step 7: Verify the console dev server renders correctly**

Run: `cd ui && pnpm --filter console dev`
Expected: Console loads at `http://localhost:5173` with teal accent, warm charcoal backgrounds, Inter for prose, JetBrains Mono for UI chrome.

- [ ] **Step 8: Commit**

```bash
git add ui/apps/console/src/styles.css
git commit -m "feat(console): migrate styles.css to design token semantics"
```

---

### Task 4: Migrate inline CSS variables in TSX components

**Files:**
- Modify: `ui/apps/console/src/routes/login.tsx`
- Modify: `ui/apps/console/src/routes/onboarding.tsx`
- Modify: `ui/apps/console/src/routes/settings.tsx`
- Modify: `ui/apps/console/src/routes/runs/new.tsx`
- Modify: `ui/apps/console/src/routes/workers/detail.tsx`
- Modify: `ui/apps/console/src/routes/admin/providers.tsx`
- Modify: `ui/apps/console/src/routes/admin/workers.tsx`
- Modify: `ui/apps/console/src/routes/landing.tsx`

- [ ] **Step 1: Global find/replace across all TSX files**

Apply the same variable renames from Task 3 Step 3 to all `.tsx` files in `ui/apps/console/src/`. Key replacements needed:

| File | Find | Replace |
|------|------|---------|
| login.tsx | `var(--void)` | `var(--bg)` |
| login.tsx | `var(--surface-2)` | `var(--surface-raised)` |
| login.tsx | `var(--surface-3)` | `var(--surface-overlay)` |
| login.tsx | `var(--text-dim)` | `var(--text-muted)` |
| login.tsx | `var(--text-muted)` (old) | `var(--text-faint)` |
| login.tsx | `var(--font-display)` | `var(--font-body)` |
| workers/detail.tsx | `var(--blue)` | `var(--accent)` |
| workers/detail.tsx | `var(--blue-dim)` | `var(--accent-dim)` |
| admin/providers.tsx | `var(--green)` | `var(--status-success)` |
| admin/providers.tsx | `var(--amber)` | `var(--status-warning)` |
| admin/providers.tsx | `var(--red)` | `var(--status-error)` |
| admin/workers.tsx | `var(--green)` | `var(--status-success)` |
| admin/workers.tsx | `var(--amber)` | `var(--status-warning)` |
| admin/workers.tsx | `var(--red)` | `var(--status-error)` |
| onboarding.tsx | `var(--font-display)` | `var(--font-body)` |
| settings.tsx | `var(--font-display)` | `var(--font-body)` |
| landing.tsx | `var(--void)` | `var(--bg)` |

**IMPORTANT ordering:** Same as Task 3 — rename old `--text-muted` to `--text-faint` first, then old `--text-dim` to `--text-muted`.

The tricky part: in inline styles, old `--text-muted` was used for subtle labels (value `#555555`) and old `--text-dim` was used for secondary text (value `#888888`). Review each usage to confirm the mapping is correct:
- `color: "var(--text-muted)"` in the old code (secondary labels) → should become `var(--text-faint)` (the `#555555` role)
- `color: "var(--text-dim)"` in the old code (descriptions) → should become `var(--text-muted)` (the `#888888` role)

Actually, reviewing the old system more carefully:
- Old `--text-dim: #888888` was used for secondary text, descriptions → maps to new `--text-muted` (still `#888888`)
- Old `--text-muted: #555555` was used for disabled, placeholders, subtle labels → maps to new `--text-faint` (still `#555555`)

So in TSX files:
- `"var(--text-dim)"` → `"var(--text-muted)"`
- `"var(--text-muted)"` → `"var(--text-faint)"`

Process all `--text-muted` → `--text-faint` first in each file, then `--text-dim` → `--text-muted`.

- [ ] **Step 2: Verify no old variable names remain**

Run: `grep -rn 'var(--void)\|var(--surface-2)\|var(--surface-3)\|var(--text-dim)\|var(--font-display)\|var(--blue)\|var(--green-dim)\|var(--amber-dim)\|var(--red-dim)\|var(--accent-mid)' ui/apps/console/src/`
Expected: No matches.

Run: `grep -rn 'var(--blue-dim)\|var(--blue[^-])' ui/apps/console/src/`
Expected: No matches (--blue should be fully gone).

- [ ] **Step 3: Commit**

```bash
git add ui/apps/console/src/routes/
git commit -m "feat(console): rename CSS variables in TSX inline styles"
```

---

### Task 5: Migrate docs custom.css to new palette

**Files:**
- Modify: `docs/_static/custom.css`
- Modify: `docs/conf.py`

- [ ] **Step 1: Rewrite custom.css with the new palette**

Replace the entire file. The structure stays the same — force dark on all pydata-sphinx-theme states — but every color value updates to the new palette.

Key changes:
- Font import: `Outfit` → `Inter`
- All `#39ff14` (old green accent) → `#36b5a0` (teal-500) for primary, `#5ce0c8` (teal-400) for bright
- All `#5b9bf5` (old blue) → `#36b5a0` (accent) for active states, keep `#5b9bf5` only for info admonitions if needed — actually no, info becomes teal too
- All `#0a0a0a` backgrounds → `#0e0e11` (gray-950)
- All `#111111` surfaces → `#131316` (gray-900)
- All `#1a1a1a` → `#1b1b1f` (gray-800)
- All `#222222` borders → `#242428` (gray-700)
- All `#333333` bright borders → `#2e2e33` (gray-600)
- All `#e0e0e0` text → `#d4d4d4` (gray-200) for body, `#ececec` (gray-100) for headings
- `#888888` muted → stays `#888888` (gray-400)
- `#555555` faint → stays `#555555` (gray-500)
- Body font: `"Outfit"` → `"Inter"`
- Link hover: `#5bff42` → `#5ce0c8`
- Code block bg: `#0d0d0d` → `#0e0e11`
- Inline code bg: `rgba(57, 255, 20, 0.08)` → `rgba(54, 181, 160, 0.08)`
- Inline code color: `#39ff14` → `#5ce0c8`
- Card hover border: `#39ff14` → `#36b5a0`
- Button primary bg: `#39ff14` → `#36b5a0`, hover `#2dd610` → `#28a594`
- Button primary text: `#0a0a0a` → `#0e0e11`
- Secondary button/badge: `#5b9bf5` → `#36b5a0`
- Admonition note border: `#5b9bf5` → `#36b5a0`
- Admonition tip/hint border: `#4ade80` → stays `#4ade80`
- Card header/footer: `#161616` → `#131316`
- Card background: `#1a1a1a` → `#1b1b1f`
- Card border: `#2a2a2a` → `#242428`
- Table header bg: `#111111` → `#131316`
- Table header border: `#333333` → `#2e2e33`
- Table row border: `#1a1a1a` → `#1b1b1f`
- Scrollbar track: `#0a0a0a` → `#0e0e11`
- Scrollbar thumb: `#333333` → `#2e2e33`
- Scrollbar thumb hover: `#444444` → `#3a3a3f`
- Mobile offcanvas bg: `#0a0a0a` → `#0e0e11`
- Sidebar link: `#c0c0c0` → `#d4d4d4`
- Syntax highlight function/class: `#5b9bf5` → stays `#5b9bf5` (keep for syntax readability)
- Syntax highlight built-in/decorator: `#38bdf8` → stays `#38bdf8`

The full replacement file should maintain the same CSS structure and selectors, just with updated color values.

- [ ] **Step 2: Update conf.py Google Fonts URL**

In `docs/conf.py`, the fonts are loaded via the theme's `html_css_files`. The current import is at the top of `custom.css` line 7. Update:

```css
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap");
```

And update the body font-family rule:
```css
body {
  font-family: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
}
```

- [ ] **Step 3: Build docs to verify**

Run: `make docs-build`
Expected: Build succeeds, no warnings related to CSS.

- [ ] **Step 4: Commit**

```bash
git add docs/_static/custom.css docs/conf.py
git commit -m "feat(docs): migrate custom.css to new teal palette and Inter font"
```

---

### Task 6: Add token sync to Makefile docs-build target

**Files:**
- Modify: `Makefile:259-260`

- [ ] **Step 1: Add the sync-tokens step inside docs-build**

Replace the current `docs-build` target:

```makefile
docs-build:
	uv run python -m sphinx -b html docs docs/_build/html
```

with:

```makefile
docs-build:
	@echo "Syncing design tokens into docs CSS..."
	@python -c "\
	import re, pathlib; \
	tokens = pathlib.Path('ui/packages/design-tokens/tokens.css').read_text(); \
	m = re.search(r'/\* ── Tier 1: Primitives ──.*?(?=/\* ── Tier 2:)', tokens, re.DOTALL); \
	prims = m.group(0).strip() if m else ''; \
	css_path = pathlib.Path('docs/_static/custom.css'); \
	css = css_path.read_text(); \
	marker_start = '/* ── BEGIN SYNCED TOKENS ── */'; \
	marker_end = '/* ── END SYNCED TOKENS ── */'; \
	if marker_start in css: \
	    css = re.sub(re.escape(marker_start) + r'.*?' + re.escape(marker_end), marker_start + '\n  ' + prims.replace(chr(10), chr(10) + '  ') + '\n  ' + marker_end, css, flags=re.DOTALL); \
	    css_path.write_text(css); \
	    print('Tokens synced.'); \
	else: \
	    print('WARNING: sync markers not found in custom.css, skipping token sync.');"
	uv run python -m sphinx -b html docs docs/_build/html
```

- [ ] **Step 2: Add sync markers to docs custom.css**

Inside the `html, html[data-theme="light"], html[data-theme="dark"] {` block in `custom.css`, wrap the primitive-equivalent values with markers:

```css
  /* ── BEGIN SYNCED TOKENS ── */
  /* (primitives synced from ui/packages/design-tokens/tokens.css) */
  /* ── END SYNCED TOKENS ── */
```

These markers let the sync script replace the primitive values block on each build. For the initial version, the primitive values are already hardcoded in custom.css from Task 5 — the sync just ensures they stay in sync going forward.

- [ ] **Step 3: Test the sync**

Run: `make docs-build`
Expected: "Syncing design tokens into docs CSS..." then "Tokens synced." then Sphinx build completes.

- [ ] **Step 4: Commit**

```bash
git add Makefile docs/_static/custom.css
git commit -m "build: sync design tokens into docs CSS during docs-build"
```

---

### Task 7: Final verification

**Files:** None (verification only)

- [ ] **Step 1: Run the console dev server and verify visually**

Run: `cd ui && pnpm --filter console dev`

Check in browser at `http://localhost:5173`:
- Login page: teal accent on warm charcoal, JetBrains Mono UI, Inter for descriptions
- Dashboard: sidebar with teal active state, cards with correct borders
- Run list: running badge is teal (accent-dim bg + accent-bright text), completed is green, failed is red
- Worker detail: charts use teal accent and accent-dim fills
- Landing page: teal CTA buttons, teal dot grid, teal globe accents
- No leftover neon green (#39ff14) or old blue (#5b9bf5) anywhere in UI chrome

- [ ] **Step 2: Build docs and verify**

Run: `make docs-build && cd docs/_build/html && python -m http.server 8080`

Check in browser at `http://localhost:8080`:
- Teal accent on links, sidebar active state, inline code
- Warm charcoal backgrounds (not true black)
- Inter body font, JetBrains Mono code font
- Cards hover with teal border
- Admonitions have correct colored left borders
- Syntax highlighting remains colorful and readable

- [ ] **Step 3: Grep for any remaining old values**

Run: `grep -rn '#39ff14\|#5b9bf5\|#5fff3a\|#5bff42' ui/apps/console/src/ docs/_static/`
Expected: No matches.

Run: `grep -rn 'var(--void)\|var(--surface-2)\|var(--surface-3)\|var(--text-dim)\|var(--accent-mid)\|var(--font-display)' ui/apps/console/src/`
Expected: No matches.

- [ ] **Step 4: Commit any fixes, then final commit**

If any straggler references were found and fixed:
```bash
git add -A
git commit -m "fix(ui): clean up remaining old color/variable references"
```
