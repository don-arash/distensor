# Unified Color System

**Date:** 2026-04-13
**Status:** Draft
**Scope:** Console UI (`ui/`), Documentation (`docs/`)

## Problem

The console and docs define the same color palette independently in two CSS files. Values can drift. The current neon green (`#39ff14`) accent sits too close to Modal's brand green. There is no separation between primitive values and semantic purpose, making palette changes expensive.

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Primary accent | Teal `#36b5a0` / bright `#5ce0c8` | Distinct from Modal's green. "Distributed network" connotation. Muted base + bright variant gives range without fatigue. |
| Surfaces | Warm charcoal (`#0e0e11` → `#131316` → `#1b1b1f` → `#242428`) | Softer than true black. Slight cool undertone complements teal. |
| Typography | JetBrains Mono (UI chrome) + Inter (prose) | Monospace-forward identity. Inter replaces Outfit — tighter, more infra-native. |
| Status model | Cyan = active/running. Green/amber/red for success/warning/error. | Accent does double duty. Three semantic statuses instead of four. |
| Token architecture | Two-tier: primitives → semantics | Components only reference semantics. Palette swaps require changing only primitive values. |
| Single source | `ui/packages/design-tokens/tokens.css` | Console imports directly. Docs gets a synced copy via build step. |
| Dark mode | Dark-only, no theme switching | Same as today. Matches audience expectations. |

## Token Architecture

### Tier 1 — Primitives

Raw values named by hue and shade. Never referenced directly by components.

**Teal ramp:**

| Token | Value | 
|-------|-------|
| `--teal-900` | `#0d3d35` |
| `--teal-800` | `#145c52` |
| `--teal-700` | `#1e8a7a` |
| `--teal-600` | `#28a594` |
| `--teal-500` | `#36b5a0` |
| `--teal-400` | `#5ce0c8` |
| `--teal-300` | `#a0f0e0` |

**Gray ramp (warm-cool):**

| Token | Value |
|-------|-------|
| `--gray-950` | `#0e0e11` |
| `--gray-900` | `#131316` |
| `--gray-800` | `#1b1b1f` |
| `--gray-700` | `#242428` |
| `--gray-600` | `#2e2e33` |
| `--gray-500` | `#555555` |
| `--gray-400` | `#888888` |
| `--gray-300` | `#b0b0b0` |
| `--gray-200` | `#d4d4d4` |
| `--gray-100` | `#ececec` |

**Status colors:**

| Token | Value |
|-------|-------|
| `--green-400` | `#4ade80` |
| `--green-600` | `#16a34a` |
| `--amber-400` | `#fbbf24` |
| `--amber-600` | `#d97706` |
| `--red-400` | `#f87171` |
| `--red-600` | `#dc2626` |

### Tier 2 — Semantic Tokens

Purpose-driven names that reference primitives. These are what components use.

**Accent:**

| Token | Maps to | Usage |
|-------|---------|-------|
| `--accent` | `teal-500` | Links, labels, active borders |
| `--accent-bright` | `teal-400` | Hover states, emphasis, badges |
| `--accent-dim` | `teal-500 @ 12%` | Tinted backgrounds |
| `--accent-glow` | `teal-500 @ 25%` | Focus rings, highlights |

**Surfaces:**

| Token | Maps to | Usage |
|-------|---------|-------|
| `--bg` | `gray-950` | Page background |
| `--surface` | `gray-900` | Cards, sidebar |
| `--surface-raised` | `gray-800` | Modals, dropdowns |
| `--surface-overlay` | `gray-700` | Tooltips, popovers |

**Borders:**

| Token | Maps to | Usage |
|-------|---------|-------|
| `--border` | `gray-700` | Default borders |
| `--border-bright` | `gray-600` | Hover, active states |

**Text:**

| Token | Maps to | Usage |
|-------|---------|-------|
| `--text-heading` | `gray-100` | Headings |
| `--text` | `gray-200` | Body text |
| `--text-muted` | `gray-400` | Secondary text, labels |
| `--text-faint` | `gray-500` | Disabled, placeholders |

**Status:**

| Token | Maps to | Usage |
|-------|---------|-------|
| `--status-active` | `accent` | Running, live, busy |
| `--status-success` | `green-400` | Completed, idle, healthy |
| `--status-warning` | `amber-400` | Queued, draining, pending |
| `--status-error` | `red-400` | Failed, cancelled, unhealthy |

## Typography

| Token | Value | Usage |
|-------|-------|-------|
| `--font-mono` | `"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace` | Nav, labels, badges, data values, buttons, code |
| `--font-body` | `"Inter", -apple-system, BlinkMacSystemFont, sans-serif` | Descriptions, docs prose, long-form tooltips |

- Letter spacing: `-0.01em` on mono UI text, `0` on body prose
- Font weights: 400 (regular), 500 (medium), 600 (semibold — headings/buttons only)
- Ratio: ~80% mono / 20% sans in console, ~60% sans / 40% mono in docs

## File Structure

```
ui/packages/design-tokens/
├── tokens.css          ← single source of truth
└── package.json        ← @distensor/design-tokens
```

**Console** (`ui/apps/console/`): imports `@distensor/design-tokens/tokens.css` directly. `styles.css` drops its `:root` color/font block and references semantic tokens throughout.

**Docs** (`docs/_static/`): `custom.css` receives a generated block of primitive CSS variable definitions. The sync runs as part of `make docs-build` before Sphinx executes.

## Migration — Variable Name Mapping

| Old | New |
|-----|-----|
| `--void` | `--bg` |
| `--surface` | `--surface` |
| `--surface-2` | `--surface-raised` |
| `--surface-3` | `--surface-overlay` |
| `--text` | `--text` |
| `--text-dim` | `--text-muted` |
| `--text-muted` | `--text-faint` |
| `--border` | `--border` |
| `--border-bright` | `--border-bright` |
| `--accent` | `--accent` |
| `--accent-dim` | `--accent-dim` |
| `--accent-mid` | (dropped — use `--accent-dim` or `--accent-glow`) |
| `--accent-glow` | `--accent-glow` |
| `--blue` | `--status-active` (where used for running state) |
| `--green` | `--status-success` |
| `--amber` | `--status-warning` |
| `--red` | `--status-error` |
| `--blue-dim` | `--accent-dim` |
| `--green-dim` | `rgba(74, 222, 128, 0.1)` inline |
| `--amber-dim` | `rgba(251, 191, 36, 0.1)` inline |
| `--red-dim` | `rgba(248, 113, 113, 0.1)` inline |
| `--dot-color` | (derive from accent @ 6%) |
| `--font-display` | `--font-body` |
| `--font-body` | `--font-body` |
| `--font-mono` | `--font-mono` |

## Files Changed

| File | Change |
|------|--------|
| `ui/packages/design-tokens/tokens.css` | **New.** All primitives and semantic tokens. |
| `ui/packages/design-tokens/package.json` | **New.** Package definition for `@distensor/design-tokens`. |
| `ui/apps/console/src/styles.css` | Delete `:root` block. Import tokens. Replace all old variable names and hex values. |
| `ui/apps/console/index.html` | Update Google Fonts link: Outfit → Inter. |
| `docs/_static/custom.css` | Replace top section with synced primitives. Update all hex values and variable names. Switch font imports. |
| `docs/conf.py` | Update Google Fonts import URL. |
| `Makefile` | Add token sync step inside `docs-build` target. |
| `pnpm-workspace.yaml` | Already includes `packages/*` — no change needed (verify). |

No component logic changes. No JS changes. Purely CSS token swap and color/font updates.
