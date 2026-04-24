# TUI Redesign — Warm Operator

**Date:** 2026-04-13
**Status:** Approved
**Mockups:** `.superpowers/brainstorm/19008-1776063537/content/full-screens.html`

## Problem

The current TUI dashboard is a bare-bones Textual prototype: plain `Static` widgets with manually formatted strings, minimal CSS, Textual's default theme, no visual hierarchy, no branding, and hidden keyboard-only navigation. It doesn't feel like a finished product.

## Goals

1. Make the TUI intuitive — reduce friction to find information and navigate
2. Make it visually polished — a branded, expressive product experience
3. Consolidate the most important data (connection status, health, activity, usage) so it's visible at a glance without screen-switching

## Design Direction: Warm Operator

Dark background (`#0c0c10`), monospace throughout, amber (`#f59e0b`) and indigo (`#6366f1`) accent palette, ASCII art logo. Feels like a purpose-built ops tool — branded and distinctive without being fatiguing.

## Color Palette

| Token | Hex | Usage |
|-------|-----|-------|
| `bg` | `#0c0c10` | Screen background |
| `surface` | `#18181b` | Card/panel backgrounds (optional elevation) |
| `border` | `#1e1e2a` | All borders, dividers |
| `border-dim` | `#16161e` | Table row separators |
| `text` | `#e4e4e7` | Primary text (names, values, titles) |
| `text-muted` | `#a1a1aa` | Secondary text |
| `text-dim` | `#71717a` | Tertiary text, labels |
| `text-faint` | `#52525b` | Metric labels, timestamps |
| `text-ghost` | `#3f3f46` | Disabled, empty-state text |
| `amber` | `#f59e0b` | Primary accent — logo, active nav, GPU bar, warnings |
| `indigo` | `#6366f1` | Secondary accent — CPU bar, INFO log level |
| `green` | `#22c55e` | Connection status, health passing, running status |
| `red` | `#ef4444` | Health failing, ERROR log level, disconnected |
| `footer-bg` | `#0a0a0e` | Footer bar background |

## Layout

Persistent two-column layout on all screens:

```
┌─────────────────────────────────────────────────────┐
│ Sidebar (200 cols)  │  Main Content (flex)           │
│                     │                                │
│  ASCII Logo         │  Header Bar                    │
│  disTensor          │  ─────────────────────────     │
│  provider node      │                                │
│                     │  [screen content]              │
│  ▸ dashboard   [d]  │                                │
│    health      [h]  │                                │
│    logs        [l]  │                                │
│    settings    [s]  │                                │
│                     │                                │
│  ─────────────      │                                │
│  ● connected        │                                │
│  node-7f3a · mps    │                                │
├─────────────────────┴────────────────────────────────┤
│  [d] dashboard  [h] health  [l] logs  [s] settings   │
└─────────────────────────────────────────────────────┘
```

### Sidebar (persistent across all screens)

- **ASCII logo** — stylized tensor blocks in amber:
  ```
  ╺━━╸╺━━╸╺━━╸
  ┃▓▓┃┃▓▓┃┃▓▓┃
  ╺━━╸╺━━╸╺━━╸
  ```
- **Product name** — "disTensor" in `text` color, "provider node" in `text-ghost`
- **Navigation** — 4 items (dashboard, health, logs, settings). Active item has amber text, amber left border, amber arrow (`▸`). Each shows its keybinding in `text-ghost`. Inactive items are `text-dim`
- **Connection status** (bottom, above footer) — green/red dot + "connected"/"disconnected" label. Below: node ID, backend, memory (e.g. "node-7f3a · mps · 8 GB")

### Footer Bar (persistent across all screens)

- Background: `footer-bg`
- Shows all keybindings available on the current screen as `[key] label` pairs
- Keys rendered as small badges (`text-dim` on `border` background)

### Main Content Header (per screen)

- Left: screen title in `text` bold
- Right: contextual metadata varying by screen

## Screens

### 1. Dashboard (default)

**Header meta:** `uptime {amber}2h 14m{/} · heartbeat {green}1.2s ago{/}`

**Metric cards row** — 3 cards side by side:

| Card | Big value | Detail | Bar color |
|------|-----------|--------|-----------|
| GPU Memory | `6.2` / 8.0 GB | — | amber |
| CPU | `34` % | — | indigo |
| Shards | `2` active | `loss: 2.3410 · grad: 0.8721` | — |

Each card: `border` outline, `metric-label` in `text-faint` uppercase, big number in `text` bold 22px-equivalent, unit in `text-faint`. GPU and CPU cards have a 5px progress bar below the value.

**Active Work panel** — bordered panel with table:
- Column headers: `JOB`, `STAGE`, `RANK`, `STATUS` in `text-ghost` uppercase
- Rows: job name in `text`, other fields in `text-dim`, status as `● running` in `green`
- Idle state: centered "waiting for work" message with `○` icon and "node registered and ready" subtitle in `text-ghost`

**Health strip** — inline row at the bottom of main content. Each check as `✓ Name` (green) or `✗ Name` (red). Compact, at-a-glance summary — the Health screen has the full detail.

### 2. Health

**Header meta:** `last checked {text-muted}4s ago{/} · [r] refresh`

**Summary counters** — 3 small metric cards: Passing (green), Failing (red), Total. Centered values.

**Health grid** — 2-column grid of bordered cards, one per check:
- Left: status icon (`✓` green or `✗` red)
- Center: check name in `text`
- Right: detail string (version, endpoint, etc.) in `text-faint`
- Failing checks get a red-tinted border (`rgba(239,68,68,0.3)`) and red text

### 3. Logs

**Header meta:** follow/paused badge + `200 lines · [f] toggle · [c] clear`

**Follow badge:** green background tint + "● follow" when active, amber tint + "● paused" when paused.

**Log viewer** — structured columns per line:
- **Timestamp** — `HH:MM:SS` in `text-ghost`, fixed width
- **Level** — fixed width, color-coded: `INFO` = indigo, `WARN` = amber, `ERROR` = red, `DEBUG` = `text-ghost`
- **Message** — `text-muted`

Log lines are parsed from the raw log string. If a line can't be parsed (no recognizable level), render the whole line in `text-dim`.

Auto-scroll to bottom when follow mode is on. When the user scrolls up, auto-pause follow mode.

### 4. Settings

**Header meta:** `read-only`

Settings grouped into bordered panels by category:

**Credentials**
- API Key → badge: green "● set" or red "● not set"

**Endpoints**
- Hub → endpoint string
- Cloud API → endpoint string

**Node**
- Node ID → value
- Device → value
- Status Port → value

**Paths**
- Log File → path in `text-faint` (dimmed, less important)
- Config File → path in `text-faint`

Each panel has an uppercase `text-faint` header. Rows are label (fixed 180px-equiv width, `text-faint`) + value (`text`).

## Component Architecture

### New Textual Widgets

- **`Sidebar`** — `Vertical` container. Holds logo, nav items, connection status. Composed once in the App, shared across screens. Not a separate widget per screen.
- **`NavItem`** — `Static` subclass with active/inactive styling. Renders `▸ name [key]` or `  name [key]`.
- **`MetricCard`** — `Static` subclass. Renders label, big value, optional bar, optional detail line. Has `update_value(big, unit, bar_pct, detail)` method.
- **`WorkTable`** — `Static` subclass for the Active Work panel. Renders columnar shard data or idle state. Has `update_from_shards(shards: list[dict])`.
- **`HealthStrip`** — `Static` subclass for the inline dashboard health summary. Renders `✓/✗ Name` pairs.
- **`HealthGrid`** — `Static` subclass for the full Health screen. 2-column grid of check cards.
- **`LogViewer`** — `Static` subclass for structured log rendering. Parses lines, color-codes levels. Has `update_lines(lines: list[str])` and `follow` toggle.
- **`SettingsPanel`** — `Static` subclass for a settings group. Renders label/value rows.

### App Structure Change

Currently each screen composes its own Header/Footer. The redesign moves to a single App-level composition:

```
ProviderApp.compose():
    Horizontal:
        Sidebar (fixed width)
        ContentSwitcher:
            DashboardContent
            HealthContent
            LogsContent
            SettingsContent
    Footer
```

Screens become regular `Container` subclasses (not `Screen`), swapped via Textual's `ContentSwitcher`. The sidebar and footer are always visible. Navigation updates the `ContentSwitcher.current` and the sidebar's active indicator.

### Removed

- Textual's built-in `Header` widget — replaced by the sidebar logo + main header bar
- Per-screen `Footer` — replaced by single app-level footer
- `ShardRow` widget — unused, replaced by `WorkTable`
- Status bar `Static` — replaced by sidebar connection status + main header metadata

## Styling Approach

All styling in `styles.tcss`. The color tokens map to Textual CSS variables or direct color values. No inline Rich markup for layout — only for inline coloring (status dots, health icons).

## Data Flow

No changes to `StatusClient` or polling. The `_poll()` method in `ProviderApp` updates whichever content container is currently visible, same as today. The sidebar connection status updates from `/status` on every poll regardless of active content.

## Keybindings

Same keys as today, but now visible in both the nav items and the footer:

| Key | Action |
|-----|--------|
| `d` | Switch to Dashboard |
| `h` | Switch to Health |
| `l` | Switch to Logs |
| `s` | Switch to Settings |
| `r` | Refresh (Health screen) |
| `f` | Toggle follow (Logs screen) |
| `c` | Clear logs (Logs screen) |
| `q` | Quit |

## Onboarding Modal

Keep the existing onboarding flow but restyle to match the Warm Operator palette: `#0c0c10` background, `border` outline, amber accent on the Continue button, `text-ghost` for placeholder text. No structural changes.

## Out of Scope

- Settings actions (rotate key, restart) — planned for M3
- Log search/filtering
- Sparklines or historical charts in metric cards
- Responsive/narrow-terminal layout
