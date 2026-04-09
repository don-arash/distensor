# disTensor — Mac Compute Provider Setup

Run a disTensor compute node on your Apple Silicon Mac and earn credits
for contributing GPU/CPU to distributed training jobs.

## Requirements

- Mac with Apple Silicon (M1 / M2 / M3 / M4)
- macOS 13 (Ventura) or newer
- A disTensor provider account ([sign up here](https://console.distensor.io/onboarding))

## Quick install

1. Sign up at https://console.distensor.io/onboarding and copy your provider
   API key (it starts with `dt_p_`).
2. Run:

   ```bash
   DISTENSOR_API_KEY=dt_p_YOUR_KEY \
     curl -fsSL https://install.distensor.io | bash
   ```

That's it. Your Mac registers with the disTensor hub immediately and starts
showing up in your provider dashboard.

## What gets installed

| Path                                          | Purpose                                          |
|-----------------------------------------------|--------------------------------------------------|
| `~/.distensor/venv/`                          | Isolated Python venv with `distensor[worker-mlx]`|
| `~/.distensor/distensor-node.log`             | Daemon stdout                                    |
| `~/.distensor/distensor-node-error.log`       | Daemon stderr                                    |
| `~/Library/LaunchAgents/com.distensor.node.plist` | LaunchAgent (auto-start, KeepAlive)         |

The LaunchAgent runs `distensor-node-daemon` with `--device auto`, which
auto-detects MLX (preferred on Apple Silicon) and falls back to MPS or CPU.

## Manage the daemon

```bash
# Status
launchctl list | grep distensor

# Stop
launchctl unload ~/Library/LaunchAgents/com.distensor.node.plist

# Start
launchctl load ~/Library/LaunchAgents/com.distensor.node.plist

# Watch logs
tail -f ~/.distensor/distensor-node.log
```

## Updating

```bash
~/.distensor/venv/bin/pip install --upgrade 'distensor[worker-mlx]'
launchctl kickstart -k "gui/$(id -u)/com.distensor.node"
```

## Uninstall

```bash
launchctl unload ~/Library/LaunchAgents/com.distensor.node.plist
rm ~/Library/LaunchAgents/com.distensor.node.plist
rm -rf ~/.distensor
```

## Troubleshooting

- **"MLX is not available"** — Either you're not on Apple Silicon, or the
  `mlx` package failed to install. The daemon will automatically fall back
  to PyTorch MPS, which works fine.
- **Daemon won't start** — Check `~/.distensor/distensor-node-error.log`.
  The most common cause is an invalid `DISTENSOR_API_KEY` (404 from hub).
- **Worker not appearing in dashboard** — Verify the hub endpoint reaches
  the public internet: `nc -vz hub.distensor.io 50051`.

## Building the .pkg installer (maintainers)

```bash
make package-macos
# → dist/macos/distensor-node-<version>.pkg
```

The `.pkg` requires Xcode Command Line Tools (`pkgbuild`, `productbuild`)
and is unsigned by default. Sign it with your Developer ID before
distribution outside testing.
