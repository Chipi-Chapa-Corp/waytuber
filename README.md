# waytuber

Wayland-first VTuber virtual camera daemon (`waytuberd`) and CLI (`waytuber`) written in Rust, designed for PipeWire, XDG Desktop Portals, and immutable distros like Fedora Silverblue (zero host RPMs, zero `v4l2loopback` kernel modules, zero `sudo`).

## Architecture

- **Virtual Camera (Zero-Root PipeWire)**: `waytuberd` publishes a native PipeWire `Video/Source` node (`media.role = "Camera"`, `node.name = "waytuber-camera"`). `xdg-desktop-portal` (`org.freedesktop.portal.Camera`), Firefox/Zen, Chromium/Vesktop, OBS Studio, GStreamer, and Flatpak apps discover it automatically without `v4l2loopback`.
- **Avatar Backends**:
  - **VRM 0.x / 1.0 & glTF 2.0 (`.vrm`, `.glb`, `.gltf`)**: Headless `wgpu` Vulkan cel/MToon renderer with humanoid head/bone tracking and blendshape/morph-target expressions (`VRMC_vrm` + `VRM` + `targetNames`).
  - **PNGTuber & Multi-State 2D Packs (`.toml`, `.png`, `.webp`)**: Audio-reactive bounce, blink/talk sprite switching, expression overrides, breathing and head roll.
  - **Built-in Procedural Avatars**: `builtin://waytuber-chan` and `builtin://neon-fox` work out of the box with animated blinking, gaze, lip-sync, and expressions.
- **Tracking Inputs**:
  - **PipeWire Mic Lip-Sync**: Connects directly to your default PipeWire microphone for real-time audio envelope & vowel visemes.
  - **VMC / OSC UDP (port 39539)**: Standard Virtual Motion Capture protocol (`/VMC/Ext/Bone/Pos`, `/VMC/Ext/Blend/Val`, `/VMC/Ext/Blend/Apply`).
  - **Camera Portal Tracker**: Optional physical webcam input opened strictly through `org.freedesktop.portal.Camera`.
  - **Procedural Idle Animator**: Natural blinking, breathing, and sway.
- **XDG Desktop Portals**: `FileChooser` (`waytuber model pick`), `GlobalShortcuts`, `Camera`, `Notification`, `Background`, and `Settings` (accent color).
- **UI-Ready IPC**: Session D-Bus service `io.github.waytuber.Daemon` at `/io/github/waytuber/Daemon` with methods, properties, and live JSON `Event` signals, plus `waytuber --json` and `waytuber watch --json` for Hyprland, Waybar, Quickshell, and GNOME Shell Extensions.

## Quick Start

```bash
# Start daemon in background
waytuberd &

# Check status (or --json for scripts/widgets)
waytuber status
waytuber status --json

# Toggle virtual camera
waytuber camera on
waytuber camera off
waytuber camera toggle
waytuber camera config --width 1280 --height 720 --fps 30 --background chroma

# Load models or pick via Wayland FileChooser portal
waytuber model list
waytuber model load builtin://neon-fox
waytuber model pick
waytuber model create-sample
waytuber model load ~/.local/share/waytuber/models/sample-avatar.vrm

# Control expressions, pose, and tracking
waytuber expression set happy
waytuber expression cycle
waytuber pose --yaw 12 --zoom 1.15
waytuber tracking mic on
waytuber tracking vmc on --port 39539

# Grab a PNG snapshot of the current rendered frame
waytuber snapshot preview.png

# Stream live JSON events (Waybar / Quickshell / Eww)
waytuber watch --initial
```

## Fedora Silverblue (Zero Host Installs)

### Option A: `pm3` (`pm2 + podman`, recommended if you already run `pm3`)

```bash
# Inside your dev/distrobox container where pm3 lives:
pm3 create . --name waytuber --local
pm3 start waytuber -d -b
pm3 enable waytuber
pm3 logs waytuber

# Install host CLI shim so `waytuber` works directly from host / Hyprland / Waybar:
install -m 755 contrib/scripts/waytuber-shim.sh ~/.local/bin/waytuber
waytuber status
```

### Option B: Rootless Podman Quadlet (systemd user unit)

```bash
podman build -t localhost/waytuber:latest .
cp contrib/quadlet/waytuberd.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user start waytuberd.service

install -m 755 contrib/scripts/waytuber-shim.sh ~/.local/bin/waytuber
waytuber status
```

## Hyprland / Waybar / GNOME Integration

Ready-to-use snippets live in `contrib/examples/`:
- `contrib/examples/hyprland.conf`
- `contrib/examples/waybar.jsonc`
- `contrib/examples/gnome-extension-dbus.js`
