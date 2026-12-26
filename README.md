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
  - **Camera Portal Tracker**: Optional physical webcam input opened strictly through `org.freedesktop.portal.Camera`. It films only while somebody watches the avatar. After installing the tracking weights, prepare them once with `scripts/prepare_networks.py SIGRID_MASK/work/models/weights` (needs `onnx`).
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

## Objects

The avatar can hold and wear what you do: mugs, bottles, cans, phones, toilet rolls, chips bags, headphones, glasses and hats become 3D props. The weights are not bundled: `objects.onnx` is [D-FINE-S trained on Objects365](https://huggingface.co/onnx-community/dfine_s_obj365-ONNX) (Apache-2.0 code and weights; its authors warn that the Objects365 dataset terms may restrict commercial use).

```bash
cd ~/.local/share/waytuber/tracking
curl -Lo objects.onnx https://huggingface.co/onnx-community/dfine_s_obj365-ONNX/resolve/main/onnx/model.onnx
waytuber tracking objects on
```

Any other thing in your hand can be shown as its real picture. This puts camera pixels into the output, so it is off by default. It also needs the [SlimSAM](https://huggingface.co/Xenova/slimsam-77-uniform) segmenter (Apache-2.0):

```bash
for part in encoder:vision_encoder decoder:prompt_encoder_mask_decoder; do
  curl -Lo objects-mask-${part%%:*}.onnx https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx/${part##*:}.onnx
done
waytuber tracking objects on --camera-cutouts on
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
