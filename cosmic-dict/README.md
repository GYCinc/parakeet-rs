# cosmic-dict

Local COSMIC Wayland dictation daemon + GPU Cosmic Nebula OSD powered by [`parakeet-rs`](..).

CPU-first by default (`ort-cpu`, `--threads 4`), zero Tokio, single `poll()` loop, click-through `zwlr_layer_shell_v1` (v5) overlay (`OverlayState::Unmapped` when idle), and direct `zwp_virtual_keyboard_v1` typing (`183..=199`).

---

## 1. Build & Run with Parakeet Redux (Recommended CPU Setup)

**Parakeet Redux** (`eschmidbauer/parakeet-redux-onnx`) keeps the whole model resident in ~300–500 MB RAM for instant 0 ms dictation across 25 languages (`auto`, `en-US`, `es-US`, ...), stored cleanly in `~/.local/share/cosmic-dict/models/` (no `~/models` clutter):

```bash
cd cosmic-dict
cargo build --release

# Download encoder-model.onnx (MatMulNBits), decoder_joint-model.onnx, vocab.txt into XDG data dir
uvx --from huggingface-hub hf download eschmidbauer/parakeet-redux-onnx \
  --local-dir ~/.local/share/cosmic-dict/models/parakeet-redux-onnx

# Start daemon (defaults: --engine tdt --backend ort-cpu --threads 4 --model ~/.local/share/cosmic-dict/models/parakeet-redux-onnx)
./target/release/cosmic-dict daemon
```

> If `libonnxruntime.so` isn't in your system library path, set `ORT_DYLIB_PATH=/path/to/libonnxruntime.so` (or build with `--features ort-download`).

---

## 2. Models & Backends (`--engine` × `--backend` × `--model`)

| Setup | Command flags | Notes |
|---|---|---|
| **CPU Redux (Default)** | `daemon` (uses `~/.local/share/cosmic-dict/models/parakeet-redux-onnx`) | ~300–500 MB RSS, EN/ES, fast on any CPU |
| **CPU Orukeet INT8** | `--engine tdt --backend ort-cpu --model ~/.local/share/cosmic-dict/models/orukeet` | ~1–1.5 GB RSS, 25 langs |
| **CPU Nemotron Live** | `--engine nemotron --mode live --backend ort-cpu --model ~/.local/share/cosmic-dict/models/nemotron-3.5-asr-streaming-0.6b-onnx` | 560 ms streaming, 40 langs |
| **Pure-Rust CPU (No ORT `.so`)** | `--engine tdt --backend burn-cpu --model ~/.local/share/cosmic-dict/models/parakeet-tdt-0.6b-v3` | FP32 `.onnx`, zero C runtime deps |
| **Hardware Vulkan GPU (Opt-in)** | `--engine tdt --backend burn-wgpu --model ~/.local/share/cosmic-dict/models/parakeet-tdt-0.6b-v3` | FP32 `.onnx`; refuses `llvmpipe`/`lavapipe` |
| **Dry Run (No Model Files)** | `--engine mock` | Tests OSD, PipeWire mic meter & typing |

---

## 3. Controls & COSMIC Integration

Add a shortcut in **COSMIC Settings → Keyboard → Custom Shortcuts**:
```text
/path/to/cosmic-dict toggle
```

Useful commands & flags:
- `./target/release/cosmic-dict toggle` / `start` / `stop` / `status` / `quit`
- `./target/release/cosmic-dict mode ptt|live` — switch push-to-talk vs live streaming
- `./target/release/cosmic-dict lang auto|en-US|es-US` — switch language
- `./target/release/cosmic-dict wpm 120` — typing speed (`0` = instant)
- `--threads <N>` — CPU inference thread cap (default: `min(cores, 4)`)
- `--inject-delay-ms <MS>` — post-stop grace delay so shortcut keys release (default: `180`)
- `--no-replace` — fail loudly instead of replacing a running daemon on startup

### `systemd --user` Service
Save as `~/.config/systemd/user/cosmic-dict.service`:

```ini
[Unit]
Description=COSMIC Dictation Daemon (parakeet-rs)
After=graphical-session.target pipewire.service

[Service]
ExecStart=%h/.local/bin/cosmic-dict daemon
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
```
