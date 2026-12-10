# cosmic-dict

Local COSMIC Wayland dictation daemon with a GPU-rendered Nebula OSD. Speech recognition uses only the native CPU `parakeet-redux-c` runtime, linked statically from the vendored C sources. It loads `parakeet-redux.bin` and its packed `parakeet-redux.pkw` weights from the model directory; ONNX Runtime and `parakeet-rs` are not dependencies.

The daemon uses a single `poll()` loop, a `zwlr_layer_shell_v1` overlay, direct Wayland virtual-keyboard delivery, and RAM-backed session history.

## Build

```bash
cd cosmic-dict
cargo test --offline
cargo build --release --offline
```

The C source is in `vendor/parakeet-redux-c/src/`. The build uses the system C compiler and links the runtime statically into `cosmic-dict`.

## Model files

The model directory must contain both files:

```text
parakeet-redux.bin
parakeet-redux.pkw
```

Default location: `~/.local/share/cosmic-dict/models/parakeet-redux-c/`. Override it with `--model <DIR>`.

## Run

```bash
~/.local/bin/cosmic-dict daemon --model ~/.local/share/cosmic-dict/models/parakeet-redux-c --scheme triadic
```

The daemon supports the built-in `--engine mock` for tests; otherwise native `parakeet-redux-c` is the only ASR backend.

## Controls

Bind a COSMIC custom shortcut to:

```text
~/.local/bin/cosmic-dict toggle
```

Useful commands include `toggle`, `start`, `stop`, `status`, `last`, `type-last`, and `wipe-history`. Dictations are saved to RAM-backed session history before delivery.
