# Measuring the port

`Horizon-Metrics.sh` is the normal game with the normal settings, recording everything it does.
It is for tuning, not for playing: it weighs a little on the console.

- `make-script.py ../Horizon.sh Horizon-Metrics.sh` makes the script, so it never drifts from the
  one players use.
- `collector.rs` (no dependencies, built with `rustc`) runs beside the game as root: where each core
  is 250 times a second and what the processor counted there (instructions, cache misses, bus
  accesses), every stretch each thread ran, pages read back from the card, the Mali's own counters,
  clocks, memory, heat. It rests 20 s in every 120, so its own cost shows in the frame rate.
- The game writes its timeline itself (`HORIZON_METRICS=FILE`,
  `crates/horizon-client/src/metrics.rs`): each frame, each named step of each thread, the GL
  backend's steps, the GPU's passes and the vblank each image came up at.
- `analyze.py RUN --symbols UNSTRIPPED_BINARY` reads a run on a PC.
- `Mali-G31.xml` names the GPU's counters: Arm's own table (MIT), from libGPUCounters by way of Mesa.

On the card: `ports/Horizon-Metrics.sh` and, in `ports/horizon/metrics/`, `horizon-official` and
`collector`. The runs go to `ports/horizon/metrics/runs/`.
