# 5Stack Game Streamer: GPL source

The source of the GPL-licensed parts of `ghcr.io/5stackgg/game-streamer`. The rest of the game streamer is proprietary and is not published.

- `src/vkcapture/` holds 5Stack's patch to [obs-vkcapture](https://github.com/nowrep/obs-vkcapture), the `vkcapture-consumer` program, and the scripts that build both into the game streamer image (`build-layer.sh`, `build-consumer.sh`). GNU GPL version 2 or later (`src/vkcapture/LICENSE`); `src/vkcapture/cuda-stub` is GNU LGPL version 2 or later (`src/vkcapture/cuda-stub/COPYING.LIB`), and `src/vkcapture/hud-surface.h` is MIT (its SPDX header).

This repository is copied from the game streamer's main branch, and published images only ever carry `src/vkcapture/` as it is on that branch. Each commit names the game streamer commit it was copied from: a `game-streamer:<commit>` image carries the source of the newest commit here at or before it. The `upstream/` tags keep the exact upstream commits the published images build from.

The build scripts expect a throwaway `nvidia/cuda:12.6.3-base-ubuntu24.04` container; `build-consumer.sh` removes the compiler when it finishes.

Pull requests here are not merged; report bugs on the [5Stack Panel issue tracker](https://github.com/5stackgg/5stack-panel/issues).
