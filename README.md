# 5Stack Game Streamer: GPL source

The source of the GPL-licensed parts of `ghcr.io/5stackgg/game-streamer` and `ghcr.io/5stackgg/hud-manager`. The rest of the game streamer is proprietary and is not published.

- `hud-manager/` builds [JTs Hud Manager](https://github.com/JohnTimmermann/JTs-Hud-Manager) at the tag named in its Dockerfile, with 5Stack's changes, and publishes it as `ghcr.io/5stackgg/hud-manager`. GNU GPL version 3 (`hud-manager/LICENSE`).
- `src/vkcapture/` holds 5Stack's patch to [obs-vkcapture](https://github.com/nowrep/obs-vkcapture), the `vkcapture-consumer` program, and the scripts that build both into the game streamer image (`build-layer.sh`, `build-consumer.sh`). GNU GPL version 2 or later (`src/vkcapture/LICENSE`); `src/vkcapture/cuda-stub` is GNU LGPL version 2 or later.

This repository is copied from the game streamer's repository on every change. Each commit names the game streamer commit it was copied from, which is also the tag of the image built from it, and stays current until the next commit here. Pull requests here are not merged; report bugs on the [5Stack Panel issue tracker](https://github.com/5stackgg/5stack-panel/issues).
