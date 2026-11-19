#!/usr/bin/env bash
# OBS Studio, for a live stream sent straight to Twitch (src/lib/obs.sh), and the
# obs-vkcapture OBS source plugin. The plugin is built from the tree and patch
# build-layer.sh pins, so it speaks the same socket protocol as the layer.
set -euxo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# OBS Studio from Ubuntu 24.04's own archive, whose release pocket keeps this
# version for good; its source is there too (apt-get source obs-studio).
obs_studio_version=30.0.2+dfsg-3build1
obs_vkcapture_tag=$(sed -n 's/^obs_vkcapture_tag=//p' "$here/build-layer.sh")
obs_vkcapture_commit=$(sed -n 's/^obs_vkcapture_commit=//p' "$here/build-layer.sh")

apt-get update
apt-get install -y --no-install-recommends \
  "obs-studio=$obs_studio_version" "libobs-dev=$obs_studio_version" libsimde-dev git ca-certificates cmake build-essential pkg-config \
  libvulkan-dev libgl-dev libegl-dev libx11-dev libxcb1-dev
git clone --depth=1 --branch "$obs_vkcapture_tag" \
  https://github.com/nowrep/obs-vkcapture /tmp/obs-vkcapture
test "$(git -C /tmp/obs-vkcapture rev-parse HEAD)" = "$obs_vkcapture_commit"
git -C /tmp/obs-vkcapture apply "$here/present-eventfd.patch"
cmake -S /tmp/obs-vkcapture -B /tmp/obs-vkcapture/build \
  -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_BUILD_TYPE=Release -DBUILD_PLUGIN=ON
cmake --build /tmp/obs-vkcapture/build --parallel
cmake --install /tmp/obs-vkcapture/build
find /usr -name 'linux-vkcapture.so' | grep -q .
command -v obs
rm -rf /tmp/obs-vkcapture /var/lib/apt/lists/*
