#!/usr/bin/env bash
set -euxo pipefail

patch="$(cd "$(dirname "$0")" && pwd)/present-eventfd.patch"
obs_vkcapture_tag=v1.5.6
obs_vkcapture_commit=a9ea91fe1994708067e95d4159852b11b4209a16

apt-get update
apt-get install -y --no-install-recommends \
  git ca-certificates cmake build-essential pkg-config \
  libvulkan-dev libgl-dev libegl-dev libx11-dev libxcb1-dev
git clone --depth=1 --branch "$obs_vkcapture_tag" \
  https://github.com/nowrep/obs-vkcapture /tmp/obs-vkcapture
test "$(git -C /tmp/obs-vkcapture rev-parse HEAD)" = "$obs_vkcapture_commit"
git -C /tmp/obs-vkcapture apply "$patch"
cmake -S /tmp/obs-vkcapture -B /tmp/obs-vkcapture/build \
  -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_BUILD_TYPE=Release -DBUILD_PLUGIN=OFF
cmake --build /tmp/obs-vkcapture/build --parallel
cmake --install /tmp/obs-vkcapture/build
test -f /usr/share/vulkan/implicit_layer.d/obs_vkcapture_64.json
rm -rf /tmp/obs-vkcapture /var/lib/apt/lists/*
