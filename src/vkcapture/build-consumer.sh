#!/usr/bin/env bash
set -euxo pipefail

dir="$(cd "$(dirname "$0")" && pwd)"
build_deps="gcc pkg-config libglib2.0-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev"

apt-get update
apt-get install -y --no-install-recommends $build_deps
# gst-cuda's headers include cuda.h, which the -base CUDA image lacks, so they build against GStreamer's own stub.
gcc -O2 -Wall -Wextra -I"$dir/cuda-stub" \
  -o /usr/local/bin/vkcapture-consumer \
  "$dir/vkcapture-consumer.c" \
  $(pkg-config --cflags --libs glib-2.0 gio-2.0 gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 gstreamer-cuda-1.0) -ldl
test -x /usr/local/bin/vkcapture-consumer
apt-get purge -y $build_deps
apt-get autoremove -y
rm -rf /var/lib/apt/lists/*
