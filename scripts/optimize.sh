#!/usr/bin/env bash
set -euo pipefail
input=$1; output=$2; level=${3:-medium}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
gltf-transform resize "$input" "$tmp/resized.glb" --width 2048 --height 2048
gltf-transform uastc "$tmp/resized.glb" "$tmp/ktx.glb"
gltf-transform meshopt "$tmp/ktx.glb" "$output" --level "$level"
