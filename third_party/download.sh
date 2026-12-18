#!/usr/bin/env bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# Licensed under the MIT License.

set -euo pipefail

if (( $# > 1 )); then
  printf 'Usage: %s [onnxruntime.nupkg]\n' "$0" >&2
  exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sdk_dir="$script_dir/onnxruntime-cpu"
ort_version=1.25.1
package_name="onnxruntime-cpu-$ort_version.nupkg"

if [[ -e "$sdk_dir" ]]; then
  if [[ -f "$sdk_dir/include/onnxruntime_c_api.h" &&
        -f "$sdk_dir/lib/libonnxruntime.so.1" &&
        -f "$sdk_dir/VERSION_NUMBER" && "$(<"$sdk_dir/VERSION_NUMBER")" == "$ort_version" ]]; then
    printf 'ONNX Runtime CPU SDK is already installed at %s\n' "$sdk_dir"
    exit 0
  fi
  printf 'Destination exists but is incomplete or uses a different SDK version: %s\n' "$sdk_dir" >&2
  exit 1
fi

stage=$(mktemp -d "$script_dir/.onnxruntime-cpu.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
package="$stage/$package_name"

if (( $# == 1 )); then
  cp -- "$1" "$package"
else
  curl --fail --location --retry 3 --connect-timeout 15 \
    "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/$ort_version" \
    --output "$package"
fi

unzip -tq "$package"
package_version=$(unzip -p "$package" Microsoft.ML.OnnxRuntime.nuspec |
  sed -n 's/.*<version>\([^<]*\)<\/version>.*/\1/p')
if [[ "$package_version" != "$ort_version" ]]; then
  printf 'Expected ONNX Runtime %s, got %s\n' "$ort_version" "$package_version" >&2
  exit 1
fi
printf '%s\n' "$ort_version" > "$stage/VERSION_NUMBER"
unzip -q "$package" 'build/native/include/*' 'runtimes/linux-x64/native/*' -d "$stage/extracted"
mv "$stage/extracted/build/native/include" "$stage/include"
mv "$stage/extracted/runtimes/linux-x64/native" "$stage/lib"
test -f "$stage/include/onnxruntime_c_api.h"
test -f "$stage/lib/libonnxruntime.so"
if [[ ! -e "$stage/lib/libonnxruntime.so.1" ]]; then
  ln -s libonnxruntime.so "$stage/lib/libonnxruntime.so.1"
fi
rm -r -- "$stage/extracted"
chmod 755 "$stage"
mv -T --no-clobber -- "$stage" "$sdk_dir"
if [[ -d "$stage" ]]; then
  printf 'Destination was created by another process: %s\n' "$sdk_dir" >&2
  exit 1
fi
printf 'ONNX Runtime CPU SDK installed at %s\n' "$sdk_dir"
