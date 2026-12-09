#!/usr/bin/env bash
# Download verified weights or build the CPU runtimes measured on the Zenbook A16.
set -euo pipefail
root=${AI_ROOT:-"$HOME/local-ai/qwen4-cpu"}
mode=${1:-help}
upstream=https://github.com/ggml-org/llama.cpp
tag=b12973
commit=59b716523f1ba73be12a9f0f51eb4c072b7fa523
revision=85a51187d937d87d799be9a10fa30732ee31432c
quant=UD-Q4_K_XL

. "$(dirname "$0")/accelerators/build-inputs.sh"

case "$mode" in
  weights|iq-weights|mtp)
    url="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$revision"
    if [[ $mode == iq-weights ]]; then
      quant=UD-IQ4_XS
    fi
    if [[ $mode == mtp ]]; then
      head=MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
      fetch_checked "$url/$head" "$root/models/$head" 397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89
    else
      main="$quant/Qwen4-35B-A3B-$quant-00001-of-00002.gguf"
      table="$quant/Qwen4-35B-A3B-$quant-00002-of-00002.gguf"
      digest=c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8
      if [[ $mode == iq-weights ]]; then digest=513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c; fi
      fetch_checked "$url/$main" "$root/models/$main" "$digest"
      fetch_checked "$url/$table" "$root/models/$table" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
    fi
    ;;
  stock|arm-base|bf16|bf16-i8mm|tuned)
    src="$root/llama.cpp"
    mkdir -p "$root"
    if [[ ! -d "$src/.git" ]]; then git clone --depth 1 --branch "$tag" "$upstream.git" "$src"; fi
    [[ $(git -C "$src" rev-parse HEAD) == "$commit" ]] || { echo "Unexpected source revision in $src" >&2; exit 1; }
    git -C "$src" diff --quiet HEAD || { echo "Baseline source has local changes" >&2; exit 1; }
    arch=(-DGGML_NATIVE=ON)
    if [[ $mode != stock ]]; then
      tuned="$root/llama-$mode"
      if [[ ! -e "$tuned" ]]; then git -C "$src" worktree add --detach "$tuned" "$commit"; fi
      src=$tuned
      [[ $(git -C "$src" rev-parse HEAD) == "$commit" ]]
      arch=(-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.6-a+i8mm+bf16+dotprod)
      if [[ $mode != arm-base ]]; then
        bf16_patch
      fi
      if [[ $mode == bf16-i8mm || $mode == tuned ]]; then
        i8mm_patch
      fi
      if [[ $mode == tuned ]]; then
        row_patch
      fi
    fi
    cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      "${arch[@]}" -DGGML_CPU_KLEIDIAI=ON -DGGML_OPENMP=OFF \
      -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF -DGGML_CUDA=OFF
    cmake --build "$src/build" --target llama-server --parallel "${BUILD_JOBS:-6}"
    "$src/build/bin/llama-server" --version
    ;;
  *) echo "Usage: $0 {weights|iq-weights|mtp|stock|arm-base|bf16|bf16-i8mm|tuned}"; [[ $mode == help ]] ;;
esac
