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

fetch_checked() {
  local url=$1 file=$2 digest=$3
  mkdir -p "$(dirname "$file")"
  if [[ -f "$file" ]]; then
    if printf '%s  %s\n' "$digest" "$file" | sha256sum -c --status; then
      printf 'Verified %s\n' "$file"
      return
    fi
    printf 'Existing file has a different checksum. Move it aside before retrying: %s\n' "$file" >&2
    return 1
  fi
  curl -fLsS --retry 5 --retry-all-errors -C - -o "$file.partial" "$url"
  printf '%s  %s\n' "$digest" "$file.partial" | sha256sum -c
  mv "$file.partial" "$file"
}

case "$mode" in
  weights|mtp)
    url="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$revision"
    if [[ $mode == mtp ]]; then
      head=MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
      fetch_checked "$url/$head" "$root/models/$head" 397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89
    else
      main="$quant/Qwen4-35B-A3B-$quant-00001-of-00002.gguf"
      table="$quant/Qwen4-35B-A3B-$quant-00002-of-00002.gguf"
      fetch_checked "$url/$main" "$root/models/$main" c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8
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
      apply_patch() {
        local number=$1 base=$2 head=$3 digest=$4 file="$root/patches/PR-$1.diff"
        fetch_checked "$upstream/compare/$base...$head.diff" "$file" "$digest"
        if ! git -C "$src" apply --reverse --check "$file" 2>/dev/null; then
          git -C "$src" apply --check "$file"
          git -C "$src" apply "$file"
        fi
      }
      if [[ $mode != arm-base ]]; then
        apply_patch 33837 0c8a9726cb38c1136401241f965f21be0368a6fb 8febf30be0d550ff0c1f77ba65726f22bf45e4bd ca75b227d5222de4c222df6f9a41a643e86f54499682123591faef650ab6d0ee
      fi
      if [[ $mode == bf16-i8mm || $mode == tuned ]]; then
        apply_patch 33872 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 951e5b4bf3a1257663d4c33e03898d86f0ebd19d 2181e9cdd8fd9787fc93b86378a2249bd7df9115f8392d8075eb5f1280a7898b
      fi
      if [[ $mode == tuned ]]; then
        apply_patch 33873 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 eae319b8fc26ba847555189a0bf96c92abc1db81 e598479b803dc352524a76a33ef82aafd2fdfe1866460e544947b1e95e016359
      fi
    fi
    cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      "${arch[@]}" -DGGML_CPU_KLEIDIAI=ON -DGGML_OPENMP=OFF \
      -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF -DGGML_CUDA=OFF
    cmake --build "$src/build" --target llama-server --parallel "${BUILD_JOBS:-6}"
    "$src/build/bin/llama-server" --version
    ;;
  *) echo "Usage: $0 {weights|mtp|stock|arm-base|bf16|bf16-i8mm|tuned}"; [[ $mode == help ]] ;;
esac
