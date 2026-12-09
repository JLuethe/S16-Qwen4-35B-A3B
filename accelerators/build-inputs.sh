# Shared pinned CPU patches and verified download helper.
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

apply_patch() {
  local number=$1 base=$2 head=$3 digest=$4 file="$root/patches/PR-$1.diff"
  fetch_checked "$upstream/compare/$base...$head.diff" "$file" "$digest"
  if ! git -C "$src" apply --reverse --check "$file" 2>/dev/null; then
    git -C "$src" apply --check "$file"
    git -C "$src" apply "$file"
  fi
}
bf16_patch() {
  apply_patch 33837 0c8a9726cb38c1136401241f965f21be0368a6fb 8febf30be0d550ff0c1f77ba65726f22bf45e4bd ca75b227d5222de4c222df6f9a41a643e86f54499682123591faef650ab6d0ee
}
i8mm_patch() {
  apply_patch 33872 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 951e5b4bf3a1257663d4c33e03898d86f0ebd19d 2181e9cdd8fd9787fc93b86378a2249bd7df9115f8392d8075eb5f1280a7898b
}
row_patch() {
  apply_patch 33873 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 eae319b8fc26ba847555189a0bf96c92abc1db81 e598479b803dc352524a76a33ef82aafd2fdfe1866460e544947b1e95e016359
}
