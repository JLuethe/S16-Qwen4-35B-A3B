# Bringing up the Zenbook A16 accelerators

**First installation:** go directly to the [numbered NPU setup](#install-the-long-document-profile-on-a-fresh-a16) after verifying CPU chat. The background sections below describe how the device support was tested.

This experiment used the existing Linux kernel and graphics driver on the ASUS UX3607OA. Downloads, extracted firmware and experimental libraries lived under a separate user directory. It used the same verified Qwen4-35B-A3B UD-Q4_K_XL shards as the CPU installation. During full-size tests the original server was stopped and the unprivileged experimental service had a 40 GiB memlock limit. The experiment used the existing desktop power-saver profile temporarily, 12 Prime cores, strict CPU affinity, a scheduler maximum of 560/1024, one slot, and an 8,192-token context for Qwen. Speculative decoding was off for the acceleration comparisons.

## Reproduce the device setup

1. Check the firmware reported by `/sys/class/remoteproc/remoteproc*/firmware`. The tested board uses `qcom/glymur/ASUSTeK/UX3607OA/qccdsp8480.mbn`. Extract the two Linux ARM64 release archives outside the CPU checkout. SHA-256 for `llama-b12973-bin-linux-arm64-snapdragon.tar.gz` was `dc48b12957ad489a828cfd9e09c642389196920b0e7aee23e3e36a15a0a5a855`. For `llama-b12973-bin-ubuntu-vulkan-arm64.tar.gz` it was `8ec919d3c2cb9ea3d4e9809d5121db68707c516f265f5a99f7ed91eab38bafcb`. [Upstream artifacts](https://github.com/ggml-org/llama.cpp/releases/tag/b12973)
2. On this installation the compute device and system DMA heap were root-only. We used temporary per-user ACLs for exactly `/dev/fastrpc-cdsp` and `/dev/dma_heap/system`. Omarchy also publishes a seat-aware rule for permanent desktop access. The workload runs as the desktop user. [Omarchy rule](https://github.com/omacom/omarchy/pull/21464)
3. Obtain the ASUS Qualcomm Board Support Package **V1.312.4500.0** for UX3607OA from ASUS. The vendor SHA-256 for the installer is `e8f2389ac5d4dfd30a1a8481ec3c1e282f24baea2898414351d0b6eb1fa8a0b3`. Open its embedded 7z data as an archive. We located the 7z header at byte 4,284,304 in this exact version and validated both header CRCs. Extract `QualcommBSP/NPU/qcnspmcdm8480/CDSP/` and the adjacent `qccdsp8480.mbn`. The latter must match the decompressed installed image. Here both were `acf13d29288d283793f418a36650e8a261eed927d30de109a59cb2210f458794`. The DSP identifies itself as `CDSP.HT.3.3-00304-GLYMUR-1`. We used the matching `fastrpc_shell_unsigned_3` from the extracted directory. Firmware and Windows executables are distributed by ASUS. [ASUS driver listing](https://www.asus.com/support/api/product.asmx/GetPDDrivers?website=global&model=UX3607OA&osid=52)
4. Build the FastRPC host library in a private directory. We used Qualcomm commit `cee3789f0dad7238908acf3c6fded7d17a71ba6a`. Run `GITCOMPILE_NO_MAKE=1 bash gitcompile --prefix="$PWD/../fastrpc"`. In the generated `src/Makefile`, prepend the two absolute paths for the OEM CDSP directory and the Snapdragon archive's `lib` directory to the semicolon-separated `DEFAULT_DSP_SEARCH_PATHS`. This matters because the shell loader uses the compiled search path. With those paths alone the DSP initialized, but compute timed out waiting for its first response.
5. For the Queue Monitor firmware use the linked experimental userspace patch (SHA-256 `1d14621a97caadb3ce88f416bcd5dcfdf285fddd87638349d9c0c37de37d03c5`). Run `git apply --check` and `git apply` on the patch. In the new `dspqueue_queue_monitor_thread`, this FastRPC version requires `dspqueue_domain_queues_lookup(q->domain)` in place of `queues->domain_queues[q->domain]`. Return NULL if lookup fails. Build with `make -C src -j3 libcdsprpc.la`. Set `LD_LIBRARY_PATH` for the test process to the Snapdragon package's `lib` and FastRPC's `src/.libs`; set `ADSP_LIBRARY_PATH` to the package lib and OEM CDSP directories separated by a semicolon. These are experimental host libraries. One matrix-test invocation produced correct numbers then segfaulted; another completed cleanly under the debugger. [FastRPC source](https://github.com/qualcomm/fastrpc/tree/cee3789f0dad7238908acf3c6fded7d17a71ba6a) · [Queue Monitor patch](https://github.com/n1c0la84/book4-edge-linux/blob/878290d9a17dbae0bc755d48a04c6f8c745f7e92/tools/npu/fastrpc-patches/0003-dspqueue-add-Queue-Monitor-support-for-newer-CDSP-fi.patch) · [Platform issue](https://github.com/qualcomm/fastrpc/issues/377)
6. Use `--list-devices` and then run real operations. We built `tests/test-backend-ops.cpp` from the exact pinned llama.cpp source with `c++ -std=c++17 -O1 -I"$SRC/ggml/include" "$SRC/tests/test-backend-ops.cpp" -L"$LIB" -Wl,-rpath-link,"$LIB" -lggml -lggml-base -lpthread -o test-backend-ops`. Use the corresponding runtime's `LD_LIBRARY_PATH` for each backend. The Adreno backend passed 11 filtered Q4_0 matrix cases, and the patched Hexagon backend passed the two selected Q4_0 cases in the clean debugger run. Both also returned correct arithmetic answers with Llama-3.2-1B-Instruct-Q4_0. [Upstream operation tests](https://github.com/ggml-org/llama.cpp/tree/59b716523f1ba73be12a9f0f51eb4c072b7fa523/tests)

## Qwen experiments

For layer tests, run the chosen archive's server with `--device HTP0 -ngl N` or `--device Vulkan0 -ngl N`, and compare with that same binary using `--device none -ngl 0`. Keep `--load-mode mmap+mlock --lazy-mode off --no-repack`, the CPU settings, the quant and the prompts fixed. The service alias was `qwen4-cpu` for compatibility with the test clients. Verify per-device dispatch, output integrity and lookup residency. On this machine a GPU device handle alone would also be present in several desktop processes.

For selective placement, the original tuned CPU executable can load both same-revision backends without rebuilding Qualcomm's DSP-side libraries. In a separate staging directory, copy the tuned executable, link the Vulkan plugin beside it and build [the Hexagon loader](hexagon-loader.c) as `libggml-hexagon.so`. Compile with `cc -O2 -fPIC -shared -I"$SRC/ggml/include" hexagon-loader.c -L"$HTP_LIB" -lggml-hexagon -Wl,-rpath,"$HTP_LIB" -o libggml-hexagon.so`. Put the tuned CPU libraries first on the test process's library path, followed by FastRPC and the Snapdragon package libraries. In that staging directory the loader shim and the vendor library are distinct files. Check `--list-devices` for **HTP0** and **Vulkan0**. Tensor overrides use the actual GGUF names, e.g. weights ending in `attn_qkv_gate.weight` and `ssm_out.weight`. Stock layer and tensor placement must be distinguished from Kobo Lab's experimental asynchronous Q8_0 projection implementation. [Published Qwen4 results](https://kareemai.com/en/lab/qwen4-35b-a3b.html)

### Run a matched pair

Point `ACCEL_SERVER` to the staged tuned executable and `QWEN_MODEL` to the first GGUF shard. Run [run-placement](run-placement) once per mode inside a service with the same 40 GiB memlock allowance and private library paths. The preset uses CPU cores 6–17 on this particular SoC. Run one server at a time. For example, compare `run-placement cpu` with `run-placement npu-dense`. Available modes also include just the NPU input projections, GPU input and output projections together, GPU output projections alone and the NPU/GPU split. While each server is ready, run the clients from the repository root.

```bash
python benchmark.py /tmp/placement-benchmark.json
python quality.py
python chat-speed.py /tmp/placement-chat.json
python accelerators/time-first-token.py 214 2048 7000 > /tmp/placement-stream.jsonl
```

For a separate DSP trace, enable `GGML_HEXAGON_VERBOSE=1` and `GGML_HEXAGON_PROFILE=1`, and set `ACCEL_LOG_LEVEL=5`. Measure timed candidates with profiling disabled. The server logs include model and compute buffers per backend. Linux per-process DRM fdinfo exposes GPU time and cycle counters.

### Reproduce Hexagon prompt processing with CPU token generation

The public `hexagon-unified-cpu-decode` branch adds a CPU path for reading Hexagon's tiled weights and routes single-token graphs to the CPU. This experiment applied commit `86721d24c32a692dd0d7b4f1edb91f9370604180` on top of the three CPU patches in this guide. Our build used the unmodified public patch, SHA-256 `2315f53a37eb8edf1088b807b401023e8e0dd66b040445ed860722971973f8c0`. This implements a handoff between prompt processing and token generation. Kobo Lab also describes a separate asynchronous Qwen path that overlaps CPU and NPU work within prompt processing. [Public handoff patch](https://github.com/abdelkareemkobo/llama.cpp/commit/86721d24c32a692dd0d7b4f1edb91f9370604180) · [Qwen4 research notes](https://kareemai.com/en/lab/qwen4-35b-a3b.html)

## Install the long-document profile on a fresh A16

Complete [steps 1–6 of the CPU setup](../START-HERE.md) first. Use this path for the **UX3607OA** with the matching Qualcomm board firmware. A low-level probe crashed once during development; the full Qwen profile later completed 152 requests in 15 minutes. Allow several extra GiB for downloads and a second build. Keep the guide directory and both GGUF shards.

### 1. Set paths and check device access

Open a Bash shell **in the extracted guide's root** (the directory with `prepare.sh`). Run the following blocks in order, in this shell. The commands below assume the default CPU install directory, or the same `AI_ROOT` as your CPU install. Use a new directory for `LAB` on a fresh build. The `set -e` setting stops this Bash session after a failed setup command; inspect the error before continuing.

```bash
set -e -o pipefail
GUIDE=$PWD
ROOT=${AI_ROOT:-"$HOME/local-ai/qwen4-cpu"}
TUNED="$ROOT/llama-tuned"
LAB="$ROOT/npu-profile"
QWEN_MODEL="$ROOT/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
HTP_LIB="$LAB/linux-arm64-snapdragon/llama-b12973/lib"
OEM_CDSP="$LAB/asus-firmware/QualcommBSP/NPU/qcnspmcdm8480/CDSP"
test -x "$GUIDE/accelerators/run-placement"
test -x "$TUNED/build/bin/llama-server"
test -s "$QWEN_MODEL"
mkdir -p "$LAB/downloads"
omarchy pkg add 7zip libbsd libyaml acl xz
cat /sys/class/remoteproc/remoteproc*/firmware
getfacl /dev/fastrpc-cdsp /dev/dma_heap/system
```

Look for `qcom/glymur/ASUSTeK/UX3607OA/qccdsp8480.mbn`. If the normal account lacks read/write access on these devices, grant it for this boot and check again:

```bash
if ! [[ -r /dev/fastrpc-cdsp && -w /dev/fastrpc-cdsp && -r /dev/dma_heap/system && -w /dev/dma_heap/system ]]; then
  sudo setfacl -m "u:$(id -un):rw" /dev/fastrpc-cdsp /dev/dma_heap/system
fi
```

### 2. Fetch and verify the matching release files

```bash
release=https://github.com/ggml-org/llama.cpp/releases/download/b12973
for platform in linux-arm64-snapdragon ubuntu-vulkan-arm64; do
  archive="llama-b12973-bin-$platform.tar.gz"
  curl -fL --retry 3 -C - "$release/$archive" -o "$LAB/downloads/$archive"
done
bsp='https://dlcdnets.asus.com/pub/ASUS/nb/Image/Driver/DriverPackage/50616/SOCPackage_forWebSite_Qualcomm_Z_V1.312.4500.0_50616.exe?model=UX3607OA'
curl -fL --retry 3 -C - "$bsp" -o "$LAB/downloads/asus-bsp.exe"
(cd "$LAB/downloads" && sha256sum -c - <<'HASHES'
dc48b12957ad489a828cfd9e09c642389196920b0e7aee23e3e36a15a0a5a855  llama-b12973-bin-linux-arm64-snapdragon.tar.gz
8ec919d3c2cb9ea3d4e9809d5121db68707c516f265f5a99f7ed91eab38bafcb  llama-b12973-bin-ubuntu-vulkan-arm64.tar.gz
e8f2389ac5d4dfd30a1a8481ec3c1e282f24baea2898414351d0b6eb1fa8a0b3  asus-bsp.exe
HASHES
)
for platform in linux-arm64-snapdragon ubuntu-vulkan-arm64; do
  mkdir -p "$LAB/$platform"
  tar -xzf "$LAB/downloads/llama-b12973-bin-$platform.tar.gz" -C "$LAB/$platform"
done
```

Expect three `OK` results before extracting the ASUS archive. The Vulkan plugin is included to reproduce the tested staging layout. The NPU profile selects only `HTP0`.

### 3. Extract the DSP userspace files and match the installed firmware

The byte offset below applies specifically to the verified ASUS package above. The commands read the Windows installer as an archive. They write the extracted files under `LAB`.

```bash
dd if="$LAB/downloads/asus-bsp.exe" of="$LAB/downloads/asus-soc.7z" bs=1M iflag=skip_bytes,count_bytes skip=4284304 count=409582976 status=none
mkdir -p "$LAB/asus-firmware"
7za x -y "-o$LAB/asus-firmware" "$LAB/downloads/asus-soc.7z" \
  'QualcommBSP/NPU/qcnspmcdm8480/CDSP/*' 'QualcommBSP/NPU/qcnspmcdm8480/qccdsp8480.mbn'
test -s "$OEM_CDSP/fastrpc_shell_unsigned_3"
fw_sha=acf13d29288d283793f418a36650e8a261eed927d30de109a59cb2210f458794
printf '%s  %s\n' "$fw_sha" "$OEM_CDSP/../qccdsp8480.mbn" | sha256sum -c -
installed_sha=$(xz -dc /usr/lib/firmware/qcom/glymur/ASUSTeK/UX3607OA/qccdsp8480.mbn.xz | sha256sum)
test "${installed_sha%% *}" = "$fw_sha" || { echo "Installed CDSP firmware differs from the tested version."; exit 1; }
```

Both images must match. If your installed image has a different digest, stop here and keep using the CPU setup until you have a matching, tested firmware combination.

### 4. Build the private FastRPC runtime and stage the device plugins

```bash
git clone https://github.com/qualcomm/fastrpc.git "$LAB/fastrpc-src"
git -C "$LAB/fastrpc-src" checkout --detach cee3789f0dad7238908acf3c6fded7d17a71ba6a
patch_url=https://raw.githubusercontent.com/n1c0la84/book4-edge-linux/878290d9a17dbae0bc755d48a04c6f8c745f7e92/tools/npu/fastrpc-patches/0003-dspqueue-add-Queue-Monitor-support-for-newer-CDSP-fi.patch
curl -fL "$patch_url" -o "$LAB/downloads/queue-monitor.patch"
printf '%s  %s\n' 1d14621a97caadb3ce88f416bcd5dcfdf285fddd87638349d9c0c37de37d03c5 "$LAB/downloads/queue-monitor.patch" | sha256sum -c -
git -C "$LAB/fastrpc-src" apply "$LAB/downloads/queue-monitor.patch"
python - "$LAB/fastrpc-src" "$OEM_CDSP" "$HTP_LIB" <<'PY'
from pathlib import Path
import sys
src = Path(sys.argv[1]) / "src"
def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"Unexpected source in {path}; check the FastRPC and patch revisions.")
    path.write_text(text.replace(old, new))
replace_once(src / "dspqueue/dspqueue_cpu.c",
             "struct dspqueue_domain_queues *dq = queues->domain_queues[q->domain];",
             "struct dspqueue_domain_queues *dq = dspqueue_domain_queues_lookup(q->domain);\n  if (!dq) return NULL;")
replace_once(src / "Makefile.am", ";/usr/lib/rfsa/adsp;/usr/lib/dsp;",
             f";{sys.argv[2]};{sys.argv[3]};/usr/lib/rfsa/adsp;/usr/lib/dsp;")
PY
(cd "$LAB/fastrpc-src" && GITCOMPILE_NO_MAKE=1 bash gitcompile --prefix="$LAB/fastrpc" && make -C src -j3 libcdsprpc.la)
mkdir -p "$LAB/tuned-accel"
cc -O2 -fPIC -shared -I"$TUNED/ggml/include" "$GUIDE/accelerators/hexagon-loader.c" \
  -L"$HTP_LIB" -lggml-hexagon -Wl,-rpath,"$HTP_LIB" -o "$LAB/tuned-accel/libggml-hexagon.so"
ln -s "$LAB/ubuntu-vulkan-arm64/llama-b12973/libggml-vulkan.so" "$LAB/tuned-accel/libggml-vulkan.so"
```

### 5. Build the patched server


```bash
git clone --no-hardlinks "$TUNED" "$LAB/unified-src"
git -C "$TUNED" diff --binary HEAD > "$LAB/tuned-working.patch"
git -C "$LAB/unified-src" apply "$LAB/tuned-working.patch"
curl -fL https://github.com/abdelkareemkobo/llama.cpp/commit/86721d24c32a692dd0d7b4f1edb91f9370604180.patch \
  -o "$LAB/unified-cpu.patch"
printf '%s  %s\n' 2315f53a37eb8edf1088b807b401023e8e0dd66b040445ed860722971973f8c0 \
  "$LAB/unified-cpu.patch" | sha256sum -c -
git -C "$LAB/unified-src" apply --check "$LAB/unified-cpu.patch"
git -C "$LAB/unified-src" apply "$LAB/unified-cpu.patch"
cmake -S "$LAB/unified-src" -B "$LAB/unified-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.6-a+i8mm+bf16+dotprod -DGGML_CPU_KLEIDIAI=ON \
  -DFETCHCONTENT_SOURCE_DIR_KLEIDIAI="$TUNED/build/_deps/kleidiai-src" \
  -DGGML_OPENMP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$LAB/unified-build" --target llama-server --parallel 3
mkdir -p "$LAB/unified-accel"
cp "$LAB/unified-build/bin/llama-server" "$LAB/unified-accel/"
ln -s "$LAB/tuned-accel/libggml-hexagon.so" "$LAB/unified-accel/"
ln -s "$LAB/tuned-accel/libggml-vulkan.so" "$LAB/unified-accel/"
```

### 6. Switch profiles, verify and chat

Keep the Bash session and variables from step 1. Stop the daily CPU service to release the model's RAM and port 8080. The transient unit runs the NPU build as your user. If a different service owns port 8080, identify it with `ss -lntp 'sport = :8080'` before continuing.

```bash
sudo systemctl stop qwen4-cpu
sudo systemd-run --unit=qwen4-npu-trial --collect --working-directory="$LAB/unified-accel" \
  -p "User=$(id -un)" -p LimitMEMLOCK=40G -p NoNewPrivileges=yes \
  --setenv="ACCEL_SERVER=$LAB/unified-accel/llama-server" \
  --setenv="QWEN_MODEL=$QWEN_MODEL" \
  --setenv="LD_LIBRARY_PATH=$LAB/unified-build/bin:$LAB/fastrpc-src/src/.libs:$HTP_LIB" \
  --setenv="ADSP_LIBRARY_PATH=$HTP_LIB;$OEM_CDSP" \
  "$GUIDE/accelerators/run-placement" npu-prefill
curl --retry 90 --retry-all-errors --retry-delay 2 --max-time 5 -fsS http://127.0.0.1:8080/health
python verify.py --unit qwen4-npu-trial
journalctl -u qwen4-npu-trial -b --no-pager | grep 'HTP0 model buffer'
xdg-open http://127.0.0.1:8080/
```

Expect a healthy server, the answer **378**, and an `HTP0 model buffer` of about **1,296 MiB**. Use the URL directly for NPU chat. The desktop shortcut starts the CPU service. If the NPU fails to start, inspect `journalctl -u qwen4-npu-trial -b -n 80 --no-pager`.

### 7. Measure or switch back to the CPU profile

Optional benchmarks reproduce the timing conditions on the plugged-in laptop:

```bash
powerprofilesctl launch -p power-saver -- python accelerators/time-first-token.py 214 2048 7000
powerprofilesctl launch -p power-saver -- python soak.py /tmp/qwen4-npu-soak.json --unit qwen4-npu-trial
```

When finished, switch back:

```bash
sudo systemctl stop qwen4-npu-trial
sudo systemctl start qwen4-cpu
```

For a later NPU session, set the paths and check device access in step 1, then repeat step 6. The downloaded files and compiled runtime are reusable.
