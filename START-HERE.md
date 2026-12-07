# Set up local Qwen4 on a 48 GB Zenbook A16

Start with the **tuned CPU profile** for chat and coding. It averaged **32.4 generated tokens/s** on ordinary replies. If you mostly read long documents, complete the CPU setup once and then follow step 7. The experimental NPU profile shortened the wait for the first answer on a fresh 6,997-token document from **62.8 to 46.5 seconds**. Both use the same Qwen4-35B-A3B model, Unsloth `UD-Q4_K_XL` quantization and 8,192-token context.

### 1. Open the guide on the target laptop

These steps assume a **48 GB ASUS Zenbook A16 UX3607OA** running ARM64 Omarchy with systemd. Plug it in. Open a terminal and enter `bash`. Run the numbered blocks in that Bash shell as your normal desktop user. Run each step only after the previous one succeeds.

**From GitHub**, clone the guide and enter the checkout:

```bash
mkdir -p "$HOME/Code"
git clone https://github.com/JLuethe/S16-Qwen4-35B-A3B.git "$HOME/Code/S16-Qwen4-35B-A3B"
cd "$HOME/Code/S16-Qwen4-35B-A3B"
```

**From the shared ZIP**, save `Zenbook-A16-Qwen4-tested-configuration.zip` in Downloads and use these commands instead:

```bash
mkdir -p "$HOME/Code"
bsdtar -xkf "$HOME/Downloads/Zenbook-A16-Qwen4-tested-configuration.zip" -C "$HOME/Code"
cd "$HOME/Code/S16-Qwen4-35B-A3B"
```

If you already have the current guide extracted or checked out, just `cd` into its directory. The archive command keeps existing files; for a fresh copy alongside an older guide, extract the new ZIP into an empty directory. The correct directory contains `prepare.sh`, `settings.example` and this file.

### 2. Check the machine and install prerequisites

```bash
uname -m
lscpu -e=CPU,ONLINE,MAXMHZ
free -h
df -h "$HOME"
omarchy pkg add base-devel cmake ninja git curl python util-linux jq xdg-utils
```

Expect `aarch64`, 18 online CPUs and about 46.5 GiB total RAM. On the tested machine cores 6–17 are the twelve fastest. Allow about **45 GiB free disk** for the CPU setup and aim for **40 GiB available RAM** before loading. In `free -h`, read the **available** column. Close memory-heavy apps if needed. The scripts default to `~/local-ai/qwen4-cpu`. If the hardware or CPU numbering differs, review the [hardware and affinity settings](TESTED-CONFIGURATION.md) before proceeding.

### 3. Download the two verified model shards

```bash
./prepare.sh weights
```

This downloads **33.75 GiB**. The script verifies both SHA-256 checksums before accepting the files. If the connection drops, rerun the same command to resume. The second shard is the 10.73 GiB lookup table. Both the CPU and NPU profiles use these files. [Filenames, sizes and checksums](TESTED-CONFIGURATION.md#model-files-and-checksums)

### 4. Build the tuned server

```bash
./prepare.sh tuned
```

The script fetches pinned llama.cpp source, verifies and applies the three ARM/Qwen patches, then compiles the CPU server. A successful build prints the server version. If compiling runs the machine short of memory, retry with `BUILD_JOBS=3 ./prepare.sh tuned`.

### 5. Start the model and verify the first answer

```bash
./install-service.sh
./install-launcher.sh
curl --retry 90 --retry-all-errors --retry-delay 2 --max-time 5 -fsS http://127.0.0.1:8080/health
```

The service installer requests administrator access to install the systemd unit. The model runs as your ordinary user. Loading both shards takes time; the health request should eventually return `{"status":"ok"}`. Then run:

```bash
python verify.py
python quality.py
```

**What success looks like:** the verifier reports `health: ok`, an answer of **378** to 27 × 14, and about **10.73 GiB** for the lookup table. The quality check should recall **FIR-482** and report **three Python cases passed**. If the health request never succeeds, inspect `journalctl -u qwen4-cpu -b -n 60 --no-pager`. If the memory check fails, check `free -h` and `systemctl show qwen4-cpu -p LimitMEMLOCK`; the expected limit is `42949672960` bytes.

### 6. Chat and release memory when finished

Open **Local Qwen Chat** from the application launcher, or run `xdg-open http://127.0.0.1:8080/` while the service is running. Try asking “What is 27 times 14?” The CPU setup is complete. After a reboot, the launcher can start the service again. Closing the browser leaves the model loaded. To free the memory:

```bash
sudo systemctl stop qwen4-cpu
```

### 7. Optional: enable Hexagon for long documents

Follow the [numbered NPU setup](accelerators/BRINGUP.md#install-the-long-document-profile-on-a-fresh-a16) on the tested board. It starts from the successful CPU build, reuses both shards, and ends with an answer and a check that Hexagon received the projection weights. The NPU profile generated ordinary replies at **30.5 tokens/s** and had about **1.6 GiB system memory available** at the end of its 15-minute test. Adreno was slower in the tested placements.

[Exact settings](TESTED-CONFIGURATION.md) · [CPU measurements](RESULTS.md) · [NPU and GPU measurements](accelerators/RESULTS.md)
