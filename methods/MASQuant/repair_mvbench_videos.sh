#!/usr/bin/env bash
set -e

PYTHON=python

CACHE_ROOT="/path/to/huggingface-cache/mvbench_video"

echo "========== Step 1: scan bad videos =========="

$PYTHON - <<'PY'
from pathlib import Path
from decord import VideoReader, cpu
from tqdm import tqdm

root = Path("/path/to/huggingface-cache/mvbench_video")
bad_file = Path("bad_mvbench_videos.txt")

videos = sorted(root.rglob("*.mp4"))
print("total videos:", len(videos))

bad = []

for p in tqdm(videos):
    try:
        vr = VideoReader(str(p), ctx=cpu(0), num_threads=1)
        n = len(vr)
        if n <= 0:
            bad.append((str(p), "zero frames"))
    except Exception as e:
        bad.append((str(p), repr(e)))

with open(bad_file, "w", encoding="utf-8") as f:
    for p, e in bad:
        f.write(p + "\n")
        f.write("  " + e + "\n")

print("bad videos:", len(bad))
print("saved:", bad_file.resolve())

for p, e in bad[:30]:
    print("[BAD]", p)
PY

echo
echo "========== Step 2: repair bad videos by ffmpeg =========="

if [ ! -s bad_mvbench_videos.txt ]; then
  echo "No bad videos found."
  exit 0
fi

grep '^/' bad_mvbench_videos.txt > bad_mvbench_video_paths.txt

while read -r BAD; do
  [ -z "$BAD" ] && continue

  echo "repairing: $BAD"

  if [ ! -f "$BAD" ]; then
    echo "  file missing, skip"
    continue
  fi

  if [ ! -f "${BAD}.bad" ]; then
    mv "$BAD" "${BAD}.bad"
  fi

  ffmpeg -y -loglevel error -i "${BAD}.bad" \
    -map 0:v:0 -an \
    -c:v libx264 -pix_fmt yuv420p \
    -movflags +faststart \
    "$BAD" || {
      echo "  ffmpeg repair failed: $BAD"
      mv "${BAD}.bad" "$BAD" 2>/dev/null || true
      echo "$BAD" >> unrepaired_mvbench_videos.txt
      continue
    }

done < bad_mvbench_video_paths.txt

echo
echo "========== Step 3: rescan after repair =========="

$PYTHON - <<'PY'
from pathlib import Path
from decord import VideoReader, cpu
from tqdm import tqdm

root = Path("/path/to/huggingface-cache/mvbench_video")
bad = []

videos = sorted(root.rglob("*.mp4"))
print("total videos:", len(videos))

for p in tqdm(videos):
    try:
        vr = VideoReader(str(p), ctx=cpu(0), num_threads=1)
        n = len(vr)
        if n <= 0:
            bad.append((str(p), "zero frames"))
    except Exception as e:
        bad.append((str(p), repr(e)))

with open("bad_mvbench_videos_after_repair.txt", "w", encoding="utf-8") as f:
    for p, e in bad:
        f.write(p + "\n")
        f.write("  " + e + "\n")

print("bad videos after repair:", len(bad))
for p, e in bad[:30]:
    print("[STILL BAD]", p)
PY

echo
echo "Done."
