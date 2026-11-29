"""Call the deployed endpoint and save the MP4.

Usage:
  export RUNPOD_API_KEY=...  RUNPOD_ENDPOINT_ID=...
  python client.py "a red fox trotting through fresh snow at dawn" [--image first_frame.jpg]
"""

import argparse
import base64
import os
import sys
import time
import urllib.request

import requests

API = f"https://api.runpod.ai/v2/{os.environ['RUNPOD_ENDPOINT_ID']}"
HEADERS = {"Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"}

ap = argparse.ArgumentParser()
ap.add_argument("prompt")
ap.add_argument("--image", help="local image for image-to-video (first frame)")
ap.add_argument("--width", type=int, default=1536)
ap.add_argument("--height", type=int, default=1024)
ap.add_argument("--frames", type=int, default=121)
ap.add_argument("--seed", type=int)
ap.add_argument("--out", default="ltx25_output.mp4")
a = ap.parse_args()

payload = {"prompt": a.prompt, "width": a.width, "height": a.height, "num_frames": a.frames}
if a.seed is not None:
    payload["seed"] = a.seed
if a.image:
    with open(a.image, "rb") as f:
        payload["image_base64"] = base64.b64encode(f.read()).decode()

job = requests.post(f"{API}/run", json={"input": payload}, headers=HEADERS, timeout=60).json()
print("job:", job.get("id"), job.get("status"))

while True:
    s = requests.get(f"{API}/status/{job['id']}", headers=HEADERS, timeout=60).json()
    if s["status"] in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
        break
    print("  ", s["status"]); time.sleep(5)

if s["status"] != "COMPLETED" or "error" in (s.get("output") or {}):
    sys.exit(f"failed: {s}")

out = s["output"]
if "video_base64" in out:
    with open(a.out, "wb") as f:
        f.write(base64.b64decode(out["video_base64"]))
elif "video_url" in out:
    urllib.request.urlretrieve(out["video_url"], a.out)
else:
    sys.exit(f"video saved on the worker's network volume at {out.get('video_path')}")

print(f"saved {a.out}  ({out['num_frames']} frames, seed {out['seed']}, {out['generation_seconds']}s)")
