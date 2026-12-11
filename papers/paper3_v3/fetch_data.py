"""Download the exact upstream Patch-seq tables used by the study."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

root = Path(__file__).resolve().parent
manifest = json.loads((root / "data_sources.json").read_text())
data = root / "data"
data.mkdir(exist_ok=True)
for name, entry in manifest.items():
    target = data / name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == entry["sha256"]:
        print(f"Verified {name}")
        continue
    request = Request(entry["url"], headers={"User-Agent": "Patch-seq reproduction"})
    with urlopen(request, timeout=45) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"Checksum mismatch for {name}")
    target.write_bytes(payload)
    print(f"Downloaded and verified {name}")
