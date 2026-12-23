from pathlib import Path
import hashlib

EXPECTED = {
    "docs/PHYSICS.md": "08611ff285467d5ee9e1be46afe6d4f3029d17d839e754fd8dc31f86ff6dbb51",
    "docs/DESIGN.md": "b48a1dda84a8d320e7281752345f2fe5e162e6910a6abade4c946ce24e508f42",
}

def test_formal_release_authority_hashes() -> None:
    root = Path(__file__).resolve().parents[1]
    observed = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in EXPECTED}
    assert observed == EXPECTED
