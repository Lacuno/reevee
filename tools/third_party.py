#!/usr/bin/env python3
"""third_party.py: writes THIRD_PARTY_LICENSES.md from the crates in Cargo.lock (their own licence files, as downloaded by Cargo)."""
import json, os, subprocess
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
meta = json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", "aarch64-apple-darwin"], cwd=root))
used = {n["id"] for n in meta["resolve"]["nodes"]}
crates = sorted((p for p in meta["packages"] if p["source"] and p["id"] in used), key=lambda p: (p["name"], p["version"]))
MIT = open(f"{root}/LICENSE", encoding="utf-8").read().split("\n\n", 2)[2].strip()
head = ["# Third-party licences", "", "Reevee is built with these Rust crates. Written by `tools/third_party.py`; do not edit by hand.",
        "Where a crate offers a choice, its MIT text is given.", "", "| Crate | Version | Licence |", "|---|---|---|"]
body = {}
for p in crates:
    head.append(f"| [{p['name']}]({p['repository'] or 'https://crates.io/crates/' + p['name']}) | {p['version']} | {p['license']} |")
    d = os.path.dirname(p["manifest_path"])
    fs = sorted(f for f in os.listdir(d) if f.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "UNLICENSE")))
    pick = [f for f in fs if "MIT" in f.upper()] or [f for f in fs if "APACHE" not in f.upper()] or fs
    pick = pick[:1] + [f for f in fs if "UNICODE" in f.upper() or f.upper().startswith("NOTICE")]
    text = "\n\n".join(open(f"{d}/{f}", encoding="utf-8", errors="replace").read().strip() for f in pick)
    if not text:
        by = ", ".join(a.split(" <")[0] for a in p["authors"]) or "not named in the crate"
        text = f"(The crate comes without a licence file. Its Cargo.toml says: {p['license']}. Authors: {by}. The MIT text:)\n\n{MIT}"
    body.setdefault(text, []).append(f"{p['name']} {p['version']}")
out = "\n".join(head) + "\n"
for text, names in body.items():
    out += f"\n## {', '.join(names)}\n\n```\n{text}\n```\n"
open(f"{root}/THIRD_PARTY_LICENSES.md", "w", encoding="utf-8").write(out)
print(f"{len(crates)} crates, {len(body)} different texts")
