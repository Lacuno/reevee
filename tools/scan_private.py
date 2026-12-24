#!/usr/bin/env python3
"""scan_private.py [--words FILE|-]: looks for private things in the repository before it is shared. Exit code 1 if any.

Built in: home folders, email addresses, keys and tokens, notes of our own work, files that do not belong here.
--words: a list of further words (one a line; - = standard input), such as your name. Keep that list out of the repository.
Looks at every file but target/, .git/ and what the example writes; .env files are reported by name and never opened."""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = {"target", ".git", "examples", "__pycache__"}
RULES = [
    ("home folder", re.compile(r"/(?:Users|home)/(?!<)[\w.-]+")),
    ("email address", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]*[a-z]{2,}\b", re.I)),
    ("key or token", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY|\b(?:sk|ghp|gho|xox[bp]|AKIA|AIza)[-_A-Za-z0-9]{16,}|(?:api[_-]?key|secret|password)\s*[=:]\s*['\"][^'\"]{6,}", re.I)),
    ("work note", re.compile(r"\b(?:RR|RM|RX|RV)\d+[a-z]?\b|\bHBB?_\w+|\bEV3_\w+|\b[WR]\d\d\b|\bZiegel\b", re.I)),
]
FOREIGN = {"THIRD_PARTY_LICENSES.md": {"email address"}}  # licence texts name their authors
TEXT = {".rs", ".metal", ".toml", ".lock", ".md", ".py", ".sh", ".txt", ".yml", ".json", ""}

words = []
if "--words" in sys.argv:
    f = sys.argv[sys.argv.index("--words") + 1]
    words = [w.strip() for w in (sys.stdin if f == "-" else open(f, encoding="utf-8")) if len(w.strip()) > 2]
if words:
    RULES.append(("private word", re.compile(r"(?<![a-z])(?:" + "|".join(re.escape(w).replace("_", "[_ -]") for w in words) + r")(?![a-z])", re.I)))

files = found = 0
def report(path, line, what, text=""):
    global found
    found += 1
    print(f"{path}:{line}: {what}: {text}" if line else f"{path}: {what}")

for d, ds, fs in os.walk(ROOT):
    ds[:] = [x for x in ds if x not in SKIP]
    for f in fs:
        p = os.path.relpath(os.path.join(d, f), ROOT)
        files += 1
        if f == ".env" or f.startswith(".env."):
            report(p, 0, "an .env file"); continue
        if os.path.islink(os.path.join(d, f)) or (os.path.splitext(f)[1] not in TEXT and f != ".gitignore"):
            report(p, 0, "not a text file or a link: look at it yourself"); continue
        for name, r in RULES:
            if (m := r.search(p)): report(p, 0, f"{name} in the file name")
        if os.path.abspath(os.path.join(d, f)) == os.path.abspath(__file__):
            rules = [r for r in RULES if r[0] == "private word"]  # its own patterns would match themselves
        else:
            rules = [r for r in RULES if r[0] not in FOREIGN.get(p, ())]
        part = ""
        for n, line in enumerate(open(os.path.join(d, f), encoding="utf-8", errors="replace"), 1):
            if line.startswith("#"): part = line.strip()
            if p == "README.md" and part == "## Work with me" and re.fullmatch(r"[\w.+-]+@[\w.-]+", line.strip()): continue  # the contact, public on purpose
            for name, r in rules:
                for m in r.finditer(line): report(p, n, name, m[0])
print(f"scan: {files} files, {len(words)} private words, {found} findings")
sys.exit(1 if found else 0)
