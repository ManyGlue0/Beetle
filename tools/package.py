"""Pack a release: beetle-<platform>.zip, or .tar.gz for Linux, with the program, README.md, the licenses
and docs in a folder beetle/, and a .sha256 file next to it, as sha256sum writes it.

Usage: python tools/package.py PROGRAM PLATFORM [FOLDER]
  e.g. python tools/package.py target/portable/dist/beetle.exe windows-x64
       python3 tools/package.py ~/beetle-portable/dist/beetle linux-x64

PROGRAM comes from a build for all GPUs (docs/RELEASING.md), and target/THIRD_PARTY_LICENSES.txt from
tools/third_party.py. The files go to FOLDER, target/dist if not given. The names have no version, so that
.../releases/latest/download/beetle-windows-x64.zip is always the newest.
"""
import hashlib
import os
import sys
import tarfile
import zipfile

if len(sys.argv) not in (3, 4):
    sys.exit(__doc__)
program, platform = sys.argv[1:3]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = sys.argv[3] if len(sys.argv) > 3 else os.path.join(root, "target", "dist")
os.makedirs(folder, exist_ok=True)
docs = sorted(name for name in os.listdir(os.path.join(root, "docs")) if name.endswith(".md"))
files = [(program, "beetle.exe" if platform.startswith("windows") else "beetle", 0o755)]
files += [(os.path.join(root, name), name, 0o644) for name in ("README.md", "LICENSE", "NOTICE")]
files += [(os.path.join(root, "target", "THIRD_PARTY_LICENSES.txt"), "THIRD_PARTY_LICENSES.txt", 0o644)]
files += [(os.path.join(root, "docs", name), f"docs/{name}", 0o644) for name in docs]
images = sorted(os.listdir(os.path.join(root, "docs", "images")))
files += [(os.path.join(root, "docs", "images", name), f"docs/images/{name}", 0o644) for name in images]
if missing := [path for path, _, _ in files if not os.path.isfile(path)]:
    sys.exit("missing: " + ", ".join(missing))

# Linux may not have unzip
windows = platform.startswith("windows")
out = os.path.join(folder, f"beetle-{platform}{'.zip' if windows else '.tar.gz'}")
if windows:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as pack:
        for path, name, _ in files:
            pack.write(path, f"beetle/{name}")
else:
    with tarfile.open(out, "w:gz", compresslevel=9) as pack:
        for path, name, mode in files:
            info = pack.gettarinfo(path, f"beetle/{name}")
            info.mode, info.uid, info.gid, info.uname, info.gname = mode, 0, 0, "", ""
            with open(path, "rb") as file:
                pack.addfile(info, file)

with open(out, "rb") as file:
    digest = hashlib.file_digest(file, "sha256").hexdigest()
with open(out + ".sha256", "w", newline="\n") as file:
    file.write(f"{digest}  {os.path.basename(out)}\n")
print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB, sha256 {digest}")
