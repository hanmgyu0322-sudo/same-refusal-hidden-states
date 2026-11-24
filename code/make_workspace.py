# What this script makes: a working directory with the original project layout (stepNN/..., data/...) from this repository.
# Used in the paper: - (helper for re-running the code).
"""The scripts keep the relative paths of the original project (for example step57/step57_labels.csv), and run with
the working directory as the project root. This script rebuilds that layout from the repository:

  python code/make_workspace.py WORKDIR [--template PATH/TO/systems-template.dot]

1. copies every code/<stage>/ tree into WORKDIR (merged; file paths inside each stage are the original ones)
2. copies or un-gzips every file listed in code/workspace_layout.csv to its original path; for the five files whose music/movie
   source values were removed, it uses the complete copies written by code/01_build_items/rebuild_music_movie.py (data/rebuilt/)
3. copies the MDPI Systems Word template from templates/systems-template.dot or --template (needed only for the .docx tables; not redistributed)

Files that are not in this repository (hidden states, raw source downloads, model weights) are not created;
the stages that need them document how to make them (see README.md)."""
import argparse, csv, gzip, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("workdir"); ap.add_argument("--template", default=None)
a = ap.parse_args(); W = os.path.abspath(a.workdir); os.makedirs(W, exist_ok=True)
n = 0
for stage in sorted(os.listdir(HERE)):
    src = os.path.join(HERE, stage)
    if not os.path.isdir(src): continue
    for root, _, files in os.walk(src):
        for f in files:
            if f.endswith(".pyc"): continue
            rel = os.path.relpath(os.path.join(root, f), src); dst = os.path.join(W, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(os.path.join(root, f), dst); n += 1
m = 0
with open(os.path.join(HERE, "workspace_layout.csv")) as fh:
    for r in csv.DictReader(fh):
        src, dst = os.path.join(REPO, r["release_path"]), os.path.join(W, r["workspace_path"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if r.get("rebuilt_path"):  # music/movie source values were removed from this file: use the rebuilt copy
            rb = os.path.join(REPO, r["rebuilt_path"])
            if not os.path.exists(rb):
                raise SystemExit(f"{r['rebuilt_path']} is missing: run python code/01_build_items/rebuild_music_movie.py first")
            shutil.copy2(rb, dst); m += 1; continue
        if r["gzip"] == "1":
            with gzip.open(src, "rb") as f, open(dst, "wb") as g: shutil.copyfileobj(f, g)
        else: shutil.copy2(src, dst)
        m += 1
# music/movie source files downloaded by rebuild_music_movie.py, placed where the original scripts read them
RAWMAP = [("data/rebuilt/raw/spotify_songs.csv", ["data_provenance/raw/spotify_songs.csv", "step50/external/spotify_songs.csv"]),
          ("data/rebuilt/raw/movies.json", ["data_provenance/raw/movies_raw.json"])]
for src, dsts in RAWMAP:
    if os.path.exists(os.path.join(REPO, src)):
        for d in dsts:
            os.makedirs(os.path.dirname(os.path.join(W, d)), exist_ok=True); shutil.copy2(os.path.join(REPO, src), os.path.join(W, d))
tpl = a.template or os.path.join(REPO, "templates", "systems-template.dot")
if os.path.exists(tpl): shutil.copy2(tpl, os.path.join(W, "systems-template.dot"))
else: print("note: MDPI Systems template not found (templates/systems-template.dot); only the .docx tables will fail")
print(f"{n} code files, {m} data files -> {W}")
