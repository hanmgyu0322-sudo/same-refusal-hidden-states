# Stage 01: questions (folder and file names use "items")

- River, airport, music and movie: `data_provenance/build_candidates.py` rebuilds the candidate pools from the raw downloads
  (put them in `data_provenance/raw/`) and checks them against the pools used in the study (same IDs and order;
  the airport and movie candidate files are byte-identical). The river pilot (first 500 questions) was drawn from an earlier
  GeoNames download that was not kept; all 500 pilot IDs are present in the current download.
- City: the city pool `data/source/v13_city_pool.csv` (112,825 cities from GeoNames cities500) was built before this
  project; the script and the exact GeoNames snapshot were not kept, so the pool itself is distributed. Questions are the first
  35,000 of a fixed permutation (seed 20260826; `code/02_greedy_and_classify/step02_pilot500.py`, `step04_expand20000.py`,
  `step09_expand35000.py`).
- The pilot/expansion scripts in stage 02 draw the questions from these pools and generate the greedy responses in the same run.
- Final question lists: `data/items/{domain}_items.csv`.
- Music and movie: the source values are not redistributed. `rebuild_music_movie.py` downloads the pinned source files
  (TidyTuesday commit 0880eb1f, vega-datasets 2.11.0; SHA-256 checked), and rebuilds the question files (`*_items.csv`) and the music/movie columns of
  the frozen intermediate files in `data/rebuilt/` from the keys in `data/items/{music,movie}_items.csv`. Run it before
  `code/make_workspace.py`.
