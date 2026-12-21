# Reproduction guide

## Rebuild the paper

Use the [installation steps](README.md#try-it-locally) from the repository root. The full environment in `requirements.lock` was installed on Linux x86-64 with Python 3.12.3. The direct dependencies are in `requirements.txt`. GNU Make runs the following targets.

| Target         | Inputs                                                | Output                                            |
| -------------- | ----------------------------------------------------- | ------------------------------------------------- |
| `make example` | Synthetic earlier hike and route, frozen coefficients | Predicted moving minutes                          |
| `make assets`  | Published JSON                                        | Six PDF figures and nine LaTeX tables             |
| `make check`   | Tracked files and rebuilt assets                      | Checksum, regression, privacy and numerical tests |
| `make paper`   | Assets, LaTeX and bibliography                        | `research/walking-time/build/paper.pdf`           |
| `make refit`   | Locally reconstructed pieces and uploaders            | `data/track_lab/work/refit.json`                  |

The manuscript build needs Tectonic on PATH. Set `TECTONIC` to an absolute executable path if needed. The first compilation may download TeX packages. Dates and PDF metadata can change on rebuild. SHA256SUMS covers the distributed PDF, aggregate datasets and worked refit. The prose contains manually reported values.

## Refit using hikr.org

Start in a clean clone with the virtual environment active. Use the CSV and both elevation layers described in [DATA.md](DATA.md). Install GDAL command-line tools including `gdalbuildvrt`. The two checksum commands compare your inputs to the December snapshot. The GLO-30 check reads around 27 GB. Different terrain preparations can change the estimates.

```sh
sha256sum --check inputs/source.sha256
(cd data/elevation/raw/cop30_glo30_europe && sha256sum --check ../../../../inputs/cop30.sha256)
```

The importer creates a local random salt and trims endpoints. The screen checks timing, relief, speed and elevation coverage. The dwell detector removes stationary periods and reconstructs 100 m pieces. The refit pools training and development uploaders for the fixed exponent of five, estimates prior widths and scores the remaining uploaders. UTC dates through 16 December 2026 are eligible for the chronological analysis.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 GDAL_CACHEMAX=64
python data/track_lab/import_hikr.py
python data/track_lab/analyze.py --workers 4
python data/track_lab/dwell_pieces.py
make refit
```

In our [example run](examples/hikr-refit.json), 11,427 of 12,141 records entered screening and 5,194 survived cleaning and deduplication. The fit used 144 uploaders. Of the 148 test uploaders, 54 supplied 210 targets with ten earlier outings. Median absolute relative error on those targets fell from 9.51% to 6.55%. This example reuses one source from the paper and illustrates the pipeline. It cannot establish performance in an independent population. A fresh split changes the counts and scores.

Use a separate local checkout for each sample. Reusing the same working directory reuses the salt, file index and cached raster catalogue. Analysis commands write under `data/track_lab/work/`. Keep that directory private.

## Extend to the three sources

The following steps document the larger experiment. They require substantial local resources. Access to the live API is optional. Before making requests, review the [OpenStreetMap API usage policy](https://operations.osmfoundation.org/policies/api/), configure a contact identifying your project in `crawl_osm.py`, and retain throttling. Avoid repeating a bulk collection just to regenerate the paper.

1. In a separate checkout with the same environment, run the three importers before screening. The live script accepts `--regions`, `--limit-tiles` and `--max-pages`. Historical collection totals are in [crawl.json](research/walking-time/data/crawl.json). For the fixed archive, run both passes of `import_dump2013.py` to populate the uploader mapping.
2. Run `analyze.py`. For path labels start a compatible Valhalla service on localhost port 8003 with the Italian extract. Install osmium-tool and run `match_trails.py` with that same extract. Run `pieces.py` for the older cleaning comparator and `dwell_pieces.py` for the main study. The core refit works without map matching.
3. For sample sizes comparable to the paper, the sequence below generates the additional analyses. These scripts assume adequate support for subgroups and histories. Some terminate if there are too few uploaders. Use Linux for the multiprocessing steps. A local fit in `work/dwell_model.json` takes precedence over the deposited coefficients in supplementary analyses.

```sh
lab=data/track_lab
python "$lab/crawl_osm.py"
python "$lab/import_dump2013.py"
python "$lab/import_dump2013.py" --uploaders-only
python "$lab/import_hikr.py"
python "$lab/analyze.py"
python "$lab/match_trails.py"
python "$lab/pieces.py"
python "$lab/dwell_pieces.py"
for step in audit study prior features freeze score levels stability detail boost; do
    python "$lab/dwell_$step.py" || exit 1
done
python "$lab/dwell_pieces.py" --external
python "$lab/dwell_score.py" --low
```

The optional additional live test used `dwell_external.py` in three passes (default, `--additional`, `--east`) followed by `dwell_transfer.py`. Its private manifest is excluded. Geography, repeatability, cleaning and in-progress analyses come from `dwell_detail.py`. The gradient-boosting run uses `dwell_boost.py`. The original OSM sample, rule selection and historical private split limit exact replication.
