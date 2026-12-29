# Data guide

## What the repository contains

The [December 2026 snapshot](research/walking-time/data) consists of 17 JSON files. The main sample contains 6,903 live OpenStreetMap recordings, 1,365 from the 2013 archive and 5,194 from hikr.org. The analysis retained 1,498,292 pieces of 100 m each. Only summary data are distributed.

| File in `research/walking-time/data/` | Contents                                                                                        |
| ------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `crawl.json`                          | Regional discovery counts and dates. Discovery can count a trace in more than one tile.         |
| `dwell_audit.json`                    | Artificial pause insertion and displacement diagnostics. Natural rests lack independent labels. |
| `dwell_cleaning.json`                 | Speed histograms under two filters on 6,032 matched recordings                                  |
| `dwell_grid.json`                     | Candidate fits and development results for the combination rule                                 |
| `dwell_features.json`                 | Development checks for altitude, terrain and progress                                           |
| `dwell_prior.json`                    | Log-rate dispersion and calibration variants                                                    |
| `dwell_model.json`                    | Frozen model, parameter names, training counts and prior widths                                 |
| `dwell_test.json`                     | Main held-out comparison, first pair, eligible histories and paired comparisons                 |
| `dwell_boost.json`                    | Tree benchmarks, personalisation comparisons and cancellation of grade errors                   |
| `dwell_diagnostics.json`              | Sources, regions, elevation bands, grade, tails and repeat routes                               |
| `dwell_geography.json`                | Model refitted on Italian elevation coverage and transferred to GLO-30                          |
| `dwell_progress.json`                 | Updates to remaining moving time at successive checkpoints                                      |
| `dwell_stability.json`                | Changes in estimated rates as the history grows                                                 |
| `dwell_levels.json`                   | Sensitivity to planner pace settings                                                            |
| `dwell_external.json`                 | Subsequent OpenStreetMap sample from 17 new accounts                                            |
| `dwell_low.json`                      | Lower-relief sensitivity sample of 49 hikes from 43 accounts                                    |
| `sensitivity.json`                    | Exponent and speed-filter checks on an earlier cohort of 6,373 hikes from 977 uploaders         |

In the score tables, `targets` counts evaluated hikes and `hikers` counts distinct uploaders. `median` and `p90` summarise absolute relative error in percent. `under20` is the percentage of predictions more than 20% short. The main `ci` intervals use 1,000 bootstrap resamples of uploaders. Gains use percentage points, with positive values indicating improvement.

The frozen model pairs `names` with `p` in order. Grades are signed rise over horizontal distance, clipped to ±0.6. Elevations are metres. The three rates are flat speed in km/h (`vref`), climb in m/h (`vu0`) and descent in m/h (`vd0`). The three `sd` values are prior widths on their natural logs. The model returns hours per 100 m piece. In `sensitivity.json`, each `fits` vector lists the flat, climb and descent rates, the climb adjustment, the altitude coefficient and, for the blend, the exponent. See [the synthetic example](data/track_lab/example.py).

## Inputs for a new study

| Source                                       | Where to obtain it                                                                                           | Local path from repository root                            |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------- |
| hikr.org, compiled by roccoli, CC0 on Kaggle | [GPS recorded hikes](https://www.kaggle.com/datasets/roccoli/gpx-hike-tracks)                                | `data/track_lab/raw/kaggle/gpx-tracks-from-hikr.org.csv`   |
| Italian 10 m terrain model                   | [TINITALY, INGV](https://tinitaly.pi.ingv.it/)                                                               | `data/world/dem/italy_dem.tif`                             |
| Copernicus GLO-30 elevation                  | [Copernicus Data Space](https://dataspace.copernicus.eu/)                                                    | `data/elevation/raw/cop30_glo30_europe/*.tif`              |
| 2013 OpenStreetMap archive                   | [9 April 2013 GPX dump](https://planet.openstreetmap.org/gps/gpx-planet-2013-04-09.tar.xz)                   | `data/track_lab/raw/dump2013/gpx-planet-2013-04-09.tar.xz` |
| OpenStreetMap live traces                    | [Sampling regions and filters](data/track_lab/crawl_osm.py)                                                  | `data/track_lab/raw/osm/`                                  |
| Optional path attributes                     | [Italian OpenStreetMap extract](https://download.geofabrik.de/europe/italy.html) and matching Valhalla graph | `valhalla/italy-latest.osm.pbf`                            |

Both elevation layers use longitude and latitude in EPSG:4326. The Italian file is a prepared mosaic. Its grid starts at (6.5276974718, 47.1559877445), with 130537 × 118524 cells at 0.000101062754 degrees and nodata −32768. The [input checksums](inputs/source.sha256) identify the exact local CSV and raster. A newly stitched raster may differ. The [GLO-30 inventory](inputs/cop30.sha256) identifies the regional tiles by filename and SHA-256. These files are large and unnecessary for the aggregate build.

## Privacy and reproducibility

The distributed results omit raw and trimmed tracks, per-piece records, timestamps, account names, mapping files, trace identifiers, bounding boxes of individual walks and the private salt. Public sampling rectangles are in the code. The scripts trim 200 m at both ends and use salted identifiers locally. Treat local derivatives as sensitive. The reporting threshold for study groups is ten uploaders.

A fresh salt changes group assignment. Live traces and path attributes also change. The historical split and raw-to-result pipeline cannot be reconstructed exactly from the archive. The aggregate build is reproducible without those inputs. The separate [worked refit](examples/hikr-refit.json) illustrates variation on one source.
