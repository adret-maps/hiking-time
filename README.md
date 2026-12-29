# How long is this hike?

**Personalising moving-time estimates from earlier GPS recordings**

[Mathieu Treves](https://orcid.org/0009-0008-4408-8776) · Independent researcher · December 2026 preprint · [doi:10.5281/zenodo.25733955](https://doi.org/10.5281/zenodo.25733955)

[Read the paper](Treves_2026_Personalised_Hiking_Time.pdf) · [Explore the results](research/walking-time/data) · [Find the inputs](DATA.md) · [Run the analysis](REPRODUCE.md)

How much does one recorded hike tell us about the next? We studied 13,462 hikes from 1,955 uploaders. We estimated moving time, excluding stops, and tested predictions on people whose recordings were excluded from fitting.

| Evaluation                           | Target hikes | Uploaders | No history | One earlier hike | Ten earlier hikes |
| ------------------------------------ | -----------: | --------: | ---------: | ---------------: | ----------------: |
| Second eligible outing               |          440 |       440 |     10.50% |            8.63% |                 — |
| Same targets at every history length |          358 |       103 |     10.32% |            7.98% |             6.84% |

Values are median absolute relative errors. Compare columns within each row. Walkers with extensive recording histories may differ from occasional contributors. An uploader account is a proxy for a walker.

Among all 6,209 held-out hikes, a smaller median error could coincide with more large underestimates. The [tail analysis](research/walking-time/figures/d3_tails.pdf) and [operating-point comparison](research/walking-time/data/dwell_levels.json) show why the choice of error measure matters. The research model estimates moving time only. Breaks and safety margins are outside its scope.

## Try it locally

Use Python 3.12 on Linux. No GPS files, credentials or elevation data are needed for these steps.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
make check
```

This rebuilds six figures and nine tables from aggregate results, verifies checksums, runs the tests and predicts a synthetic 6 km hike. The example takes 110.2 minutes at population rates and 125.3 minutes after calibration on a slower earlier walk.

- **Read the model** in [example.py](data/track_lab/example.py), [the estimation code](data/track_lab/dwell_study.py) and [the frozen coefficients](research/walking-time/data/dwell_model.json).
- **Build the manuscript** with [Tectonic](https://tectonic-typesetting.github.io/) and `make paper`. The output is `research/walking-time/build/paper.pdf`.
- **Refit from public inputs** using the [hikr.org walkthrough](REPRODUCE.md). This worked example covers one source and uses a fresh split.
- **Check the evidence** in the [data dictionary](DATA.md). Individual tracks, private identifiers and the original split are excluded.

## Citation and contact

Treves, M. (2026). _How long is this hike? Personalising moving-time estimates from earlier GPS recordings_. Preprint, December 2026. Zenodo. [https://doi.org/10.5281/zenodo.25733955](https://doi.org/10.5281/zenodo.25733955). The DOI covers all versions. Please include the Git commit when referring to an analysis run.

[MIT code and CC BY 4.0 research materials](LICENSE.md) · [Machine-readable citation](CITATION.cff) · [Attribution and reuse](NOTICE.md) · [info@adret.it](mailto:info@adret.it)

Please keep GPS files, coordinates and uploader information out of issues and pull requests.
