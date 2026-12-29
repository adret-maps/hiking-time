# Releases

## v1.1.0 · Rescaled rules, duration bias and data citations

This revision changes how the published rules are compared and adds checks on the personalisation result. The sample, the frozen three-rate model and all earlier figures are unchanged.

- Each published rule is also scored after one population scale factor, as the boosted trees already were. Tobler and the Swiss rule then both give 11.52% median error against 10.91% for the three-rate model. The gain over Tobler falls from 1.26 to 0.61 points and its 95% interval includes zero (-0.16 to 1.35).
- Errors are reported by predicted duration. The three-rate model runs a median 5.8% short on hikes predicted under two hours and 6.8% long from six hours.
- The personalisation gain survives removing targets with a repeated route in their history. Histories borrowed from other uploaders make estimates worse.
- The paper now states how weakly the data identify the blend exponent, compares every rule on low-relief walks and discloses the use of AI tools.
- TINITALY, Copernicus GLO-30, the hikr.org collection, the OpenStreetMap sources, scikit-learn and the source used for the DIN 33466 rule are cited, with attribution notices. The paper notes that the hikr.org tracks were simplified before release.

## v1.0.0 · Initial preprint

This release accompanies *How long is this hike? Personalising moving-time estimates from earlier GPS recordings* by Mathieu Treves.

The study covers 13,462 hikes from 1,955 uploaders. For 440 uploaders, using the first eligible recording reduced median absolute relative error on the second from 10.50% to 8.63%. On 358 fixed targets from 103 uploaders, ten earlier hikes reduced error from 10.32% to 6.84%.

The PDF and companion ZIP come from the same commit. The ZIP includes the manuscript source, original analysis code, frozen coefficients, aggregate results, input checksums and a worked hikr.org refit. Run `make check` after installing the locked dependencies. See REPRODUCE.md for instructions.

The archive excludes individual recordings, private identifiers and the original uploader mapping. Fresh samples and splits can change the results. The code is licensed under MIT and eligible original research materials under CC BY 4.0. See LICENSE.md for scope and third-party notices.
