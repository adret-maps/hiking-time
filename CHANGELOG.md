# Releases

## v1.0.0 · Initial preprint

This release accompanies *How long is this hike? Personalising moving-time estimates from earlier GPS recordings* by Mathieu Treves.

The study covers 13,462 hikes from 1,955 uploaders. For 440 uploaders, using the first eligible recording reduced median absolute relative error on the second from 10.50% to 8.63%. On 358 fixed targets from 103 uploaders, ten earlier hikes reduced error from 10.32% to 6.84%.

The PDF and companion ZIP come from the same commit. The ZIP includes the manuscript source, original analysis code, frozen coefficients, aggregate results, input checksums and a worked hikr.org refit. Run `make check` after installing the locked dependencies. See REPRODUCE.md for instructions.

The archive excludes individual recordings, private identifiers and the original uploader mapping. Fresh samples and splits can change the results. The code is licensed under MIT and eligible original research materials under CC BY 4.0. See LICENSE.md for scope and third-party notices.
