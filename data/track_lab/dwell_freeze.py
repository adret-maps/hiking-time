"""Refit the chosen k=5 blend on both development partitions before opening test results."""

import json

import dwell_study as st
import numpy as np
import time_model_bench as b
from dwell_prior import estimate

if __name__ == "__main__":
    st.initialise("develop")
    st.hikes.loc[st.hikes.test == 1, "test"] = 0
    config = st.fit("k5")
    n, sd = estimate(config)
    config.update(
        sd=sd.tolist(),
        prior_uploaders=n,
        training_uploaders=st.hikes[st.hikes.test == 0].uid.nunique(),
        names=b.NAMES,
        protocol="dwell-v1",
    )
    b.log(config)
    local = st.LOCAL / "dwell_model.json"
    if local.exists():
        frozen = json.loads(local.read_text())
        for key in ("p", "vref", "sd"):
            np.testing.assert_allclose(config[key], frozen[key], rtol=1e-5, atol=1e-6)
        for key in ("rule", "names", "prior_uploaders", "training_uploaders", "protocol"):
            if config[key] != frozen[key]:
                raise ValueError(f"Frozen model differs in {key}")
        b.log("Verified frozen parameters")
    else:
        st.save("dwell_model", config)
