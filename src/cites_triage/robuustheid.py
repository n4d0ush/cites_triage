"""Herhaalt het hele experiment met andere seeds.

Eén run kan geluk of pech zijn. Door de simulatie tien keer opnieuw te maken,
zie je hoe stabiel de verschillen tussen de methodes zijn.
"""

import numpy as np
import pandas as pd

from . import analyse
from . import config as C
from .modellen import (baseline_score, checklist_model_score, model_score,
                       train_checklist_model, train_model)
from .simulatie import simuleer_advertenties, tijdsplits


def een_run(seed: int, k: int = C.CAPACITEIT_PER_WEEK) -> list[dict]:
    df = simuleer_advertenties(seed=seed)
    train, test = tijdsplits(df)
    test = test.copy()
    test["model"] = model_score(train_model(train), test)
    test["checklist"] = checklist_model_score(train_checklist_model(train), test)
    test["baseline"] = baseline_score(test)
    test["toeval"] = np.random.default_rng(seed).random(len(test))

    rijen = []
    vergelijkbaar = test[test.beschermd & ~test.illegaal]
    for m in ["model", "checklist", "baseline", "toeval"]:
        r = analyse.triage_resultaat(test, m, k)
        gekozen = analyse.selecteer_per_week(test, m, k)[vergelijkbaar.index]
        fpr = gekozen.groupby(vergelijkbaar["schrijfstijl"]).mean()
        rijen.append({
            "seed": seed, "methode": m,
            "illegaal_in_test": int(test.illegaal.sum()),
            "illegaal_gevonden": r["illegaal_gevonden"],
            "recall": r["recall"],
            "onterecht_NT2": float(fpr.get("NT2", np.nan)),
            "onterecht_standaard": float(fpr.get("standaard", np.nan)),
        })
    return rijen


def draai(seeds=range(1, 11)) -> tuple[pd.DataFrame, pd.DataFrame]:
    rijen = []
    for s in seeds:
        print(f"    seed {s}...")
        rijen += een_run(s)
    detail = pd.DataFrame(rijen)
    samenvatting = (
        detail.groupby("methode")[["illegaal_gevonden", "recall", "onterecht_NT2", "onterecht_standaard"]]
        .agg(["mean", "min", "max"])
        .round(3)
    )
    return detail, samenvatting
