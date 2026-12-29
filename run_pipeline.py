"""Draait het hele project: data maken, modellen trainen, evalueren, figuren maken.

Gebruik:  python run_pipeline.py
Duurt ongeveer een halve minuut (de herhaling met 10 seeds is het langzaamste deel).
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from cites_triage import analyse, figuren  # noqa: E402
from cites_triage import config as C  # noqa: E402
from cites_triage.modellen import (  # noqa: E402
    baseline_score, checklist_kenmerken, checklist_model_score, model_score,
    train_checklist_model, train_model,
)
from cites_triage.robuustheid import draai as draai_robuustheid  # noqa: E402
from cites_triage.simulatie import simuleer_advertenties, tijdsplits  # noqa: E402

METHODES = ["model", "checklist", "baseline", "toeval"]


def main():
    for d in (C.DATA_DIR, C.REPORTS_DIR, C.MODELS_DIR):
        os.makedirs(d, exist_ok=True)
    k = C.CAPACITEIT_PER_WEEK

    print("1/6 Advertenties simuleren...")
    df = simuleer_advertenties()
    df.to_csv(os.path.join(C.DATA_DIR, "advertenties.csv"), index=False)
    train, test = tijdsplits(df)
    print(f"    {len(df)} advertenties, {df.illegaal.mean():.1%} illegaal; "
          f"train {len(train)} (jan-sep), test {len(test)} (okt-dec)")

    print("2/6 Modellen trainen op januari t/m september...")
    model = train_model(train)
    checklist_model = train_checklist_model(train)
    joblib.dump(model, os.path.join(C.MODELS_DIR, "model.joblib"))

    print("3/6 Scoren en evalueren op oktober t/m december...")
    test = test.copy()
    test["model"] = model_score(model, test)
    test["checklist"] = checklist_model_score(checklist_model, test)
    test["baseline"] = baseline_score(test)
    test["toeval"] = np.random.default_rng(C.SEED).random(len(test))

    resultaten = {m: analyse.triage_resultaat(test, m, k) for m in METHODES}
    rangorde = {m: analyse.rangorde_metrics(test, m) for m in ["model", "checklist", "baseline"]}
    boot_baseline = analyse.bootstrap_verschil(test, "model", "baseline", k)
    boot_checklist = analyse.bootstrap_verschil(test, "model", "checklist", k)
    curve = analyse.capaciteitscurve(test, METHODES)
    gekozen = {m: analyse.selecteer_per_week(test, m, k) for m in ["model", "checklist", "baseline"]}

    codewoord = test[test.nieuw_codewoord]
    codewoord_gevonden = {m: int(gekozen[m][codewoord.index].sum()) for m in gekozen}

    gewichten = dict(zip(checklist_kenmerken(train.head(1)).columns,
                         np.round(checklist_model.named_steps["lr"].coef_[0], 3).tolist()))

    print("4/6 Uitleg per geselecteerde advertentie...")
    uitlegger = analyse.Uitlegger(model, train)
    uitleg = {}
    for idx in test.index[gekozen["model"]]:
        uitleg[int(test.at[idx, "advertentie_id"])] = uitlegger.uitleg(test.loc[[idx]])
    test["geselecteerd_model"] = gekozen["model"]
    test["geselecteerd_checklist"] = gekozen["checklist"]
    test["geselecteerd_baseline"] = gekozen["baseline"]
    test["uitleg"] = test["advertentie_id"].map(lambda i: json.dumps(uitleg.get(int(i), []), ensure_ascii=False))
    test.to_csv(os.path.join(C.DATA_DIR, "test_scores.csv"), index=False)

    redenen = (
        pd.DataFrame([r for lijst in uitleg.values() for r in lijst])
        .groupby("onderdeel")["bijdrage"].agg(totale_bijdrage="sum", aantal="size")
        .reset_index()
    )
    redenen = redenen.reindex(redenen.totale_bijdrage.abs().sort_values(ascending=False).index).head(15)
    redenen = redenen.sort_values("totale_bijdrage")

    print("5/6 Robuustheid: alles 10 keer herhalen met andere seeds...")
    detail, samenvatting = draai_robuustheid()
    detail.to_csv(os.path.join(C.REPORTS_DIR, "robuustheid_detail.csv"), index=False)
    samenvatting.to_csv(os.path.join(C.REPORTS_DIR, "robuustheid_samenvatting.csv"))

    print("6/6 Figuren en metrics opslaan...")
    totaal_illegaal = int(test.illegaal.sum())
    figuren.capaciteitscurve(curve, totaal_illegaal, os.path.join(C.REPORTS_DIR, "capaciteitscurve.png"), k)
    per_week = pd.DataFrame({m: analyse.treffers_per_week(test, m, k) for m in ["baseline", "checklist", "model"]})
    figuren.treffers_per_week(per_week, os.path.join(C.REPORTS_DIR, "treffers_per_week.png"), k)
    figuren.redenen(redenen, os.path.join(C.REPORTS_DIR, "redenen_model.png"))
    figuren.bias_robuust(detail, os.path.join(C.REPORTS_DIR, "bias_schrijfstijl.png"))
    curve.to_csv(os.path.join(C.REPORTS_DIR, "capaciteitscurve.csv"), index=False)

    gem = detail.groupby("methode").mean(numeric_only=True)
    metrics = {
        "data": {
            "advertenties": len(df),
            "aandeel_illegaal": round(float(df.illegaal.mean()), 4),
            "train": len(train), "test": len(test),
            "illegaal_in_test": totaal_illegaal,
            "weken_in_test": int(test.week.nunique()),
            "codewoord_advertenties_in_test": int(len(codewoord)),
        },
        "capaciteit_per_week": k,
        "triage_seed_42": resultaten,
        "rangorde_seed_42": rangorde,
        "bootstrap_model_min_baseline": boot_baseline,
        "bootstrap_model_min_checklist": boot_checklist,
        "codewoord_geselecteerd": codewoord_gevonden,
        "checklist_geleerde_gewichten": gewichten,
        "robuustheid_10_seeds_gemiddeld": {
            m: {kol: round(float(gem.at[m, kol]), 3)
                for kol in ["illegaal_in_test", "illegaal_gevonden", "recall", "onterecht_NT2", "onterecht_standaard"]}
            for m in METHODES
        },
    }
    with open(os.path.join(C.REPORTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print()
    print(f"Seed {C.SEED}: bij {k} advertenties per week ({resultaten['model']['bekeken']} in totaal), "
          f"van de {totaal_illegaal} illegale advertenties gevonden:")
    for m in ["toeval", "baseline", "checklist", "model"]:
        r = resultaten[m]
        print(f"  {m:<10} {r['illegaal_gevonden']:>4}  (precisie {r['precisie']:.0%}, recall {r['recall']:.0%})")
    print(f"  Model - checklist: {boot_checklist['verschil']} meer "
          f"(95%-interval {boot_checklist['ondergrens_95']:.0f} tot {boot_checklist['bovengrens_95']:.0f})")
    print("Gemiddeld over 10 andere seeds (gevonden / onterecht NT2 / onterecht standaard):")
    for m in ["toeval", "baseline", "checklist", "model"]:
        print(f"  {m:<10} {gem.at[m, 'illegaal_gevonden']:>6.1f}   "
              f"{gem.at[m, 'onterecht_NT2']:.1%}   {gem.at[m, 'onterecht_standaard']:.1%}")
    print("Klaar. Zie reports/ voor figuren en metrics.json. Dashboard: streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
