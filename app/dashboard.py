"""Klein dashboard: de triagelijst zoals een rechercheur of analist hem zou zien.

Start eerst de pipeline (python run_pipeline.py), daarna:
    streamlit run app/dashboard.py
"""

import json
import os
import sys

import joblib
import pandas as pd
import streamlit as st

HIER = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HIER)
sys.path.insert(0, os.path.join(ROOT, "src"))

from cites_triage import analyse  # noqa: E402
from cites_triage import config as C  # noqa: E402
from cites_triage.simulatie import tijdsplits  # noqa: E402

st.set_page_config(page_title="CITES-triage", layout="wide")


@st.cache_data
def laad_data():
    test = pd.read_csv(os.path.join(ROOT, C.DATA_DIR, "test_scores.csv"), parse_dates=["datum", "week"])
    alles = pd.read_csv(os.path.join(ROOT, C.DATA_DIR, "advertenties.csv"), parse_dates=["datum", "week"])
    with open(os.path.join(ROOT, C.REPORTS_DIR, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    return test, alles, metrics


@st.cache_resource
def laad_uitlegger():
    _, alles, _ = laad_data()
    train, _ = tijdsplits(alles)
    model = joblib.load(os.path.join(ROOT, C.MODELS_DIR, "model.joblib"))
    return analyse.Uitlegger(model, train)


if not os.path.exists(os.path.join(ROOT, C.DATA_DIR, "test_scores.csv")):
    st.error("Nog geen resultaten. Draai eerst: python run_pipeline.py")
    st.stop()

test, alles, metrics = laad_data()

st.title("CITES-triage: welke advertenties bekijk je deze week eerst?")
st.caption("Prototype op **nagebootste** data. Het model doet een voorstel; een mens beslist. "
           "Geen echte personen, geen echte NVWA-gegevens.")

methode_labels = {"model": "Tekstmodel", "checklist": "Checklist (geleerde gewichten)",
                  "baseline": "Regel-baseline", "toeval": "Willekeurig"}
links, rechts = st.columns([1, 3])
with links:
    methode = st.radio("Methode", list(methode_labels), format_func=methode_labels.get)
    k = st.slider("Capaciteit: advertenties per week", 2, 40, C.CAPACITEIT_PER_WEEK)
    weken = sorted(test["week"].dt.date.unique())
    week = st.selectbox("Week", weken, index=len(weken) // 2)
    toon_antwoord = st.checkbox("Toon het (gesimuleerde) antwoord", value=False,
                                help="In het echt weet je dit pas na onderzoek.")

gekozen = analyse.selecteer_per_week(test, methode, k)
r = analyse.triage_resultaat(test, methode, k)
with rechts:
    a, b, c = st.columns(3)
    a.metric("Bekeken in okt-dec", r["bekeken"])
    b.metric("Illegaal gevonden", f"{r['illegaal_gevonden']} van {int(test.illegaal.sum())}")
    c.metric("Precisie", f"{r['precisie']:.0%}")

    deze_week = test[(test["week"].dt.date == week) & gekozen].sort_values(methode, ascending=False)
    st.subheader(f"Triagelijst week van {week:%d-%m-%Y} ({len(deze_week)} advertenties)")
    uitlegger = laad_uitlegger() if methode == "model" else None
    for _, rij in deze_week.iterrows():
        kop = f"{rij[methode]:.2f} · {rij['titel']} · €{rij['prijs_eur']:.0f}"
        if toon_antwoord:
            kop += "  ·  " + ("ILLEGAAL" if rij["illegaal"] else "legaal")
        with st.expander(kop):
            st.write(rij["tekst"])
            st.caption(f"Account {rij['accountleeftijd_dagen']} dagen oud, "
                       f"{rij['eerdere_advertenties']} eerdere advertenties, schrijfstijl: {rij['schrijfstijl']}")
            if uitlegger is not None:
                uitleg = uitlegger.uitleg(test.loc[[rij.name]].drop(columns=["uitleg"], errors="ignore"))
                st.write("**Waarom deze score** (positief = verdachter, negatief = minder verdacht):")
                st.dataframe(pd.DataFrame(uitleg), hide_index=True)

st.divider()
st.subheader("Resultaten van de pipeline")
c1, c2 = st.columns(2)
c1.image(os.path.join(ROOT, C.REPORTS_DIR, "capaciteitscurve.png"))
c2.image(os.path.join(ROOT, C.REPORTS_DIR, "bias_schrijfstijl.png"))
