"""Evaluatie: hoeveel illegale advertenties vind je met een vaste capaciteit,
waarom krijgt een advertentie een hoge score, en behandelt het model groepen gelijk?
"""

import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from .modellen import voeg_kenmerken_toe

# --- Triage met beperkte capaciteit -----------------------------------------


def selecteer_per_week(df: pd.DataFrame, score_kolom: str, k: int, seed: int = C.SEED) -> pd.Series:
    """Markeert per week de k advertenties met de hoogste score.

    Bij gelijke scores beslist het toeval (met vaste seed), zodat de uitkomst
    niet afhangt van de volgorde in het bestand.
    """
    rng = np.random.default_rng(seed)
    tiebreak = pd.Series(rng.random(len(df)), index=df.index)
    geordend = df.assign(_t=tiebreak).sort_values(["week", score_kolom, "_t"], ascending=[True, False, True])
    rang = geordend.groupby("week").cumcount()
    return (rang < k).reindex(df.index)


def triage_resultaat(df: pd.DataFrame, score_kolom: str, k: int) -> dict:
    gekozen = selecteer_per_week(df, score_kolom, k)
    treffers = int((gekozen & df["illegaal"]).sum())
    return {
        "bekeken": int(gekozen.sum()),
        "illegaal_gevonden": treffers,
        "precisie": treffers / max(int(gekozen.sum()), 1),
        "recall": treffers / max(int(df["illegaal"].sum()), 1),
    }


def capaciteitscurve(df: pd.DataFrame, score_kolommen: list[str], capaciteiten=C.CAPACITEITEN_CURVE) -> pd.DataFrame:
    rijen = []
    for k in capaciteiten:
        for kol in score_kolommen:
            r = triage_resultaat(df, kol, k)
            rijen.append({"capaciteit_per_week": k, "methode": kol, **r})
    return pd.DataFrame(rijen)


def treffers_per_week(df: pd.DataFrame, score_kolom: str, k: int) -> pd.Series:
    gekozen = selecteer_per_week(df, score_kolom, k)
    return (gekozen & df["illegaal"]).groupby(df["week"]).sum()


def bootstrap_verschil(df: pd.DataFrame, kol_a: str, kol_b: str, k: int,
                       n: int = C.N_BOOTSTRAP, seed: int = C.SEED) -> dict:
    """Hoeveel meer treffers vindt A dan B? Onzekerheid via het herbemonsteren van weken."""
    a = treffers_per_week(df, kol_a, k)
    b = treffers_per_week(df, kol_b, k)
    verschil = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    sommen = [verschil[rng.integers(0, len(verschil), len(verschil))].sum() for _ in range(n)]
    return {
        "verschil": int(verschil.sum()),
        "ondergrens_95": float(np.percentile(sommen, 2.5)),
        "bovengrens_95": float(np.percentile(sommen, 97.5)),
        "aantal_weken": int(len(verschil)),
    }


def rangorde_metrics(df: pd.DataFrame, score_kolom: str) -> dict:
    y = df["illegaal"].astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, df[score_kolom])),
        "average_precision": float(average_precision_score(y, df[score_kolom])),
    }


# --- Uitleg per advertentie ----------------------------------------------------


class Uitlegger:
    """Legt de score van de logistische regressie uit.

    Bij een lineair model is de bijdrage van een kenmerk:
        coëfficiënt x (waarde - gemiddelde waarde in de trainingsdata)
    Dat is precies wat SHAP voor lineaire modellen berekent. De bijdragen van
    lettergroepjes (zoals 'pier') tellen we op per woord, zodat je leesbare woorden ziet.
    """

    def __init__(self, model, train: pd.DataFrame):
        self.model = model
        self.kenmerken = model.named_steps["kenmerken"]
        self.coef = model.named_steps["lr"].coef_[0]
        X = self.kenmerken.transform(voeg_kenmerken_toe(train))
        self.gemiddelde = np.asarray(X.mean(axis=0)).ravel()
        self.namen = self.kenmerken.get_feature_names_out()
        self.letters = self.kenmerken.named_transformers_["letters"]
        self.woorden_vec = self.kenmerken.named_transformers_["woorden"]
        self.index = {n: i for i, n in enumerate(self.namen)}

    def bijdragen(self, rij: pd.DataFrame) -> pd.Series:
        x = self.kenmerken.transform(voeg_kenmerken_toe(rij))
        x = np.asarray(x.todense()).ravel() if hasattr(x, "todense") else np.asarray(x).ravel()
        return pd.Series(self.coef * (x - self.gemiddelde), index=self.namen)

    def uitleg(self, rij: pd.DataFrame, top: int = 5) -> list[dict]:
        bijdr = self.bijdragen(rij)
        tekst = voeg_kenmerken_toe(rij)["volledige_tekst"].iloc[0]
        per_onderdeel: dict[str, float] = {}

        # Woorden en woordparen die in de tekst staan
        for term in self.woorden_vec.build_analyzer()(tekst):
            naam = f"woorden__{term}"
            if naam in self.index:
                per_onderdeel[term] = per_onderdeel.get(term, 0.0) + bijdr[naam]

        # Lettergroepjes, verdeeld over de woorden waarin ze voorkomen
        analyser = self.letters.build_analyzer()
        losse_woorden = re.findall(r"\w+", tekst)
        ngram_woorden: dict[str, list[str]] = {}
        for w in set(losse_woorden):
            for g in set(analyser(w)):
                ngram_woorden.setdefault(g, []).append(w)
        for g, ws in ngram_woorden.items():
            naam = f"letters__{g}"
            if naam in self.index:
                for w in ws:
                    per_onderdeel[w] = per_onderdeel.get(w, 0.0) + bijdr[naam] / len(ws)

        # Cijfermatige kenmerken
        leesbaar = {"log_prijs": "prijs", "log_accountleeftijd": "leeftijd account",
                    "log_eerdere_advertenties": "eerdere advertenties"}
        for kol, label in leesbaar.items():
            per_onderdeel[f"[{label}]"] = bijdr[f"numeriek__{kol}"]

        reeks = pd.Series(per_onderdeel)
        reeks = reeks.reindex(reeks.abs().sort_values(ascending=False).index)[:top]
        return [{"onderdeel": k, "bijdrage": round(float(v), 3)} for k, v in reeks.items()]


# --- Gelijke behandeling (bias) ----------------------------------------------


def selectie_bij_legaal(df: pd.DataFrame, score_kolom: str, k: int, groep_kolom: str) -> pd.DataFrame:
    """Welk deel van de LEGALE advertenties wordt toch geselecteerd, per groep?

    Dit is de vals-positieve kans: een eerlijke verkoper die onnodig onderzocht wordt.
    """
    gekozen = selecteer_per_week(df, score_kolom, k)
    legaal = ~df["illegaal"]
    uit = (
        pd.DataFrame({"groep": df[groep_kolom], "gekozen": gekozen, "legaal": legaal})
        .query("legaal")
        .groupby("groep")["gekozen"]
        .agg(aantal_legaal="size", onterecht_geselecteerd="sum", kans="mean")
        .reset_index()
    )
    uit["methode"] = score_kolom
    return uit
