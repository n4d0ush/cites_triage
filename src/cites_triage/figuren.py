"""Figuren voor reports/."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

KLEUREN = {"model": "#1f6feb", "checklist": "#8250df", "baseline": "#d29922", "toeval": "#8b949e"}
LABELS = {"model": "Tekstmodel (logistische regressie)", "checklist": "Checklist met geleerde gewichten",
          "baseline": "Regel-baseline (vaste punten)", "toeval": "Willekeurig"}


def capaciteitscurve(curve: pd.DataFrame, totaal_illegaal: int, pad: str, k_gekozen: int):
    fig, ax = plt.subplots(figsize=(8, 5))
    for methode, g in curve.groupby("methode"):
        ax.plot(g["capaciteit_per_week"], g["illegaal_gevonden"], marker="o",
                color=KLEUREN[methode], label=LABELS[methode])
    ax.axhline(totaal_illegaal, color="black", ls=":", lw=1)
    ax.text(curve["capaciteit_per_week"].max(), totaal_illegaal, f" alle {totaal_illegaal} illegale",
            va="bottom", ha="right", fontsize=9)
    ax.axvline(k_gekozen, color="grey", ls="--", lw=1)
    ax.set_xlabel("Aantal advertenties dat het team per week bekijkt")
    ax.set_ylabel("Illegale advertenties gevonden (okt-dec)")
    ax.set_title("Meer capaciteit vindt meer, maar de volgorde bepaalt hoeveel")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(pad, dpi=130)
    plt.close(fig)


def treffers_per_week(per_week: pd.DataFrame, pad: str, k: int):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = list(range(len(per_week)))
    breedte = 0.8 / len(per_week.columns)
    for j, m in enumerate(per_week.columns):
        ax.bar([i + (j - (len(per_week.columns) - 1) / 2) * breedte for i in x], per_week[m], breedte,
               color=KLEUREN[m], label=LABELS[m])
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%d-%m") for d in per_week.index], rotation=45, ha="right")
    ax.set_xlabel("Week (startdatum)")
    ax.set_ylabel(f"Illegaal gevonden bij {k} per week")
    ax.set_title("Treffers per week in de testperiode")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(pad, dpi=130)
    plt.close(fig)


def redenen(df: pd.DataFrame, pad: str):
    """df: kolommen onderdeel, totale_bijdrage, aantal."""
    fig, ax = plt.subplots(figsize=(8, 6))
    kleuren = ["#cf222e" if c > 0 else "#1a7f37" for c in df["totale_bijdrage"]]
    ax.barh(df["onderdeel"], df["totale_bijdrage"], color=kleuren)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Opgetelde bijdrage aan de score (rechts = verdachter)")
    ax.set_title("Waarom koos het tekstmodel deze advertenties?\n(opgeteld over alle geselecteerde advertenties, okt-dec)")
    fig.tight_layout()
    fig.savefig(pad, dpi=130)
    plt.close(fig)


def bias_robuust(detail: pd.DataFrame, pad: str):
    """Onterecht geselecteerd per schrijfstijl, gemiddeld over seeds, met min-max als foutbalk."""
    methodes = ["model", "checklist", "baseline"]
    stijlen = [("onterecht_NT2", "NT2"), ("onterecht_standaard", "standaard")]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    breedte = 0.8 / len(methodes)
    for j, m in enumerate(methodes):
        sub = detail[detail["methode"] == m]
        gem = [sub[k].mean() * 100 for k, _ in stijlen]
        laag = [g - sub[k].min() * 100 for g, (k, _) in zip(gem, stijlen)]
        hoog = [sub[k].max() * 100 - g for g, (k, _) in zip(gem, stijlen)]
        ax.bar([i + (j - 1) * breedte for i in range(len(stijlen))], gem, breedte,
               yerr=[laag, hoog], capsize=4, color=KLEUREN[m], label=LABELS[m])
    ax.set_xticks(range(len(stijlen)))
    ax.set_xticklabels([label for _, label in stijlen])
    ax.set_ylabel("% legale advertenties toch geselecteerd")
    ax.set_title("Legale advertenties die toch geselecteerd worden\n(beschermde soorten, gemiddelde van 10 runs; zwarte streep = min-max)", fontsize=11)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(pad, dpi=130)
    plt.close(fig)
