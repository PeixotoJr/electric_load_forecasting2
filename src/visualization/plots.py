"""Matplotlib figures saved to ``reports/figures`` (no notebook required).

Every figure carries a footer with the data label (REAL / SYNTHETIC) and, for
backtest figures, the weather mode, so results cannot be mistaken for
operational or real-data performance.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import Settings  # noqa: E402
from src.features.engineering import SeriesData, temperature_response  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

log = get_logger("visualization")

PALETTE = {
    "NOR": "#2a9d8f",
    "NE": "#e9c46a",
    "SECO": "#e76f51",
    "SUL": "#264653",
    "BRA": "#6a4c93",
    "persistence_24": "#9aa0a6",
    "persistence_168": "#5f6368",
    "gbm": "#1a73e8",
    "prophet": "#e8710a",
    "sarimax": "#188038",
}
MODEL_ORDER = ["persistence_24", "persistence_168", "gbm", "prophet", "sarimax"]


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "font.size": 9,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, s: Settings, name: str, note: str = "") -> Path:
    label = s.data_label + (f" | {note}" if note else "")
    color = "#c62828" if s.is_synthetic else "#555555"
    fig.text(0.995, 0.005, label, ha="right", va="bottom", fontsize=8, color=color, fontweight="bold" if s.is_synthetic else "normal")
    path = s.report_subdir("figures") / f"{name}.png"
    fig.savefig(path, dpi=s["reporting"]["figure_dpi"], bbox_inches="tight")
    plt.close(fig)
    return path


def _name(s: Settings, sid: str) -> str:
    return s.series_name(sid).replace("BRA_direct", "Brasil (direto)")


def historical_load(s: Settings, load: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(len(load.columns), 1, figsize=(12, 1.9 * len(load.columns)), sharex=True)
    for ax, sid in zip(np.atleast_1d(axes), load.columns, strict=True):
        daily = load[sid].resample("D").mean()
        ax.plot(daily.index, daily, color=PALETTE.get(sid, "k"), lw=1)
        ax.plot(daily.rolling(30, center=True).mean(), color="k", lw=1, alpha=0.6)
        ax.set_title(_name(s, sid), loc="left")
        ax.set_ylabel("MWmed")
    fig.suptitle("Carga histórica — média diária e média móvel de 30 dias", fontweight="bold")
    fig.tight_layout()
    return _save(fig, s, "01_historical_load")


def regional_comparison(s: Settings, load: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    base = [c for c in load.columns if c != "BRA"]
    monthly = load[base].resample("MS").mean()
    for sid in base:
        axes[0].plot(monthly.index, monthly[sid] / monthly[sid].mean(), label=_name(s, sid), color=PALETTE.get(sid))
    axes[0].set_title("Sazonalidade mensal (índice = carga / média)")
    axes[0].legend(fontsize=8)
    prof = load[base].groupby(load.index.hour).mean()
    for sid in base:
        axes[1].plot(prof.index, prof[sid] / prof[sid].mean(), label=sid, color=PALETTE.get(sid), marker="o", ms=3)
    axes[1].set_title("Perfil horário médio (índice)")
    axes[1].set_xlabel("Hora (horário de Brasília)")
    axes[1].set_xticks(range(0, 24, 2))
    fig.tight_layout()
    return _save(fig, s, "02_regional_comparison")


def load_temperature(s: Settings, data: dict[str, SeriesData]) -> Path:
    sids = [k for k in data if k != "BRA"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for sid in sids:
        tr = temperature_response(data[sid])
        tr = tr[tr["count"] >= 30]
        ax.plot(tr["temp_mid"], tr["load_index"], marker="o", ms=4, label=_name(s, sid), color=PALETTE.get(sid))
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xlabel("Temperatura regional ponderada (°C)")
    ax.set_ylabel("Carga média / carga média geral")
    ax.set_title("Relação carga × temperatura por região (bins de 2 °C, n ≥ 30 h)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, s, "03_load_temperature")


def peak_load(s: Settings, load: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for sid in load.columns:
        mpeak = load[sid].resample("MS").max()
        ax.plot(mpeak.index, mpeak / 1000, marker="o", ms=3, label=_name(s, sid), color=PALETTE.get(sid))
    ax.set_ylabel("GW (máximo horário do mês)")
    ax.set_title("Carga de ponta mensal")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    return _save(fig, s, "04_peak_load")


def model_comparison(s: Settings, hm: pd.DataFrame, period: str) -> Path:
    d = hm[(hm["period"] == period) & (hm["weather_mode"] == "climatology")]
    sids = list(dict.fromkeys(d["series"]))
    fig, axes = plt.subplots(1, len(sids), figsize=(3.2 * len(sids), 3.8), sharey=False)
    for ax, sid in zip(np.atleast_1d(axes), sids, strict=True):
        g = d[d["series"] == sid]
        for m in [x for x in MODEL_ORDER if x in set(g["model"])]:
            gm = g[g["model"] == m].sort_values("horizon_h")
            ax.plot(gm["horizon_h"], gm["WAPE"], marker="o", label=m, color=PALETTE[m])
        ax.set_xscale("log")
        ax.set_xticks([24, 48, 168, 720])
        ax.set_xticklabels(["24h", "48h", "7d", "30d"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(sid)
        ax.set_ylabel("WAPE (%)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(f"WAPE por horizonte — período {period}, clima disponível na origem (climatologia)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, s, f"05_model_comparison_{period}", "backtest, weather = climatology")


def oracle_gap(s: Settings, hm: pd.DataFrame, period: str) -> Path:
    d = hm[(hm["period"] == period) & (hm["horizon_h"] == 168) & hm["model"].isin(["gbm", "prophet", "sarimax"])]
    p = d.pivot_table(index=["series", "model"], columns="weather_mode", values="WAPE").reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(p))
    ax.bar(x - 0.2, p["oracle"], 0.4, label="clima observado (oráculo)", color="#90caf9")
    ax.bar(x + 0.2, p["climatology"], 0.4, label="clima disponível na origem", color="#1565c0")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n{b}" for a, b in zip(p["series"], p["model"], strict=True)], fontsize=7)
    ax.set_ylabel("WAPE 1–168 h (%)")
    ax.set_title(f"Efeito da informação meteorológica — período {period}")
    ax.legend()
    fig.tight_layout()
    return _save(fig, s, f"06_oracle_vs_climatology_{period}", "backtest")


def error_heatmap(s: Settings, bt: pd.DataFrame, champions: dict[str, dict], period: str) -> Path:
    sids = [k for k in champions if k in set(bt["series"])]
    fig, axes = plt.subplots(1, len(sids), figsize=(3.3 * len(sids), 4.2), sharey=True)
    im = None
    for ax, sid in zip(np.atleast_1d(axes), sids, strict=True):
        g = bt[
            (bt["period"] == period)
            & (bt["series"] == sid)
            & (bt["model"] == champions[sid]["model"])
            & (bt["weather_mode"] == "climatology")
        ]
        g = g.assign(ape=100 * (g["yhat"] - g["y_true"]).abs() / g["y_true"], hour=g["timestamp"].dt.hour, dow=g["timestamp"].dt.dayofweek)
        piv = g.pivot_table(index="hour", columns="dow", values="ape", aggfunc="mean")
        im = ax.imshow(piv, aspect="auto", cmap="magma_r", vmin=0, vmax=np.nanpercentile(piv.to_numpy(), 95))
        ax.set_xticks(range(7))
        ax.set_xticklabels(["S", "T", "Q", "Q", "S", "S", "D"])
        ax.set_title(f"{sid} · {champions[sid]['model']}", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("Hora")
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.8, label="Erro absoluto médio (%)")
    fig.suptitle(f"Erro do campeão por hora × dia da semana — {period}, horizonte até 30 dias", fontweight="bold")
    return _save(fig, s, f"07_error_heatmap_{period}", "backtest, weather = climatology")


def backtest_example(s: Settings, bt: pd.DataFrame, champions: dict[str, dict], period: str) -> Path:
    sids = [k for k in champions if k in set(bt["series"])]
    fig, axes = plt.subplots(len(sids), 1, figsize=(12, 2.3 * len(sids)))
    for ax, sid in zip(np.atleast_1d(axes), sids, strict=True):
        champ = champions[sid]["model"]
        g = bt[(bt["period"] == period) & (bt["series"] == sid) & (bt["horizon_h"] <= 168)]
        origin = sorted(g["origin"].unique())[len(g["origin"].unique()) // 2]
        g = g[g["origin"] == origin]
        t = g[(g["model"] == champ) & (g["weather_mode"] == "climatology")]
        ax.plot(t["timestamp"], t["y_true"], color="k", lw=1.2, label="real")
        ax.plot(t["timestamp"], t["yhat"], color=PALETTE.get(champ, "C0"), lw=1.2, label=f"{champ} (clima na origem)")
        ax.fill_between(t["timestamp"], t["yhat_lower"], t["yhat_upper"], color=PALETTE.get(champ, "C0"), alpha=0.15, label="intervalo")
        b = g[(g["model"] == "persistence_168") & (g["weather_mode"] == "climatology")]
        ax.plot(b["timestamp"], b["yhat"], color="#9e9e9e", lw=0.8, ls="--", label="persistência 168h")
        ax.set_title(f"{_name(s, sid)} — origem {pd.Timestamp(origin):%d/%m/%Y}", loc="left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    return _save(fig, s, f"08_backtest_example_{period}", "backtest")


def forecast_plot(s: Settings, load: pd.DataFrame, fc: pd.DataFrame, national: pd.DataFrame | None, horizon: int) -> Path:
    champ = fc[fc["requested_model"] == "champion"]
    if champ.empty:
        champ = fc
    sids = list(dict.fromkeys(champ["series"]))
    panels = sids + (["BRA"] if national is not None and not national.empty else [])
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.3 * len(panels)))
    for ax, sid in zip(np.atleast_1d(axes), panels, strict=True):
        f = national if sid == "BRA" else champ[champ["series"] == sid]
        hist_sid = "BRA" if sid in ("BRA", "BRA_direct") else sid
        start = f["origin"].iloc[0] - pd.Timedelta(days=14)
        h = load[hist_sid].loc[start:]
        ax.plot(h.index, h, color="k", lw=1, label="histórico")
        color = PALETTE.get(hist_sid, "C0")
        ax.plot(f["timestamp"], f["yhat"], color=color, lw=1.3, label="previsão central")
        ax.fill_between(f["timestamp"], f["yhat_lower"], f["yhat_upper"], color=color, alpha=0.2, label="intervalo 90%")
        title = "Brasil (SIN) — soma das previsões regionais" if sid == "BRA" else f"{_name(s, sid)} — {f['model'].iloc[0]}"
        ax.set_title(title, loc="left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=3)
    fig.suptitle(f"Previsão operacional {horizon} h (modelo campeão por região; clima = cenário climatológico)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, s, f"09_forecast_{horizon}h", "weather = climatology scenario (no NWP)")


def long_term_plot(s: Settings, lt: pd.DataFrame) -> Path:
    sids = list(dict.fromkeys(lt["series"]))
    fig, axes = plt.subplots(1, len(sids), figsize=(3.2 * len(sids), 3.6))
    styles = {"conservador": ":", "referencia": "-", "otimista": "--"}
    for ax, sid in zip(np.atleast_1d(axes), sids, strict=True):
        g = lt[lt["series"] == sid]
        for sc, gs in g.groupby("scenario"):
            ax.plot(gs["year"], gs["projected_mwmed"] / 1000, ls=styles.get(sc, "-"), label=sc, color=PALETTE.get(sid))
        ax.set_title(sid)
        ax.set_ylabel("GWmed")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("Projeção decenal por cenário de PIB (método do projeto original)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, s, "10_long_term_projection", "scenario projection, not a statistical forecast")


def make_all_figures(s: Settings, data: dict[str, SeriesData], load: pd.DataFrame, lt: pd.DataFrame, horizon: int) -> list[Path]:
    from src.utils.file_utils import read_json

    _style()
    figs = [historical_load(s, load), regional_comparison(s, load), load_temperature(s, data), peak_load(s, load), long_term_plot(s, lt)]
    mdir = s.reports_dir / "metrics"
    if (mdir / "metrics_by_horizon.csv").exists():
        hm = pd.read_csv(mdir / "metrics_by_horizon.csv")
        bt = pd.read_parquet(mdir / "backtest_predictions.parquet")
        champs = read_json(mdir / "champions.json")
        for period in hm["period"].unique():
            figs += [
                model_comparison(s, hm, period),
                oracle_gap(s, hm, period),
                error_heatmap(s, bt, champs, period),
                backtest_example(s, bt, champs, period),
            ]
    fdir = s.data_dir / "forecasts"
    fpath = fdir / f"forecast_regional_{horizon}h.parquet"
    if fpath.exists():
        fc = pd.read_parquet(fpath)
        npath = fdir / f"forecast_BRA_aggregated_{horizon}h.parquet"
        national = pd.read_parquet(npath) if npath.exists() else None
        figs.append(forecast_plot(s, load, fc[fc["series"] != "BRA_direct"], national, horizon))
    log.info("%d figures saved to %s", len(figs), s.reports_dir / "figures")
    return figs
