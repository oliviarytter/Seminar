# -*- coding: utf-8 -*-
# ============================================================
# SIFI-regulering: Event study + (dynamisk) DiD på aktiekurser
# ============================================================
# Kræver: pandas, numpy, statsmodels, matplotlib
# Læsser direkte: "Aktiekurser.xlsx" (samme mappe som dette script)
# ------------------------------------------------------------
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

# -----------------------------
# 0) Indstillinger / parametre
# -----------------------------

excel_path = "Aktiekurser.xlsx"

# >>> Markedsindeks-fane i Excel (fundet i din fil) <<<
market_sheet_name = "OMXCLCAP"

# Mulige kolonnenavne for pris (vi leder efter disse i rækkefølge)
market_col_preference = ["Adj Close", "Close", "Price", "Last", "Value"]

# Eventdatoer (tilpas efter behov)
events = [
    {"name": "BRRD_vedtagelse", "date": "2014-05-15"},
    {"name": "BRRD_ikrafttraeden","date": "2014-06-04"},
    {"name": "BRRD_national_implementering","date": "2015-01-01"},
    {"name": "BailIn_traeder_i_kraft","date": "2016-01-01"},
]
# Eventvinduer (handelsdage relativt til event)
event_windows = [(-1,1), (-3,3), (-5,5), (0,1), (0,3), (0,5)]

# Estimeringsvindue til CAPM, estimerer normalt afkast relativt til event (handelsdage relativt til event)
est_win_left, est_win_right = -250, -30

# >>> DINE tickere fra Excel (fanenavne) <<<
# Tre danske SIFI-banker:
dk_sifi_tickers = {"DANSKE", "SYDBANK", "JYSKE"}
# Tre kontrolbanker (SSM/eurozonen) i din fil:
control_tickers = {"KBC", "COMMERZBANK", "BANKINTER"}

# Hvis du ønsker KUN disse seks banker, så sæt:
restrict_to_six = True

# -------------------------------------------------
# 1) Indlæs Excel (alle ark) og long-formatér data
# -------------------------------------------------
dfs = pd.read_excel(excel_path, sheet_name=None)

price_col = "Price"

# --- Læs marked ---
assert market_sheet_name in dfs, f"Fanen '{market_sheet_name}' blev ikke fundet i {excel_path}."
mkt_df = dfs[market_sheet_name].copy()

#Definerer dato kolonne
date_col = "Date"

mkt_df = mkt_df[["Date", "Price"]].copy()
mkt_df["Date"] = pd.to_datetime(mkt_df["Date"])
mkt_df = mkt_df.sort_values("Date").dropna()
mkt_df["mkt_ret"] = np.log(mkt_df["Price"]).diff()
mkt_df = mkt_df.dropna(subset=["mkt_ret"])

# --- Læs banker (alle andre ark end markedet) ---
# --- Læs banker (alle andre ark end markedet) ---
bank_frames = []

allowed_tickers = (dk_sifi_tickers | control_tickers) if restrict_to_six else None

for sheet, df in dfs.items():
    # spring markedet over – det er ikke en bank
    if sheet == market_sheet_name:
        continue

    # kun medtag de valgte banker, hvis det er slået til
    if restrict_to_six and (sheet not in allowed_tickers):
        continue

    if df is None or df.empty:
        continue

    # vi forventer 'Date' og 'Price' i alle faner
    sub = df[["Date", "Price"]].copy()
    sub["Date"] = pd.to_datetime(sub["Date"], errors="coerce")
    sub = sub.dropna(subset=["Date", "Price"]).sort_values("Date")

    sub["ticker"] = sheet  # brug fanenavnet som ticker
    bank_frames.append(sub)

# concat samler alle faner (banker) i ét langt datasæt.
prices = pd.concat(bank_frames, ignore_index=True).sort_values(["ticker", "Date"])

# Sikr numerisk Price (hvis der skulle snige sig tekst ind)
prices["Price"] = pd.to_numeric(prices["Price"], errors="coerce")
prices = prices.dropna(subset=["Price"])

# Log-afkast pr. bank
prices["ret"] = (
    prices.groupby("ticker", group_keys=False)["Price"]
          .apply(lambda s: np.log(s).diff())
)
prices = prices.dropna(subset=["ret"])

# Merge med marked (kun fælles handelsdage)
panel = prices.merge(mkt_df[["Date", "mkt_ret"]], on="Date", how="inner")

# -------------------------------------------------
# 2) Event study: AR/CAR omkring specificerede events
# -------------------------------------------------

def estimate_capm_alpha_beta(df_est):
    """OLS: ret ~ const + mkt_ret -> returner (alpha, beta)"""
    X = sm.add_constant(df_est["mkt_ret"].values)
    y = df_est["ret"].values
    model = sm.OLS(y, X, missing="drop").fit()
    return model.params  # [alpha, beta]

def abnormal_returns(df_ev, alpha, beta):
    """AR = ret - (alpha + beta * mkt_ret)"""
    return df_ev["ret"] - (alpha + beta * df_ev["mkt_ret"])

def get_window(df_ticker, event_date, left, right):
    """
    Vælg rækker i positionsvindue relativt til første handelsdag >= event_date.
    left/right i antal handelsdage.
    """
    df = df_ticker.sort_values("Date").reset_index(drop=True).copy()
    idxs = df.index[df["Date"] >= event_date]
    if len(idxs) == 0:
        return df.iloc[[]].copy()
    idx_event = idxs[0]
    lo = max(0, idx_event + left)
    hi = min(len(df)-1, idx_event + right)
    return df.iloc[lo:hi+1].copy()

results_rows = []
car_series_plots = []

for tkr, g in panel.groupby("ticker"):
    g = g.sort_values("Date").reset_index(drop=True)
    for ev in events:
        ev_date = pd.to_datetime(ev["date"])

        # Estimeringsvindue til CAPM (fx [-250,-30])
        df_est = get_window(g, ev_date, est_win_left, est_win_right)
        if len(df_est) < 50:
            # for lidt data – spring event/bank over
            continue
        alpha, beta = estimate_capm_alpha_beta(df_est)

        # Beregn CAR for alle eventvinduer
        for (L, R) in event_windows:
            df_ev = get_window(g, ev_date, L, R)
            if df_ev.empty:
                continue
            df_ev = df_ev.copy()
            df_ev["AR"] = abnormal_returns(df_ev, alpha, beta)
            df_ev["cum_AR"] = df_ev["AR"].cumsum()
            CAR = df_ev["AR"].sum()
            N = len(df_ev)

            # Grov t-stat (kan forfines med Patell/Boehmer-M)
            ar_std = df_est["ret"].std()
            se = (ar_std / np.sqrt(N)) if N > 0 else np.nan
            tstat = CAR / se if (se and se > 0) else np.nan

            results_rows.append({
                "ticker": tkr,
                "event": ev["name"],
                "event_date": ev_date.date(),
                "window": f"[{L},{R}]",
                "N_days": N,
                "alpha_capm": alpha,
                "beta_capm": beta,
                "CAR": CAR,
                "tstat_rough": tstat
            })

            tmp_plot = df_ev[["Date", "cum_AR"]].copy()
            tmp_plot["ticker"] = tkr
            tmp_plot["event"] = ev["name"]
            tmp_plot["window"] = f"[{L},{R}]"
            car_series_plots.append(tmp_plot)

event_results = pd.DataFrame(results_rows).sort_values(["event", "ticker", "window"])
print("Event study – CAR (uddrag):")
print(event_results.head(10))

# Gem tabel til Excel
event_results.to_excel("event_study_results.xlsx", index=False)

# Valgfri figur: CAR i [-3,+3] for første event
if car_series_plots:
    car_series = pd.concat(car_series_plots, ignore_index=True)
    ev_name_to_plot = events[0]["name"]
    win_to_plot = "[-3,3]"
    plot_df = car_series[(car_series["event"] == ev_name_to_plot) &
                         (car_series["window"] == win_to_plot)]
    if not plot_df.empty:
        plt.figure(figsize=(8,4))
        for tkr, gg in plot_df.groupby("ticker"):
            plt.plot(gg["Date"], gg["cum_AR"], label=tkr)  # ingen farver specificeret
        plt.axhline(0, linestyle="--")
        plt.title(f"Cumulativt abnormt afkast: {ev_name_to_plot} {win_to_plot}")
        plt.xlabel("Dato"); plt.ylabel("CAR"); plt.legend(); plt.tight_layout(); plt.show()

# --------------------------------------
# 3) Simpel DiD som robusthed
# --------------------------------------
# Behandlet = DK-SIFI (fra din liste), kontrol = øvrige banker i filen.

panel["is_dk_sifi"] = panel["ticker"].isin(dk_sifi_tickers).astype(int)

# Policy-dato: Sæt evt. til DK SIFI-start (her: BRRD ikrafttræden som placeholder)
policy_date = pd.to_datetime("2015-01-01")
panel["Post"] = (panel["Date"] >= policy_date).astype(int)
panel["Treat"] = panel["is_dk_sifi"]
panel["TP"] = panel["Treat"] * panel["Post"]

did_df = panel.dropna(subset=["ret", "mkt_ret"]).copy()

# Bank-FE + dato-FE via dummies (simpelt; ok til mellemstore datasæt)
bank_dum = pd.get_dummies(did_df["ticker"], prefix="b", drop_first=True)
# Brug måned som tids-FE for hurtigere model og færre dummies
did_df["month"] = did_df["Date"].dt.to_period("M").dt.to_timestamp()
date_dum = pd.get_dummies(did_df["month"], prefix="tm", drop_first=True)

X = pd.concat([did_df[["TP", "mkt_ret"]].reset_index(drop=True),
               bank_dum.reset_index(drop=True),
               date_dum.reset_index(drop=True)], axis=1)
X = sm.add_constant(X)
y = did_df["ret"].values

model_did = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": did_df["ticker"]})
print(model_did.summary().as_text())
print("\\nDiD-estimat (TP):", model_did.params.get("TP", np.nan))

print("\\nFærdig. Output gemt som 'event_study_results.xlsx'.")
