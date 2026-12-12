from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
import yfinance as yf

from market_data import (
    HORIZONS, build_reasons, calculate_indicators, fetch_company_info,
    fetch_company_name, fetch_history, fetch_news, forecast_price,
    format_financials, make_prediction_id, now_iso, technical_reasons,
)
from storage import (
    get_outcome, init_storage, list_predictions, save_outcome,
    save_prediction, storage_mode, save_ranking_scan, list_ranking_scans,
)
from scanner import scan_nifty500, fetch_nifty500_universe, download_price_chunk


st.set_page_config(page_title="Invest | Personal Stock Analyst", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1450px;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
.small-note {font-size: .82rem; color: #7c8798;}
</style>
""", unsafe_allow_html=True)


def _get_secret(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    try:
        value = st.secrets.get(name, value)
    except Exception:
        pass
    return str(value or "")


# Optional single-user gate. Configure APP_PASSWORD in Streamlit secrets for a private personal app.
APP_PASSWORD = _get_secret("APP_PASSWORD")
if _get_secret("SUPABASE_SERVICE_ROLE_KEY") and not APP_PASSWORD:
    st.error("Security setup incomplete: configure APP_PASSWORD in Streamlit Secrets before enabling Supabase service-role storage.")
    st.stop()
if APP_PASSWORD and not st.session_state.get("authenticated", False):
    st.title("Invest")
    st.caption("Personal stock research terminal")
    with st.form("login_form"):
        entered = st.text_input("App password", type="password")
        submitted = st.form_submit_button("Unlock Invest", use_container_width=True)
        if submitted:
            if entered == APP_PASSWORD:
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password.")
    st.stop()

init_storage()



def money(value: float) -> str:
    return f"₹{value:,.2f}"


def pct(value: float) -> str:
    return f"{value:+.2f}%"


def render_price_chart(ind: pd.DataFrame) -> None:
    data = ind.tail(220).copy()
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
        row_heights=[0.55, 0.14, 0.16, 0.15],
        subplot_titles=("Price, trend and Bollinger bands", "Volume", "RSI (14)", "MACD"),
    )
    fig.add_trace(go.Candlestick(
        x=data.index, open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"],
        name="Price", increasing_line_color="#16a085", decreasing_line_color="#d35454",
    ), row=1, col=1)
    for col, name, color in [("EMA20", "EMA 20", "#f39c12"), ("EMA50", "EMA 50", "#3498db"), ("SMA200", "SMA 200", "#9b59b6")]:
        if col in data and data[col].notna().any():
            fig.add_trace(go.Scatter(x=data.index, y=data[col], mode="lines", name=name, line=dict(width=1.3, color=color)), row=1, col=1)
    if data["BBUpper"].notna().any():
        fig.add_trace(go.Scatter(x=data.index, y=data["BBUpper"], line=dict(width=0.8, color="rgba(120,120,120,.5)"), name="BB upper"), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data["BBLower"], line=dict(width=0.8, color="rgba(120,120,120,.5)"), fill="tonexty", fillcolor="rgba(120,120,120,.08)", name="BB lower"), row=1, col=1)
    fig.add_trace(go.Bar(x=data.index, y=data["Volume"], name="Volume", marker_color="#6c8ebf"), row=2, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["RSI14"], name="RSI", line=dict(color="#8e44ad", width=1.4)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="gray", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="gray", row=3, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MACD"], name="MACD", line=dict(color="#2980b9", width=1.3)), row=4, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MACDSignal"], name="Signal", line=dict(color="#e67e22", width=1.2)), row=4, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="gray", row=4, col=1)
    fig.update_layout(height=850, template="plotly_white", xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.02), margin=dict(l=15, r=15, t=60, b=15))
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)


def render_news(news: list[dict]) -> None:
    if not news:
        st.info("No usable headlines were returned. Check exchange filings and official company announcements manually.")
        return
    for item in news:
        tone = item.get("tone", "Neutral / unclear")
        color = "green" if tone.startswith("Positive") else "red" if tone.startswith("Negative") else "gray"
        title = item.get("title", "Untitled")
        source = item.get("source", "News source")
        published = item.get("published", "Date unavailable")
        st.markdown(f"**[{title}]({item.get('link', '#')})**")
        st.caption(f"{source} · {published} · {item.get('category', 'General')} · {tone}")


def build_snapshot(symbol_input: str, exchange: str, horizon: str, entry_price: float | None) -> dict:
    yf_ticker, raw = fetch_history(symbol_input, exchange, "5y")
    info = fetch_company_info(yf_ticker)
    company = fetch_company_name(yf_ticker, info)
    sector = str(info.get("sector") or "")
    ind = calculate_indicators(raw)
    horizon_days = HORIZONS[horizon]
    news = fetch_news(company, yf_ticker, sector, max_items=15)
    negative_headlines = sum(1 for item in news if item.get("tone", "").startswith("Negative"))
    # Keyword-based headlines only widen risk bands slightly; they never push the target up/down.
    headline_risk_multiplier = min(1.15, 1.0 + 0.03 * negative_headlines)
    forecast = forecast_price(ind, horizon_days, reference_price_override=entry_price, headline_risk_multiplier=headline_risk_multiplier)
    # Store only serialisable forecast statistics, never the full Monte Carlo path array.
    forecast = {k: v for k, v in forecast.items() if k != "paths"}
    positives, risks = build_reasons(info, ind, news, sector)
    tech_positive, tech_risks, metrics = technical_reasons(ind)
    reference_date = str(ind.index[-1].date())
    data_price = float(ind["Close"].iloc[-1])
    actual_entry = entry_price if entry_price and entry_price > 0 else data_price
    forecast["reference_price"] = float(actual_entry)
    forecast["reference_price_source"] = "User-entered execution price" if entry_price and entry_price > 0 else "Latest available adjusted daily close"
    calendar_days = {"1 month": 31, "3 months": 92, "6 months": 183, "1 year": 366}[horizon]
    created = datetime.now(timezone.utc)
    snapshot = {
        "id": make_prediction_id(),
        "created_at": created.isoformat(),
        "expected_review_date": (created + timedelta(days=calendar_days)).date().isoformat(),
        "ticker": yf_ticker,
        "company": company,
        "exchange": exchange,
        "sector": sector,
        "industry": str(info.get("industry") or ""),
        "horizon": horizon,
        "horizon_days": horizon_days,
        "price_data_date": reference_date,
        "price_data_close": data_price,
        "forecast": forecast,
        "fundamentals": format_financials(info),
        "technicals": metrics,
        "positive_reasons": positives,
        "risk_reasons": risks,
        "news": news,
        "model_version": "Invest-Hybrid-0.1",
        "methodology": "Ridge regression + shrunk momentum + 5-day block bootstrap of historical daily log returns. The intervals are exploratory and not yet empirically calibrated.",
    }
    return snapshot, ind


def page_header():
    st.title("Invest")
    st.caption("Personal Indian equity research · NSE/BSE · 1M / 3M / 6M / 1Y")


def page_dynamic_top25():
    page_header()
    st.subheader("Top 25 stocks selected from the Nifty 500")
    st.markdown("Choose your intended holding period. Invest refreshes the official Nifty 500 universe, screens available price history across the universe, then deep-screens leading candidates using available financial profiles, technical factors, headline signals and horizon-specific forecasts.")
    st.info("The Top 25 is generated dynamically from the current Nifty 500 constituent universe for the selected holding horizon. No fixed list of 25 names is used. Every completed scan is saved as an immutable ranking snapshot; later prices and new scans do not rewrite prior results.")
    c1, c2 = st.columns([2, 1])
    with c1:
        horizon = st.selectbox("Your intended holding period", list(HORIZONS.keys()), index=1, key="nifty500_scan_horizon")
    with c2:
        st.metric("Stocks requested", "25")
    force = st.checkbox("Force refresh cached prices and Nifty 500 constituents", value=False, help="Use this when you need to bypass the 30-minute price cache and 24-hour constituent cache. Yahoo may throttle large requests.")
    if st.button("Scan Nifty 500 and generate Top 25", type="primary", use_container_width=True):
        if force:
            try:
                download_price_chunk.clear()
                fetch_nifty500_universe.clear()
            except Exception:
                pass
        bar = st.progress(0)
        status = st.empty()
        def update_progress(value: float, message: str):
            bar.progress(max(0, min(100, int(value * 100))))
            status.caption(message)
        try:
            with st.spinner("Scanning the Nifty 500. This can take several minutes because the application checks hundreds of securities."):
                scan = scan_nifty500(horizon, progress=update_progress)
                backend = save_ranking_scan(scan)
            st.session_state["last_ranked_scan"] = scan
            st.session_state["last_ranked_scan_backend"] = backend
            st.success(f"Horizon-specific Top 25 generated and saved as a new immutable scan using {backend}.")
        except Exception as exc:
            st.error(f"Nifty 500 scan could not be completed: {exc}")
            st.warning("Invest will not substitute the old fixed 25-stock list or label a partial download as a full-universe ranking. Check the app logs, network access and Yahoo Finance availability, then retry.")

    scan = st.session_state.get("last_ranked_scan")
    if scan and scan.get("horizon") != horizon:
        st.info(f"Your previous saved result is for {scan.get('horizon')}. Run a new scan to generate a fresh Top 25 for {horizon}.")
        scan = None
    if not scan:
        st.markdown("#### How the ranking works")
        st.markdown("""- All available constituents are checked for price history, liquidity, trend, momentum, relative strength and volatility.
- A horizon-specific preliminary screen selects candidates for slower company-profile and news checks.
- Candidate scores combine price/technical factors, available financial quality/growth/valuation metrics, event headlines and the horizon-specific forecast model.
- Missing data is not treated as positive evidence. Governance remains marked for manual filing-level verification.""")
        return

    st.divider()
    st.markdown(f"### Top 25 · {scan['horizon']} holding period")
    st.caption(f"Scan ID: {scan['scan_id']} · Created: {scan['created_at']} · Price data through: {scan['price_data_date']} · Constituents in official file: {scan['constituent_count']} · Usable price histories: {scan['price_coverage']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Universe members", str(scan["constituent_count"]))
    m2.metric("Price coverage", f"{scan['price_coverage']} / {scan['constituent_count']}")
    m3.metric("Deep-screen candidates", str(scan["profile_candidate_count"]))
    m4.metric("Candidates with financial fields", str(scan["profile_data_count"]))
    st.caption(f"Relative-strength benchmark: {scan['benchmark_label']} · Reference benchmark return over the selected horizon: {scan['benchmark_return_pct']:.2f}%")

    rows = scan["top25"]
    table = pd.DataFrame(rows)
    display = table[["rank", "symbol", "company", "sector", "score", "price", "median_price", "expected_return_pct", "low60", "high60", "prob_positive_pct", "std_return_pct", "rsi14"]].copy()
    display = display.rename(columns={
        "rank": "Rank", "symbol": "NSE Symbol", "company": "Company", "sector": "Sector",
        "score": "Score / 100", "price": "Reference ₹", "median_price": "Median forecast ₹",
        "expected_return_pct": "Expected return %", "low60": "60% range low ₹", "high60": "60% range high ₹",
        "prob_positive_pct": "Positive-return probability %", "std_return_pct": "Simulated std. dev. %", "rsi14": "RSI14",
    })
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button("Download this Top 25 ranking (CSV)", data=table.to_csv(index=False).encode("utf-8"), file_name=f"Invest_Nifty500_Top25_{scan['horizon'].replace(' ', '_')}_{scan['scan_id'][:8]}.csv", mime="text/csv")

    st.markdown("#### Sector distribution of selected stocks")
    sector_counts = table.groupby("sector").size().sort_values(ascending=False).rename("Stocks").reset_index()
    st.dataframe(sector_counts, use_container_width=True, hide_index=True)

    macro_events = scan.get("macro_events", [])
    with st.expander("India-wide policy, macroeconomic and geopolitical headlines"):
        if macro_events:
            for event in macro_events:
                st.markdown(f"- [{event['title']}]({event['link']}) · {event.get('source','')} · {event.get('published','')} · {event.get('category','')} · {event.get('tone','')}")
        else:
            st.caption("No usable macro headlines were returned. Check RBI, government and official notifications independently.")

    st.markdown("#### Stock-by-stock prediction and reasons")
    for item in rows:
        with st.expander(f"#{item['rank']} · {item['company']} ({item['symbol']}) · Score {item['score']:.1f}"):
            a, b, c, d = st.columns(4)
            a.metric("Latest reference price", money(item["price"]))
            b.metric("Median forecast", money(item["median_price"]), pct(item["expected_return_pct"]))
            c.metric("Positive-return probability", f"{item['prob_positive_pct']:.1f}%")
            d.metric("Simulated standard deviation", "Not available" if pd.isna(item["std_return_pct"]) else f"{item['std_return_pct']:.1f}%")
            st.write(f"**Central 60% simulated range:** {money(item['low60'])} – {money(item['high60'])}")
            st.write(f"**Wider 90% simulated range:** {money(item['low90'])} – {money(item['high90'])}")
            score_cols = st.columns(5)
            score_cols[0].metric("Technical", f"{item['technical_score']:.1f}")
            score_cols[1].metric("Quality", f"{item['quality_score']:.1f}")
            score_cols[2].metric("Growth", f"{item['growth_score']:.1f}")
            score_cols[3].metric("Valuation", f"{item['valuation_score']:.1f}")
            score_cols[4].metric("Events", f"{item['event_score']:.1f}")
            st.markdown("**Reasons contributing to the ranking**")
            for reason in item.get("reasons", []):
                st.write(f"- {reason}")
            st.markdown("**Available financial indicators**")
            st.write({
                "Forward P/E": None if pd.isna(item.get("forward_pe")) else round(item["forward_pe"], 2),
                "Trailing P/E": None if pd.isna(item.get("trailing_pe")) else round(item["trailing_pe"], 2),
                "ROE": None if pd.isna(item.get("roe")) else round(item["roe"]*100, 2),
                "Revenue growth": None if pd.isna(item.get("revenue_growth")) else round(item["revenue_growth"]*100, 2),
                "Earnings growth": None if pd.isna(item.get("earnings_growth")) else round(item["earnings_growth"]*100, 2),
                "Financial fields available": item["financial_fields_available"],
                "Financial data coverage %": item["financial_data_coverage_pct"],
            })
            st.warning(item["governance_status"] + ". Check promoter pledge, auditor remarks, related-party transactions, regulatory proceedings and exchange filings before investing.")
            news = item.get("news", [])
            st.markdown("**Recent company headline triage**")
            if news:
                for headline in news:
                    st.markdown(f"- [{headline['title']}]({headline['link']}) · {headline.get('source','')} · {headline.get('published','')} · {headline.get('category','')} · {headline.get('tone','')}")
            else:
                st.caption("No usable company-specific headlines returned. This does not mean no material event exists.")
            st.caption("Price range is generated by the current exploratory Ridge + shrunk-momentum + historical block-bootstrap model. It has not yet been proven or calibrated as a reliable confidence interval.")

    with st.expander("Scoring weights and limitations"):
        st.write(scan["weights"])
        st.write("**Current limitations:**")
        for limitation in scan["limitations"]:
            st.write(f"- {limitation}")
        st.write(f"Universe source: {scan['universe_source']} · Retrieved: {scan['universe_retrieved_at']}")


def page_scan_history():
    page_header()
    st.subheader("Saved Nifty 500 Top 25 scan history")
    try:
        scans = list_ranking_scans(50)
    except Exception as exc:
        st.error(f"Could not load saved scans: {exc}")
        return
    if not scans:
        st.info("No saved Nifty 500 scans yet. Open Top 25 by Horizon and run a scan.")
        return
    labels = [f"{s['created_at'][:19]} · {s['horizon']} · {s['price_coverage']}/{s['constituent_count']} prices · {s['scan_id'][:8]}" for s in scans]
    selected = st.selectbox("Select a saved ranking snapshot", range(len(scans)), format_func=lambda i: labels[i])
    snap = scans[selected]
    st.caption("This is the originally saved ranking. Later scans do not overwrite it.")
    frame = pd.DataFrame(snap.get("top25", []))
    if not frame.empty:
        show_cols = [c for c in ["rank", "symbol", "company", "sector", "score", "price", "median_price", "expected_return_pct", "low60", "high60"] if c in frame]
        st.dataframe(frame[show_cols], use_container_width=True, hide_index=True)
        st.download_button("Download saved scan", data=frame.to_csv(index=False).encode("utf-8"), file_name=f"Invest_saved_scan_{snap['scan_id'][:8]}.csv", mime="text/csv")
    with st.expander("Saved scan methodology and limitations"):
        st.write(snap.get("weights", {}))
        for limitation in snap.get("limitations", []):
            st.write(f"- {limitation}")


def page_analyse():
    page_header()
    st.subheader("Create a new forecast snapshot")
    st.info("A forecast created here is stored as a new immutable snapshot. Later price changes and new analysis runs do not overwrite it.")
    latest_scan = st.session_state.get("last_ranked_scan") or {}
    dynamic_candidates = latest_scan.get("top25", [])
    choice_list = ["Custom ticker"] + [f"{r.get('symbol')} — {r.get('company')}" for r in dynamic_candidates]
    selected = st.selectbox("Choose from your latest horizon-ranked Top 25 or enter a custom ticker", choice_list)
    default_symbol = "RELIANCE"
    default_exchange = "NSE"
    if selected != "Custom ticker":
        default_symbol = selected.split(" — ")[0]
        default_exchange = "NSE"
    with st.form("analysis_form"):
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            symbol = st.text_input("NSE/BSE ticker", value=default_symbol, help="Examples: RELIANCE, HDFCBANK, BEL, M&M. Do not add .NS or .BO unless already part of your ticker.")
        with c2:
            exchange = st.selectbox("Exchange", ["NSE", "BSE"], index=0 if default_exchange == "NSE" else 1)
        with c3:
            horizon = st.selectbox("Holding horizon", list(HORIZONS.keys()), index=1)
        entry_input = st.number_input("Your actual purchase price (optional; 0 = use latest available close)", min_value=0.0, value=0.0, step=0.05)
        submitted = st.form_submit_button("Run analysis and lock forecast", type="primary", use_container_width=True)
    if submitted:
        try:
            with st.spinner("Fetching price history, company data, indicators and recent headlines; calculating the forecast..."):
                snapshot, ind = build_snapshot(symbol, exchange, horizon, entry_input if entry_input > 0 else None)
                backend = save_prediction(snapshot)
                st.session_state["last_snapshot"] = snapshot
                st.session_state["last_chart_data"] = ind
                st.session_state["last_backend"] = backend
            st.success(f"Forecast saved as a new, immutable record using {backend}.")
        except Exception as exc:
            st.error(f"Analysis could not be completed: {exc}")
            st.caption("Possible causes: ticker mapping, Yahoo Finance rate limits, missing history, or temporary network/data-provider issues. Confirm the symbol and retry.")

    snapshot = st.session_state.get("last_snapshot")
    ind = st.session_state.get("last_chart_data")
    if snapshot and ind is not None:
        st.divider()
        render_snapshot(snapshot, ind)


def render_snapshot(snapshot: dict, ind: pd.DataFrame | None = None):
    f = snapshot["forecast"]
    st.subheader(f"{snapshot['company']} · {snapshot['ticker']}")
    st.caption(f"Snapshot created: {snapshot['created_at']} · Price data date: {snapshot['price_data_date']} · {snapshot['horizon']} horizon · ID: {snapshot['id'][:8]}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reference / entry price", money(f["reference_price"]))
    m2.metric("Median forecast price", money(f["median_price"]), pct(f["expected_return_pct"]))
    m3.metric("Positive-return probability", f"{f['prob_positive_pct']:.1f}%")
    m4.metric("Simulated return standard deviation", f"{f['std_return_pct']:.1f}%")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Central 60% simulated range**")
        st.markdown(f"### {money(f['low60'])} – {money(f['high60'])}")
    with c2:
        st.markdown("**Wider 90% simulated range**")
        st.markdown(f"### {money(f['low90'])} – {money(f['high90'])}")
    st.warning("These are exploratory historical-bootstrap ranges, not calibrated confidence intervals or guaranteed price targets. Do not interpret a narrow range as certainty. The model has not yet accumulated a validated forecast history.")
    st.markdown("**What drives the forecast?**")
    a, b, c = st.columns(3)
    a.metric("Ridge model signal", "Not available" if f["ridge_forecast_pct"] is None else pct(f["ridge_forecast_pct"]))
    b.metric("Shrunk momentum signal", pct(f["trend_forecast_pct"]))
    c.metric("Annualised realised volatility", f"{f['vol_annual_pct']:.1f}%")
    st.caption("The price range is generated by resampling blocks of the stock's own historical daily returns and blending the ridge forecast with a heavily shrunk momentum signal. It is not a promise of accuracy. Negative headline keywords may widen the simulated range slightly; they never move the median target. This overlay is heuristic and not yet calibrated.")
    st.caption(f"Headline risk-width overlay: ×{f.get('headline_risk_multiplier', 1.0):.2f} (keyword triage only; verify the underlying reports).")

    st.markdown("#### Fundamental data snapshot")
    fund = snapshot.get("fundamentals", {})
    fdf = pd.DataFrame([{"Metric": k, "Latest vendor value": v} for k, v in fund.items()])
    st.dataframe(fdf, hide_index=True, use_container_width=True)
    st.caption("Financial ratios come from the available Yahoo Finance company profile and can be incomplete or delayed. Verify audited figures in NSE/BSE filings and company reports.")

    if ind is not None:
        st.markdown("#### Technical charts")
        render_price_chart(ind)
    st.markdown("#### Reasons supporting the forecast")
    positives = snapshot.get("positive_reasons", [])
    risks = snapshot.get("risk_reasons", [])
    if positives:
        for reason in positives:
            st.markdown(f"- ✅ {reason}")
    else:
        st.write("No strong positive technical/fundamental signal was identified from the available fields.")
    st.markdown("#### Risks and what could invalidate the forecast")
    if risks:
        for reason in risks:
            st.markdown(f"- ⚠️ {reason}")
    else:
        st.write("No automated warning was identified. This does not mean the stock is risk-free.")
    st.markdown("#### External intelligence and business developments")
    render_news(snapshot.get("news", []))
    st.markdown("#### Forecast record")
    st.code(json.dumps({k: v for k, v in snapshot.items() if k not in ("news",)}, indent=2, default=str), language="json")


def page_monitor():
    page_header()
    st.subheader("Live monitor – original forecasts remain unchanged")
    try:
        predictions = list_predictions(100)
    except Exception as exc:
        st.error(f"Could not load forecast history: {exc}")
        return
    if not predictions:
        st.info("No forecasts saved yet. Go to Stock Analysis and run your first analysis.")
        return
    options = {f"{p['created_at'][:10]} · {p['ticker']} · {p['horizon']} · {p['id'][:8]}": p for p in predictions}
    selected = st.selectbox("Select an original prediction", list(options.keys()))
    p = options[selected]
    f = p["forecast"]
    st.markdown(f"### {p['company']} ({p['ticker']})")
    a, b, c = st.columns(3)
    a.metric("Original reference price", money(f["reference_price"]))
    b.metric("Original median target", money(f["median_price"]))
    c.metric("Original expected return", pct(f["expected_return_pct"]))
    st.caption(f"Original snapshot: {p['created_at']} · Expected review date: {p.get('expected_review_date', 'Not recorded')}")
    if st.button("Fetch current price – do not alter original forecast", type="primary"):
        try:
            hist = yf.Ticker(p["ticker"]).history(period="5d", interval="1d", auto_adjust=True)
            if hist.empty:
                st.warning("Current price could not be fetched.")
            else:
                live = float(hist["Close"].dropna().iloc[-1])
                move = (live / float(f["reference_price"]) - 1) * 100
                gap = (float(f["median_price"]) / live - 1) * 100
                st.metric("Latest available market price", money(live), pct(move) + " from original reference")
                st.metric("Distance to original median target", pct(gap))
                st.info(f"Original median target remains {money(f['median_price'])}. Original price ranges and probabilities are unchanged.")
        except Exception as exc:
            st.error(f"Could not fetch current price: {exc}")
    st.divider()
    st.markdown("#### Record an outcome check")
    st.caption("This saves a separate mark-to-market outcome. It does not edit the forecast snapshot.")
    if st.button("Save latest price as an outcome check", key="save_outcome"):
        try:
            hist = yf.Ticker(p["ticker"]).history(period="5d", interval="1d", auto_adjust=True)
            if hist.empty:
                st.error("No current price returned.")
            else:
                live = float(hist["Close"].dropna().iloc[-1])
                actual_ret = (live / float(f["reference_price"]) - 1) * 100
                expected_date = p.get("expected_review_date", "")
                matured = datetime.now(timezone.utc).date().isoformat() >= expected_date if expected_date else False
                note = "Horizon matured" if matured else "Interim mark-to-market; holding period not yet matured"
                save_outcome(p["id"], now_iso(), live, actual_ret, note)
                st.success(f"Outcome check saved: {money(live)} ({pct(actual_ret)}). {note}.")
        except Exception as exc:
            st.error(f"Could not save outcome: {exc}")
    prior = get_outcome(p["id"])
    if prior:
        st.write(f"Last outcome check: {prior.get('checked_at')} · Price {money(float(prior.get('actual_price', 0)))} · Return {pct(float(prior.get('actual_return_pct', 0)))} · {prior.get('note', '')}")


def page_history():
    page_header()
    st.subheader("Immutable forecast history")
    try:
        predictions = list_predictions(200)
    except Exception as exc:
        st.error(f"Unable to load saved history: {exc}")
        return
    if not predictions:
        st.info("No saved forecast records yet.")
        return
    rows = []
    for p in predictions:
        f = p["forecast"]
        rows.append({
            "Created (UTC)": p["created_at"][:19], "Ticker": p["ticker"], "Company": p["company"],
            "Horizon": p["horizon"], "Reference": round(f["reference_price"], 2),
            "Median target": round(f["median_price"], 2), "Expected return %": round(f["expected_return_pct"], 2),
            "60% low": round(f["low60"], 2), "60% high": round(f["high60"], 2),
            "Positive probability %": round(f["prob_positive_pct"], 1), "ID": p["id"][:8],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    selected_id = st.selectbox("Inspect saved record", [p["id"] for p in predictions], format_func=lambda x: next((f"{p['ticker']} · {p['created_at'][:10]} · {p['horizon']} · {x[:8]}" for p in predictions if p["id"] == x), x))
    snap = next(p for p in predictions if p["id"] == selected_id)
    render_snapshot(snap, None)


def page_methodology():
    page_header()
    st.subheader("Methodology, data limitations and sources")
    st.markdown("""
### Dynamic Nifty 500 screening methodology
- Universe: refreshed from the official NSE Indices Nifty 500 constituent CSV at scan time (cached for up to 24 hours); a failed refresh falls back only to a previously cached official file. If no official file or cache is available, the scan stops rather than inventing a universe.
- Price coverage: adjusted daily OHLCV history is downloaded in batches for all retrieved constituents. The app requires at least 350 usable histories before calling the run a full-universe scan.
- Two-stage scan: price/trend/momentum/relative-strength/volatility/liquidity pre-screen across the usable universe; Yahoo company profiles for the leading 180 candidates; company-news checks for the leading 55; horizon forecasts for every candidate with a successful profile enrichment.
- Forecast horizons: 21, 63, 126 and 252 trading sessions as approximations for 1, 3, 6 and 12 months.
- Forecast: Ridge regression on lagged technical/return features, combined with shrunk momentum; 5-day block bootstrap of historical daily log returns.
- Technical factors: EMA20/50, SMA200, RSI, MACD, ATR, volatility, turnover, price momentum, relative strength, volume confirmation and CMF.
- Fundamental factors: available Yahoo profile fields such as ROE/ROA, margins, revenue growth, earnings growth, debt/equity and valuation multiples. Financials are not complete for all Indian securities and some fields may be missing or stale.
- Events: Google News RSS company headline triage; event labels/tone are keyword-based and require source verification. Order-book values, government policy impact, geopolitical transmission and official governance checks are not comprehensively automated in this release.
- Every scan stores its own horizon, universe coverage, factor weights and Top 25 in a separate immutable ranking snapshot.

### Horizon-specific factor weights
The scanner uses different weights for 1M, 3M, 6M and 1Y: short horizons favour momentum/trend/relative strength; longer horizons raise the influence of quality, earnings growth, valuation and business/event factors. See each scan's methodology expander for the exact weights.

### Important limitations
1. This release is a dynamic ranking prototype, not a validated Nifty 500 stock-selection strategy. The deeper financial-profile pass is applied to the top 180 price/technical candidates, not every constituent; headlines are checked for the leading 55.
2. Yahoo Finance is unofficial and may be delayed, incomplete, rate-limited or inaccurate. Confirm prices and financial results using NSE/BSE and audited company filings.
3. Promoter pledge, auditor observations, related-party transactions and regulatory proceedings are not automatically cleared. Governance is explicitly marked for manual verification.
4. The app does not comprehensively extract order books, parse official government notifications, or quantify geopolitical transmission into each company's earnings. Headlines are research leads, not verified causal factors.
5. Simulated price ranges are exploratory and not calibrated prediction intervals. They must not be interpreted as guaranteed or proven 60%/90% coverage.
6. Model ranking scores are relative rankings within the candidate pool, not probabilities of return or guarantees of outperformance.
7. Corporate actions, suspensions, illiquidity, circuit limits, taxes, transaction costs and slippage can materially affect realised returns.

### Primary verification sources
- [NSE corporate financial results](https://www.nseindia.com/companies-listing/corporate-filings-financial-results)
- [NSE shareholding patterns](https://www.nseindia.com/companies-listing/corporate-filings-shareholding-pattern)
- [BSE India](https://www.bseindia.com/)
- [SEBI corporate filings](https://www.sebi.gov.in/curation/corporate_filings.html)
- [Nifty 500 index and constituents](https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-500)
- [RBI](https://www.rbi.org.in/)
- [India Budget](https://www.indiabudget.gov.in/)
- [eGazette of India](https://egazette.gov.in/)

### Forecast integrity
Every run creates a new record. The app never updates an old forecast. A current price check is saved separately as an outcome observation. For durable history on Streamlit Cloud, configure Supabase using the included SQL schema and Streamlit secrets.
""")
    st.markdown("---")
    st.markdown("**Storage mode:** " + storage_mode())
    if storage_mode() == "Local SQLite":
        st.warning("Local SQLite is active. It is useful for testing, but files on hosted app instances may not be durable across restarts or redeploys. Configure Supabase before relying on long-term forecast history.")
    else:
        st.success("Supabase is configured for forecast persistence.")


with st.sidebar:
    st.title("Invest")
    st.caption("Personal stock analysis")
    page = st.radio("Navigate", ["Top 25 by Horizon", "Single Stock Analysis", "Live Monitor", "Forecast History", "Nifty 500 Scan History", "Methodology & Sources"], index=0)
    st.divider()
    st.caption(f"Storage: {storage_mode()}")
    st.caption("Dynamic Nifty 500 scanner · Research use only")

if page == "Top 25 by Horizon":
    page_dynamic_top25()
elif page == "Single Stock Analysis":
    page_analyse()
elif page == "Live Monitor":
    page_monitor()
elif page == "Forecast History":
    page_history()
elif page == "Nifty 500 Scan History":
    page_scan_history()
else:
    page_methodology()

st.divider()
st.caption("Invest is a personal research tool, not investment advice. Market securities are subject to risk. Verify all information against official disclosures before making decisions.")
