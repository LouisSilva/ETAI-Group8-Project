"""
Client interface as a web app for the commercial team. Start it with `python main.py app`
(or `streamlit run app/streamlit_app.py` from the project root).

Three tabs over the same core as the terminal command (src/client.py), so both always agree:
1. Single purchase: a returning or new customer's purchase -> return probability, spend, expected value,
   recommended action and the reasons; what-if controls re-score it live.
2. Customer profile: the customer's known purchases in train.csv, and a quick score of their next purchase.
3. Call list: every purchase of test.csv (or an uploaded CSV) ranked for the commercial team, with
   sorting and filters.
"""
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                      # config.yaml paths are relative to the project root
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.client import NO_REASONS, Client, ModelsNotFoundError, reason_label, reason_text
from src.config import load_yaml_config
from src.history import matching_history

st.set_page_config(page_title="Will they return? | Everything & Then Some", layout="wide")


@st.cache_resource(show_spinner="Loading the models and the customer history...")
def get_client() -> Client:
    """Client with the trained models, loaded once and shared by every page."""
    return Client(load_yaml_config())


@st.cache_data(show_spinner="Scoring the purchases...")
def score_csv(data: bytes) -> pd.DataFrame:
    """Call list for an uploaded CSV (test.csv schema)."""
    from io import BytesIO
    return get_client().call_list(pd.read_csv(BytesIO(data)))


def euro(value: float) -> str:
    """Formats an amount in euros for display."""
    return f"EUR {value:,.0f}"


def incentive_verdict(gain: float) -> str:
    """One sentence on whether a retention incentive is worth it for this purchase."""
    if gain > 0:
        return f"A retention incentive is worth it: about {euro(gain)} of margin won back after its cost."
    return f"A retention incentive is not worth it here: it would cost {euro(-gain)} more than the margin it brings back."


def reasons_chart(reasons: list[dict]):
    """Horizontal bars: how much each reason pushes the prediction up (blue) or down (grey), from SHAP."""
    fig, ax = plt.subplots(figsize=(6, 0.55 * len(reasons) + 0.6))
    labels = [reason_label(r) for r in reasons][::-1]
    values = [r["shap"] for r in reasons][::-1]
    ax.barh(labels, values, color=["#2f6fde" if v > 0 else "#9aa0a6" for v in values])
    ax.axvline(0, color="#5f6368", linewidth=0.8)
    ax.set_xlabel("<- pushes the prediction down     |     pushes it up ->", fontsize=9)
    ax.tick_params(labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def show_reasons(reasons: list[dict], target: str):
    """The chart and the sentences behind one prediction."""
    if not reasons:
        st.write(NO_REASONS)
        return
    fig = reasons_chart(reasons)
    st.pyplot(fig)
    plt.close(fig)              # the app re-runs on every click: open figures would pile up in memory
    for r in reasons:
        st.write("- " + reason_text(r, target))


st.title("Will they return, and how much will they spend?")
try:
    client = get_client()
except ModelsNotFoundError as error:
    st.error(str(error))
    st.stop()
history = client.history

with st.expander("How to read the results"):
    st.markdown(
        f"- **Repeat purchase within 90 days**: the chance that the customer buys again within 90 days. "
        f"At {client.settings['threshold']:.0%} or more, they are counted as returning.\n"
        "- **Spend if they return**: what they are expected to spend in those 90 days, with a likely range.\n"
        "- **Expected value**: chance of returning x spend, the value of the customer for the next 90 days.\n"
        "- **Why**: the facts about the purchase that move each prediction most, up or down.\n"
        "- **Recommendation**: the commercial segment and what to do, based on both predictions."
    )

customers = sorted(history.by_customer, key=lambda c: -len(history.purchases(c)))
tab_single, tab_profile, tab_list = st.tabs(["Single purchase", "Customer profile", "Call list"])

# ----- 1. Single purchase ----- #
with tab_single:
    left, right = st.columns([1, 2], gap="large")
    with left:
        kind = st.radio("Customer", ["Returning customer", "New customer"], horizontal=True)
        customer_id = None
        if kind == "Returning customer":
            customer_id = st.selectbox("customer_id (most purchases first)", customers,
                                       format_func=lambda c: f"{c}  ({len(history.purchases(c))} purchases)")
        last = history.purchases(customer_id).iloc[-1] if customer_id is not None else None
        default_date = (last["purchase_date"] + pd.Timedelta(days=30)).date() if last is not None else date.today()
        purchase_date = st.date_input("Purchase date", value=default_date)

        past = history.purchases(customer_id, as_of=purchase_date)
        available = history.train.loc[history.train["purchase_date"] < pd.Timestamp(purchase_date)]
        default_amount = (
            float(past["total_amount_payable"].median())
            if not past.empty
            else 300.0
        )

        payable = st.number_input("Total amount payable (EUR)", min_value=0.0, value=round(default_amount, 2), step=10.0)
        basket = {"total_amount_payable": payable}

        with st.expander("Basket details (default: the customer's last basket, scaled)"):
            for column in ["salesperson", "commercial_zone", "transport_method", "payment_type", "warehouse"]:
                options = sorted(available[column].dropna().astype(str).unique())
                choice = st.selectbox(
                    column.replace("_", " ").capitalize(),
                    options,
                    index=None,
                    placeholder="Use historical default",
                    format_func=lambda value,
                    column=column: history.to_display(column, value)
                )

                if choice is not None:
                    basket[column] = choice

        overrides = {}
        with st.expander("What-if: change the customer's recent activity"):
            built = history.history_features(customer_id, pd.Timestamp(purchase_date))
            if customer_id is not None and pd.notna(built["days_since_previous_purchase"]):
                shown = dict(built)             # a slider starts where the ones above it leave the history
                for col, label, top in [("days_since_previous_purchase", "Days since previous purchase", 730),
                                        ("purchase_count_90d", "Purchases in the last 90 days", 30),
                                        ("purchase_count_365d", "Purchases in the last 365 days", 100)]:
                    default = int(shown[col])
                    value = st.slider(label, 0, max(top, default), default)

                    if value != default:
                        overrides[col] = value
                        try:
                            shown.update(matching_history(built, {**built, **overrides}, set(overrides)))
                        except ValueError:
                            pass # two values that contradict each other: reported with the result
                st.caption("Defaults are computed from train.csv. Moving a slider re-scores the purchase.")
            elif customer_id is not None:
                st.caption("This customer has no known purchase before this date, so there is no history to change.")
            else:
                st.caption("A new customer has no history to change; try another basket amount or date.")

    with right:
        try:
            result = client.score_purchase(purchase_date, basket, customer_id, overrides)
        except ValueError as error:
            st.error(str(error))
            st.stop()

        c1, c2, c3 = st.columns(3)
        c1.metric("Repeat purchase within 90 days", f"{result.probability:.0%}",
                  "will return" if result.will_return else "will not return",
                  delta_color="normal" if result.will_return else "inverse")
        c2.metric("Spend if they return", euro(result.spend_if_return),
                  f"likely {euro(result.spend_range[0])} to {euro(result.spend_range[1])}" if result.spend_range else None,
                  delta_color="off")
        c3.metric("Expected value (P x spend)", euro(result.expected_value))

        st.subheader(f"Recommendation: {result.segment}")
        st.write(result.action)
        st.write(incentive_verdict(result.incentive_gain))
        st.caption(f"Assumptions (config.yaml): an incentive costs {euro(client.settings['incentive_cost'])}, raises the "
                   f"chance of returning by {client.settings['incentive_uplift']:.0%}, and the margin is "
                   f"{client.settings['margin_rate']:.0%} of the spend.")

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("**Why: return**")
            show_reasons(result.reasons_return, "return")
        with r2:
            st.markdown("**Why: spend**")
            show_reasons(result.reasons_spend, "spend")
        for warning in result.warnings:
            st.warning(warning)

# ----- 2. Customer profile ----- #
with tab_profile:
    chosen = st.selectbox("customer_id", customers, key="profile_customer",
                          format_func=lambda c: f"{c}  ({len(history.purchases(c))} purchases)")
    profile = history.customer_profile(chosen)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Purchases known", profile["known_purchases"])
    m2.metric("Average basket", euro(profile["average_basket"]))
    m3.metric("Typical gap", f"{profile['median_gap_days']:.0f} days" if profile.get("median_gap_days") is not None else "n/a")
    rate = profile.get("return_rate_90d")
    m4.metric("Returned within 90 days", f"{rate:.0%}" if pd.notna(rate) else "n/a")
    st.caption(f"Known purchases from {profile['first_known_purchase']} to {profile['last_known_purchase']} (train.csv).")

    timeline = pd.DataFrame({"date": pd.to_datetime(profile["dates"]), "amount (EUR)": profile["amounts"]}).set_index("date")
    st.markdown("**Purchases over time**")
    st.scatter_chart(timeline, y="amount (EUR)")
    months = pd.Series(pd.to_datetime(profile["dates"]).month).value_counts().reindex(range(1, 13), fill_value=0)
    months.index = [date(2000, m, 1).strftime("%b") for m in months.index]
    st.markdown("**Purchases by month** (the company's volume peaks in Mar, Jul and Nov)")
    st.bar_chart(months.rename("purchases"), sort=False)

    st.markdown("**Their next purchase**")
    last_known = pd.Timestamp(profile["last_known_purchase"])
    n1, n2 = st.columns(2)
    next_date = n1.date_input("Date", value=(last_known + pd.Timedelta(days=30)).date(), key="profile_date")
    next_amount = n2.number_input("Amount payable (EUR)", min_value=0.0, step=10.0, key="profile_amount",
                                  value=round(float(profile["average_basket"]), 2))
    try:
        quick = client.score_purchase(next_date, {"total_amount_payable": next_amount}, chosen, explain=False)
        q1, q2, q3 = st.columns(3)
        q1.metric("Repeat purchase within 90 days", f"{quick.probability:.0%}")
        q2.metric("Spend if they return", euro(quick.spend_if_return))
        q3.metric("Expected value", euro(quick.expected_value))
        st.write(f"**{quick.segment}**: {quick.action}")
        st.caption("The Single purchase tab gives the reasons and the what-if controls for this customer.")
    except ValueError as error:
        st.error(str(error))

# ----- 3. Call list ----- #
with tab_list:
    st.write("Every purchase scored and ranked for the commercial team: win-backs first, by the value at risk.")
    upload = st.file_uploader("Purchases CSV (test.csv schema). Leave empty to score data/test.csv.", type="csv")
    data = upload.getvalue() if upload is not None else Path(client.config["data"]["csv_paths"]["test"]).read_bytes()
    calls = score_csv(data)

    counts = calls.groupby("segment").agg(purchases=("ID", "size"), value_at_risk=("value_at_risk", "sum"),
                                          expected_value=("expected_value", "sum")).round(0)
    st.dataframe(counts, width="content")
    f1, f2, f3 = st.columns([2, 2, 1])
    segments = f1.multiselect("Segments", list(counts.index),
                              default=[s for s in ["Win back", "Protect (VIP)"] if s in counts.index])
    low, high = f2.slider("Chance of returning", 0.0, 1.0, (0.0, 1.0), step=0.05)
    only_incentive = f3.checkbox("Incentive worth it only")
    sort_by = st.selectbox("Sort by", ["Recommended order", "value_at_risk", "expected_value", "probability",
                                       "spend_if_return"])

    shown = calls[calls["segment"].isin(segments)] if segments else calls
    shown = shown[shown["probability"].between(low, high)]
    if only_incentive:
        shown = shown[shown["incentive_pays"]]
    if sort_by != "Recommended order":
        shown = shown.sort_values(sort_by, ascending=False)
    st.caption(f"{len(shown)} purchases shown.")
    st.dataframe(shown[["ID", "customer_id", "purchase_date", "probability", "spend_if_return", "expected_value",
                        "value_at_risk", "segment", "action", "incentive_pays", "main_reason"]], hide_index=True)
    st.download_button("Download the call list (CSV)", shown.to_csv(index=False).encode(), "call_list.csv", "text/csv")