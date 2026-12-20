"""Streamlit demo for the CS495 sequence-aware fraud detector.

Run with:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from model_utils import (
    MODEL_PATH,
    PREPROCESSING_PATH,
    REQUIRED_COLUMNS,
    ROOT,
    complete_manual_transaction,
    load_model,
    predict_alone,
    predict_transactions,
    sequence_positions,
    validate_transactions,
)

st.set_page_config(page_title="TransFraud demo", page_icon="🔎", layout="wide")

DEMO_SAMPLE = ROOT / "demo_sample.csv"
FULL_PAYSIM = ROOT / "paysim.csv"
SAMPLE_ROWS = 20_000

# Test-set numbers from the notebook (sections 6 and 7), shown in the sidebar.
TEST_METRICS = {
    "Average precision": "0.817 (baseline 0.610)",
    "ROC-AUC": "0.996",
    "Recall": "69.6% (878 of 1,262 frauds)",
    "Precision": "86.2%",
    "False-positive rate": "0.03%",
}

# Hand-made single transactions for the quick demo (no file needed).
PRESETS = {
    "Account emptied by a transfer": dict(
        type="TRANSFER", amount=181_000.0, oldbalanceOrg=181_000.0, newbalanceOrig=0.0,
        oldbalanceDest=0.0, newbalanceDest=0.0,
        note="The whole balance leaves the sender's account. This is the pattern of most frauds in the data.",
    ),
    "Large cash-out that empties the account": dict(
        type="CASH_OUT", amount=1_385_946.0, oldbalanceOrg=1_385_946.0, newbalanceOrig=0.0,
        oldbalanceDest=50_000.0, newbalanceDest=1_435_946.0,
        note="Similar to a fraud the model caught in the test set.",
    ),
    "Ordinary transfer": dict(
        type="TRANSFER", amount=50_000.0, oldbalanceOrg=300_000.0, newbalanceOrig=250_000.0,
        oldbalanceDest=100_000.0, newbalanceDest=150_000.0,
        note="Part of the balance moves and both balances add up. Looks normal.",
    ),
    "Hard case: sender balance already 0": dict(
        type="CASH_OUT", amount=291_520.0, oldbalanceOrg=0.0, newbalanceOrig=0.0,
        oldbalanceDest=100_000.0, newbalanceDest=391_520.0,
        note="Similar to a fraud the model missed: with a sender balance of 0 the 'emptied account' signal is gone.",
    ),
}

THRESHOLD_CHOICES = {
    "0.5": 0.5,
    "0.9": 0.9,
    "0.99": 0.99,
    "0.9988 (model default)": None,  # filled from preprocessing.json
    "0.9999": 0.9999,
}


@st.cache_resource(show_spinner="Loading the saved model…")
def get_model():
    return load_model()


if not MODEL_PATH.exists() or not PREPROCESSING_PATH.exists():
    st.error(
        "The saved model or preprocessing.json is missing. Put "
        "`best_transfraud_encoder_decoder.pth` in the project folder or in `checkpoints/`."
    )
    st.stop()

try:
    model, preprocessing = get_model()
except Exception as exc:  # noqa: BLE001 - show any loading problem in the page
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

DEFAULT_THRESHOLD = float(preprocessing["decision_threshold"])
THRESHOLD_CHOICES["0.9988 (model default)"] = DEFAULT_THRESHOLD
SEQ_LEN = int(preprocessing["sequence_length"])

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🔎 TransFraud")
    st.caption("Encoder-decoder Transformer built from scratch in PyTorch, trained on PaySim.")
    threshold_label = st.select_slider(
        "Decision threshold",
        options=list(THRESHOLD_CHOICES),
        value="0.9988 (model default)",
        help="A transaction is flagged as fraud when its probability is at or above this value. "
        "The default was chosen on the validation set to maximise F1. Lower it to catch more "
        "frauds at the cost of more false alarms.",
    )
    threshold = THRESHOLD_CHOICES[threshold_label]
    st.divider()
    st.subheader("Test-set results")
    for name, value in TEST_METRICS.items():
        st.markdown(f"**{name}:** {value}")
    with st.expander("Model and preprocessing"):
        st.markdown(
            "- 7 features: step, type, amount, 4 balances\n"
            "- `log1p` on amount and balances; CASH_OUT = 0, TRANSFER = 1\n"
            f"- Transactions grouped by receiver (`nameDest`), sorted by step, cut into sequences of {SEQ_LEN}\n"
            "- d_model 128, 4 heads, 3 encoder + 3 decoder layers, causal + padding masks\n"
            "- About 1M parameters"
        )


def verdict(probability: float) -> str:
    return "Fraud" if probability >= threshold else "Not fraud"


def show_verdict(probability: float) -> None:
    flagged = probability >= threshold
    left, right = st.columns([1, 2])
    left.metric("Fraud probability", f"{probability:.4%}")
    with right:
        st.progress(float(np.clip(probability, 0, 1)), text=f"Threshold: {threshold:g}")
        if flagged:
            st.error("🚨 **Flagged as fraud**")
        else:
            st.success("✅ **Not flagged**")


def signals(row: dict) -> list[str]:
    """Plain facts from the notebook's test-set analysis (section 7), not model internals."""
    notes = []
    if row["oldbalanceOrg"] > 0 and row["newbalanceOrig"] == 0:
        notes.append("Empties the sender's account: 1,233 of the 1,262 test frauds do this (so do many normal ones).")
    if row["oldbalanceOrg"] == 0:
        notes.append("Sender balance is 0 before the transaction: the model misses many frauds like this.")
    if row["type"] == "TRANSFER":
        notes.append("TRANSFER: the model caught 92% of TRANSFER frauds in the test set.")
    else:
        notes.append("CASH_OUT: the model caught 50% of CASH_OUT frauds; nearly all false alarms are cash-outs.")
    amount = row["amount"]
    bucket = (
        "under 10k: 21% of frauds caught" if amount < 1e4 else
        "10k–100k: 33% of frauds caught" if amount < 1e5 else
        "100k–1M: 69% of frauds caught" if amount < 1e6 else
        "1M or more: 94% of frauds caught"
    )
    notes.append(f"Amount {bucket} in the test set.")
    return notes


def score_dataframe(raw: pd.DataFrame, status) -> None:
    transactions = validate_transactions(raw)
    excluded = transactions.attrs.get("excluded_type_counts", {})
    if excluded:
        status.write(f"Kept CASH_OUT and TRANSFER only (as in training). Skipped: {excluded}")
    progress = st.progress(0.0, text="Scoring…")

    def report(done, total):
        progress.progress(min(done / total, 1.0) if total else 1.0, text=f"Scoring {done:,} of {total:,}")

    scored = predict_transactions(transactions, model, preprocessing, batch_size=256, progress_callback=report)
    progress.empty()
    status.write("Scoring each transaction again without its history…")
    scored["probability_no_history"] = predict_alone(transactions, model, preprocessing)
    scored["position_in_sequence"] = sequence_positions(transactions, SEQ_LEN)
    st.session_state.scored = scored
    st.session_state.excluded = excluded


def load_into_session(raw: pd.DataFrame, source: str) -> None:
    st.session_state.source = source
    st.session_state.scored = None
    st.session_state.error = None
    try:
        with st.status(f"Reading {source}…", expanded=True) as status:
            score_dataframe(raw, status)
            status.update(label=f"Scored {len(st.session_state.scored):,} transactions from {source}", state="complete", expanded=False)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        st.session_state.error = f"CSV validation failed: {exc}"
    except Exception as exc:  # noqa: BLE001
        st.session_state.error = f"Could not score this CSV: {exc}"


def with_labels(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["prediction"] = np.where(out["fraud_probability"] >= threshold, "Fraud", "Not fraud")
    return out


# ---------------------------------------------------------------- page
st.title("Sequence-aware transaction fraud detection")
st.caption("CS495 Deep Learning final project · live demo of the trained model (no training happens here)")

tab_try, tab_file, tab_history = st.tabs(["① Try a transaction", "② Score a file", "③ Does the history help?"])

# ---------------------------------------------------------------- tab 1
with tab_try:
    st.markdown("Pick an example or type your own transaction. The model scores it **on its own**, with no account history.")
    preset_name = st.radio("Example", list(PRESETS), horizontal=True)
    preset = PRESETS[preset_name]
    st.caption(preset["note"])
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        tx_type = c1.selectbox("Type", ["TRANSFER", "CASH_OUT"], index=["TRANSFER", "CASH_OUT"].index(preset["type"]), key=f"t_{preset_name}")
        amount = c1.number_input("Amount", min_value=0.0, value=preset["amount"], step=1000.0, format="%.2f", key=f"a_{preset_name}")
        old_org = c2.number_input("Sender balance before", min_value=0.0, value=preset["oldbalanceOrg"], step=1000.0, format="%.2f", key=f"oo_{preset_name}")
        new_org = c2.number_input("Sender balance after", min_value=0.0, value=preset["newbalanceOrig"], step=1000.0, format="%.2f", key=f"no_{preset_name}")
        old_dest = c3.number_input("Receiver balance before", min_value=0.0, value=preset["oldbalanceDest"], step=1000.0, format="%.2f", key=f"od_{preset_name}")
        new_dest = c3.number_input("Receiver balance after", min_value=0.0, value=preset["newbalanceDest"], step=1000.0, format="%.2f", key=f"nd_{preset_name}")
        go = st.form_submit_button("Score this transaction", type="primary")
    if go:
        row = dict(
            step=1, type=tx_type, amount=amount, nameOrig="SENDER", oldbalanceOrg=old_org,
            newbalanceOrig=new_org, nameDest="RECEIVER", oldbalanceDest=old_dest, newbalanceDest=new_dest,
        )
        probability = float(predict_alone(pd.DataFrame([row]), model, preprocessing)[0])
        show_verdict(probability)
        st.markdown("**What our test-set analysis says about transactions like this**")
        for note in signals(row):
            st.markdown(f"- {note}")
        st.caption("These are facts from the test-set analysis, not an explanation of the model's internal reasoning.")

# ---------------------------------------------------------------- tab 2
with tab_file:
    st.markdown(
        "Upload PaySim-style transactions. Rows are grouped by receiver account, sorted by step and cut into "
        f"sequences of {SEQ_LEN}, exactly as in training. If the file has an `isFraud` column, the demo also checks the answers."
    )
    source_col, upload_col = st.columns([1, 2])
    with source_col:
        if DEMO_SAMPLE.exists():
            if st.button(f"Load {DEMO_SAMPLE.name}", type="primary"):
                load_into_session(pd.read_csv(DEMO_SAMPLE, low_memory=False), DEMO_SAMPLE.name)
        elif FULL_PAYSIM.exists():
            if st.button(f"Create {DEMO_SAMPLE.name} from paysim.csv", type="primary"):
                pd.read_csv(FULL_PAYSIM, nrows=SAMPLE_ROWS).to_csv(DEMO_SAMPLE, index=False)
                load_into_session(pd.read_csv(DEMO_SAMPLE, low_memory=False), DEMO_SAMPLE.name)
        else:
            st.caption("Tip: put `paysim.csv` in the project folder to get a one-click demo sample.")
    with upload_col:
        uploaded = st.file_uploader("…or upload a CSV", type=["csv"], label_visibility="collapsed")
        if uploaded is not None:
            key = getattr(uploaded, "file_id", None) or f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("upload_key") != key:
                st.session_state.upload_key = key
                load_into_session(pd.read_csv(uploaded, low_memory=False), uploaded.name)

    if st.session_state.get("error"):
        st.error(st.session_state.error)

    scored = st.session_state.get("scored")
    if scored is not None:
        labelled = with_labels(scored)
        flagged = labelled["prediction"].eq("Fraud")
        st.caption(f"Source: {st.session_state.get('source')}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Transactions scored", f"{len(labelled):,}")
        m2.metric("Flagged as fraud", f"{int(flagged.sum()):,}")
        m3.metric("Share flagged", f"{flagged.mean():.2%}")

        if "isFraud" in labelled.columns:
            truth = labelled["isFraud"].eq(1)
            tp = int((flagged & truth).sum()); fn = int((~flagged & truth).sum())
            fp = int((flagged & ~truth).sum()); tn = int((~flagged & ~truth).sum())
            st.markdown("**Checked against the real labels (`isFraud`)**")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Frauds caught", f"{tp} of {tp + fn}")
            k2.metric("Recall", f"{tp / (tp + fn):.1%}" if tp + fn else "–")
            k3.metric("Precision", f"{tp / (tp + fp):.1%}" if tp + fp else "–")
            k4.metric("False alarms", f"{fp:,}")
            st.dataframe(
                pd.DataFrame(
                    {"Predicted fraud": [tp, fp], "Predicted not fraud": [fn, tn]},
                    index=["Actually fraud", "Actually not fraud"],
                ),
            )
            st.caption("Move the threshold in the sidebar to see the trade-off between catching frauds and false alarms.")

        # Fixed bucket order (st.bar_chart would sort the labels alphabetically).
        edges = sorted({0.0, 0.01, 0.1, 0.5, 0.9, 0.99, threshold, 1.0})
        labels = [f"{lo:g}–{hi:g}" for lo, hi in zip(edges[:-1], edges[1:])]
        bucket = np.clip(np.searchsorted(edges, labelled["fraud_probability"].to_numpy(), side="right") - 1, 0, len(labels) - 1)
        spread = pd.DataFrame({
            "probability range": labels,
            "transactions": np.bincount(bucket, minlength=len(labels)),
            "side": ["flagged" if lo >= threshold else "not flagged" for lo in edges[:-1]],
        })
        st.markdown("**How the probabilities are spread**")
        st.altair_chart(
            alt.Chart(spread).mark_bar().encode(
                x=alt.X("probability range:N", sort=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("transactions:Q"),
                color=alt.Color("side:N", scale=alt.Scale(domain=["not flagged", "flagged"], range=["#4C9BE8", "#E5484D"]), legend=alt.Legend(title=None, orient="top")),
                tooltip=["probability range", "transactions"],
            ).properties(height=240),
        )

        only_flagged = st.toggle("Show flagged transactions only", value=bool(flagged.any()))
        view = labelled[flagged] if only_flagged else labelled
        view = view.sort_values("fraud_probability", ascending=False)
        columns = [c for c in [
            "prediction", "fraud_probability", "isFraud", "step", "type", "amount", "nameOrig", "oldbalanceOrg",
            "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest", "position_in_sequence",
        ] if c in view.columns]
        st.dataframe(
            view[columns].head(1000),
            hide_index=True,
            column_config={"fraud_probability": st.column_config.ProgressColumn("fraud probability", format="%.4f", min_value=0.0, max_value=1.0)},
        )
        if len(view) > 1000:
            st.caption(f"Showing the top 1,000 of {len(view):,} rows. The download has every row.")
        st.download_button("Download all predictions (CSV)", labelled.to_csv(index=False).encode("utf-8"), "fraud_predictions.csv", "text/csv")

# ---------------------------------------------------------------- tab 3
with tab_history:
    scored = st.session_state.get("scored")
    if scored is None:
        st.info("Load or upload a file in tab ② first.")
    else:
        labelled = with_labels(scored)
        with_h = labelled["fraud_probability"] >= threshold
        alone = labelled["probability_no_history"] >= threshold
        has_past = labelled["position_in_sequence"] > 1
        st.markdown(
            "Each transaction is scored twice by the **same trained model**: once with the earlier transactions "
            "received by the same account (normal use), and once **alone**. This is the inference-time ablation from the notebook (section 7.9)."
        )
        a1, a2, a3 = st.columns(3)
        a1.metric("Transactions with a past", f"{int(has_past.sum()):,}")
        a2.metric("Flagged only with history", f"{int((with_h & ~alone).sum()):,}")
        a3.metric("Flagged only without history", f"{int((~with_h & alone).sum()):,}")
        if "isFraud" in labelled.columns:
            truth = labelled["isFraud"].eq(1) & has_past
            if truth.any():
                st.caption(
                    f"Frauds that have a past in this file: {int(truth.sum())}. Caught with history: "
                    f"{int((with_h & truth).sum())}, caught alone: {int((alone & truth).sum())}."
                )

        # Accounts worth showing: verdict changes first, then biggest probability change.
        labelled["change"] = labelled["fraud_probability"] - labelled["probability_no_history"]
        labelled["verdict_changed"] = with_h != alone
        account_stats = labelled.groupby("nameDest").agg(
            transactions=("step", "size"),
            biggest_change=("change", lambda s: s.abs().max()),
            verdict_changes=("verdict_changed", "sum"),
        )
        account_stats = account_stats[account_stats["transactions"] > 1].sort_values(
            ["verdict_changes", "biggest_change"], ascending=False
        )
        if account_stats.empty:
            st.warning("No receiver account in this file has more than one transaction, so there is no history to compare.")
        else:
            options = account_stats.head(200).index.tolist()
            account = st.selectbox(
                "Receiver account (accounts where the history changes the verdict come first)",
                options,
                format_func=lambda a: (
                    f"{a} · {account_stats.loc[a, 'transactions']} transactions · "
                    + ("verdict changes with history · " if account_stats.loc[a, "verdict_changes"] else "")
                    + f"max change {account_stats.loc[a, 'biggest_change']:.3f}"
                ),
            )
            rows = labelled[labelled["nameDest"] == account].sort_values("step", kind="stable")
            n = len(rows)
            points = pd.DataFrame({
                "transaction": np.tile(np.arange(1, n + 1), 2),
                "fraud probability": np.concatenate([rows["fraud_probability"].to_numpy(), rows["probability_no_history"].to_numpy()]),
                "scored": ["with history"] * n + ["alone"] * n,
            })
            lines = alt.Chart(points).mark_line(point=True, strokeWidth=3).encode(
                x=alt.X("transaction:O", title="Transaction received by this account (in time order)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("fraud probability:Q", title="Fraud probability", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("scored:N", scale=alt.Scale(domain=["with history", "alone"], range=["#E5484D", "#8FA3B8"]), legend=alt.Legend(title=None, orient="top")),
                strokeDash=alt.StrokeDash("scored:N", scale=alt.Scale(domain=["with history", "alone"], range=[[1, 0], [6, 4]]), legend=None),
                tooltip=["transaction", "scored", alt.Tooltip("fraud probability:Q", format=".4f")],
            )
            rule = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(color="#F5A524", strokeDash=[2, 2]).encode(y=alt.Y("y:Q", title="Fraud probability"))
            st.altair_chart((lines + rule).properties(height=260))
            st.caption(f"Dotted orange line = decision threshold ({threshold:g}).")
            table_cols = [c for c in [
                "position_in_sequence", "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
                "oldbalanceDest", "newbalanceDest", "isFraud", "fraud_probability", "probability_no_history", "prediction",
            ] if c in rows.columns]
            st.dataframe(rows[table_cols], hide_index=True)
            st.caption(f"Sequences restart every {SEQ_LEN} transactions, so position 1 never has history.")

            with st.expander("What if this account received one more transaction?"):
                st.caption(
                    "The new transaction uses the next step, the sender's latest balance and this account's latest balance; "
                    "the amount is taken from the sender and added to the receiver."
                )
                # Senders with the most money left come first, so the default can pay.
                latest = labelled.sort_values("step", kind="stable").groupby("nameOrig")["newbalanceOrig"].last()
                origins = latest[latest > 0].sort_values(ascending=False).head(500).index.astype(str).tolist() or latest.index.astype(str).tolist()[:500]
                with st.form("what_if"):
                    w1, w2, w3 = st.columns(3)
                    w_type = w1.selectbox("Type", ["TRANSFER", "CASH_OUT"])
                    w_amount = w2.number_input("Amount", min_value=0.01, value=1000.0, step=1000.0, format="%.2f")
                    w_origin = w3.selectbox("Sender (from the file)", origins)
                    w_go = st.form_submit_button("Add and score", type="primary")
                if w_go:
                    try:
                        base = scored[[c for c in scored.columns if c in REQUIRED_COLUMNS]]
                        new_row = complete_manual_transaction(base, w_type, w_amount, w_origin, account)
                        context = pd.concat([base[base["nameDest"] == account], new_row], ignore_index=True)
                        p_hist = float(predict_transactions(context, model, preprocessing)["fraud_probability"].iloc[-1])
                        p_alone = float(predict_alone(new_row, model, preprocessing)[0])
                        st.dataframe(new_row, hide_index=True)
                        show_verdict(p_hist)
                        st.caption(f"Same transaction scored alone: {p_alone:.4%}")
                    except ValueError as exc:
                        st.error(str(exc))
