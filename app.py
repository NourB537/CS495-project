from __future__ import annotations

import pandas as pd
import streamlit as st

from model_utils import (
    MODEL_PATH,
    PREPROCESSING_PATH,
    REQUIRED_COLUMNS,
    complete_manual_transaction,
    load_model,
    predict_transactions,
    validate_transactions,
)


st.set_page_config(page_title="PaySim Fraud Demo", page_icon="🔎", layout="wide")
st.title("Transaction Fraud Detection")
st.caption("Project demonstration using the saved encoder-decoder Transformer.")


@st.cache_resource(show_spinner="Loading the saved model…")
def get_model():
    return load_model()


if not MODEL_PATH.exists() or not PREPROCESSING_PATH.exists():
    st.error("The saved model or preprocessing configuration is missing. See the README for the expected files and notebook cells that produce them.")
    st.stop()

try:
    model, preprocessing = get_model()
except Exception as exc:
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

uploaded = st.file_uploader("Upload a transaction CSV", type=["csv"])
data = scored = upload_error = None
if uploaded is not None:
    upload_key = getattr(uploaded, "file_id", None) or f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("upload_key") != upload_key:
        st.session_state.upload_key = upload_key
        st.session_state.transactions = None
        st.session_state.scored_transactions = None
        st.session_state.upload_error = None
        try:
            with st.status("Reading uploaded CSV…", expanded=True) as status:
                status.write(f"File size: {uploaded.size / (1024 * 1024):,.1f} MiB")
                raw = pd.read_csv(uploaded, low_memory=False)
                status.update(label=f"Validating {len(raw):,} rows…", state="running")
                transactions = validate_transactions(raw)
                excluded_types = transactions.attrs.get("excluded_type_counts", {})
                del raw
                if excluded_types:
                    removed = sum(excluded_types.values())
                    status.write(f"Following notebook preprocessing, excluded {removed:,} rows: {excluded_types}")
                progress = st.progress(0, text="Preparing model sequences…")

                def report_progress(done, total):
                    fraction = min(done / total, 1.0) if total else 1.0
                    progress.progress(fraction, text=f"Scoring transactions: {done:,} of {total:,}")

                predictions = predict_transactions(
                    transactions, model, preprocessing, batch_size=128, progress_callback=report_progress
                )
                st.session_state.transactions = predictions
                st.session_state.scored_transactions = predictions
                st.session_state.excluded_type_counts = excluded_types
                status.update(label=f"Scored {len(predictions):,} transactions", state="complete", expanded=False)
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            st.session_state.upload_error = f"CSV validation failed: {exc}"
        except Exception as exc:
            st.session_state.upload_error = f"Could not score this CSV: {exc}"
    data = st.session_state.get("transactions")
    scored = st.session_state.get("scored_transactions")
    upload_error = st.session_state.get("upload_error")
    if upload_error:
        st.error(upload_error)
    excluded_types = st.session_state.get("excluded_type_counts", {})
    if excluded_types and scored is not None:
        st.info(f"The notebook filters out other PaySim types before model input. Excluded rows: {excluded_types}")

if scored is not None:
    fraud_count = int(scored["prediction"].eq("Fraud").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", f"{len(scored):,}")
    c2.metric("Predicted fraud", f"{fraud_count:,}")
    c3.metric("Predicted not fraud", f"{len(scored) - fraud_count:,}")
    st.subheader("Scored transactions")
    display_limit = 1_000
    if len(scored) > display_limit:
        st.caption(f"Showing the first {display_limit:,} of {len(scored):,} scored rows. The download contains every row.")
        st.dataframe(scored.head(display_limit), use_container_width=True, hide_index=True)
    else:
        st.dataframe(scored, use_container_width=True, hide_index=True)
    st.download_button("Download predictions", scored.to_csv(index=False).encode("utf-8"), "fraud_predictions.csv", "text/csv")

st.divider()
st.subheader("Add one transaction")
st.caption("The account dropdowns use accounts already present in the uploaded file. Step is set to the next observed step. Balances use each account’s latest observed balance; the demo subtracts the amount from the origin and adds it to the destination.")

if data is None:
    st.info("Upload a valid CSV to enable account selection and transaction entry.")
else:
    large_account_lists = len(data) > 100_000
    if large_account_lists:
        st.caption("This upload contains many accounts. Search to narrow the existing-account dropdowns.")
        search_left, search_right = st.columns(2)
        origin_search = search_left.text_input("Search origin accounts", key="origin_search").strip()
        destination_search = search_right.text_input("Search destination accounts", key="destination_search").strip()

        def matching_accounts(column, query):
            values = data[column].astype("string")
            if query:
                values = values[values.str.contains(query, case=False, regex=False, na=False)]
            return values.drop_duplicates().head(500).astype(str).tolist()

        origin_accounts = matching_accounts("nameOrig", origin_search)
        destination_accounts = matching_accounts("nameDest", destination_search)
    else:
        origin_accounts = sorted(data["nameOrig"].astype(str).unique())
        destination_accounts = sorted(data["nameDest"].astype(str).unique())
    if not origin_accounts or not destination_accounts:
        st.warning("Search did not match an account in the upload. Try a shorter search.")
        st.stop()
    with st.form("manual_transaction"):
        left, right = st.columns(2)
        with left:
            tx_type = st.selectbox("type", sorted(preprocessing["type_to_id"].keys()))
            amount = st.number_input("amount", min_value=0.01, value=100.0, step=10.0, format="%.2f")
            origin = st.selectbox("nameOrig", origin_accounts, key="manual_origin")
        with right:
            destination_options = [account for account in destination_accounts if account != origin]
            if not destination_options:
                st.warning("No different destination account is available in this upload.")
                st.stop()
            destination = st.selectbox("nameDest", destination_options, key="manual_destination")
            st.write("Completed fields are derived when you submit.")
        submitted = st.form_submit_button("Complete and predict", type="primary")

    if submitted:
        try:
            transaction = complete_manual_transaction(data, tx_type, amount, origin, destination)
            combined = pd.concat([data, transaction], ignore_index=True)
            # Only the destination's history is needed: the notebook forms each
            # destination's sequences independently and the new row is last.
            context = combined[combined["nameDest"] == destination]
            manual_scored = predict_transactions(context, model, preprocessing).tail(1)
            st.markdown("**Completed transaction and prediction**")
            st.dataframe(manual_scored, use_container_width=True, hide_index=True)
            prediction = manual_scored.iloc[0]
            if prediction["prediction"] == "Fraud":
                st.error(f"Predicted fraud — probability {prediction['fraud_probability']:.1%}")
            else:
                st.success(f"Predicted not fraud — probability {prediction['fraud_probability']:.1%}")
        except ValueError as exc:
            st.error(str(exc))

with st.expander("Model preprocessing used"):
    st.write(f"Feature order: `{', '.join(preprocessing['feature_order'])}`")
    st.write(f"Type encoding: `{preprocessing['type_to_id']}`")
    st.write(f"Log transform: `log1p` on `{', '.join(preprocessing['log_features'])}`")
    st.write(f"Sequence context: grouped by `{preprocessing['sequence_group']}`, sorted by `{preprocessing['sequence_sort']}`, chunks of {preprocessing['sequence_length']}.")
    st.write(f"Fraud class threshold: `{preprocessing['decision_threshold']}` (notebook validation F1 threshold).")
