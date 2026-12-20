# Transaction Fraud Detection Demo

This Streamlit app runs the saved encoder-decoder Transformer from `final_CS495.ipynb`. It does not train or modify the model.

## Setup

Use Python 3.10 or 3.11 on Windows (matching the project environments), then install the project requirements:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

From the project directory:

```powershell
streamlit run app.py
```

## What the demo shows

- **① Try a transaction**: four ready-made examples (two frauds, a normal transfer, and a hard case the model misses) or your own numbers. No file needed.
- **② Score a file**: one click on **Load demo_sample.csv** (or **Create demo_sample.csv from paysim.csv** if only `paysim.csv` is in the folder; it takes the first 20,000 rows). If the file has `isFraud`, the app shows frauds caught, recall, precision, false alarms and a confusion table.
- **③ Does the history help?**: every transaction is scored with its account history and alone (the notebook's section 7.9 ablation), with a per-account chart and a "what if this account received one more transaction" form.
- **Sidebar**: test-set results and a decision-threshold slider (0.5 to 0.9999, default 0.9988) that updates every tab.

The checkpoint can be either in `checkpoints/` or in the project folder.

## Run the notebook

Activate the project environment, then start Jupyter from the project directory:

```powershell
jupyter notebook final_CS495.ipynb
```

Alternatively, open the notebook in JupyterLab:

```powershell
jupyter lab final_CS495.ipynb
```

Run the notebook cells in order. The training section can take a long time; it is only needed if you want to retrain the model or recreate a missing checkpoint. The Streamlit demo uses the existing checkpoint and does not require running notebook training cells.

Upload a CSV with these columns: `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, and `newbalanceDest`. The notebook filters PaySim to `CASH_OUT` and `TRANSFER` before model input construction, so the app applies the same filter and reports excluded known PaySim types. Unknown transaction types are reported as an error.

The app reports the model's fraud probability and uses the notebook's recorded validation F1 threshold (`0.998835`) for the displayed class label (cell 73). The uploaded rows are grouped by `nameDest`, sorted by `step`, and chunked into sequences of 10 as in the notebook. Results are displayed in the original CSV row order.

Large uploads are scored in small batches with a progress indicator. The configured upload limit is 600 MiB. For large result files, the app previews the first 1,000 rows in the page; **Download predictions** includes every scored row. The uploaded file is processed once per browser session, so selecting accounts in the manual form does not trigger another full scoring run.

## Add one transaction

After a valid CSV is uploaded, select an origin and destination from accounts already used in the corresponding columns of that file. Enter type and amount. The demonstration completes the transaction with the next step after the upload, the latest observed origin and destination balances, and a debit/credit by the entered amount. An amount greater than the origin balance is rejected. The notebook defines model preprocessing, but does not define this manual transaction simulation rule; the app shows the chosen rule above the form.

## Model files and notebook configuration

The app expects:

- `checkpoints/best_transfraud_encoder_decoder.pth` — checkpoint created by notebook cell 65.
- `preprocessing.json` — feature order, type mapping, logarithmic transforms, sequence grouping and length transcribed from notebook cells 22, 24, 26 and 57.

The model feature order is `step`, encoded `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`. The type encoding is `CASH_OUT: 0`, `TRANSFER: 1`. `log1p` is applied to the five amount and balance features. Account names are excluded from the numeric input and used to form destination sequences.

If the checkpoint is missing, run the notebook's existing data preparation/model definition and training cells (including cells 22–26, 39–57, and 61–65) to produce it. This app does not start training. If the notebook's preprocessing changes, update `preprocessing.json` to exactly match it before running the app.
