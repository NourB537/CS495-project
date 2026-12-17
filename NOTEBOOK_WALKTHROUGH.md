# Walkthrough of `final_CS495.ipynb`

This guide follows the notebook's 82 cells in order. It explains the code statements, the saved text/table outputs, and what the figures are intended to show. Empty markdown cells/heading cells have no computed output. The notebook was saved with plots, so plots are described rather than reproduced here.

## Cells 0–14: load, inspect, and select data

### Cell 0 — Notebook title (Markdown)

Names the project: PaySim fraud detection using an encoder–decoder Transformer. It is a heading only and produces no output.

### Cell 1 — Import libraries (Markdown)

Introduces the next code cell. No output.

### Cell 2 — Imports and display settings (Code)

- `import pandas as pd`: tabular data reading and manipulation.
- `import numpy as np`: arrays and numerical operations.
- `import matplotlib.pyplot as plt`: plots.
- `import json`: JSON serialization support; it is imported but not central to the shown training flow.
- `import torch`: tensor operations and model execution.
- `import math`: mathematical functions used in attention and position encoding.
- `import time`: timing training epochs.
- `import random`: Python random seed control.
- `import os`: filesystem and checkpoint directory handling.
- `import torch.nn as nn`: neural network layers and losses.
- `import torch.nn.functional as F`: functional neural-network utilities; imported but not visibly used in the notebook cells.
- `import torch_directml`: DirectML device support for the AMD GPU configuration.
- `Dataset, DataLoader`: PyTorch dataset/batch interfaces.
- `GroupShuffleSplit`: train/validation/test splitting while keeping account groups separate.
- `average_precision_score`, `roc_auc_score`, `precision_recall_curve`, `confusion_matrix`, `recall_score`, `f1_score`, `accuracy_score`, `precision_score`: metrics and threshold selection.
- `StandardScaler`, `LogisticRegression`: preprocessing and baseline classifier.
- `pd.set_option("display.max_columns", None)`: show all columns in notebook tables.
- `pd.set_option("display.width", 120)`: use a wider textual table layout.

**Output:** None. This cell only prepares dependencies and display options. Missing packages or an unavailable DirectML environment would fail here.

### Cell 3 — Load CSV (Markdown)

Labels the dataset-loading step. No output.

### Cell 4 — Read the dataset (Code)

- `DATASET_PATH = "paysim.csv"`: chooses a CSV in the notebook's current working directory.
- `pd.read_csv(DATASET_PATH)`: reads the CSV into DataFrame `df`.
- `print("Shape:", df.shape)`: reports row and column counts.
- `display(df.head())`: shows the first five rows to check column names and values.

**Output:** Shape `(6,362,620, 11)`. The five preview rows show fields such as `step`, `type`, amount, account IDs, balances, `isFraud`, and `isFlaggedFraud`. The preview is a quick sanity check, not a representative sample of every class.

### Cell 5 — Remove unnecessary columns (Markdown)

Introduces removal of a field. No output.

### Cell 6 — Drop the flagged-fraud field (Code)

- `df.drop(columns=["isFlaggedFraud"])`: removes the rule-based flag column. The classifier's target remains `isFraud`.
- The next `print` shows the new DataFrame shape.
- `display(df.head())` previews the same records without the removed column.

**Output:** Shape `(6,362,620, 10)`. The preview confirms that `isFraud` remains and `isFlaggedFraud` is gone.

### Cell 7 — Inspect the dataset (Markdown)

Introduces data-quality and summary checks. No output.

### Cell 8 — Data quality and descriptive statistics (Code)

- `print` labels the metadata output.
- `df.info()` reports row count, column names, non-null counts, data types, and approximate memory use.
- `df.columns.tolist()` prints the exact remaining column names.
- `df.isnull().sum()` counts missing values by column.
- `df.duplicated().sum()` counts fully duplicated rows.
- `df.describe(include="all").T` computes summaries for numeric and categorical columns, then transposes them so each feature gets one row.

**Output:** 6,362,620 rows, 10 columns; five `float64`, two `int64`, and three object columns; about 485.4 MB reported by pandas. No missing values and zero duplicate rows were reported. The description includes count, unique/top/frequency for categorical columns and mean, standard deviation, min, quartiles, and max for numeric columns. For example, `step` ranges from 1 to 743; `type` has five values; `isFraud` has mean about 0.001291, which is its positive-class fraction. `NaN` descriptive fields for categorical/numeric-inapplicable statistics are expected.

### Cell 9 — Analyze fraud distribution (Markdown)

Introduces the label-count analysis. No output.

### Cell 10 — Count and plot fraud labels (Code)

- `value_counts()` counts label 0 and label 1.
- The first `display` shows the counts.
- `value_counts(normalize=True) * 100` turns counts into percentages.
- The second `display` shows those percentages.
- `plt.figure(...)` creates a chart area.
- `fraud_counts.plot(kind="bar")` plots the two class counts.
- The title, x-label, y-label, and tick rotation make the chart readable.
- `plt.show()` renders it.

**Output:** 6,354,407 non-fraud and 8,213 fraud transactions. Their shares are approximately 99.870918% and 0.129082%. The bar plot visually emphasizes how rare fraud is in the full dataset.

### Cell 11 — Analyze transaction types (Markdown)

Introduces transaction-type counts and fraud by type. No output.

### Cell 12 — Counts and fraud rates by type (Code)

- `df["type"].value_counts()` counts each transaction category.
- `groupby("type")["isFraud"].agg(["count", "sum", "mean"])` computes rows per type, fraud count (sum of binary labels), and fraud fraction (mean).
- Multiplying the mean by 100 creates a percentage column.
- The table is displayed.
- Plotting the `sum` column shows fraud counts by type; title and labels describe the chart; `show()` renders it.

**Output:** Types/counts are CASH_OUT 2,237,500; PAYMENT 2,151,495; CASH_IN 1,399,284; TRANSFER 532,909; DEBIT 41,432. Fraud counts are 4,116 for CASH_OUT and 4,097 for TRANSFER, and zero for other types. The table's means are rates, not counts: CASH_OUT is about 0.184% fraud and TRANSFER about 0.769%. The plot is of absolute fraud counts, so CASH_OUT is slightly taller even though TRANSFER has the higher rate.

### Cell 13 — Filter relevant types (Markdown)

Introduces the model's selected transaction categories. No output.

### Cell 14 — Keep CASH_OUT and TRANSFER (Code)

- `.isin(["CASH_OUT", "TRANSFER"])` creates a Boolean filter for the two selected categories.
- `.copy()` makes a separate working DataFrame, avoiding accidental edits to a view.
- `reset_index(drop=True)` gives the reduced data consecutive row indices.
- The prints/displays show the resulting size, type counts, and labels.

**Output:** `(2,770,409, 10)` rows/columns. There are 2,237,500 CASH_OUT and 532,909 TRANSFER rows. Labels are 2,762,196 legitimate and 8,213 fraud. The fraud prevalence in this selected subset is about 0.2964%, still highly imbalanced.

## Cells 15–30: explore time/accounts, transform, sequence, and split

### Cell 15 — Fraud over time (Markdown)

Introduces statistics by simulation step. No output.

### Cell 16 — Aggregate by step and plot (Code)

- `groupby("step").agg(...)` creates one row per simulation step with transaction count, fraud count, and total amount.
- `fraud_rate` divides fraud count by transaction count for each step.
- `hourly.describe()` summarizes the 743 step-level rows. Here, “hourly” is a variable name; `step` is the simulation time index.
- `plt.subplots(2, 1, ...)` creates two stacked plots.
- The first plot displays total transactions by step; the second displays fraud count by step.
- Titles and axis labels describe each plot; `tight_layout()` reduces overlap; `show()` renders the figure.

**Output:** Summary table for 743 steps. Transaction volume ranges from 2 to 23,768; fraud counts per step range from 0 to 40. The two plots show activity volume and fraud counts over the simulated time index. They are descriptive charts, not model predictions.

### Cell 17 — Origin account history (Markdown)

Introduces a count of transactions per originating account. No output.

### Cell 18 — Count origin-account transactions (Code)

- `groupby("nameOrig").size()` counts rows for every origin account.
- `len(account_counts)` gives the number of distinct origin accounts.
- The loop tests thresholds 1 through 7.
- For each threshold, it counts accounts meeting it and calculates the percentage of all origin accounts.
- The formatted `print` adds thousands separators and two decimal places.

**Output:** 2,768,630 distinct origin accounts. Every account appears at least once; 1,776 appear at least twice; three appear at least three times; none appear four or more times. This shows that origin histories are usually very short in this dataset.

### Cell 19 — Destination account history (Markdown)

Introduces counts for destination accounts. No output.

### Cell 20 — Count destination-account transactions (Code)

- `groupby("nameDest").size()` counts transactions received by each destination.
- `len(destination_counts)` reports distinct destinations.
- The loop checks several minimum history lengths.
- Each iteration computes a count and its percentage of all destinations.
- The formatted print reports the result.

**Output:** 509,565 destinations. 301,785 (59.22%) have at least three transactions; 86,777 (17.03%) have at least ten; 69 (0.01%) have at least fifty; none have at least 100. This motivates building short destination histories, while showing most are short.

### Cell 21 — Encode and log-transform (Markdown)

Introduces the actual numeric preprocessing. No output.

### Cell 22 — Encode type and transform money fields (Code)

- `TYPE_TO_ID` defines the exact mapping CASH_OUT→0, TRANSFER→1.
- `.map(...).astype(np.int64)` replaces strings with integer IDs.
- `value_counts()` prints counts after encoding; 0 and 1 correspond to the mapping above.
- `LOG_FEATURES` lists amount and the four balances.
- `.astype(np.float32)` sets the transformation input precision.
- `np.log1p(...)` applies (log(1+x)), which is defined at zero and compresses large values.
- The final cast keeps values as `float32` for model arrays.
- The cell displays ten transformed rows with the type code.

**Output:** Type codes have counts 2,237,500 for 0 and 532,909 for 1. The preview shows transformed values, not raw currency values. The `step` and fraud label are not log-transformed.

### Cell 23 — Construct sequences (Markdown)

Introduces grouping by destination and sequence construction. No output.

### Cell 24 — Group, sort, and chunk (Code)

- `SEQUENCE_LENGTH = 10` fixes the maximum sequence length.
- `sort_values(["nameDest", "step"])` orders each destination's rows by time; resetting index makes the new order consecutive.
- `groupby("nameDest", sort=False)` iterates destination groups in the already-sorted order.
- Three Python lists collect feature arrays, label arrays, and the associated destination account for each generated sequence.
- The loop gets each destination and its transaction group.
- `drop(columns=["nameDest", "nameOrig"])` removes both IDs from the sequence matrix. The destination still determines the group, but is not a numeric feature.
- `labels = ...isFraud.to_numpy()` separates transaction labels from inputs.
- Dropping `isFraud` from `transactions` produces only input features.
- `range(0, len(features), 10)` advances through each group's history in non-overlapping chunks of ten.
- `sequence` and `sequence_target` select matching features and labels for a chunk.
- Appending `account` records the group key, later used to prevent account overlap in splits.
- The three print statements report sequence count and one example's shapes.

**Output:** 603,371 sequences. The first example has shape `(3, 7)`, meaning three actual rows and seven features; its labels have shape `(3,)`. Sequences can be shorter than ten before padding.

### Cell 25 — Pad sequences (Markdown)

Introduces conversion to fixed-size tensors. No output.

### Cell 26 — Pad and make masks/labels (Code)

- `NUM_FEATURES` obtains the width (seven) from the first sequence.
- `X_padded` allocates zeros shaped `(number of sequences, 10, 7)` for inputs.
- `padding_mask` starts all `True`; `True` will mark positions that are padding.
- `y_padded` allocates zero labels at all positions; padded labels are ignored later by the mask.
- The loop pairs each variable-length feature sequence with its labels.
- `length` gets the real row count in this sequence.
- The two assignments copy real features and labels into the first `length` positions.
- `padding_mask[i, :length] = False` marks real positions; remaining positions stay `True`.
- The prints show dimensions and total padding count.

**Output:** Inputs `(603371, 10, 7)`, masks `(603371, 10)`, labels `(603371, 10)`. There are 3,263,301 padded positions. The mask is essential so padded zeros do not become training examples.

### Cell 27 — Split the dataset (Markdown)

Introduces train/validation/test splitting. No output.

### Cell 28 — Group-aware split (Code)

- `groups` contains the destination account associated with each sequence.
- The first `GroupShuffleSplit` reserves 30% of groups as a temporary holdout and assigns the rest to training.
- `random_state=42` makes the split reproducible.
- The second group split divides the temporary portion equally into validation and test sets.
- Relative indices from the temporary subset are mapped back to the full sequence index with `val_idx` and `test_idx`.
- Inputs, labels, and masks are indexed into the three subsets.
- The printed sequence counts report split sizes.
- Sets of group names are formed for each split.
- Intersections count shared destination accounts; zero indicates no destination group crosses splits.

**Output:** 422,242 training sequences, 90,519 validation, and 90,610 test. All three account-overlap counts are zero. These are sequence counts; transaction counts differ because sequence lengths vary.

### Cell 29 — Check split label balance (Markdown)

Introduces label distribution checks per split. No output.

### Cell 30 — Print valid label distributions (Code)

- `show_fraud_distribution` accepts a split name, padded labels, and mask.
- `labels[~mask]` selects only real transaction positions.
- It counts fraud (`1`) and legitimate (`0`) labels and totals them.
- Four prints show split name, totals, each class count, and fraud percentage.
- The function is called on train, validation, and test.

**Output:** Train: 1,939,317 transactions; 1,933,589 legitimate and 5,728 fraud (0.2954%). Validation: 414,307; 413,084 legitimate and 1,223 fraud (0.2952%). Test: 416,785; 415,523 legitimate and 1,262 fraud (0.3028%). Padded locations are excluded from these figures.

## Cells 31–37: wrap data for PyTorch

### Cell 31 — Prepare PyTorch dataset (Markdown)

Section heading only; no output.

### Cell 32 — Custom dataset (Markdown)

Section heading only; no output.

### Cell 33 — Dataset class and instances (Code)

- `FraudSequenceDataset(Dataset)` defines PyTorch's dataset interface.
- `__init__` stores feature, mask, and label arrays as tensors with explicit types: `float32`, boolean, and `int64`.
- `__len__` reports the number of sequence samples.
- `__getitem__` returns the feature sequence, its padding mask, and its labels at an index.
- Three objects wrap the train, validation, and test arrays.
- The sample variables read the first training example.
- Prints report dataset sizes and tensor dimensions.

**Output:** Dataset lengths match the split sequence counts. A sample has features `(10, 7)`, mask `(10,)`, and labels `(10,)`. Each dataset item is one whole sequence.

### Cell 34 — Create DataLoaders (Markdown)

Section heading only; no output.

### Cell 35 — Batch datasets and select device (Code)

- `BATCH_SIZE = 256` sets sequences per model batch.
- `NUM_WORKERS = 0` keeps loading in the main process.
- `torch_directml.device()` selects the DirectML device.
- `PIN_MEMORY = False` disables pinned-memory loading, as noted for DirectML.
- The three `DataLoader`s batch their datasets. Training shuffles; validation/test preserve order. Each also receives worker and pin-memory settings.
- Prints show selected device, batch size, and number of batches.
- `next(iter(train_loader))` fetches a batch as a shape sanity check.

**Output:** Device `privateuseone:0`; batch size 256; 1,650 train, 354 validation, and 354 test batches. Example shapes are `(256, 10, 7)`, `(256, 10)`, and `(256, 10)`.

### Cell 36 — Reproducibility (Markdown)

Section heading only; no output.

### Cell 37 — Seed random generators (Code)

- `SEED = 42` chooses the fixed seed.
- `random.seed`, `np.random.seed`, and `torch.manual_seed` initialize Python, NumPy, and PyTorch random generators.
- If CUDA is available, `torch.cuda.manual_seed_all` seeds CUDA generators too. The notebook's main configured device is DirectML, not CUDA.
- Prints confirm the seed setup.

**Output:** Seed 42 and a completion message. Seeds improve repeatability but do not guarantee identical runs across all hardware and libraries.

## Cells 38–57: define and initialize the Transformer

### Cell 38 — Positional encoding (Markdown)

Section heading only; no output.

### Cell 39 — PositionalEncoding class (Code)

- The class inherits from `nn.Module` so PyTorch can track it.
- `__init__(d_model, max_len=10)` defines the embedding width and maximum positions.
- `super().__init__()` initializes the module base.
- `position` creates position numbers from zero through `max_len-1`, shaped as a column.
- `div_term` computes the sinusoidal frequency scale for even embedding dimensions.
- `pe` allocates a `(max_len, d_model)` matrix.
- The even columns receive sine values; odd columns receive cosine values. The slice handles the odd/even column count correctly.
- `register_buffer` stores the table with the model so it moves with the model device but is not a trainable parameter.
- `forward` adds the positions matching the current input sequence length to the input embeddings.

**Output:** None. The encoding is created as part of model initialization.

### Cell 40 — Scaled dot-product attention (Markdown)

Section heading only; no output.

### Cell 41 — Attention calculation (Code)

- `ScaledDotProductAttention` defines the attention calculation module.
- `__init__` creates dropout for attention weights.
- `forward(Q,K,V,...)` accepts queries, keys, values, and optional masks.
- `d_k` gets the per-head vector width.
- `Q @ K^T` computes pairwise query-key compatibility scores.
- Division by (sqrt{d_k}) keeps score magnitude controlled.
- If supplied, `attn_mask` blocks future/forbidden positions by replacing scores with a very negative number.
- If supplied, `padding_mask` blocks padded keys.
- `softmax` converts each score row to attention weights summing to one.
- Dropout regularizes those weights during training.
- Multiplying weights by `V` creates the weighted value output.
- `return` passes the result back to the attention layer.

**Output:** None. This is a layer definition; it runs when the Transformer forward method is called.

### Cell 42 — Multi-head attention (Markdown)

Section heading only; no output.

### Cell 43 — Split into heads and combine (Code)

- The constructor stores `d_model`, number of heads, and head width `d_k`.
- `assert` requires the model width to divide evenly among heads.
- `W_Q`, `W_K`, and `W_V` are learned linear transforms that create queries, keys, and values.
- `attention` is the scaled-dot-product module from cell 41.
- `output_projection` mixes the concatenated heads back into model width.
- `forward` reads batch size and applies the three learned transforms.
- Each `.view(..., num_heads, d_k).transpose(1,2)` rearranges the tensor into separate heads.
- The attention module processes all heads.
- A transpose and `.contiguous()` restore the token-major layout needed for reshaping.
- The final view joins heads back to `d_model` features.
- The output projection returns the combined representation.

**Output:** None; this is a reusable layer definition.

### Cell 44 — Feed-forward network (Markdown)

Section heading only; no output.

### Cell 45 — Position-wise feed-forward block (Code)

- The class defines the same MLP independently at each sequence position.
- The first linear layer expands from `d_model` to `ffn_dim`.
- GELU is a nonlinear activation.
- Dropout regularizes activations.
- The second linear layer projects back to `d_model`.
- `forward` applies this sequential network.

**Output:** None; layer definition only.

### Cell 46 — Encoder layer (Markdown)

Section heading only; no output.

### Cell 47 — One encoder layer (Code)

- The constructor creates self-attention and feed-forward sublayers.
- Two `LayerNorm`s normalize model features before each sublayer.
- Two dropout layers regularize the sublayer outputs.
- `forward` normalizes `x`, uses it as query/key/value in self-attention, and passes masks through.
- The attention result is dropped out and added back to `x` (residual connection).
- The updated value is normalized and sent through the feed-forward network.
- That result is dropped out and added through a second residual connection.
- The final `x` is returned.

**Output:** None; it is run inside the encoder.

### Cell 48 — Transformer encoder (Markdown)

Section heading only; no output.

### Cell 49 — Stack encoder layers (Code)

- The constructor makes a `ModuleList` containing `num_layers` encoder layers with shared configuration values but separate parameters.
- `forward` loops through the layers in order, sending the current representation and masks into each one.
- The final encoded representation is returned.

**Output:** None; architecture definition only.

### Cell 50 — Decoder layer (Markdown)

Section heading only; no output.

### Cell 51 — One decoder layer (Code)

- The constructor creates masked self-attention, encoder-decoder cross-attention, and a feed-forward block.
- Three normalization layers and three dropout layers correspond to these sublayers.
- In `forward`, the first normalized `x` goes through masked self-attention; its output is added residually.
- The second normalized value queries `memory` through cross-attention; the supplied memory and padding masks control visibility. The result is added residually.
- The third normalized value goes through the feed-forward block and is added residually.
- The resulting decoder representation is returned.

**Output:** None; this is a reusable decoder layer.

### Cell 52 — Transformer decoder (Markdown)

Section heading only; no output.

### Cell 53 — Stack decoder layers (Code)

- The constructor creates `num_layers` decoder layers in a `ModuleList`.
- `forward` loops through them, passing the current decoder values, encoder `memory`, and all attention/padding masks.
- It returns the final decoded representation.

**Output:** None; architecture definition only.

### Cell 54 — Complete model (Markdown)

Section heading only; no output.

### Cell 55 — Encoder-decoder classifier (Code)

- `TransFraudTransformer` combines the input projection, positional encoding, encoder, decoder, normalization, and classification head.
- Constructor arguments specify input width, model width, head count, layer count, feed-forward width, dropout, and maximum length.
- `input_projection` maps each 7-feature transaction into a 128-wide representation.
- `positional_encoding` adds position information.
- `causal_mask` is an upper-triangular Boolean matrix: future positions are masked. It is not a persistent checkpoint parameter.
- `encoder` and `decoder` instantiate the configured layer stacks.
- `final_norm` normalizes decoded features.
- `classifier` maps each position from 128 features to 64, applies GELU and dropout, then outputs one scalar logit.
- In `forward`, `length` reads the input sequence length.
- `embedded` projects input features and adds position encodings.
- `causal_mask[:length,:length]` selects the mask matching the current sequence.
- The encoder processes `embedded` with causal and padding masks to produce `memory`.
- The decoder receives the same embedded input and encoded memory; its self-attention and cross-attention use causal and padding masks.
- Final normalization and the classifier produce a logit for each position.
- `squeeze(-1)` removes the final singleton class dimension, giving shape `(batch, sequence_length)`.

**Output:** None; model definition only.

### Cell 56 — Initialize model (Markdown)

Section heading only; no output.

### Cell 57 — Configure and smoke-check model (Code)

- Constants set the input width to 7, model width to 128, four heads, three encoder/decoder layers, feed-forward width 256, dropout 0.2, and maximum sequence length 10.
- `TransFraudTransformer(...)` instantiates the architecture and `.to(DEVICE)` moves it to DirectML.
- The parameter-count comprehension sums trainable parameter elements.
- Prints report architecture and parameter count.
- The `no_grad` block disables gradient recording for a forward-pass check.
- `next(iter(train_loader))` fetches a real batch.
- The model receives the batch and mask on the selected device.
- Prints show input/output shapes; `assert` checks that logits align with label positions.

**Output:** Model initializes on `privateuseone:0`; 1,003,393 trainable parameters. Forward pass succeeds: input `(256,10,7)`, logits `(256,10)`. This verifies dimensions, not predictive quality.

## Cells 58–75: loss, training, and Transformer evaluation

### Cell 58 — Class weights and loss (Markdown)

Section heading only; no output.

### Cell 59 — Positive class weight (Code)

- `y_train[~mask_train]` selects only true training positions.
- `negative_count` and `positive_count` count classes.
- The conditional raises an error if the training split has no positive examples.
- `POS_WEIGHT = negative_count / positive_count` makes positive examples more influential.
- The weight is wrapped as a float tensor on the training device.
- `BCEWithLogitsLoss` combines sigmoid and binary cross entropy in a numerically stable loss. `reduction="none"` keeps one loss per position so padding can be excluded later.
- The final print confirms setup.

**Output:** 1,933,589 legitimate and 5,728 fraud training transactions; positive weight 337.5679. The model is heavily penalized for missing fraud relative to a negative example.

### Cell 60 — Optimizer/training settings (Markdown)

Section heading only; no output.

### Cell 61 — Optimizer, scheduler, and checkpoint path (Code)

- Learning rate and weight decay are each `0.0001`.
- `EPOCHS=40`, `PATIENCE=7`, and `MIN_DELTA=0.0001` configure training and early stopping.
- `GRADIENT_CLIP=1.0` limits gradient norm.
- `AdamW` creates the optimizer.
- `ReduceLROnPlateau` monitors a metric in max mode, halves learning rate after two unimproved validations, and enforces the minimum learning rate.
- `CHECKPOINT_PATH` names the `.pth` checkpoint.
- `os.makedirs(..., exist_ok=True)` ensures the checkpoint directory exists.
- Prints show the settings and path.

**Output:** Confirms maximum 40 epochs, patience 7, initial learning rate 0.0001, weight decay 0.0001, clipping 1.0, and the project checkpoint path.

### Cell 62 — Evaluation function (Markdown)

Section heading only; no output.

### Cell 63 — Evaluate loss, AP, and ROC-AUC (Code)

- `evaluate_model` switches to evaluation mode.
- Initializes loss totals, valid-position count, and prediction/label lists.
- `torch.no_grad()` disables gradient storage.
- For each batch, inputs, masks, and labels move to `DEVICE`.
- `model(X, padding_mask)` computes logits.
- `~padding_mask` identifies real transaction positions.
- The loss function runs on all positions, then indexing retains only unpadded losses.
- The valid loss sum and valid count accumulate across batches.
- `sigmoid` converts logits to probabilities; only real positions' probabilities and labels are collected on CPU.
- A guard errors if there were no real positions.
- `torch.cat` combines batch results; `.numpy()` exposes NumPy arrays.
- Average loss divides summed loss by valid transaction count.
- AP ranks transactions using their probabilities.
- ROC-AUC is computed only if both classes appear; otherwise it returns NaN.
- The function returns average loss, AP, and ROC-AUC.

**Output:** Function definition only; actual outputs occur when the function is called during training and test evaluation.

### Cell 64 — Train Transformer (Markdown)

Section heading only; no output.

### Cell 65 — Training loop (Code)

This is the longest cell. Its output repeats once per epoch.

- Initializes best validation AP to negative infinity, best epoch to zero, and no-improvement counter to zero.
- Creates lists for training loss, validation loss, validation AP/AUC, and learning-rate history.
- Starts a wall-clock timer.
- The outer loop runs up to 40 epochs.
- `model.train()` turns on training behavior such as dropout.
- Loss totals and epoch timer are reset.
- The inner loop gets batches from `train_loader`.
- Each tensor moves to the device.
- `optimizer.zero_grad(set_to_none=True)` clears the previous batch's gradients.
- A forward pass produces logits.
- `valid_mask` marks real positions.
- The loss is computed against float labels, then padded losses are removed.
- Empty batches are skipped defensively.
- The mean valid loss becomes the scalar training objective.
- `loss.backward()` computes gradients.
- `clip_grad_norm_` limits gradient magnitude.
- `optimizer.step()` updates parameters.
- The cell accumulates loss weighted by valid transaction count, then computes mean loss across all training positions.
- `evaluate_model` computes validation loss, AP, and ROC-AUC.
- A guard rejects invalid validation AP.
- `scheduler.step(val_ap)` adjusts learning rate based on validation AP.
- Current learning rate is recorded.
- All history lists receive the epoch metrics.
- Epoch time is calculated and printed along with epoch number, losses, validation metrics, learning rate, and seconds.
- If AP improves by more than `MIN_DELTA`, the best values are updated and the patience counter resets.
- The checkpoint dictionary stores epoch, model weights, optimizer/scheduler state, validation scores, positive weight, and model configuration.
- `torch.save` writes the best checkpoint; the notebook prints a save message.
- Otherwise, the no-improvement count increments and is printed.
- When the count reaches patience, training stops early.
- At the end, total training time is calculated.

**Saved output:** A DirectML warning says the backend falls back to CPU for `log_sigmoid_forward`, which may reduce speed. The cell then prints epoch-by-epoch train loss, validation loss, AP, ROC-AUC, learning rate, duration, and whether the checkpoint was saved or patience increased. It completed all 40 epochs, saving a new best checkpoint at epoch 40. Validation AP rose from 0.449893 at epoch 1 to 0.830771 at epoch 40; learning rate was reduced over training. The long output is a progress log, not an additional prediction result.

### Cell 66 — Plot training performance (Markdown)

Section heading only; no output.

### Cell 67 — Plot history (Code)

- `epochs_range` creates epoch numbers matching the stored histories.
- `plt.subplots(1,2,...)` creates side-by-side charts.
- The left chart plots training and validation loss by epoch.
- Titles, axis labels, legends, and grids explain the two curves.
- The right chart plots validation AP and validation ROC-AUC by epoch.
- `tight_layout()` arranges the charts; `show()` renders them.

**Output:** A two-panel figure. The left panel compares training and validation loss; the right shows how validation ranking metrics changed. The chart is a diagnostic view of recorded history, not a separate test result.

### Cell 68 — Evaluate test set (Markdown)

Section heading only; no output.

### Cell 69 — Test AP and ROC-AUC (Code)

- Calls `evaluate_model` on the test loader, returning loss, AP, and ROC-AUC.
- Prints the best saved epoch and validation AP from the checkpoint.
- Prints the test metrics.

**Output:** Best epoch 40, best validation AP 0.830771, test loss 0.288386, test AP 0.816734, test ROC-AUC 0.995618. AP and AUC assess ranking across thresholds; they do not use the final class threshold.

### Cell 70 — Collect validation predictions (Markdown)

Section heading only; no output.

### Cell 71 — Return probabilities and labels (Code)

- Defines `collect_predictions` and sets evaluation mode.
- Creates lists for probabilities and labels.
- Iterates without gradients through batches and moves tensors to device.
- Computes logits then sigmoid probabilities.
- Uses the inverse padding mask to keep only real positions.
- Extends lists with valid CPU NumPy values.
- Returns integer labels and probability arrays.
- Calls the function for validation data.
- Prints transaction count, fraud count, and legitimate count.

**Output:** 414,307 validation transactions: 1,223 fraud and 413,084 legitimate. Padded positions are excluded.

### Cell 72 — Find validation threshold (Markdown)

Section heading only; no output.

### Cell 73 — Choose threshold by validation F1 (Code)

- `precision_recall_curve` computes precision and recall for candidate thresholds.
- The F1 formula is computed for each threshold; `[:-1]` aligns with thresholds, and a small epsilon avoids division by zero.
- `argmax` finds the index with highest validation F1.
- The selected threshold, precision, recall, and F1 are saved into variables.
- The print statements report the selected values.

**Output:** Threshold 0.998835; validation precision 0.877406, recall 0.708095, F1 0.783710. This threshold is selected on validation data, not test data.

### Cell 74 — Apply threshold to test set (Markdown)

Section heading only; no output.

### Cell 75 — Thresholded test metrics (Code)

- Collects test labels/probabilities.
- Compares probabilities against the validation threshold, producing binary predictions.
- Computes precision, recall, F1, and accuracy; `zero_division=0` prevents errors for undefined ratios.
- `confusion_matrix(..., labels=[0,1])` fixes the matrix label order, then unpacks TN, FP, FN, TP.
- Specificity is TN/(TN+FP); false-positive rate is FP/(FP+TN).
- Prints threshold, all metrics, and four counts.

**Output:** Threshold 0.998835; accuracy 0.998743; precision 0.862475; recall 0.695721; F1 0.770175; specificity 0.999663; false-positive rate 0.000337. Confusion counts: TN 415,383; FP 140; FN 384; TP 878. High accuracy reflects many legitimate cases, so precision/recall and the counts are also important.

## Cells 76–81: Logistic Regression baseline

### Cell 76 — Prepare baseline data (Markdown)

Section heading only; no output.

### Cell 77 — Flatten real positions for baseline (Code)

- `extract_tabular_data` creates feature and label lists.
- It iterates batches, uses the inverse padding mask, and extracts only real rows.
- Valid tensors are converted to NumPy and appended.
- `np.concatenate` joins all batches into one feature matrix and label vector.
- The function returns those arrays.
- It is called for train, validation, and test.
- Prints show matrix sizes and positive counts.

**Output:** Training `(1,939,317, 7)`, validation `(414,307, 7)`, test `(416,785, 7)`. Fraud counts are 5,728, 1,223, and 1,262. This removes sequence padding and uses each transaction independently for Logistic Regression.

### Cell 78 — Scale and fit Logistic Regression (Markdown)

Section heading only; no output.

### Cell 79 — Fit baseline (Code)

- `StandardScaler()` creates a scaler.
- `fit_transform` learns means/standard deviations from training data and scales training features.
- `transform` applies the same training-derived scaling to validation and test data, avoiding fitting on those splits.
- `LogisticRegression` uses class-balanced weights, up to 1,000 iterations, the LBFGS solver, and random seed 42.
- `.fit(...)` trains the baseline on the scaled training rows and labels.

**Output:** Jupyter displays the fitted estimator summary: `LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)`. This confirms configuration, not model quality.

### Cell 80 — Evaluate Logistic Regression (Markdown)

Section heading only; no output.

### Cell 81 — Baseline AP and ROC-AUC (Code)

- `predict_proba(... )[:,1]` obtains positive-class probabilities for validation and test rows.
- `average_precision_score` computes AP for each split.
- `roc_auc_score` computes ROC-AUC for each split.
- Prints label the validation and test results.

**Output:** Validation AP 0.606038 and ROC-AUC 0.993267. Test AP 0.609775 and ROC-AUC 0.990577. The Transformer scores higher on both test ranking metrics in the saved notebook outputs: AP 0.816734 and ROC-AUC 0.995618.

## Overall notebook flow

In one sentence: load and inspect PaySim → analyze imbalance and transaction/account patterns → retain two types → encode and log-transform features → group destination histories into padded sequences → split by destination account → define and train the Transformer with weighted loss → select a threshold on validation data → evaluate test performance → compare a standardized Logistic Regression baseline.

The notebook's saved outputs are from an executed run. Rerunning all cells from the beginning retrains the model at cell 65 and can take a long time; cells 0–81 include training code, not just inference.
