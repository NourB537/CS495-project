"""Inference utilities matching the TransFraud notebook and saved checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
_CHECKPOINT_NAME = "best_transfraud_encoder_decoder.pth"
# Accept the checkpoint either in checkpoints/ or next to this file (as in the repo).
MODEL_PATH = next(
    (path for path in (ROOT / "checkpoints" / _CHECKPOINT_NAME, ROOT / _CHECKPOINT_NAME) if path.exists()),
    ROOT / "checkpoints" / _CHECKPOINT_NAME,
)
PREPROCESSING_PATH = ROOT / "preprocessing.json"
REQUIRED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest",
]
MODEL_FEATURES = [
    "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
]


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, attn_mask=None, padding_mask=None):
        scores = torch.matmul(query, key.transpose(-2, -1)) / np.sqrt(query.size(-1))
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), -1e9)
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), -1e9)
        return torch.matmul(self.dropout(torch.softmax(scores, dim=-1)), value)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.d_model, self.num_heads = d_model, num_heads
        self.d_k = d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout)
        self.output_projection = nn.Linear(d_model, d_model)

    def forward(self, query, key, value, attn_mask=None, padding_mask=None):
        batch = query.size(0)
        split = lambda layer, value: layer(value).view(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
        q, k, v = split(self.W_Q, query), split(self.W_K, key), split(self.W_V, value)
        out = self.attention(q, k, v, attn_mask, padding_mask)
        out = out.transpose(1, 2).contiguous().view(batch, -1, self.d_model)
        return self.output_projection(out)


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, d_model))

    def forward(self, x):
        return self.network(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, ffn_dim, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForwardNetwork(d_model, ffn_dim, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout1, self.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, padding_mask=None):
        x = x + self.dropout1(self.self_attention(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask, padding_mask))
        return x + self.dropout2(self.feed_forward(self.norm2(x)))


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(config["d_model"], config["num_heads"], config["ffn_dim"], config["dropout"]) for _ in range(config["num_layers"])])

    def forward(self, x, attn_mask=None, padding_mask=None):
        for layer in self.layers:
            x = layer(x, attn_mask, padding_mask)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, ffn_dim, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForwardNetwork(d_model, ffn_dim, dropout)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout1, self.dropout2, self.dropout3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, memory, self_mask=None, memory_mask=None, padding_mask=None, memory_padding_mask=None):
        n = self.norm1(x)
        x = x + self.dropout1(self.self_attention(n, n, n, self_mask, padding_mask))
        n = self.norm2(x)
        x = x + self.dropout2(self.cross_attention(n, memory, memory, memory_mask, memory_padding_mask))
        return x + self.dropout3(self.feed_forward(self.norm3(x)))


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(config["d_model"], config["num_heads"], config["ffn_dim"], config["dropout"]) for _ in range(config["num_layers"])])

    def forward(self, x, memory, self_mask=None, memory_mask=None, padding_mask=None, memory_padding_mask=None):
        for layer in self.layers:
            x = layer(x, memory, self_mask, memory_mask, padding_mask, memory_padding_mask)
        return x


class TransFraudTransformer(nn.Module):
    """Checkpoint-compatible implementation of notebook cells 39–55."""
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.max_len = config["max_len"]
        d_model = config["d_model"]
        self.input_projection = nn.Linear(config["input_dim"], d_model)
        self.positional_encoding = PositionalEncoding(d_model, self.max_len)
        self.register_buffer("causal_mask", torch.triu(torch.ones(self.max_len, self.max_len, dtype=torch.bool), diagonal=1), persistent=False)
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(config["dropout"]), nn.Linear(64, 1))

    def forward(self, x, padding_mask):
        length = x.size(1)
        embedded = self.positional_encoding(self.input_projection(x))
        mask = self.causal_mask[:length, :length]
        memory = self.encoder(embedded, attn_mask=mask, padding_mask=padding_mask)
        decoded = self.decoder(embedded, memory, self_mask=mask, memory_mask=mask, padding_mask=padding_mask, memory_padding_mask=padding_mask)
        return self.classifier(self.final_norm(decoded)).squeeze(-1)


def load_model() -> tuple[TransFraudTransformer, dict[str, Any]]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}")
    if not PREPROCESSING_PATH.exists():
        raise FileNotFoundError(f"Preprocessing configuration not found: {PREPROCESSING_PATH}")
    preprocessing = json.loads(PREPROCESSING_PATH.read_text(encoding="utf-8"))
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    config = checkpoint.get("model_config")
    if not config or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing model_config or model_state_dict. Re-run notebook cells 57 and 65 to save a model checkpoint.")
    if preprocessing.get("feature_order") != MODEL_FEATURES or preprocessing.get("sequence_length") != config.get("max_len"):
        raise ValueError("Preprocessing config does not match checkpoint feature order or sequence length.")
    model = TransFraudTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, preprocessing


def validate_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    # Keep the PaySim label when present so the demo can check its answers.
    keep = REQUIRED_COLUMNS + (["isFraud"] if "isFraud" in frame.columns else [])
    data = frame[keep].copy()
    for column in ("nameOrig", "nameDest", "type"):
        data[column] = data[column].astype("string").str.strip()
        if data[column].isna().any() or data[column].eq("").any():
            raise ValueError(f"'{column}' contains blank values.")
    supported = set(json.loads(PREPROCESSING_PATH.read_text(encoding="utf-8"))["type_to_id"])
    known_paysim_types = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
    bad_types = sorted(set(data["type"].dropna()) - known_paysim_types)
    if bad_types:
        raise ValueError(f"Unknown transaction type(s): {', '.join(bad_types)}. The notebook's PaySim preprocessing supports known types {', '.join(sorted(known_paysim_types))}.")
    for column in ("step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        invalid = ~np.isfinite(data[column].to_numpy(dtype=float))
        if invalid.any():
            raise ValueError(f"'{column}' has missing, non-numeric, or non-finite values (row {int(np.flatnonzero(invalid)[0]) + 2}).")
        if (data[column] < 0).any():
            raise ValueError(f"'{column}' must contain non-negative values.")
    if (data["step"] != np.floor(data["step"])).any():
        raise ValueError("'step' must contain whole numbers.")
    if (data["step"] < 1).any():
        raise ValueError("'step' must be at least 1.")
    data["step"] = data["step"].astype(np.int64)
    if "isFraud" in data.columns:
        labels = pd.to_numeric(data["isFraud"], errors="coerce")
        if labels.isin([0, 1]).all():
            data["isFraud"] = labels.astype(np.int64)
        else:
            data = data.drop(columns="isFraud")
    excluded_counts = data.loc[~data["type"].isin(supported), "type"].value_counts().to_dict()
    data = data[data["type"].isin(supported)].reset_index(drop=True)
    if data.empty:
        raise ValueError(f"No supported transactions found. This model supports only {', '.join(sorted(supported))}.")
    data.attrs["excluded_type_counts"] = {str(k): int(v) for k, v in excluded_counts.items()}
    return data


def prepare_sequences(frame: pd.DataFrame, preprocessing: dict[str, Any]):
    """Match notebook: group by nameDest, sort by step, then chunk by 10."""
    ordered = frame.copy()
    ordered["_row_id"] = np.arange(len(ordered))
    ordered.sort_values(["nameDest", "step"], kind="stable", inplace=True)
    length = int(preprocessing["sequence_length"])
    mapping = preprocessing["type_to_id"]
    features = []
    masks = []
    row_ids = []
    for _, group in ordered.groupby("nameDest", sort=False):
        values = group[MODEL_FEATURES].copy()
        values["type"] = values["type"].map(mapping)
        log_fields = preprocessing["log_features"]
        values[log_fields] = np.log1p(values[log_fields].astype(np.float32))
        matrix = values.to_numpy(dtype=np.float32)
        ids = group["_row_id"].to_numpy(dtype=np.int64)
        for start in range(0, len(matrix), length):
            seq = matrix[start:start + length]
            seq_ids = ids[start:start + length]
            padded = np.zeros((length, matrix.shape[1]), dtype=np.float32)
            padded[:len(seq)] = seq
            mask = np.ones(length, dtype=bool)
            mask[:len(seq)] = False
            features.append(padded)
            masks.append(mask)
            row_ids.extend(seq_ids.tolist())
    return np.stack(features), np.stack(masks), np.asarray(row_ids)


def predict_transactions(
    frame: pd.DataFrame,
    model: TransFraudTransformer,
    preprocessing: dict[str, Any],
    batch_size: int = 128,
    progress_callback=None,
) -> pd.DataFrame:
    """Score all rows in notebook-compatible sequences, with bounded memory."""
    ordered = frame.copy()
    ordered["_row_id"] = np.arange(len(ordered))
    ordered = ordered.sort_values(["nameDest", "step"], kind="stable")
    sequence_length = int(preprocessing["sequence_length"])
    mapping = preprocessing["type_to_id"]
    log_fields = preprocessing["log_features"]
    rows = np.empty(len(frame), dtype=np.float32)
    batch_features: list[np.ndarray] = []
    batch_masks: list[np.ndarray] = []
    batch_row_ids: list[np.ndarray] = []
    completed = 0

    def score_pending():
        nonlocal completed
        if not batch_features:
            return
        x = torch.from_numpy(np.stack(batch_features))
        masks = torch.from_numpy(np.stack(batch_masks))
        with torch.inference_mode():
            probabilities = torch.sigmoid(model(x, masks)).numpy()
        valid = ~masks.numpy()
        ids = np.concatenate(batch_row_ids)
        rows[ids] = probabilities[valid]
        completed += len(ids)
        if progress_callback is not None:
            progress_callback(completed, len(frame))
        batch_features.clear()
        batch_masks.clear()
        batch_row_ids.clear()

    for _, group in ordered.groupby("nameDest", sort=False):
        values = group[MODEL_FEATURES].copy()
        values["type"] = values["type"].map(mapping)
        values[log_fields] = np.log1p(values[log_fields].astype(np.float32))
        matrix = values.to_numpy(dtype=np.float32)
        ids = group["_row_id"].to_numpy(dtype=np.int64)
        for start in range(0, len(matrix), sequence_length):
            seq = matrix[start:start + sequence_length]
            seq_ids = ids[start:start + sequence_length]
            padded = np.zeros((sequence_length, matrix.shape[1]), dtype=np.float32)
            padded[:len(seq)] = seq
            mask = np.ones(sequence_length, dtype=bool)
            mask[:len(seq)] = False
            batch_features.append(padded)
            batch_masks.append(mask)
            batch_row_ids.append(seq_ids)
            if len(batch_features) >= batch_size:
                score_pending()
    score_pending()
    result = frame.copy()
    result["fraud_probability"] = rows
    result["prediction"] = np.where(rows >= float(preprocessing["decision_threshold"]), "Fraud", "Not fraud")
    return result


def predict_alone(frame: pd.DataFrame, model: TransFraudTransformer, preprocessing: dict[str, Any], batch_size: int = 4096) -> np.ndarray:
    """Score every row on its own (a sequence of length 1, no history).

    Same idea as the notebook's inference-time ablation (section 7.9): the
    trained model sees only the current transaction, at position 1.
    """
    values = frame[MODEL_FEATURES].copy()
    values["type"] = values["type"].map(preprocessing["type_to_id"])
    log_fields = preprocessing["log_features"]
    values[log_fields] = np.log1p(values[log_fields].astype(np.float32))
    matrix = values.to_numpy(dtype=np.float32)
    out = np.empty(len(matrix), dtype=np.float32)
    for start in range(0, len(matrix), batch_size):
        x = torch.from_numpy(matrix[start:start + batch_size]).unsqueeze(1)
        mask = torch.zeros(x.shape[0], 1, dtype=torch.bool)
        with torch.inference_mode():
            out[start:start + batch_size] = torch.sigmoid(model(x, mask)).squeeze(-1).numpy()
    return out


def sequence_positions(frame: pd.DataFrame, sequence_length: int) -> np.ndarray:
    """Position (1..sequence_length) of each row inside its destination sequence."""
    ordered = frame[["nameDest", "step"]].copy()
    ordered["_row_id"] = np.arange(len(ordered))
    ordered = ordered.sort_values(["nameDest", "step"], kind="stable")
    rank = ordered.groupby("nameDest", sort=False).cumcount().to_numpy()
    positions = np.empty(len(frame), dtype=np.int64)
    positions[ordered["_row_id"].to_numpy()] = rank % sequence_length + 1
    return positions


def complete_manual_transaction(data: pd.DataFrame, tx_type: str, amount: float, origin: str, destination: str) -> pd.DataFrame:
    """Complete a demonstration row from latest observed balances."""
    if origin == destination:
        raise ValueError("Choose different origin and destination accounts.")
    origin_rows = data[data["nameOrig"] == origin].sort_values("step", kind="stable")
    if origin_rows.empty:
        raise ValueError(f"No origin balance history is available for {origin}.")
    dest_rows = data[data["nameDest"] == destination].sort_values("step", kind="stable")
    if dest_rows.empty:
        raise ValueError(f"No destination balance history is available for {destination}.")
    old_origin = float(origin_rows.iloc[-1]["newbalanceOrig"])
    old_dest = float(dest_rows.iloc[-1]["newbalanceDest"])
    if amount > old_origin:
        raise ValueError(f"Amount ({amount:,.2f}) exceeds the latest origin balance ({old_origin:,.2f}).")
    return pd.DataFrame([{
        "step": int(data["step"].max()) + 1,
        "type": tx_type,
        "amount": float(amount),
        "nameOrig": origin,
        "oldbalanceOrg": old_origin,
        "newbalanceOrig": old_origin - float(amount),
        "nameDest": destination,
        "oldbalanceDest": old_dest,
        "newbalanceDest": old_dest + float(amount),
    }])
