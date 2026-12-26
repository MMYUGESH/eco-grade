"""Split-isolated, resumable frozen LaBSE embedding generator for ingredients_normalized."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
CACHE_DIR = BASE_DIR / "data" / "cache" / "embeddings" / "LaBSE" / "ingredients_normalized"

ENCODER_NAME = "LaBSE"
ENCODER_MODEL_ID = "sentence-transformers/LaBSE"
PINNED_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
EMBEDDING_DIM = 768
MAX_SEQ_LENGTH = 256
TEXT_FIELD = "ingredients_normalized"
NORMALIZE_EMBEDDINGS = True
CHUNK_SIZE = 1000
BATCH_SIZE = 64


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_row_ids(row_ids: list[int] | np.ndarray) -> str:
    return hashlib.sha256(",".join(str(int(x)) for x in row_ids).encode("utf-8")).hexdigest()


def verify_approved_splits() -> dict[str, dict[str, Any]]:
    approval = json.loads(APPROVAL_PATH.read_text())
    expected_ver = approval["split_verification"]
    info: dict[str, dict[str, Any]] = {}
    for split_name, expected_rows in [("train", 31_850), ("validation", 6_826), ("test", 6_826)]:
        p = SPLITS_DIR / f"{split_name}.parquet"
        actual_hash = sha256_file(p)
        exp_hash = expected_ver[split_name]["sha256"]
        if actual_hash != exp_hash:
            raise RuntimeError(f"Split hash mismatch for {split_name}: {actual_hash} != {exp_hash}")
        df = pd.read_parquet(p, columns=["row_id", TEXT_FIELD])
        if len(df) != expected_rows:
            raise RuntimeError(f"Row count mismatch for {split_name}: {len(df)} != {expected_rows}")
        info[split_name] = {
            "path": p,
            "sha256": actual_hash,
            "row_count": len(df),
            "row_ids": df["row_id"].astype(int).values,
            "row_ids_sha256": sha256_row_ids(df["row_id"].astype(int).values),
            "texts": df[TEXT_FIELD].fillna("").astype(str).tolist(),
        }
    return info


def is_valid_cache(split_name: str, split_info: dict[str, Any], cache_dir: Path = CACHE_DIR) -> tuple[bool, dict[str, Any] | None]:
    npy_path = cache_dir / f"{split_name}.npy"
    man_path = cache_dir / f"{split_name}_manifest.json"
    if not (npy_path.exists() and man_path.exists()):
        return False, None
    try:
        man = json.loads(man_path.read_text())
    except Exception:
        return False, None

    expected_checks = [
        man.get("encoder_model_id") == ENCODER_MODEL_ID,
        man.get("pinned_revision") == PINNED_REVISION,
        man.get("embedding_dim") == EMBEDDING_DIM,
        man.get("max_seq_length") == MAX_SEQ_LENGTH,
        man.get("text_field") == TEXT_FIELD,
        man.get("normalize_embeddings") is NORMALIZE_EMBEDDINGS,
        man.get("split_name") == split_name,
        man.get("row_count") == split_info["row_count"],
        man.get("row_ids_sha256") == split_info["row_ids_sha256"],
        man.get("embedding_file_sha256") == sha256_file(npy_path),
    ]
    if not all(expected_checks):
        return False, None
    arr = np.load(npy_path, mmap_mode="r")
    if arr.shape != (split_info["row_count"], EMBEDDING_DIM):
        return False, None
    return True, man


def _select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def encode_split_resumable(
    encoder: SentenceTransformer,
    split_name: str,
    split_info: dict[str, Any],
    device: str,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    valid, existing_man = is_valid_cache(split_name, split_info, cache_dir)
    if valid and existing_man is not None:
        print(f"  [{split_name}] Valid verified cache found -> reusing {cache_dir / f'{split_name}.npy'}")
        return existing_man

    texts: list[str] = split_info["texts"]
    # Deduplicate STRICTLY within this split only
    unique_texts: list[str] = []
    text_to_uid: dict[str, int] = {}
    row_to_uid = np.empty(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        uid = text_to_uid.get(t)
        if uid is None:
            uid = len(unique_texts)
            text_to_uid[t] = uid
            unique_texts.append(t)
        row_to_uid[i] = uid

    n_unique = len(unique_texts)
    print(f"  [{split_name}] Encoding {n_unique:,} unique strings (from {len(texts):,} rows) on {device}...")

    tmp_dir = cache_dir / f"_chunks_{split_name}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    eta_printed = False
    chunk_arrays: list[np.ndarray] = []

    with torch.no_grad():
        for c_idx, start in enumerate(range(0, n_unique, CHUNK_SIZE)):
            end = min(start + CHUNK_SIZE, n_unique)
            chunk_path = tmp_dir / f"chunk_{c_idx:04d}_{start}_{end}.npy"
            if chunk_path.exists():
                arr = np.load(chunk_path)
                if arr.shape == (end - start, EMBEDDING_DIM):
                    chunk_arrays.append(arr)
                    continue
            batch_texts = unique_texts[start:end]
            # Estimate ETA after first 500 texts on first chunk
            if not eta_printed and start == 0 and len(batch_texts) > 500:
                t_500_start = time.perf_counter()
                emb_first = encoder.encode(
                    batch_texts[:500],
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False,
                    normalize_embeddings=NORMALIZE_EMBEDDINGS,
                    convert_to_numpy=True,
                ).astype(np.float32)
                dt_500 = time.perf_counter() - t_500_start
                est_rem = (dt_500 / 500.0) * (n_unique - 500)
                print(f"    [{split_name}] First 500 unique texts encoded in {dt_500:.1f}s -> est. remaining: {est_rem/60.0:.1f} min", flush=True)
                eta_printed = True
                emb_rest = encoder.encode(
                    batch_texts[500:],
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False,
                    normalize_embeddings=NORMALIZE_EMBEDDINGS,
                    convert_to_numpy=True,
                ).astype(np.float32)
                arr = np.vstack([emb_first, emb_rest])
            else:
                arr = encoder.encode(
                    batch_texts,
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False,
                    normalize_embeddings=NORMALIZE_EMBEDDINGS,
                    convert_to_numpy=True,
                ).astype(np.float32)
            np.save(chunk_path, arr)
            chunk_arrays.append(arr)
            elapsed = time.perf_counter() - t_start
            print(f"    [{split_name}] {end:,} / {n_unique:,} unique encoded ({elapsed:.1f}s elapsed)", flush=True)

    unique_embs = np.vstack(chunk_arrays).astype(np.float32)
    assert unique_embs.shape == (n_unique, EMBEDDING_DIM)

    # Restore exact split row ordering
    full_embs = unique_embs[row_to_uid]
    assert full_embs.shape == (len(texts), EMBEDDING_DIM)
    assert bool(np.all(np.isfinite(full_embs))), f"Non-finite embeddings in {split_name}"

    npy_path = cache_dir / f"{split_name}.npy"
    np.save(npy_path, full_embs)
    duration = time.perf_counter() - t_start

    # Clean up temporary chunk files after final .npy is saved safely
    for p in tmp_dir.glob("chunk_*.npy"):
        p.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    manifest = {
        "encoder_name": ENCODER_NAME,
        "encoder_model_id": ENCODER_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "embedding_dim": EMBEDDING_DIM,
        "max_seq_length": MAX_SEQ_LENGTH,
        "text_field": TEXT_FIELD,
        "normalize_embeddings": NORMALIZE_EMBEDDINGS,
        "split_name": split_name,
        "row_count": int(len(texts)),
        "unique_text_count_within_split": int(n_unique),
        "row_ids_sha256": split_info["row_ids_sha256"],
        "split_parquet_sha256": split_info["sha256"],
        "embedding_file_sha256": sha256_file(npy_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_used": device,
        "generation_duration_sec": round(duration, 3),
    }
    (cache_dir / f"{split_name}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"  [{split_name}] Saved {npy_path} ({full_embs.shape}) in {duration:.1f}s")
    return manifest


def ensure_all_labse_embeddings() -> dict[str, dict[str, Any]]:
    split_infos = verify_approved_splits()
    all_valid = True
    manifests: dict[str, dict[str, Any]] = {}
    for s in ("train", "validation", "test"):
        ok, man = is_valid_cache(s, split_infos[s], CACHE_DIR)
        if not ok:
            all_valid = False
        else:
            manifests[s] = man  # type: ignore[assignment]

    if all_valid:
        print("All 3 LaBSE split caches verified and valid.")
        return manifests

    device = _select_device()
    print(f"Loading frozen {ENCODER_MODEL_ID} (rev={PINNED_REVISION}) on device={device}...")
    encoder = SentenceTransformer(
        ENCODER_MODEL_ID,
        device=device,
        revision=PINNED_REVISION,
        local_files_only=True,
    )
    encoder.max_seq_length = MAX_SEQ_LENGTH
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    for s in ("train", "validation", "test"):
        manifests[s] = encode_split_resumable(encoder, s, split_infos[s], device, CACHE_DIR)
    return manifests


if __name__ == "__main__":
    ensure_all_labse_embeddings()
