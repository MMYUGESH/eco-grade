"""Exact, near-duplicate, and ingredient-only duplicate detection (target-blind)."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn import set_config as sklearn_set_config
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


class UnionFind:
    """Deterministic path-compressed union-find over 0..n-1."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def group_labels(self, prefix: str) -> list[str]:
        roots = [self.find(i) for i in range(len(self.parent))]
        root_to_id: dict[int, str] = {}
        out: list[str] = []
        counter = 0
        for r in roots:
            if r not in root_to_id:
                root_to_id[r] = f"{prefix}_{counter:05d}"
                counter += 1
            out.append(root_to_id[r])
        return out


def _component_size_stats(labels: list[str]) -> dict[str, Any]:
    counts = Counter(labels)
    sizes = list(counts.values())
    n_gt1 = sum(1 for s in sizes if s > 1)
    rows_gt1 = sum(s for s in sizes if s > 1)
    n_gt50 = sum(1 for s in sizes if s > 50)
    rows_gt50 = sum(s for s in sizes if s > 50)
    hist = {
        "size_1": sum(1 for s in sizes if s == 1),
        "size_2_5": sum(1 for s in sizes if 2 <= s <= 5),
        "size_6_20": sum(1 for s in sizes if 6 <= s <= 20),
        "size_21_50": sum(1 for s in sizes if 21 <= s <= 50),
        "size_gt_50": n_gt50,
    }
    return {
        "num_groups": len(counts),
        "groups_size_gt_1": int(n_gt1),
        "rows_in_groups_gt_1": int(rows_gt1),
        "groups_size_gt_50": int(n_gt50),
        "rows_in_groups_gt_50": int(rows_gt50),
        "max_group_size": int(max(sizes)) if sizes else 0,
        "top_10_sizes": sorted(sizes, reverse=True)[:10],
        "histogram": hist,
    }


def _collect_radius_pairs(
    X: csr_matrix,
    radius: float,
    chunk_size: int,
    rep_name: str,
) -> dict[tuple[int, int], set[str]]:
    """Exhaustive cosine-radius candidate retrieval on L2-normalized sparse matrix X."""
    n = X.shape[0]
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(X)
    pairs: dict[tuple[int, int], set[str]] = defaultdict(set)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        _, nbrs_list = nn.radius_neighbors(X[start:end], radius=radius, return_distance=True)
        for local_i, nbrs in enumerate(nbrs_list):
            i = start + local_i
            for j in nbrs:
                j_int = int(j)
                if i < j_int:
                    pairs[(i, j_int)].add(rep_name)
    return pairs


def _sparse_pair_cosine(X: csr_matrix, idx_i: np.ndarray, idx_j: np.ndarray, batch_size: int = 100_000) -> np.ndarray:
    """Exact cosine similarity for L2-normalized rows (dot product in batches)."""
    n = len(idx_i)
    sims = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        prod = X[idx_i[start:end]].multiply(X[idx_j[start:end]]).sum(axis=1)
        sims[start:end] = np.asarray(prod, dtype=np.float32).ravel()
    return np.clip(sims, 0.0, 1.0)


def _export_oversized_components(
    df: pd.DataFrame,
    group_cols_to_check: list[tuple[str, str]],
    threshold: int,
    out_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Export all members of components exceeding `threshold` records plus 3 representative examples."""
    export_rows: list[dict[str, Any]] = []
    summaries: dict[str, list[dict[str, Any]]] = {}

    for g_name, g_col in group_cols_to_check:
        vc = df[g_col].value_counts()
        oversized_ids = vc[vc > threshold].index.tolist()
        g_summaries: list[dict[str, Any]] = []
        for gid in oversized_ids:
            sub = df[df[g_col] == gid]
            examples = [
                {
                    "row_id": int(r["row_id"]),
                    "code": str(r["code"]),
                    "product_name": str(r["product_name_normalized"])[:120],
                    "ingredients": str(r["ingredients_normalized"])[:150],
                    "packaging": str(r["packaging_normalized"])[:80],
                }
                for r in sub.head(3).to_dict(orient="records")
            ]
            g_summaries.append({
                "group_id": str(gid),
                "size": int(len(sub)),
                "representative_examples": examples,
            })
            for r in sub.to_dict(orient="records"):
                export_rows.append({
                    "grouping_level": g_name,
                    "group_id": str(gid),
                    "group_size": int(len(sub)),
                    "row_id": int(r["row_id"]),
                    "code": str(r["code"]),
                    "product_name_normalized": str(r["product_name_normalized"]),
                    "ingredients_normalized": str(r["ingredients_normalized"]),
                    "packaging_normalized": str(r["packaging_normalized"]),
                })
        summaries[g_name] = g_summaries

    cols = [
        "grouping_level",
        "group_id",
        "group_size",
        "row_id",
        "code",
        "product_name_normalized",
        "ingredients_normalized",
        "packaging_normalized",
    ]
    pd.DataFrame(export_rows, columns=cols).to_csv(out_path, index=False)
    return summaries


def run_duplicate_detection(
    df: pd.DataFrame,
    dup_cfg: dict[str, Any],
    audit_dir: Path,
    *,
    random_seed: int = 42,
    legacy_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build exact, near-duplicate (0.85/0.90/0.95), ingredient-only, and primary group IDs."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    out = df.copy().reset_index(drop=True)

    # A. Exact duplicate groups (code OR exact normalized key triple)
    uf_exact = UnionFind(n)
    code_first: dict[str, int] = {}
    key3_first: dict[tuple[str, str, str], int] = {}
    for pos, r in enumerate(out.to_dict(orient="records")):
        c = str(r["code"]).strip()
        if c:
            if c in code_first:
                uf_exact.union(pos, code_first[c])
            else:
                code_first[c] = pos
        k3 = (str(r["product_name_key"]), str(r["ingredients_key"]), str(r["packaging_key"]))
        if all(k3):
            if k3 in key3_first:
                uf_exact.union(pos, key3_first[k3])
            else:
                key3_first[k3] = pos
    exact_labels = uf_exact.group_labels("EXACT")
    out["exact_dup_group_id"] = exact_labels

    # B. Sparse TF-IDF representations (fit on all records prior to split; grouping only, never saved as features)
    sklearn_set_config(working_memory=int(dup_cfg.get("working_memory_mb", 1024)))
    combined_texts = (
        out["product_name_key"].fillna("")
        + " || "
        + out["ingredients_key"].fillna("")
        + " || "
        + out["packaging_key"].fillna("")
    ).tolist()
    name_texts = out["product_name_key"].fillna("").tolist()
    ing_texts = out["ingredients_key"].fillna("").tolist()
    pkg_texts = out["packaging_key"].fillna("").tolist()

    vec_comb_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=300_000,
        sublinear_tf=True, dtype=np.float32,
    )
    vec_comb_word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\b\w+\b",
        sublinear_tf=True, dtype=np.float32,
    )
    vec_name_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True, dtype=np.float32,
    )
    vec_ing_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True, dtype=np.float32,
    )
    vec_pkg_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True, dtype=np.float32,
    )

    X_comb_char = vec_comb_char.fit_transform(combined_texts)
    X_comb_word = vec_comb_word.fit_transform(combined_texts)
    X_name_char = vec_name_char.fit_transform(name_texts)
    X_ing_char = vec_ing_char.fit_transform(ing_texts)
    X_pkg_char = vec_pkg_char.fit_transform(pkg_texts)

    radius = float(dup_cfg.get("radius_cutoff", 0.20))
    chunk_size = int(dup_cfg.get("chunk_size", 5000))

    pairs_char = _collect_radius_pairs(X_comb_char, radius=radius, chunk_size=chunk_size, rep_name="combined_char")
    pairs_word = _collect_radius_pairs(X_comb_word, radius=radius, chunk_size=chunk_size, rep_name="combined_word")

    merged_pairs: dict[tuple[int, int], set[str]] = defaultdict(set)
    for k, reps in pairs_char.items():
        merged_pairs[k].update(reps)
    for k, reps in pairs_word.items():
        merged_pairs[k].update(reps)

    if merged_pairs:
        pair_keys = sorted(merged_pairs.keys())
        idx_i = np.array([p[0] for p in pair_keys], dtype=np.int32)
        idx_j = np.array([p[1] for p in pair_keys], dtype=np.int32)
        sim_comb_char = _sparse_pair_cosine(X_comb_char, idx_i, idx_j)
        sim_comb_word = _sparse_pair_cosine(X_comb_word, idx_i, idx_j)
        sim_name_char = _sparse_pair_cosine(X_name_char, idx_i, idx_j)
        sim_ing_char = _sparse_pair_cosine(X_ing_char, idx_i, idx_j)
        sim_pkg_char = _sparse_pair_cosine(X_pkg_char, idx_i, idx_j)
        source_reps = ["|".join(sorted(merged_pairs[p])) for p in pair_keys]
    else:
        idx_i = np.array([], dtype=np.int32)
        idx_j = np.array([], dtype=np.int32)
        sim_comb_char = np.array([], dtype=np.float32)
        sim_comb_word = np.array([], dtype=np.float32)
        sim_name_char = np.array([], dtype=np.float32)
        sim_ing_char = np.array([], dtype=np.float32)
        sim_pkg_char = np.array([], dtype=np.float32)
        source_reps = []

    ing_guard_thresh = float(dup_cfg.get("ingredients_char_guard", 0.80))
    pkg_guard_thresh = float(dup_cfg.get("packaging_char_guard", 0.50))
    passes_guards = (sim_ing_char >= ing_guard_thresh) & (sim_pkg_char >= pkg_guard_thresh)

    codes_arr = out["code"].astype(str).values
    row_ids_arr = out["row_id"].astype(np.int64).values

    pairs_df = pd.DataFrame({
        "i": idx_i,
        "j": idx_j,
        "row_id_i": row_ids_arr[idx_i] if len(idx_i) else np.array([], dtype=np.int64),
        "row_id_j": row_ids_arr[idx_j] if len(idx_j) else np.array([], dtype=np.int64),
        "code_i": codes_arr[idx_i] if len(idx_i) else np.array([], dtype=object),
        "code_j": codes_arr[idx_j] if len(idx_j) else np.array([], dtype=object),
        "combined_char_sim": sim_comb_char,
        "combined_word_sim": sim_comb_word,
        "name_char_sim": sim_name_char,
        "ingredients_char_sim": sim_ing_char,
        "packaging_char_sim": sim_pkg_char,
        "source_representation": source_reps,
        "passed_field_guards": passes_guards,
    })
    pairs_df.to_parquet(audit_dir / "near_duplicate_pairs.parquet", index=False)

    # Candidate counts by representation & guards at 0.85, 0.90, 0.95
    pair_counts_by_threshold: dict[str, dict[str, int]] = {}
    for t in (0.85, 0.90, 0.95):
        m_char = sim_comb_char >= t
        m_word = sim_comb_word >= t
        m_op = m_char & passes_guards
        m_guard_fail = m_char & (~passes_guards)
        pair_counts_by_threshold[f"{t:.2f}"] = {
            "combined_char_ge_t": int(m_char.sum()),
            "combined_word_ge_t": int(m_word.sum()),
            "operational_edges_passing_guards": int(m_op.sum()),
            "combined_char_rejected_by_field_guards": int(m_guard_fail.sum()),
        }

    # Build near-dup component IDs at 0.85, 0.90, 0.95 (exact union operational edges)
    threshold_to_col = {0.85: "near_dup_group_id_085", 0.90: "near_dup_group_id_090", 0.95: "near_dup_group_id_095"}
    uf_by_t: dict[float, UnionFind] = {}
    for t, col_name in threshold_to_col.items():
        uf = UnionFind(n)
        # Union exact groups first
        for _, grp_idx in out.groupby("exact_dup_group_id").groups.items():
            g_list = list(grp_idx)
            for pos in g_list[1:]:
                uf.union(g_list[0], pos)
        # Union operational near-dup edges
        edge_mask = (sim_comb_char >= t) & passes_guards
        for p_i, p_j in zip(idx_i[edge_mask], idx_j[edge_mask]):
            uf.union(int(p_i), int(p_j))
        uf_by_t[t] = uf
        out[col_name] = uf.group_labels(f"ND{int(round(t * 100))}")

    # C. Ingredient-only duplicate groups (identical non-empty ingredients_key)
    ing_key_to_id: dict[str, str] = {}
    ing_group_ids: list[str] = []
    ing_singleton_counter = 0
    for k in out["ingredients_key"].tolist():
        if not k:
            ing_group_ids.append(f"ING_EMPTY_{ing_singleton_counter:05d}")
            ing_singleton_counter += 1
        else:
            if k not in ing_key_to_id:
                ing_key_to_id[k] = f"ING_{len(ing_key_to_id):05d}"
            ing_group_ids.append(ing_key_to_id[k])
    out["ingredient_group_id"] = ing_group_ids

    # Primary group ID (Approval item C): union of exact_dup_group_id, near_dup_095 edges, and identical non-empty ingredients_key
    uf_primary = UnionFind(n)
    for col in ("exact_dup_group_id", "near_dup_group_id_095", "ingredient_group_id"):
        for _, grp_idx in out.groupby(col).groups.items():
            if len(grp_idx) > 1:
                g_list = list(grp_idx)
                for pos in g_list[1:]:
                    uf_primary.union(g_list[0], pos)
    out["primary_group_id"] = uf_primary.group_labels("PRI")

    # Ingredient-only conflict statistics & legacy cross-split overlap
    ing_groups_gt1 = out.groupby("ingredient_group_id").filter(lambda g: len(g) > 1)
    ing_nunique_grades = out.groupby("ingredient_group_id")["environmental_score_grade"].nunique()
    conflicting_ing_ids = sorted(ing_nunique_grades[ing_nunique_grades > 1].index.tolist())
    n_ing_groups_gt1 = int((out.groupby("ingredient_group_id").size() > 1).sum())

    # Export up to 50 seeded conflicting ingredient groups
    rng = np.random.default_rng(random_seed)
    sampled_conflict_ids = list(
        rng.choice(conflicting_ing_ids, size=min(50, len(conflicting_ing_ids)), replace=False)
    ) if conflicting_ing_ids else []
    ing_conf_rows = out[out["ingredient_group_id"].isin(sampled_conflict_ids)][
        ["ingredient_group_id", "row_id", "code", "product_name_normalized", "ingredients_normalized", "packaging_normalized", "environmental_score_grade"]
    ].sort_values(["ingredient_group_id", "row_id"])
    ing_conf_rows.to_csv(audit_dir / "ingredient_conflict_examples.csv", index=False)

    legacy_ing_overlap = {}
    if legacy_df is not None and "legacy_split" in out.columns:
        tr_k = set(out.loc[out["legacy_split"] == "train", "ingredients_key"]) - {""}
        va_k = set(out.loc[out["legacy_split"] == "val", "ingredients_key"]) - {""}
        legacy_ing_overlap = {
            "val_in_train_rows": int(out.loc[out["legacy_split"] == "val", "ingredients_key"].isin(tr_k).sum()),
            "test_in_train_rows": int(out.loc[out["legacy_split"] == "test", "ingredients_key"].isin(tr_k).sum()),
            "test_in_val_rows": int(out.loc[out["legacy_split"] == "test", "ingredients_key"].isin(va_k).sum()),
        }

    # Export oversized components (>50 records)
    oversized_thresh = int(dup_cfg.get("oversized_component_threshold", 50))
    oversized_summary = _export_oversized_components(
        out,
        [
            ("near_dup_085", "near_dup_group_id_085"),
            ("near_dup_090", "near_dup_group_id_090"),
            ("near_dup_095", "near_dup_group_id_095"),
            ("ingredient_group", "ingredient_group_id"),
            ("primary_group", "primary_group_id"),
        ],
        oversized_thresh,
        audit_dir / "oversized_components.csv",
    )

    # Export near-duplicate human review sample: 50 pairs >= 0.90, 50 pairs in [0.80, 0.90)
    high_mask = sim_comb_char >= 0.90
    mid_mask = (sim_comb_char >= 0.80) & (sim_comb_char < 0.90)
    high_indices = np.where(high_mask)[0]
    mid_indices = np.where(mid_mask)[0]
    n_high = min(int(dup_cfg.get("review_sample_high_n", 50)), len(high_indices))
    n_mid = min(int(dup_cfg.get("review_sample_mid_n", 50)), len(mid_indices))
    sel_high = rng.choice(high_indices, size=n_high, replace=False) if n_high else np.array([], dtype=int)
    sel_mid = rng.choice(mid_indices, size=n_mid, replace=False) if n_mid else np.array([], dtype=int)

    review_rows: list[dict[str, Any]] = []
    for band_name, sel_arr in [("ge_0.90", sel_high), ("0.80_to_0.90", sel_mid)]:
        for p_idx in sorted(sel_arr.tolist()):
            ii = int(idx_i[p_idx])
            jj = int(idx_j[p_idx])
            ri, rj = out.iloc[ii], out.iloc[jj]
            review_rows.append({
                "similarity_band": band_name,
                "row_id_i": int(ri["row_id"]),
                "row_id_j": int(rj["row_id"]),
                "code_i": str(ri["code"]),
                "code_j": str(rj["code"]),
                "product_name_i": str(ri["product_name_normalized"]),
                "product_name_j": str(rj["product_name_normalized"]),
                "ingredients_i": str(ri["ingredients_normalized"]),
                "ingredients_j": str(rj["ingredients_normalized"]),
                "packaging_i": str(ri["packaging_normalized"]),
                "packaging_j": str(rj["packaging_normalized"]),
                "combined_char_sim": round(float(sim_comb_char[p_idx]), 6),
                "combined_word_sim": round(float(sim_comb_word[p_idx]), 6),
                "name_char_sim": round(float(sim_name_char[p_idx]), 6),
                "ingredients_char_sim": round(float(sim_ing_char[p_idx]), 6),
                "packaging_char_sim": round(float(sim_pkg_char[p_idx]), 6),
                "source_representation": source_reps[p_idx],
                "passed_field_guards": bool(passes_guards[p_idx]),
                "near_dup_group_id_090_i": str(ri["near_dup_group_id_090"]),
                "near_dup_group_id_090_j": str(rj["near_dup_group_id_090"]),
                "near_dup_group_id_095_i": str(ri["near_dup_group_id_095"]),
                "near_dup_group_id_095_j": str(rj["near_dup_group_id_095"]),
                "primary_group_id_i": str(ri["primary_group_id"]),
                "primary_group_id_j": str(rj["primary_group_id"]),
                "requires_human_review": True,
                "human_annotation": "",
            })
    pd.DataFrame(review_rows).to_csv(audit_dir / "near_duplicate_review_sample.csv", index=False)

    summary = {
        "methodology": {
            "candidate_generation": (
                "Exact sparse brute-force radius_neighbors (metric='cosine', radius=0.20, chunk_size=5000) "
                "on L2-normalized combined_char (char_wb 3-5, min_df=2, max_features=300k) and combined_word (1-2, min_df=2)."
            ),
            "exhaustiveness_note": (
                "Exhaustive for all pairs with cosine >= 0.80 WITHIN combined_char and combined_word TF-IDF representations; "
                "does NOT claim exhaustive discovery of all human semantic duplicates."
            ),
            "operational_edge_rule": (
                f"combined_char >= t AND ingredients_char >= {ing_guard_thresh} AND packaging_char >= {pkg_guard_thresh}"
            ),
            "vectorizer_leakage_note": (
                "TF-IDF vectorizers were fit on all 45,502 records prior to splitting solely for target-blind duplicate grouping, "
                "are NOT saved as model artifacts, and are NEVER used as predictive features."
            ),
            "primary_group_rule": (
                "primary_group_id = union(exact_dup_group_id, near_dup_095 operational edges, identical non-empty ingredients_key)"
            ),
        },
        "exact_groups": _component_size_stats(out["exact_dup_group_id"].tolist()),
        "near_duplicate_pairs": {
            "total_candidate_pairs_ge_080": int(len(pairs_df)),
            "by_threshold": pair_counts_by_threshold,
        },
        "near_duplicate_components": {
            "0.85": _component_size_stats(out["near_dup_group_id_085"].tolist()),
            "0.90": _component_size_stats(out["near_dup_group_id_090"].tolist()),
            "0.95": _component_size_stats(out["near_dup_group_id_095"].tolist()),
        },
        "ingredient_only_groups": {
            **_component_size_stats(out["ingredient_group_id"].tolist()),
            "conflicting_grade_groups_count": len(conflicting_ing_ids),
            "conflicting_grade_fraction_of_multi_groups": (
                round(len(conflicting_ing_ids) / n_ing_groups_gt1, 4) if n_ing_groups_gt1 else 0.0
            ),
            "legacy_cross_split_overlap": legacy_ing_overlap,
        },
        "primary_groups": _component_size_stats(out["primary_group_id"].tolist()),
        "oversized_components_gt_50": oversized_summary,
        "review_sample": {
            "path": str(audit_dir / "near_duplicate_review_sample.csv"),
            "ge_0_90_count": int(n_high),
            "0_80_to_0_90_count": int(n_mid),
            "requires_human_review": True,
        },
    }
    return out, summary
