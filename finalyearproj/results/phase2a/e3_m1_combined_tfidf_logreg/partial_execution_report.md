# E3 Model 1 — Partial Execution Report (Hard Deadline Stop)

- **Start time:** 2026-12-27 10:48:26 AM IST (`05:18:26Z`)
- **Hard stop time:** 2026-12-27 11:58:26 AM IST (`06:28:26Z`)
- **Total elapsed time:** 70 minutes 00 seconds (`task-1114` cancelled; zero orphaned Python processes verified via `pgrep`)
- **Note:** Test evaluation (`Step 6`), subgroup analysis (`Step 7`), paired comparisons (`Step 8`), and frontend updates were **not** executed and are **not** reported as completed results.

## 1. Completed vs. Unfinished Configurations (23 / 32 Logged Before Stop)

### Experiment A — Ingredients-Only (`136,962` features) — **8 / 8 Validation Logged**
| C | class_weight | Converged | Iters | Val Exact Acc | Val Macro-F1 |
|---:|---|---|---:|---:|---:|
| 0.01 | `None` | True | 23 | 40.30% | 0.3327 |
| 0.01 | `balanced` | True | 24 | 39.86% | 0.3837 |
| 0.1 | `None` | True | 24 | 47.35% | 0.4538 |
| 0.1 | `balanced` | True | 47 | 46.16% | 0.4602 |
| 1.0 | `None` | True | 79 | 51.17% | **0.5234** |
| 1.0 | `balanced` | **False** | 3000 | 49.52% | 0.4891 |
| 10.0 | `None` | True | 219 | 50.67% | 0.5181 |
| 10.0 | `balanced` | **False** | 3000 | 50.35% | 0.5108 |

### Experiment B — Product-Name-Only (`55,437` features) — **8 / 8 Validation Logged**
| C | class_weight | Converged | Iters | Val Exact Acc | Val Macro-F1 |
|---:|---|---|---:|---:|---:|
| 0.01 | `None` | True | 22 | 37.84% | 0.2933 |
| 0.01 | `balanced` | True | 22 | 41.74% | 0.4106 |
| 0.1 | `None` | True | 23 | 46.37% | 0.4420 |
| 0.1 | `balanced` | True | 50 | 46.73% | 0.4700 |
| 1.0 | `None` | True | 27 | 49.72% | **0.5013** |
| 1.0 | `balanced` | **False** | 3000 | 49.44% | 0.4992 |
| 10.0 | `None` | True | 84 | 48.74% | 0.4966 |
| 10.0 | `balanced` | **False** | 3000 | 47.95% | 0.4829 |

### Experiment C1 — Separate Feature Blocks (`192,399` features) — **7 / 8 Validation Logged**
| C | class_weight | Converged | Iters | Val Exact Acc | Val Macro-F1 |
|---:|---|---|---:|---:|---:|
| 0.01 | `None` | True | 22 | 44.10% | 0.3686 |
| 0.01 | `balanced` | True | 25 | 44.74% | 0.4377 |
| 0.1 | `None` | True | 25 | 52.36% | 0.5213 |
| 0.1 | `balanced` | **False** | 3000 | 51.93% | 0.5230 |
| 1.0 | `None` | True | 147 | **54.73%** | **0.5591** |
| 1.0 | `balanced` | **False** | 3000 | 54.53% | 0.5565 |
| 10.0 | `None` | True | 324 | 53.78% | 0.5535 |
| 10.0 | `balanced` | *Unfinished* | — | — | — |

### Experiment C2 — Combined Single-String (`174,125` features) — **0 / 8 Grid Logged**
- Only Section 5b first-config probe completed (`C=0.01, None`: `5.66s`, 22 iters, converged=True). All 8 validation grid runs remain unfinished.

## 2. Bottleneck Diagnosis
Every `"balanced"` configuration at `C >= 1.0` (`A`, `B`, `C1`) — and even `C=0.1, balanced` on `C1` — hit `max_iter=1000`, triggered the `max_iter=3000` retry (`4,000` total SAGA iterations), still failed to converge, and consumed ~10–15 minutes each (~80%+ of the 70-minute budget), whereas **all 100% of `class_weight=None` runs across `A`, `B`, and `C1` converged in 22–324 iterations**.
