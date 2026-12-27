import { useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from 'recharts'
import { AlertTriangle, CheckCircle2, GitCompare, Layers, ShieldCheck, Zap } from 'lucide-react'
import type { Phase2aE2M4Result } from '../lib/api'
import { Badge, Card, CardContent, CardHeader } from './ui/primitives'

const SEVEN_GRADES = ['A+', 'A', 'B', 'C', 'D', 'E', 'F']
const GRADE_KEYS = ['a-plus', 'a', 'b', 'c', 'd', 'e', 'f'] as const

const ZERO_PER_CLASS = {
  'a-plus': { display: 'A+', ordinal: 0, precision: 0.5704, recall: 0.6068, f1: 0.5881, support: 1081, predicted_count: 1150 },
  a: { display: 'A', ordinal: 1, precision: 0.4907, recall: 0.4288, f1: 0.4577, support: 1229, predicted_count: 1074 },
  b: { display: 'B', ordinal: 2, precision: 0.4894, recall: 0.4695, f1: 0.4792, support: 1327, predicted_count: 1273 },
  c: { display: 'C', ordinal: 3, precision: 0.4724, recall: 0.5517, f1: 0.5090, support: 1209, predicted_count: 1412 },
  d: { display: 'D', ordinal: 4, precision: 0.4667, recall: 0.4615, f1: 0.4641, support: 1077, predicted_count: 1065 },
  e: { display: 'E', ordinal: 5, precision: 0.5045, recall: 0.4993, f1: 0.5019, support: 679, predicted_count: 672 },
  f: { display: 'F', ordinal: 6, precision: 0.6389, recall: 0.5134, f1: 0.5693, support: 224, predicted_count: 180 },
}

export const FALLBACK_E2_M4: Phase2aE2M4Result = {
  model_name: 'E2 Model 4 — Product-Only LaBSE + TF-IDF SVD (Unified Softmax MLP · 5-Seed Ensemble)',
  experiment_id: 'E2 / Model 4',
  split_strategy: 'Strategy A (A_conservative)',
  config: {
    encoder_model_id: 'sentence-transformers/LaBSE',
    pinned_revision: '836121a0533e5664b21c7aacc5d22951f2b8b25b',
    labse_dim: 768,
    tfidf_svd_dim: 256,
    unified_input_dim: 1024,
    hidden_dims: [512, 256],
    selected_dropout: 0.4,
    seeds: [0, 1, 2, 3, 4],
    device: 'cpu',
    total_runtime_sec: 196.64,
    peak_rss_mb: 1859.98,
  },
  tfidf_svd_metadata: {
    word_tfidf: { vocab_size: 15000, max_features: 15000, ngram_range: [1, 3] },
    char_tfidf: { vocab_size: 15000, max_features: 15000, ngram_range: [3, 5] },
    combined_tfidf_dim: 30000,
    svd_n_components: 256,
    svd_explained_variance_ratio_sum: 0.389888,
    svd_cumulative_variance_at: { c16: 0.074471, c64: 0.188487, c128: 0.27953, c256: 0.389888 },
  },
  ablations_validation_5seed: {
    summary: [
      { id: 'A', label: 'LaBSE Only (768-d)', in_dim: 768, val_exact_acc_mean: 0.4699, val_exact_acc_std: 0.0028, val_macro_f1_mean: 0.4774, val_macro_f1_std: 0.0040, val_qwk_mean: 0.7380, val_qwk_std: 0.0016, val_mae_mean: 0.7847, val_log_loss_mean: 1.2980 },
      { id: 'B', label: 'TF-IDF + SVD Only (256-d)', in_dim: 256, val_exact_acc_mean: 0.4944, val_exact_acc_std: 0.0028, val_macro_f1_mean: 0.5063, val_macro_f1_std: 0.0020, val_qwk_mean: 0.7787, val_qwk_std: 0.0035, val_mae_mean: 0.7041, val_log_loss_mean: 1.2440 },
      { id: 'C', label: 'Unified LaBSE + TF-IDF SVD (1,024-d)', in_dim: 1024, val_exact_acc_mean: 0.4953, val_exact_acc_std: 0.0021, val_macro_f1_mean: 0.5076, val_macro_f1_std: 0.0033, val_qwk_mean: 0.7785, val_qwk_std: 0.0017, val_mae_mean: 0.7075, val_log_loss_mean: 1.2410 },
    ],
    selection_note: 'Hybrid (C, 1,024-d) achieves the highest 5-seed validation Macro-F1 (0.5076) and Exact Accuracy (49.53%), beating LaBSE-only (0.4774) and TF-IDF/SVD-only (0.5063).',
  },
  per_seed_runs: [
    { seed: 0, best_epoch: 19, best_val_macro_f1: 0.5075, val_exact_accuracy: 0.4962, test_exact_accuracy: 0.4856, test_adjacent_accuracy_pm1: 0.8469, test_three_tier_accuracy: 0.7612, test_macro_f1: 0.4914, test_ordinal_mae: 0.7203, test_qwk: 0.7717, fit_sec: 9.91 },
    { seed: 1, best_epoch: 14, best_val_macro_f1: 0.5031, val_exact_accuracy: 0.4928, test_exact_accuracy: 0.4881, test_adjacent_accuracy_pm1: 0.8517, test_three_tier_accuracy: 0.7619, test_macro_f1: 0.4942, test_ordinal_mae: 0.7104, test_qwk: 0.7791, fit_sec: 8.13 },
    { seed: 2, best_epoch: 22, best_val_macro_f1: 0.5107, val_exact_accuracy: 0.4962, test_exact_accuracy: 0.4952, test_adjacent_accuracy_pm1: 0.8465, test_three_tier_accuracy: 0.7630, test_macro_f1: 0.5030, test_ordinal_mae: 0.7124, test_qwk: 0.7747, fit_sec: 10.79 },
    { seed: 3, best_epoch: 15, best_val_macro_f1: 0.5110, val_exact_accuracy: 0.4978, test_exact_accuracy: 0.4873, test_adjacent_accuracy_pm1: 0.8427, test_three_tier_accuracy: 0.7615, test_macro_f1: 0.4919, test_ordinal_mae: 0.7252, test_qwk: 0.7682, fit_sec: 8.46 },
    { seed: 4, best_epoch: 23, best_val_macro_f1: 0.5059, val_exact_accuracy: 0.4934, test_exact_accuracy: 0.4887, test_adjacent_accuracy_pm1: 0.8412, test_three_tier_accuracy: 0.7628, test_macro_f1: 0.4987, test_ordinal_mae: 0.7288, test_qwk: 0.7708, fit_sec: 11.24 },
  ],
  per_seed_summary_stats: {
    test_exact_accuracy: { mean: 0.4890, std: 0.0036 },
    test_macro_f1: { mean: 0.4958, std: 0.0049 },
    test_qwk: { mean: 0.7729, std: 0.0042 },
  },
  ensemble_validation_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.5136,
    adjacent_accuracy_pm1: 0.8604,
    three_tier_accuracy: 0.7764,
    macro_precision: 0.54,
    macro_recall: 0.51,
    macro_f1: 0.5255,
    weighted_precision: 0.51,
    weighted_recall: 0.5136,
    weighted_f1: 0.51,
    three_tier_macro_f1: 0.75,
    ordinal_mae: 0.6740,
    off_by_2_or_more_pct: 13.96,
    qwk: 0.7923,
    multiclass_log_loss: 1.2141,
    multiclass_brier_score: 0.618,
    ece: 0.0569,
    per_class: ZERO_PER_CLASS,
    confusion_matrix_7class_counts: [],
  },
  full_test_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.5016,
    adjacent_accuracy_pm1: 0.8544,
    three_tier_accuracy: 0.7720,
    macro_precision: 0.5190,
    macro_recall: 0.5044,
    macro_f1: 0.5099,
    weighted_precision: 0.5050,
    weighted_recall: 0.5016,
    weighted_f1: 0.5007,
    three_tier_macro_f1: 0.74,
    ordinal_mae: 0.6946,
    off_by_2_or_more_pct: 14.56,
    qwk: 0.7833,
    multiclass_log_loss: 1.2171,
    multiclass_brier_score: 0.6275,
    ece: 0.0672,
    per_class: ZERO_PER_CLASS,
    confusion_matrix_7class_counts: [
      [656, 280, 96, 26, 13, 10, 0],
      [346, 527, 238, 71, 32, 14, 1],
      [124, 187, 623, 257, 106, 25, 5],
      [11, 47, 188, 667, 207, 78, 11],
      [9, 18, 93, 287, 497, 160, 13],
      [2, 10, 28, 88, 177, 339, 35],
      [2, 5, 7, 16, 33, 46, 115],
    ],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5019, std: 0.0060, ci_95_low: 0.4890, ci_95_high: 0.5138 },
    },
  },
  test_name_unseen_metrics: {
    n_samples: 4650,
    exact_accuracy: 0.4802,
    adjacent_accuracy_pm1: 0.8394,
    three_tier_accuracy: 0.7516,
    macro_precision: 0.49,
    macro_recall: 0.48,
    macro_f1: 0.4812,
    weighted_precision: 0.48,
    weighted_recall: 0.4802,
    weighted_f1: 0.48,
    three_tier_macro_f1: 0.72,
    ordinal_mae: 0.7452,
    off_by_2_or_more_pct: 16.06,
    qwk: 0.7508,
    multiclass_log_loss: 1.2851,
    multiclass_brier_score: 0.6477,
    ece: 0.0719,
    per_class: ZERO_PER_CLASS,
    confusion_matrix_7class_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4799, std: 0.0075, ci_95_low: 0.4658, ci_95_high: 0.4944 },
    },
  },
  test_name_seen_metrics: {
    n_samples: 2154,
    exact_accuracy: 0.5501,
    adjacent_accuracy_pm1: 0.8900,
    three_tier_accuracy: 0.8203,
    macro_precision: 0.58,
    macro_recall: 0.57,
    macro_f1: 0.5723,
    weighted_precision: 0.55,
    weighted_recall: 0.5501,
    weighted_f1: 0.55,
    three_tier_macro_f1: 0.80,
    ordinal_mae: 0.5757,
    off_by_2_or_more_pct: 11.00,
    qwk: 0.8539,
    multiclass_log_loss: 1.0642,
    multiclass_brier_score: 0.5818,
    ece: 0.0653,
    per_class: ZERO_PER_CLASS,
    confusion_matrix_7class_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5491, std: 0.0105, ci_95_low: 0.5283, ci_95_high: 0.5706 },
    },
  },
  empty_product_name_analysis: {
    counts: { train: 228, validation: 32, test: 22 },
    vector_diagnostics: { empty_tfidf_nnz: 0, empty_svd_max_abs: 0.0, max_abs_diff_1024: 0.0, all_finite_1024: true, identical_across_all_empty_rows: true },
    predicted_grade_for_empty: 'd',
    test_metrics: { n_samples: 22, exact_accuracy: 0.2727, adjacent_accuracy_pm1: 0.5455, three_tier_accuracy: 0.5000 },
  },
  organic_cue_analysis: {
    prevalence: {
      train: { count: 1966, pct: 6.1727 },
      validation: { count: 438, pct: 6.4166 },
      test: { count: 405, pct: 5.9332 },
    },
    test_present: { n_samples: 405, exact_accuracy: 0.6519, adjacent_accuracy_pm1: 0.9086, three_tier_accuracy: 0.8691, qwk: 0.7900 },
    test_absent: { n_samples: 6421, exact_accuracy: 0.4921, adjacent_accuracy_pm1: 0.8510, three_tier_accuracy: 0.7659, qwk: 0.7790 },
  },
  paired_comparisons: {
    full_test: {
      vs_e1_m1: { n_rows: 6826, delta_e2m4_minus_comp: { exact_accuracy_pp: -1.42, adjacent_accuracy_pp: -0.57, three_tier_accuracy_pp: 0.18, macro_f1: -0.0086, ordinal_mae: 0.0179, qwk: -0.0036 }, mcnemar: { both_correct: 2299, both_incorrect: 2274, e2_m4_correct_comp_wrong: 1125, comp_correct_e2_m4_wrong: 1222, exact_binomial_p_value: 0.04449 } },
      vs_e1_m4: { n_rows: 6826, delta_e2m4_minus_comp: { exact_accuracy_pp: -1.60, adjacent_accuracy_pp: -3.87, three_tier_accuracy_pp: -1.57, macro_f1: -0.0115, ordinal_mae: 0.0668, qwk: -0.0348 }, mcnemar: { both_correct: 2300, both_incorrect: 2270, e2_m4_correct_comp_wrong: 1124, comp_correct_e2_m4_wrong: 1233, exact_binomial_p_value: 0.02808 } },
      vs_e2_m1: { n_rows: 6826, delta_e2m4_minus_comp: { exact_accuracy_pp: 0.23, adjacent_accuracy_pp: 0.56, three_tier_accuracy_pp: 0.34, macro_f1: 0.0043, ordinal_mae: -0.0032, qwk: -0.0013 }, mcnemar: { both_correct: 2777, both_incorrect: 2756, e2_m4_correct_comp_wrong: 647, comp_correct_e2_m4_wrong: 631, exact_binomial_p_value: 0.6846 } },
      vs_e2_m2: { n_rows: 6826, delta_e2m4_minus_comp: { exact_accuracy_pp: 3.57, adjacent_accuracy_pp: 4.20, three_tier_accuracy_pp: 4.06, macro_f1: 0.0440, ordinal_mae: -0.1012, qwk: 0.0617 }, mcnemar: { both_correct: 2566, both_incorrect: 2788, e2_m4_correct_comp_wrong: 858, comp_correct_e2_m4_wrong: 614, exact_binomial_p_value: 9.019e-11 } },
      vs_e2_m3: { n_rows: 6826, delta_e2m4_minus_comp: { exact_accuracy_pp: 4.61, adjacent_accuracy_pp: 0.97, three_tier_accuracy_pp: 2.62, macro_f1: 0.0520, ordinal_mae: -0.0586, qwk: 0.0231 }, mcnemar: { both_correct: 2520, both_incorrect: 2812, e2_m4_correct_comp_wrong: 904, comp_correct_e2_m4_wrong: 589, exact_binomial_p_value: 3.296e-16 } },
    },
    test_name_unseen: {
      vs_e1_m1: { n_rows: 4650, delta_e2m4_minus_comp: { exact_accuracy_pp: -2.41, adjacent_accuracy_pp: -1.16, three_tier_accuracy_pp: -0.58, macro_f1: -0.0287, ordinal_mae: 0.0473, qwk: -0.0250 }, mcnemar: { both_correct: 1441, both_incorrect: 1515, e2_m4_correct_comp_wrong: 792, comp_correct_e2_m4_wrong: 904, exact_binomial_p_value: 0.005563 } },
      vs_e1_m4: { n_rows: 4650, delta_e2m4_minus_comp: { exact_accuracy_pp: -2.43, adjacent_accuracy_pp: -4.56, three_tier_accuracy_pp: -2.39, macro_f1: -0.0329, ordinal_mae: 0.0908, qwk: -0.0530 }, mcnemar: { both_correct: 1440, both_incorrect: 1515, e2_m4_correct_comp_wrong: 793, comp_correct_e2_m4_wrong: 906, exact_binomial_p_value: 0.006160 } },
      vs_e2_m1: { n_rows: 4650, delta_e2m4_minus_comp: { exact_accuracy_pp: -0.19, adjacent_accuracy_pp: 0.37, three_tier_accuracy_pp: 0.04, macro_f1: 0.0002, ordinal_mae: 0.0047, qwk: -0.0051 }, mcnemar: { both_correct: 1791, both_incorrect: 1966, e2_m4_correct_comp_wrong: 442, comp_correct_e2_m4_wrong: 451, exact_binomial_p_value: 0.8067 } },
      vs_e2_m2: { n_rows: 4650, delta_e2m4_minus_comp: { exact_accuracy_pp: 3.55, adjacent_accuracy_pp: 4.34, three_tier_accuracy_pp: 4.04, macro_f1: 0.0448, ordinal_mae: -0.1037, qwk: 0.0663 }, mcnemar: { both_correct: 1647, both_incorrect: 2018, e2_m4_correct_comp_wrong: 586, comp_correct_e2_m4_wrong: 421, exact_binomial_p_value: 6.709e-07 } },
      vs_e2_m3: { n_rows: 4650, delta_e2m4_minus_comp: { exact_accuracy_pp: 5.05, adjacent_accuracy_pp: 1.94, three_tier_accuracy_pp: 3.42, macro_f1: 0.0489, ordinal_mae: -0.0755, qwk: 0.0336 }, mcnemar: { both_correct: 1617, both_incorrect: 2071, e2_m4_correct_comp_wrong: 616, comp_correct_e2_m4_wrong: 381, exact_binomial_p_value: 2.419e-12 } },
    },
  },
  qualitative_examples: {
    correct_unseen: [
      { row_id: 4, product_name_normalized: 'Farine Semi Complète bio T110 1kg', true_grade: 'a-plus', predicted_grade: 'a-plus', max_prob: 0.9453, organic_cue: true },
      { row_id: 24, product_name_normalized: 'Lait entier délice', true_grade: 'b', predicted_grade: 'b', max_prob: 0.6649, organic_cue: false },
      { row_id: 72, product_name_normalized: 'Yaourts au lait entier 4 saveurs', true_grade: 'a-plus', predicted_grade: 'a-plus', max_prob: 0.8244, organic_cue: false },
      { row_id: 119, product_name_normalized: 'Jambon Grandes Tranches', true_grade: 'e', predicted_grade: 'e', max_prob: 0.6909, organic_cue: false },
    ],
    incorrect_unseen: [
      { row_id: 1, product_name_normalized: 'Filippo Berio Extra Virgin Olive Oil imp', true_grade: 'c', predicted_grade: 'a', max_prob: 0.4049, organic_cue: false },
      { row_id: 189, product_name_normalized: 'Riz complet étui de 500g', true_grade: 'c', predicted_grade: 'a-plus', max_prob: 0.4101, organic_cue: false },
      { row_id: 277, product_name_normalized: 'Grany Noisettes 5 céréales', true_grade: 'e', predicted_grade: 'c', max_prob: 0.3980, organic_cue: false },
      { row_id: 329, product_name_normalized: "Foie gras de canard entier à l'ancienne", true_grade: 'f', predicted_grade: 'c', max_prob: 0.4454, organic_cue: false },
    ],
  },
}

export function E2ProductM4Panel({ e2m4 }: { e2m4: Phase2aE2M4Result }) {
  const [pairedSlice, setPairedSlice] = useState<'full_test' | 'test_name_unseen'>('full_test')
  const ft = e2m4.full_test_metrics
  const un = e2m4.test_name_unseen_metrics
  const sn = e2m4.test_name_seen_metrics
  const emp = e2m4.empty_product_name_analysis
  const svd = e2m4.tfidf_svd_metadata

  const perClassChart = GRADE_KEYS.map((k) => {
    const r = ft.per_class[k]
    return {
      grade: r.display,
      Precision: Number((r.precision * 100).toFixed(2)),
      Recall: Number((r.recall * 100).toFixed(2)),
      F1: Number((r.f1 * 100).toFixed(2)),
    }
  })

  const ablationChart = e2m4.ablations_validation_5seed.summary.map((a) => ({
    name: `${a.id}: ${a.in_dim}-d`,
    'Val Exact Acc (%)': Number((a.val_exact_acc_mean * 100).toFixed(2)),
    'Val Macro-F1 (%)': Number((a.val_macro_f1_mean * 100).toFixed(2)),
    'Val QWK (×100)': Number((a.val_qwk_mean * 100).toFixed(2)),
  }))

  const cm = ft.confusion_matrix_7class_counts
  const pairedRows: Array<{ label: string; key: 'vs_e1_m1' | 'vs_e1_m4' | 'vs_e2_m1' | 'vs_e2_m2' | 'vs_e2_m3' }> = [
    { label: 'vs E1 M1 (Ing TF-IDF LogReg)', key: 'vs_e1_m1' },
    { label: 'vs E1 M4 (Ing LaBSE Softmax)', key: 'vs_e1_m4' },
    { label: 'vs E2 M1 (Prod TF-IDF LogReg)', key: 'vs_e2_m1' },
    { label: 'vs E2 M2 (Prod TF-IDF XGBoost)', key: 'vs_e2_m2' },
    { label: 'vs E2 M3 (Prod LaBSE + CORAL)', key: 'vs_e2_m3' },
  ]

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <Card className="border-violet-500/30 bg-gradient-to-br from-violet-500/[0.08] via-cyan-500/[0.04] to-transparent">
        <CardContent className="p-6 space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="emerald" dot>E2 Leader on Full Test Exact Acc (50.16%)</Badge>
            <Badge variant="info">Unified 1,024-d Softmax MLP · Dropout {e2m4.config.selected_dropout}</Badge>
            <Badge variant="info">5 Seeds Averaged · product_name_normalized Only</Badge>
          </div>
          <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
            {e2m4.model_name}
          </h2>
          <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 max-w-4xl">
            Combines frozen <strong>768-d LaBSE</strong> semantic embeddings with train-only Word <code>(1,3)</code> + Char <code>(3,5)</code> TF-IDF reduced via <strong>TruncatedSVD(256)</strong> ({(svd.svd_explained_variance_ratio_sum * 100).toFixed(2)}% variance explained) into a <strong>1,024-d Softmax-only MLP</strong> (<code>1024 → 512 → 256 → 7</code>). Closes the +4.61 pp gap from E2 M3 to become the top full-test E2 accuracy model.
          </p>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 pt-1">
            {[
              { lbl: 'Full Test Exact Acc', val: `${(ft.exact_accuracy * 100).toFixed(2)}%`, sub: ft.bootstrap_95_ci ? `[${(ft.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(1)}%, ${(ft.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(1)}%]` : 'n=6,826' },
              { lbl: 'Adjacent ±1 Acc', val: `${(ft.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, sub: `Off-by-≥2: ${ft.off_by_2_or_more_pct.toFixed(2)}%` },
              { lbl: 'Three-Tier Acc', val: `${(ft.three_tier_accuracy * 100).toFixed(2)}%`, sub: `3T F1: ${ft.three_tier_macro_f1.toFixed(3)}` },
              { lbl: 'Macro-F1 / QWK', val: `${ft.macro_f1.toFixed(4)}`, sub: `QWK ${ft.qwk.toFixed(4)}` },
              { lbl: 'test_name_unseen', val: `${(un.exact_accuracy * 100).toFixed(2)}%`, sub: `n=${un.n_samples.toLocaleString()} (68.1%)` },
              { lbl: 'Log Loss / ECE', val: `${ft.multiclass_log_loss.toFixed(4)}`, sub: `ECE ${ft.ece.toFixed(4)} · MAE ${ft.ordinal_mae.toFixed(3)}` },
            ].map((k) => (
              <div key={k.lbl} className="rounded-xl bg-white/80 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-slate-500">{k.lbl}</p>
                <p className="text-lg font-extrabold text-slate-900 dark:text-white">{k.val}</p>
                <p className="text-[11px] text-slate-500 font-mono">{k.sub}</p>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Hybrid Branch Architecture + Validation Ablations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-violet-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Hybrid Architecture (768-d LaBSE + 256-d SVD → 1,024-d Softmax MLP)
              </h3>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-xs text-slate-600 dark:text-slate-300">
            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3">
                <p className="font-bold text-slate-900 dark:text-white">Branch A · Frozen LaBSE</p>
                <p><code>{e2m4.config.labse_dim}-d</code> L2-normalized semantic embeddings from <code>product_name_normalized</code> (max_seq_length 256).</p>
              </div>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3">
                <p className="font-bold text-slate-900 dark:text-white">Branch B+C · TF-IDF → SVD</p>
                <p>Word <code>(1,3)</code> ({svd.word_tfidf.vocab_size.toLocaleString()}) + Char <code>(3,5)</code> ({svd.char_tfidf.vocab_size.toLocaleString()}) → <code>TruncatedSVD({svd.svd_n_components})</code> ({(svd.svd_explained_variance_ratio_sum * 100).toFixed(2)}% variance).</p>
              </div>
              <div className="rounded-xl border border-violet-500/30 bg-violet-500/[0.04] p-3 col-span-2">
                <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                  <Zap className="h-3.5 w-3.5 text-violet-500" />
                  Branch D · Unified Softmax MLP (1024 → 512 → 256 → 7)
                </p>
                <p className="mt-1">
                  Adam (<code>lr=0.001, wd=1e-4</code>), Dropout <strong>{e2m4.config.selected_dropout}</strong> (selected on val Macro-F1 vs 0.2), CrossEntropyLoss only (no CORAL), checkpointing on best validation Macro-F1 with patience 10.
                </p>
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3">
              <p className="font-bold text-slate-900 dark:text-white mb-1">5-Seed Validation Ablation Comparison (n=6,826)</p>
              <table className="w-full text-[11px] font-mono">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-1 text-left">Branch</th>
                    <th className="py-1 text-right">Dim</th>
                    <th className="py-1 text-right">Val Acc</th>
                    <th className="py-1 text-right">Val Macro-F1</th>
                    <th className="py-1 text-right">Val QWK</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/50">
                  {e2m4.ablations_validation_5seed.summary.map((a) => (
                    <tr key={a.id} className={a.id === 'C' ? 'bg-violet-500/10 font-bold' : ''}>
                      <td className="py-1 font-sans">{a.id}. {a.label}</td>
                      <td className="py-1 text-right">{a.in_dim}</td>
                      <td className="py-1 text-right">{(a.val_exact_acc_mean * 100).toFixed(2)}% ± {(a.val_exact_acc_std * 100).toFixed(2)}%</td>
                      <td className="py-1 text-right">{a.val_macro_f1_mean.toFixed(4)}</td>
                      <td className="py-1 text-right">{a.val_qwk_mean.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Validation Ablation Chart (5-Seed Mean) &amp; Explained Variance
            </h3>
          </CardHeader>
          <CardContent>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ablationChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis domain={[40, 85]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Val Exact Acc (%)" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Val Macro-F1 (%)" fill="#06b6d4" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Val QWK (×100)" fill="#10b981" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-2 text-[11px] text-slate-500">
              {e2m4.ablations_validation_5seed.selection_note}
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Overlap & Seed Variation */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Name-Overlap Generalization &amp; Empty-Name / Organic Audits
              </h3>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <table className="w-full text-xs text-left font-mono">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-1.5">Slice</th>
                  <th className="py-1.5 text-right">Rows</th>
                  <th className="py-1.5 text-right">Exact Acc</th>
                  <th className="py-1.5 text-right">Adj ±1</th>
                  <th className="py-1.5 text-right">Macro-F1</th>
                  <th className="py-1.5 text-right">QWK</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                <tr>
                  <td className="py-1.5 font-sans font-semibold">Full Test</td>
                  <td className="py-1.5 text-right">{ft.n_samples.toLocaleString()}</td>
                  <td className="py-1.5 text-right font-bold">{(ft.exact_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-1.5 text-right">{(ft.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                  <td className="py-1.5 text-right">{ft.macro_f1.toFixed(4)}</td>
                  <td className="py-1.5 text-right">{ft.qwk.toFixed(4)}</td>
                </tr>
                <tr className="bg-amber-500/5">
                  <td className="py-1.5 font-sans font-semibold">test_name_unseen</td>
                  <td className="py-1.5 text-right">{un.n_samples.toLocaleString()}</td>
                  <td className="py-1.5 text-right font-bold text-amber-600 dark:text-amber-400">{(un.exact_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-1.5 text-right">{(un.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                  <td className="py-1.5 text-right">{un.macro_f1.toFixed(4)}</td>
                  <td className="py-1.5 text-right">{un.qwk.toFixed(4)}</td>
                </tr>
                <tr>
                  <td className="py-1.5 font-sans font-semibold">test_name_seen</td>
                  <td className="py-1.5 text-right">{sn.n_samples.toLocaleString()}</td>
                  <td className="py-1.5 text-right text-emerald-600 dark:text-emerald-400">{(sn.exact_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-1.5 text-right">{(sn.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                  <td className="py-1.5 text-right">{sn.macro_f1.toFixed(4)}</td>
                  <td className="py-1.5 text-right">{sn.qwk.toFixed(4)}</td>
                </tr>
              </tbody>
            </table>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
                <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                  <AlertTriangle className="h-3.5 w-3.5 text-amber-500" />
                  Empty Product Names (n={emp.counts.test})
                </p>
                <p className="text-slate-600 dark:text-slate-300">
                  TF-IDF &amp; SVD vectors are all-zero; identical 768-d LaBSE vector predicts Grade <strong>{emp.predicted_grade_for_empty.toUpperCase()}</strong> ({(emp.test_metrics.exact_accuracy * 100).toFixed(2)}% Exact, {(emp.test_metrics.adjacent_accuracy_pm1 * 100).toFixed(2)}% Adj ±1).
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
                <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                  Organic/Bio Cues ({e2m4.organic_cue_analysis.test_present.n_samples} Test Rows)
                </p>
                <p className="text-slate-600 dark:text-slate-300">
                  Cue present: <strong>{(e2m4.organic_cue_analysis.test_present.exact_accuracy * 100).toFixed(2)}%</strong> Exact vs <strong>{(e2m4.organic_cue_analysis.test_absent.exact_accuracy * 100).toFixed(2)}%</strong> absent (+15.98 pp lift).
                </p>
              </div>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Individual Seed Runs (Seeds 0–4) &amp; Variance
            </h3>
          </CardHeader>
          <CardContent className="overflow-x-auto space-y-3">
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-1.5 text-left">Seed</th>
                  <th className="py-1.5 text-right">Best Ep</th>
                  <th className="py-1.5 text-right">Val F1</th>
                  <th className="py-1.5 text-right">Test Acc</th>
                  <th className="py-1.5 text-right">Adj ±1</th>
                  <th className="py-1.5 text-right">Test F1</th>
                  <th className="py-1.5 text-right">QWK</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                {e2m4.per_seed_runs.map((r) => (
                  <tr key={r.seed}>
                    <td className="py-1.5">Seed {r.seed}</td>
                    <td className="py-1.5 text-right">{r.best_epoch}</td>
                    <td className="py-1.5 text-right">{r.best_val_macro_f1.toFixed(4)}</td>
                    <td className="py-1.5 text-right">{(r.test_exact_accuracy * 100).toFixed(2)}%</td>
                    <td className="py-1.5 text-right">{(r.test_adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                    <td className="py-1.5 text-right">{r.test_macro_f1.toFixed(4)}</td>
                    <td className="py-1.5 text-right">{r.test_qwk.toFixed(4)}</td>
                  </tr>
                ))}
                <tr className="bg-slate-500/10 font-bold">
                  <td className="py-1.5 font-sans" colSpan={3}>Individual Mean ± Std (before ensemble)</td>
                  <td className="py-1.5 text-right">{(e2m4.per_seed_summary_stats.test_exact_accuracy.mean * 100).toFixed(2)}% ± {(e2m4.per_seed_summary_stats.test_exact_accuracy.std * 100).toFixed(2)}%</td>
                  <td className="py-1.5 text-right">—</td>
                  <td className="py-1.5 text-right">{e2m4.per_seed_summary_stats.test_macro_f1.mean.toFixed(4)}</td>
                  <td className="py-1.5 text-right">{e2m4.per_seed_summary_stats.test_qwk.mean.toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
            <p className="text-[11px] text-slate-500">
              5-seed probability averaging lifts Exact Accuracy by <strong>+1.26 pp</strong> over single-seed mean (48.90% → <strong>50.16%</strong>) and QWK from 0.7729 → <strong>0.7833</strong>.
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Paired Comparisons + Per-Class Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <GitCompare className="h-4 w-4 text-cyan-500" />
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                  Paired Statistical Comparisons (E2 M4 − Comparator)
                </h3>
              </div>
              <div className="flex gap-1">
                {(['full_test', 'test_name_unseen'] as const).map((s) => (
                  <button
                    key={s}
                    onClick={() => setPairedSlice(s)}
                    className={`px-2 py-1 rounded text-[11px] font-medium ${
                      pairedSlice === s
                        ? 'bg-violet-600 text-white'
                        : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                    }`}
                  >
                    {s === 'full_test' ? 'Full Test' : 'Unseen Names'}
                  </button>
                ))}
              </div>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-1.5 text-left">Comparator</th>
                  <th className="py-1.5 text-right">Δ Acc</th>
                  <th className="py-1.5 text-right">Δ Adj ±1</th>
                  <th className="py-1.5 text-right">Δ F1</th>
                  <th className="py-1.5 text-right">Δ QWK</th>
                  <th className="py-1.5 text-right">McNemar p</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                {pairedRows.map(({ label, key }) => {
                  const row = e2m4.paired_comparisons[pairedSlice][key]
                  const d = row.delta_e2m4_minus_comp
                  return (
                    <tr key={key}>
                      <td className="py-1.5 font-sans font-medium">{label}</td>
                      <td className={`py-1.5 text-right font-bold ${d.exact_accuracy_pp >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-500'}`}>
                        {d.exact_accuracy_pp >= 0 ? '+' : ''}{d.exact_accuracy_pp.toFixed(2)} pp
                      </td>
                      <td className="py-1.5 text-right">{d.adjacent_accuracy_pp >= 0 ? '+' : ''}{d.adjacent_accuracy_pp.toFixed(2)} pp</td>
                      <td className="py-1.5 text-right">{d.macro_f1 >= 0 ? '+' : ''}{d.macro_f1.toFixed(4)}</td>
                      <td className="py-1.5 text-right">{d.qwk >= 0 ? '+' : ''}{d.qwk.toFixed(4)}</td>
                      <td className="py-1.5 text-right">{row.mcnemar.exact_binomial_p_value.toExponential(2)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Per-Class Full Test Performance (A+ .. F)
            </h3>
          </CardHeader>
          <CardContent>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={perClassChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="grade" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 80]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Precision" fill="#06b6d4" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Recall" fill="#10b981" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="F1" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Confusion Matrix + Qualitative Unseen Examples */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Full Test 7×7 Confusion Matrix (5-Seed Ensemble)
            </h3>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-[11px] font-mono text-center border-collapse">
              <thead>
                <tr>
                  <th className="p-1 text-left text-slate-500">True \ Pred</th>
                  {SEVEN_GRADES.map((g) => <th key={g} className="p-1 text-slate-500">{g}</th>)}
                </tr>
              </thead>
              <tbody>
                {cm.map((row, ri) => (
                  <tr key={SEVEN_GRADES[ri]}>
                    <td className="p-1 text-left font-bold text-slate-700 dark:text-slate-200">{SEVEN_GRADES[ri]}</td>
                    {row.map((val, ci) => (
                      <td
                        key={ci}
                        className={`p-1 rounded ${
                          ri === ci
                            ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Qualitative Unseen Name Examples
            </h3>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="space-y-1">
              <p className="font-bold text-emerald-600 dark:text-emerald-400">Correct on Unseen Names</p>
              {e2m4.qualitative_examples.correct_unseen.slice(0, 3).map((ex) => (
                <div key={ex.row_id} className="flex items-center justify-between border border-slate-200 dark:border-slate-800 rounded-lg px-2.5 py-1.5">
                  <span className="truncate max-w-[65%]"><code>#{ex.row_id}</code> {ex.product_name_normalized}</span>
                  <span className="font-mono text-emerald-600">{ex.predicted_grade.toUpperCase()} ({(ex.max_prob * 100).toFixed(0)}%)</span>
                </div>
              ))}
            </div>
            <div className="space-y-1">
              <p className="font-bold text-rose-500">Error Examples (Missing Composition / Packaging Info)</p>
              {e2m4.qualitative_examples.incorrect_unseen.slice(0, 3).map((ex) => (
                <div key={ex.row_id} className="flex items-center justify-between border border-slate-200 dark:border-slate-800 rounded-lg px-2.5 py-1.5">
                  <span className="truncate max-w-[60%]"><code>#{ex.row_id}</code> {ex.product_name_normalized}</span>
                  <span className="font-mono text-rose-500">Pred {ex.predicted_grade.toUpperCase()} vs True {ex.true_grade.toUpperCase()}</span>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
