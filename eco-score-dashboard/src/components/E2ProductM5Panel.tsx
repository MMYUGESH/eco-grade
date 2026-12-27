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
import { AlertTriangle, CheckCircle2, GitCompare, Globe, ShieldCheck, Trophy } from 'lucide-react'
import type { Phase2aE2M5Result } from '../lib/api'
import { Badge, Card, CardContent, CardHeader } from './ui/primitives'

const SEVEN_GRADES = ['A+', 'A', 'B', 'C', 'D', 'E', 'F']
const GRADE_KEYS = ['a-plus', 'a', 'b', 'c', 'd', 'e', 'f'] as const

const FALLBACK_PER_CLASS = {
  'a-plus': { display: 'A+', ordinal: 0, precision: 0.5155, recall: 0.5708, f1: 0.5417, support: 1081, predicted_count: 1197 },
  a: { display: 'A', ordinal: 1, precision: 0.4556, recall: 0.3922, f1: 0.4215, support: 1229, predicted_count: 1058 },
  b: { display: 'B', ordinal: 2, precision: 0.4419, recall: 0.3783, f1: 0.4076, support: 1327, predicted_count: 1136 },
  c: { display: 'C', ordinal: 3, precision: 0.3939, recall: 0.5252, f1: 0.4502, support: 1209, predicted_count: 1612 },
  d: { display: 'D', ordinal: 4, precision: 0.4441, recall: 0.4132, f1: 0.4281, support: 1077, predicted_count: 1002 },
  e: { display: 'E', ordinal: 5, precision: 0.4560, recall: 0.4507, f1: 0.4533, support: 679, predicted_count: 671 },
  f: { display: 'F', ordinal: 6, precision: 0.6000, recall: 0.4018, f1: 0.4813, support: 224, predicted_count: 150 },
}

export const FALLBACK_E2_M5: Phase2aE2M5Result = {
  model_name: 'E2 Model 5 — Product-Only Multilingual MPNet + Softmax MLP (5-Seed Ensemble)',
  experiment_id: 'E2 / Model 5',
  split_strategy: 'Strategy A (A_conservative)',
  config: {
    encoder_model_id: 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
    pinned_revision: '4328cf26390c98c5e3c738b4460a05b95f4911f5',
    tokenizer_class: 'XLMRobertaTokenizerFast',
    embedding_dim: 768,
    max_seq_length: 128,
    selected_dropout: 0.4,
    seeds: [0, 1, 2, 3, 4],
    device: 'cpu',
    total_runtime_sec: 157.99,
    peak_rss_mb: 1653.66,
  },
  embedding_stats: {
    raw_sample_l2_norm_mean: 2.4611,
    raw_sample_l2_norm_std: 0.4213,
    test_normalized_l2_norm_mean: 1.0,
  },
  per_seed_runs: [
    { seed: 0, best_epoch: 32, best_val_loss: 1.3556, val_exact_accuracy: 0.4435, test_exact_accuracy: 0.4370, test_adjacent_accuracy_pm1: 0.7993, test_three_tier_accuracy: 0.7134, test_macro_f1: 0.4370, test_ordinal_mae: 0.8586, test_qwk: 0.6972, fit_sec: 13.98 },
    { seed: 1, best_epoch: 31, best_val_loss: 1.3638, val_exact_accuracy: 0.4430, test_exact_accuracy: 0.4338, test_adjacent_accuracy_pm1: 0.8003, test_three_tier_accuracy: 0.7143, test_macro_f1: 0.4345, test_ordinal_mae: 0.8591, test_qwk: 0.7024, fit_sec: 14.50 },
    { seed: 2, best_epoch: 35, best_val_loss: 1.3574, val_exact_accuracy: 0.4512, test_exact_accuracy: 0.4410, test_adjacent_accuracy_pm1: 0.8003, test_three_tier_accuracy: 0.7158, test_macro_f1: 0.4485, test_ordinal_mae: 0.8471, test_qwk: 0.7029, fit_sec: 15.21 },
    { seed: 3, best_epoch: 29, best_val_loss: 1.3598, val_exact_accuracy: 0.4490, test_exact_accuracy: 0.4355, test_adjacent_accuracy_pm1: 0.8053, test_three_tier_accuracy: 0.7184, test_macro_f1: 0.4381, test_ordinal_mae: 0.8450, test_qwk: 0.6908, fit_sec: 13.19 },
    { seed: 4, best_epoch: 35, best_val_loss: 1.3524, val_exact_accuracy: 0.4521, test_exact_accuracy: 0.4420, test_adjacent_accuracy_pm1: 0.8006, test_three_tier_accuracy: 0.7139, test_macro_f1: 0.4454, test_ordinal_mae: 0.8506, test_qwk: 0.7070, fit_sec: 15.14 },
  ],
  per_seed_summary_stats: {
    test_exact_accuracy: { mean: 0.4379, std: 0.0035 },
    test_macro_f1: { mean: 0.4407, std: 0.0060 },
    test_qwk: { mean: 0.7001, std: 0.0062 },
  },
  ensemble_validation_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.4603,
    adjacent_accuracy_pm1: 0.8202,
    three_tier_accuracy: 0.7338,
    macro_precision: 0.49,
    macro_recall: 0.46,
    macro_f1: 0.4671,
    weighted_precision: 0.46,
    weighted_recall: 0.4603,
    weighted_f1: 0.46,
    three_tier_macro_f1: 0.71,
    ordinal_mae: 0.8011,
    off_by_2_or_more_pct: 17.98,
    qwk: 0.7236,
    multiclass_log_loss: 1.3208,
    multiclass_brier_score: 0.66,
    ece: 0.0193,
    per_class: FALLBACK_PER_CLASS,
    confusion_matrix_7class_counts: [],
  },
  full_test_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.4508,
    adjacent_accuracy_pm1: 0.8116,
    three_tier_accuracy: 0.7237,
    macro_precision: 0.4724,
    macro_recall: 0.4475,
    macro_f1: 0.4548,
    weighted_precision: 0.4563,
    weighted_recall: 0.4508,
    weighted_f1: 0.4491,
    three_tier_macro_f1: 0.70,
    ordinal_mae: 0.8224,
    off_by_2_or_more_pct: 18.84,
    qwk: 0.7137,
    multiclass_log_loss: 1.3209,
    multiclass_brier_score: 0.6643,
    ece: 0.0235,
    per_class: FALLBACK_PER_CLASS,
    confusion_matrix_7class_counts: [
      [617, 270, 98, 56, 18, 21, 1],
      [350, 482, 195, 143, 32, 25, 2],
      [167, 198, 502, 322, 110, 24, 4],
      [29, 48, 210, 635, 188, 85, 14],
      [24, 32, 88, 318, 445, 158, 12],
      [8, 25, 27, 111, 175, 306, 27],
      [2, 3, 16, 27, 34, 52, 90],
    ],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4510, std: 0.0060, ci_95_low: 0.4395, ci_95_high: 0.4628 },
    },
  },
  test_name_unseen_metrics: {
    n_samples: 4650,
    exact_accuracy: 0.4228,
    adjacent_accuracy_pm1: 0.7869,
    three_tier_accuracy: 0.6953,
    macro_precision: 0.44,
    macro_recall: 0.41,
    macro_f1: 0.4179,
    weighted_precision: 0.42,
    weighted_recall: 0.4228,
    weighted_f1: 0.42,
    three_tier_macro_f1: 0.67,
    ordinal_mae: 0.8994,
    off_by_2_or_more_pct: 21.31,
    qwk: 0.6601,
    multiclass_log_loss: 1.3992,
    multiclass_brier_score: 0.6893,
    ece: 0.0345,
    per_class: FALLBACK_PER_CLASS,
    confusion_matrix_7class_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4228, std: 0.007, ci_95_low: 0.4084, ci_95_high: 0.4370 },
    },
  },
  test_name_seen_metrics: {
    n_samples: 2154,
    exact_accuracy: 0.5130,
    adjacent_accuracy_pm1: 0.8677,
    three_tier_accuracy: 0.7888,
    macro_precision: 0.54,
    macro_recall: 0.53,
    macro_f1: 0.5329,
    weighted_precision: 0.52,
    weighted_recall: 0.5130,
    weighted_f1: 0.51,
    three_tier_macro_f1: 0.77,
    ordinal_mae: 0.6481,
    off_by_2_or_more_pct: 13.23,
    qwk: 0.8247,
    multiclass_log_loss: 1.1467,
    multiclass_brier_score: 0.6087,
    ece: 0.0267,
    per_class: FALLBACK_PER_CLASS,
    confusion_matrix_7class_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5122, std: 0.0107, ci_95_low: 0.4912, ci_95_high: 0.5330 },
    },
  },
  empty_product_name_analysis: {
    counts: { train: 228, validation: 32, test: 22 },
    vector_diagnostics: { raw_l2_norm: 3.015647, normalized_l2_norm: 1.0, identical_across_all_empty_rows: true, max_abs_diff_across_empty_rows: 0.0 },
    predicted_grade_for_empty: 'd',
    test_metrics: { n_samples: 22, exact_accuracy: 0.2727, adjacent_accuracy_pm1: 0.5455, three_tier_accuracy: 0.3636 },
  },
  organic_cue_analysis: {
    prevalence: {
      train: { count: 1966, pct: 6.1727 },
      validation: { count: 438, pct: 6.4166 },
      test: { count: 405, pct: 5.9332 },
    },
    test_present: { n_samples: 405, exact_accuracy: 0.5481, adjacent_accuracy_pm1: 0.8617, three_tier_accuracy: 0.8074, qwk: 0.6952 },
    test_absent: { n_samples: 6421, exact_accuracy: 0.4446, adjacent_accuracy_pm1: 0.8084, three_tier_accuracy: 0.7184, qwk: 0.7069 },
  },
  paired_comparisons: {
    full_test: {
      vs_e1_m5: { n_rows: 6826, delta_e2m5_minus_comp: { exact_accuracy_pp: -5.70, adjacent_accuracy_pp: -6.27, three_tier_accuracy_pp: -5.36, macro_f1: -0.0523, ordinal_mae: 0.1459, qwk: -0.0681 }, mcnemar: { both_correct: 2079, both_incorrect: 2368, e2_m5_correct_comp_wrong: 998, comp_correct_e2_m5_wrong: 1381, exact_binomial_p_value: 9.705e-16 } },
      vs_e1_m4: { n_rows: 6826, delta_e2m5_minus_comp: { exact_accuracy_pp: -6.68, adjacent_accuracy_pp: -8.15, three_tier_accuracy_pp: -6.40, macro_f1: -0.0666, ordinal_mae: 0.1947, qwk: -0.1043 }, mcnemar: { both_correct: 2051, both_incorrect: 2341, e2_m5_correct_comp_wrong: 1026, comp_correct_e2_m5_wrong: 1408, exact_binomial_p_value: 4.580e-20 } },
      vs_e2_m1: { n_rows: 6826, delta_e2m5_minus_comp: { exact_accuracy_pp: -4.85, adjacent_accuracy_pp: -3.72, three_tier_accuracy_pp: -4.50, macro_f1: -0.0507, ordinal_mae: 0.1247, qwk: -0.0708 }, mcnemar: { both_correct: 2343, both_incorrect: 2748, e2_m5_correct_comp_wrong: 734, comp_correct_e2_m5_wrong: 1001, exact_binomial_p_value: 2.148e-15 } },
      vs_e2_m2: { n_rows: 6826, delta_e2m5_minus_comp: { exact_accuracy_pp: -1.51, adjacent_accuracy_pp: -0.07, three_tier_accuracy_pp: -0.78, macro_f1: -0.0111, ordinal_mae: 0.0267, qwk: -0.0079 }, mcnemar: { both_correct: 2299, both_incorrect: 2875, e2_m5_correct_comp_wrong: 778, comp_correct_e2_m5_wrong: 874, exact_binomial_p_value: 0.01386 } },
      vs_e2_m3: { n_rows: 6826, delta_e2m5_minus_comp: { exact_accuracy_pp: -0.47, adjacent_accuracy_pp: -3.31, three_tier_accuracy_pp: -2.21, macro_f1: -0.0031, ordinal_mae: 0.0693, qwk: -0.0465 }, mcnemar: { both_correct: 2436, both_incorrect: 3112, e2_m5_correct_comp_wrong: 641, comp_correct_e2_m5_wrong: 637, exact_binomial_p_value: 0.4662 } },
      vs_e2_m4: { n_rows: 6826, delta_e2m5_minus_comp: { exact_accuracy_pp: -5.08, adjacent_accuracy_pp: -4.28, three_tier_accuracy_pp: -4.83, macro_f1: -0.0551, ordinal_mae: 0.1279, qwk: -0.0696 }, mcnemar: { both_correct: 2331, both_incorrect: 2716, e2_m5_correct_comp_wrong: 746, comp_correct_e2_m5_wrong: 1033, exact_binomial_p_value: 4.729e-17 } },
    },
    test_name_unseen: {
      vs_e1_m5: { n_rows: 4650, delta_e2m5_minus_comp: { exact_accuracy_pp: -7.25, adjacent_accuracy_pp: -8.11, three_tier_accuracy_pp: -6.95, macro_f1: -0.0789, ordinal_mae: 0.2028, qwk: -0.1112 }, mcnemar: { both_correct: 1277, both_incorrect: 1621, e2_m5_correct_comp_wrong: 689, comp_correct_e2_m5_wrong: 1063, exact_binomial_p_value: 2.542e-17 } },
      vs_e1_m4: { n_rows: 4650, delta_e2m5_minus_comp: { exact_accuracy_pp: -8.17, adjacent_accuracy_pp: -9.81, three_tier_accuracy_pp: -8.02, macro_f1: -0.0962, ordinal_mae: 0.2449, qwk: -0.1438 }, mcnemar: { both_correct: 1261, both_incorrect: 1599, e2_m5_correct_comp_wrong: 705, comp_correct_e2_m5_wrong: 1085, exact_binomial_p_value: 1.778e-20 } },
      vs_e2_m1: { n_rows: 4650, delta_e2m5_minus_comp: { exact_accuracy_pp: -5.94, adjacent_accuracy_pp: -4.88, three_tier_accuracy_pp: -5.59, macro_f1: -0.0631, ordinal_mae: 0.1589, qwk: -0.0959 }, mcnemar: { both_correct: 1419, both_incorrect: 1861, e2_m5_correct_comp_wrong: 547, comp_correct_e2_m5_wrong: 823, exact_binomial_p_value: 2.657e-14 } },
      vs_e2_m2: { n_rows: 4650, delta_e2m5_minus_comp: { exact_accuracy_pp: -2.19, adjacent_accuracy_pp: -0.90, three_tier_accuracy_pp: -1.59, macro_f1: -0.0185, ordinal_mae: 0.0505, qwk: -0.0244 }, mcnemar: { both_correct: 1384, both_incorrect: 1995, e2_m5_correct_comp_wrong: 582, comp_correct_e2_m5_wrong: 689, exact_binomial_p_value: 0.004937 } },
      vs_e2_m3: { n_rows: 4650, delta_e2m5_minus_comp: { exact_accuracy_pp: -0.69, adjacent_accuracy_pp: -3.31, three_tier_accuracy_pp: -2.22, macro_f1: -0.0143, ordinal_mae: 0.0787, qwk: -0.0571 }, mcnemar: { both_correct: 1518, both_incorrect: 2158, e2_m5_correct_comp_wrong: 448, comp_correct_e2_m5_wrong: 526, exact_binomial_p_value: 0.4084 } },
      vs_e2_m4: { n_rows: 4650, delta_e2m5_minus_comp: { exact_accuracy_pp: -5.74, adjacent_accuracy_pp: -5.25, three_tier_accuracy_pp: -5.63, macro_f1: -0.0633, ordinal_mae: 0.1542, qwk: -0.0907 }, mcnemar: { both_correct: 1413, both_incorrect: 1859, e2_m5_correct_comp_wrong: 553, comp_correct_e2_m5_wrong: 825, exact_binomial_p_value: 1.615e-13 } },
    },
  },
  e2_family_comparison: {
    rows: [
      { model_id: 'E2 M1', architecture: 'TF-IDF + Logistic Regression', full_exact_accuracy: 0.4993, full_adjacent_accuracy_pm1: 0.8488, full_three_tier_accuracy: 0.7687, full_macro_f1: 0.5055, full_ordinal_mae: 0.6978, full_qwk: 0.7846, full_log_loss: 1.2428, full_ece: 0.0228, unseen_exact_accuracy: 0.4822, unseen_adjacent_accuracy_pm1: 0.8357, unseen_macro_f1: 0.4810, unseen_ordinal_mae: 0.7405, unseen_qwk: 0.7559, seen_exact_accuracy: 0.5399 },
      { model_id: 'E2 M2', architecture: 'TF-IDF + Multiclass XGBoost (5-Seed)', full_exact_accuracy: 0.4659, full_adjacent_accuracy_pm1: 0.8123, full_three_tier_accuracy: 0.7315, full_macro_f1: 0.4659, full_ordinal_mae: 0.7958, full_qwk: 0.7216, full_log_loss: 1.4117, full_ece: 0.0860, unseen_exact_accuracy: 0.4447, unseen_adjacent_accuracy_pm1: 0.7959, unseen_macro_f1: 0.4364, unseen_ordinal_mae: 0.8489, unseen_qwk: 0.6845, seen_exact_accuracy: 0.5149 },
      { model_id: 'E2 M3', architecture: 'LaBSE + Dual CORAL & Softmax (5-Seed)', full_exact_accuracy: 0.4555, full_adjacent_accuracy_pm1: 0.8447, full_three_tier_accuracy: 0.7458, full_macro_f1: 0.4579, full_ordinal_mae: 0.7531, full_qwk: 0.7602, full_log_loss: 1.3105, full_ece: 0.0281, unseen_exact_accuracy: 0.4297, unseen_adjacent_accuracy_pm1: 0.8200, unseen_macro_f1: 0.4322, unseen_ordinal_mae: 0.8206, unseen_qwk: 0.7172, seen_exact_accuracy: 0.5144 },
      { model_id: 'E2 M4', architecture: 'LaBSE + TF-IDF SVD Unified (5-Seed)', full_exact_accuracy: 0.5016, full_adjacent_accuracy_pm1: 0.8544, full_three_tier_accuracy: 0.7720, full_macro_f1: 0.5099, full_ordinal_mae: 0.6946, full_qwk: 0.7833, full_log_loss: 1.2171, full_ece: 0.0672, unseen_exact_accuracy: 0.4802, unseen_adjacent_accuracy_pm1: 0.8394, unseen_macro_f1: 0.4812, unseen_ordinal_mae: 0.7452, unseen_qwk: 0.7508, seen_exact_accuracy: 0.5501 },
      { model_id: 'E2 M5', architecture: 'Multilingual MPNet + Softmax MLP (5-Seed)', full_exact_accuracy: 0.4508, full_adjacent_accuracy_pm1: 0.8116, full_three_tier_accuracy: 0.7237, full_macro_f1: 0.4548, full_ordinal_mae: 0.8224, full_qwk: 0.7137, full_log_loss: 1.3209, full_ece: 0.0235, unseen_exact_accuracy: 0.4228, unseen_adjacent_accuracy_pm1: 0.7869, unseen_macro_f1: 0.4179, unseen_ordinal_mae: 0.8994, unseen_qwk: 0.6601, seen_exact_accuracy: 0.5130 },
    ],
    winners_by_metric: {
      exact_accuracy: 'E2 M4',
      macro_f1: 'E2 M4',
      adjacent_accuracy_pm1: 'E2 M4',
      qwk: 'E2 M1',
      ordinal_mae: 'E2 M4',
      log_loss: 'E2 M4',
      ece: 'E2 M1',
      unseen_exact_accuracy: 'E2 M1',
    },
  },
  qualitative_examples: {
    correct_unseen: [
      { row_id: 4, product_name_normalized: 'Farine Semi Complète bio T110 1kg', true_grade: 'a-plus', predicted_grade: 'a-plus', max_prob: 0.9766, organic_cue: true },
      { row_id: 5, product_name_normalized: 'Arizona Lite Half Iced Tea & Half Lemonade', true_grade: 'b', predicted_grade: 'b', max_prob: 0.4946, organic_cue: false },
      { row_id: 72, product_name_normalized: 'Yaourts au lait entier 4 saveurs', true_grade: 'a-plus', predicted_grade: 'a-plus', max_prob: 0.7035, organic_cue: false },
      { row_id: 119, product_name_normalized: 'Jambon Grandes Tranches', true_grade: 'e', predicted_grade: 'e', max_prob: 0.4116, organic_cue: false },
    ],
    incorrect_unseen: [
      { row_id: 10, product_name_normalized: 'Couscous grain moyen 5 minutes', true_grade: 'a', predicted_grade: 'e', max_prob: 0.2413, organic_cue: false },
      { row_id: 189, product_name_normalized: 'Riz complet étui de 500g', true_grade: 'c', predicted_grade: 'a-plus', max_prob: 0.3408, organic_cue: false },
      { row_id: 277, product_name_normalized: 'Grany Noisettes 5 céréales', true_grade: 'e', predicted_grade: 'c', max_prob: 0.4859, organic_cue: false },
      { row_id: 312, product_name_normalized: 'Œuf bio confiance', true_grade: 'a-plus', predicted_grade: 'c', max_prob: 0.4280, organic_cue: true },
    ],
  },
}

export function E2ProductM5Panel({ e2m5 }: { e2m5: Phase2aE2M5Result }) {
  const [pairedSlice, setPairedSlice] = useState<'full_test' | 'test_name_unseen'>('full_test')
  const ft = e2m5.full_test_metrics
  const un = e2m5.test_name_unseen_metrics
  const sn = e2m5.test_name_seen_metrics
  const emp = e2m5.empty_product_name_analysis

  const perClassChart = GRADE_KEYS.map((k) => {
    const r = ft.per_class[k]
    return {
      grade: r.display,
      Precision: Number((r.precision * 100).toFixed(2)),
      Recall: Number((r.recall * 100).toFixed(2)),
      F1: Number((r.f1 * 100).toFixed(2)),
    }
  })

  const cm = ft.confusion_matrix_7class_counts
  const pairedRows: Array<{ label: string; key: 'vs_e1_m5' | 'vs_e1_m4' | 'vs_e2_m1' | 'vs_e2_m2' | 'vs_e2_m3' | 'vs_e2_m4' }> = [
    { label: 'vs E1 M5 (Ing MPNet)', key: 'vs_e1_m5' },
    { label: 'vs E1 M4 (Ing LaBSE)', key: 'vs_e1_m4' },
    { label: 'vs E2 M1 (Prod LogReg)', key: 'vs_e2_m1' },
    { label: 'vs E2 M2 (Prod XGBoost)', key: 'vs_e2_m2' },
    { label: 'vs E2 M3 (Prod LaBSE+CORAL)', key: 'vs_e2_m3' },
    { label: 'vs E2 M4 (Prod LaBSE+SVD)', key: 'vs_e2_m4' },
  ]

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <Card className="border-emerald-500/30 bg-gradient-to-br from-emerald-500/[0.08] via-cyan-500/[0.04] to-transparent">
        <CardContent className="p-6 space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="emerald" dot>E2 Final Model · Complete (5/5)</Badge>
            <Badge variant="info">paraphrase-multilingual-mpnet-base-v2 · max_seq_len {e2m5.config.max_seq_length}</Badge>
            <Badge variant="amber">768 → 512 → 256 → 7 Softmax · Dropout {e2m5.config.selected_dropout}</Badge>
          </div>
          <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
            {e2m5.model_name}
          </h2>
          <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 max-w-4xl">
            Controlled encoder comparison mirroring E1 M5: frozen <strong>768-d Multilingual MPNet</strong> (<code>{e2m5.config.tokenizer_class}</code>, raw mean norm {e2m5.embedding_stats.raw_sample_l2_norm_mean}, normalized to {e2m5.embedding_stats.test_normalized_l2_norm_mean}) trained on <code>product_name_normalized</code> only. Achieves <strong>45.08%</strong> Full Test Exact Accuracy and strong calibration (<strong>ECE {ft.ece.toFixed(4)}</strong>), statistically indistinguishable from E2 M3 LaBSE+CORAL on exact accuracy (<code>p=0.466</code>) while trailing E2 M4 Unified and E2 M1 TF-IDF LogReg.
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

      {/* Complete E2 Five-Model Family Comparison */}
      <Card className="border-cyan-500/30">
        <CardHeader>
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-2">
              <Trophy className="h-4 w-4 text-amber-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Complete E2 Product-Name-Only Five-Model Comparison (M1–M5)
              </h3>
            </div>
            <div className="flex flex-wrap gap-1.5 text-[11px]">
              <Badge variant="emerald">Full Acc &amp; F1 Leader: {e2m5.e2_family_comparison.winners_by_metric.exact_accuracy}</Badge>
              <Badge variant="info">Unseen Acc, QWK &amp; ECE Leader: {e2m5.e2_family_comparison.winners_by_metric.unseen_exact_accuracy}</Badge>
            </div>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full text-xs font-mono text-left">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <th className="py-2 pr-2 font-sans">Model</th>
                <th className="py-2 px-2 font-sans">Architecture</th>
                <th className="py-2 px-2 text-right">Full Acc</th>
                <th className="py-2 px-2 text-right">Adj ±1</th>
                <th className="py-2 px-2 text-right">Macro-F1</th>
                <th className="py-2 px-2 text-right">MAE ↓</th>
                <th className="py-2 px-2 text-right">QWK ↑</th>
                <th className="py-2 px-2 text-right">ECE ↓</th>
                <th className="py-2 px-2 text-right">Unseen Acc</th>
                <th className="py-2 pl-2 text-right">Seen Acc</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
              {e2m5.e2_family_comparison.rows.map((r) => (
                <tr key={r.model_id} className={r.model_id === 'E2 M5' ? 'bg-emerald-500/10 font-bold' : ''}>
                  <td className="py-2 pr-2 font-sans font-bold text-slate-900 dark:text-white">{r.model_id}</td>
                  <td className="py-2 px-2 font-sans">{r.architecture}</td>
                  <td className="py-2 px-2 text-right">{(r.full_exact_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{(r.full_adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{r.full_macro_f1.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{r.full_ordinal_mae.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{r.full_qwk.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{r.full_ece.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{(r.unseen_exact_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 pl-2 text-right">{(r.seen_exact_accuracy * 100).toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* Subgroups + Seed Runs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Name-Overlap, Empty-Name &amp; Organic-Cue Subgroups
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
                  Raw MPNet norm {emp.vector_diagnostics.raw_l2_norm.toFixed(3)} → normalized {emp.vector_diagnostics.normalized_l2_norm.toFixed(1)}, identical across rows, predicts <strong>{emp.predicted_grade_for_empty.toUpperCase()}</strong> ({(emp.test_metrics.exact_accuracy * 100).toFixed(2)}% Exact, {(emp.test_metrics.adjacent_accuracy_pm1 * 100).toFixed(2)}% Adj ±1).
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
                <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                  Organic/Bio Cues ({e2m5.organic_cue_analysis.test_present.n_samples} Test Rows)
                </p>
                <p className="text-slate-600 dark:text-slate-300">
                  Cue present: <strong>{(e2m5.organic_cue_analysis.test_present.exact_accuracy * 100).toFixed(2)}%</strong> Exact vs <strong>{(e2m5.organic_cue_analysis.test_absent.exact_accuracy * 100).toFixed(2)}%</strong> absent (+10.35 pp lift).
                </p>
              </div>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <Globe className="h-4 w-4 text-cyan-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Individual Seed Runs (Seeds 0–4, Dropout {e2m5.config.selected_dropout})
              </h3>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto space-y-3">
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-1.5 text-left">Seed</th>
                  <th className="py-1.5 text-right">Best Ep</th>
                  <th className="py-1.5 text-right">Val CE</th>
                  <th className="py-1.5 text-right">Test Acc</th>
                  <th className="py-1.5 text-right">Adj ±1</th>
                  <th className="py-1.5 text-right">Test F1</th>
                  <th className="py-1.5 text-right">QWK</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                {e2m5.per_seed_runs.map((r) => (
                  <tr key={r.seed}>
                    <td className="py-1.5">Seed {r.seed}</td>
                    <td className="py-1.5 text-right">{r.best_epoch}</td>
                    <td className="py-1.5 text-right">{r.best_val_loss.toFixed(4)}</td>
                    <td className="py-1.5 text-right">{(r.test_exact_accuracy * 100).toFixed(2)}%</td>
                    <td className="py-1.5 text-right">{(r.test_adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                    <td className="py-1.5 text-right">{r.test_macro_f1.toFixed(4)}</td>
                    <td className="py-1.5 text-right">{r.test_qwk.toFixed(4)}</td>
                  </tr>
                ))}
                <tr className="bg-slate-500/10 font-bold">
                  <td className="py-1.5 font-sans" colSpan={3}>Individual Mean ± Std</td>
                  <td className="py-1.5 text-right">{(e2m5.per_seed_summary_stats.test_exact_accuracy.mean * 100).toFixed(2)}% ± {(e2m5.per_seed_summary_stats.test_exact_accuracy.std * 100).toFixed(2)}%</td>
                  <td className="py-1.5 text-right">—</td>
                  <td className="py-1.5 text-right">{e2m5.per_seed_summary_stats.test_macro_f1.mean.toFixed(4)}</td>
                  <td className="py-1.5 text-right">{e2m5.per_seed_summary_stats.test_qwk.mean.toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
            <p className="text-[11px] text-slate-500">
              Probability averaging adds <strong>+1.29 pp</strong> Exact Accuracy (43.79% → <strong>45.08%</strong>) and reduces ECE to <strong>0.0235</strong> (2nd-best calibrated model in E2).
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
                  Paired Statistical Comparisons (E2 M5 − Comparator)
                </h3>
              </div>
              <div className="flex gap-1">
                {(['full_test', 'test_name_unseen'] as const).map((s) => (
                  <button
                    key={s}
                    onClick={() => setPairedSlice(s)}
                    className={`px-2 py-1 rounded text-[11px] font-medium ${
                      pairedSlice === s
                        ? 'bg-emerald-600 text-white'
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
                  const row = e2m5.paired_comparisons[pairedSlice][key]
                  const d = row.delta_e2m5_minus_comp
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
                  <YAxis domain={[0, 75]} tick={{ fontSize: 11 }} />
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

      {/* Confusion Matrix + Qualitative Examples */}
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
              {e2m5.qualitative_examples.correct_unseen.slice(0, 3).map((ex) => (
                <div key={ex.row_id} className="flex items-center justify-between border border-slate-200 dark:border-slate-800 rounded-lg px-2.5 py-1.5">
                  <span className="truncate max-w-[65%]"><code>#{ex.row_id}</code> {ex.product_name_normalized}</span>
                  <span className="font-mono text-emerald-600">{ex.predicted_grade.toUpperCase()} ({(ex.max_prob * 100).toFixed(0)}%)</span>
                </div>
              ))}
            </div>
            <div className="space-y-1">
              <p className="font-bold text-rose-500">Error Examples (Missing Composition / Origin Info)</p>
              {e2m5.qualitative_examples.incorrect_unseen.slice(0, 3).map((ex) => (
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
