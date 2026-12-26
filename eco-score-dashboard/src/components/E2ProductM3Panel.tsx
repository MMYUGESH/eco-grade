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
import { AlertTriangle, CheckCircle2, Cpu, GitCompare, Layers, ShieldCheck } from 'lucide-react'
import type { Phase2aE2M3Result } from '../lib/api'
import { Badge, Card, CardContent, CardHeader } from './ui/primitives'

const SEVEN_GRADES = ['A+', 'A', 'B', 'C', 'D', 'E', 'F']

export const FALLBACK_E2_M3: Phase2aE2M3Result = {
  model_name: 'E2 Model 3 — Product-Only LaBSE + Dual CORAL & Softmax MLP (5-Seed Ensemble)',
  experiment_id: 'E2 / Model 3',
  split_strategy: 'Strategy A (A_conservative)',
  config: {
    encoder_model_id: 'sentence-transformers/LaBSE',
    pinned_revision: '836121a0533e5664b21c7aacc5d22951f2b8b25b',
    embedding_dim: 768,
    max_seq_length: 256,
    lambda_coral: 1.0,
    selected_dropout: 0.4,
    selected_w_coral: 0.1,
    selected_temperature: 1.162,
    seeds: [0, 1, 2, 3, 4],
    device: 'cpu',
  },
  embedding_metadata: {
    total_prepare_sec: 51.57,
    empty_string_embedding_diagnostic: {
      empty_test_rows: 22,
      raw_norm_l2: 1.0,
      normalized_l2_norm: 1.0,
      identical_across_all_empty_rows: true,
    },
  },
  per_seed_runs: [
    { seed: 0, best_epoch: 26, best_val_loss: 3.1939, fit_sec: 14.0, test_blend_exact_accuracy: 0.4461, test_blend_adjacent_accuracy_pm1: 0.8331, test_blend_three_tier_accuracy: 0.7389, test_blend_macro_f1: 0.4511, test_blend_qwk: 0.7460, test_softmax_exact_accuracy: 0.4461, test_coral_exact_accuracy: 0.3939 },
    { seed: 1, best_epoch: 24, best_val_loss: 3.1656, fit_sec: 13.0, test_blend_exact_accuracy: 0.4370, test_blend_adjacent_accuracy_pm1: 0.8349, test_blend_three_tier_accuracy: 0.7367, test_blend_macro_f1: 0.4353, test_blend_qwk: 0.7519, test_softmax_exact_accuracy: 0.4385, test_coral_exact_accuracy: 0.3917 },
    { seed: 2, best_epoch: 30, best_val_loss: 3.1403, fit_sec: 15.0, test_blend_exact_accuracy: 0.4454, test_blend_adjacent_accuracy_pm1: 0.8330, test_blend_three_tier_accuracy: 0.7407, test_blend_macro_f1: 0.4513, test_blend_qwk: 0.7431, test_softmax_exact_accuracy: 0.4471, test_coral_exact_accuracy: 0.4024 },
    { seed: 3, best_epoch: 26, best_val_loss: 3.1840, fit_sec: 14.0, test_blend_exact_accuracy: 0.4473, test_blend_adjacent_accuracy_pm1: 0.8317, test_blend_three_tier_accuracy: 0.7351, test_blend_macro_f1: 0.4471, test_blend_qwk: 0.7446, test_softmax_exact_accuracy: 0.4486, test_coral_exact_accuracy: 0.3950 },
    { seed: 4, best_epoch: 39, best_val_loss: 3.1610, fit_sec: 16.1, test_blend_exact_accuracy: 0.4522, test_blend_adjacent_accuracy_pm1: 0.8362, test_blend_three_tier_accuracy: 0.7375, test_blend_macro_f1: 0.4576, test_blend_qwk: 0.7509, test_softmax_exact_accuracy: 0.4537, test_coral_exact_accuracy: 0.4040 },
  ],
  per_seed_summary_stats: {
    test_blend_exact_accuracy: { mean: 0.4456, std: 0.0055 },
    test_blend_macro_f1: { mean: 0.4485, std: 0.0083 },
    test_blend_qwk: { mean: 0.7473, std: 0.0039 },
  },
  calibration_diagnostics: {
    val_pre_temp: { log_loss: 1.3033, brier: 0.6576, ece: 0.0207 },
    val_post_temp: { log_loss: 1.3043, brier: 0.6592, ece: 0.0317 },
    test_pre_temp: { log_loss: 1.3113, brier: 0.6601, ece: 0.0190 },
    test_post_temp: { log_loss: 1.3105, brier: 0.6612, ece: 0.0281 },
    coral_monotonicity_violations: 0,
  },
  head_diagnostics_test: {
    coral: { exact_accuracy: 0.4133, adjacent_accuracy_pm1: 0.8349, three_tier_accuracy: 0.7460, macro_f1: 0.3927, ordinal_mae: 0.7952, qwk: 0.7645, log_loss: 1.3915, ece: 0.0506 },
    softmax: { exact_accuracy: 0.4574, adjacent_accuracy_pm1: 0.8421, three_tier_accuracy: 0.7461, macro_f1: 0.4630, ordinal_mae: 0.7561, qwk: 0.7567, log_loss: 1.3103, ece: 0.0198 },
    blend: { exact_accuracy: 0.4555, adjacent_accuracy_pm1: 0.8447, three_tier_accuracy: 0.7458, macro_f1: 0.4579, ordinal_mae: 0.7531, qwk: 0.7602, log_loss: 1.3105, ece: 0.0281 },
  },
  ensemble_validation_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.4632,
    adjacent_accuracy_pm1: 0.8446,
    three_tier_accuracy: 0.7479,
    macro_precision: 0.48,
    macro_recall: 0.46,
    macro_f1: 0.4726,
    weighted_precision: 0.46,
    weighted_recall: 0.4632,
    weighted_f1: 0.46,
    three_tier_macro_precision: 0.73,
    three_tier_macro_recall: 0.71,
    three_tier_macro_f1: 0.72,
    ordinal_mae: 0.741,
    off_by_2_or_more_pct: 15.54,
    qwk: 0.7668,
    multiclass_log_loss: 1.3043,
    multiclass_brier_score: 0.6592,
    ece: 0.0317,
    confusion_matrix_7class_counts: [],
    confusion_matrix_3tier_counts: [],
  },
  full_test_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.4555,
    adjacent_accuracy_pm1: 0.8447,
    three_tier_accuracy: 0.7458,
    macro_precision: 0.4849,
    macro_recall: 0.4455,
    macro_f1: 0.4579,
    weighted_precision: 0.4601,
    weighted_recall: 0.4555,
    weighted_f1: 0.4539,
    three_tier_macro_precision: 0.73,
    three_tier_macro_recall: 0.71,
    three_tier_macro_f1: 0.72,
    ordinal_mae: 0.7531,
    off_by_2_or_more_pct: 15.53,
    qwk: 0.7602,
    multiclass_log_loss: 1.3105,
    multiclass_brier_score: 0.6612,
    ece: 0.0281,
    confusion_matrix_7class_counts: [
      [607, 303, 93, 51, 21, 6, 0],
      [331, 526, 219, 108, 35, 10, 0],
      [115, 262, 504, 346, 88, 8, 4],
      [14, 60, 191, 660, 210, 66, 8],
      [6, 32, 87, 361, 437, 145, 9],
      [1, 14, 37, 107, 201, 293, 26],
      [0, 4, 11, 14, 51, 62, 82],
    ],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4555, std: 0.006, ci_95_low: 0.4434, ci_95_high: 0.4679 },
    },
  },
  test_name_unseen_metrics: {
    n_samples: 4650,
    exact_accuracy: 0.4297,
    adjacent_accuracy_pm1: 0.8200,
    three_tier_accuracy: 0.7174,
    macro_precision: 0.45,
    macro_recall: 0.42,
    macro_f1: 0.4322,
    weighted_precision: 0.43,
    weighted_recall: 0.4297,
    weighted_f1: 0.429,
    three_tier_macro_precision: 0.70,
    three_tier_macro_recall: 0.68,
    three_tier_macro_f1: 0.69,
    ordinal_mae: 0.8206,
    off_by_2_or_more_pct: 18.00,
    qwk: 0.7172,
    multiclass_log_loss: 1.3911,
    multiclass_brier_score: 0.6849,
    ece: 0.0173,
    confusion_matrix_7class_counts: [
      [391, 204, 71, 43, 19, 5, 0],
      [194, 324, 180, 79, 29, 6, 0],
      [70, 181, 350, 265, 72, 7, 4],
      [14, 51, 130, 415, 155, 45, 7],
      [6, 32, 70, 234, 298, 95, 7],
      [1, 13, 33, 80, 128, 166, 17],
      [0, 4, 11, 14, 44, 32, 54],
    ],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4297, std: 0.007, ci_95_low: 0.4151, ci_95_high: 0.4428 },
    },
  },
  test_name_seen_metrics: {
    n_samples: 2154,
    exact_accuracy: 0.5144,
    adjacent_accuracy_pm1: 0.9025,
    three_tier_accuracy: 0.8101,
    macro_precision: 0.54,
    macro_recall: 0.51,
    macro_f1: 0.5149,
    weighted_precision: 0.52,
    weighted_recall: 0.5144,
    weighted_f1: 0.513,
    three_tier_macro_precision: 0.80,
    three_tier_macro_recall: 0.79,
    three_tier_macro_f1: 0.79,
    ordinal_mae: 0.5984,
    off_by_2_or_more_pct: 9.75,
    qwk: 0.8504,
    multiclass_log_loss: 1.1304,
    multiclass_brier_score: 0.6079,
    ece: 0.0598,
    confusion_matrix_7class_counts: [],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5144, std: 0.010, ci_95_low: 0.4926, ci_95_high: 0.5334 },
    },
  },
  empty_name_metrics: {
    n_rows: 22,
    pct_of_test: 0.3223,
    exact_accuracy: 0.1364,
    adjacent_accuracy_pm1: 0.4091,
    three_tier_accuracy: 0.4545,
    true_grade_distribution: { 'A+': 3, A: 4, B: 3, C: 2, D: 6, E: 4, F: 0 },
    predicted_grade_distribution: { 'A+': 0, A: 0, B: 22, C: 0, D: 0, E: 0, F: 0 },
  },
  organic_cue_analysis: {
    prevalence: {
      train: { count: 1966, total: 31850, pct: 6.17 },
      validation: { count: 438, total: 6826, pct: 6.42 },
      test: { count: 405, total: 6826, pct: 5.93 },
    },
    test_organic_cue_present: { n: 405, exact_accuracy: 0.5481, adjacent_accuracy_pm1: 0.9062, three_tier_accuracy: 0.8296, qwk: 0.7923 },
    test_organic_cue_absent: { n: 6421, exact_accuracy: 0.4496, adjacent_accuracy_pm1: 0.8408, three_tier_accuracy: 0.7405, qwk: 0.7523 },
  },
  paired_vs_e1_m1: {
    full_test: { n_rows: 6826, delta_e2m2_minus_comp: { exact_accuracy_pp: -6.0357, adjacent_accuracy_pp: -1.5382, three_tier_accuracy_pp: -2.4465, macro_f1: -0.0606, ordinal_mae: 0.0765, qwk: -0.0266, multiclass_log_loss: 0.1138 }, mcnemar: { both_correct: 2134, both_incorrect: 2330, only_e2_m2_correct: 975, only_comparator_correct: 1387, exact_binomial_p_value: 2.291e-17 } },
    test_name_unseen: { n_rows: 4650, delta_e2m2_minus_comp: { exact_accuracy_pp: -7.4624, adjacent_accuracy_pp: -3.0968, three_tier_accuracy_pp: -4.0, macro_f1: -0.0776, ordinal_mae: 0.1228, qwk: -0.0586, multiclass_log_loss: 0.1740 }, mcnemar: { both_correct: 1320, both_incorrect: 1627, only_e2_m2_correct: 678, only_comparator_correct: 1025, exact_binomial_p_value: 3.990e-17 } },
    test_name_seen: { n_rows: 2154, delta_e2m2_minus_comp: { exact_accuracy_pp: -2.6462, adjacent_accuracy_pp: 2.2748, three_tier_accuracy_pp: 1.1142, macro_f1: -0.0207, ordinal_mae: -0.0320, qwk: 0.0408, multiclass_log_loss: -0.0225 }, mcnemar: { both_correct: 812, both_incorrect: 693, only_e2_m2_correct: 296, only_comparator_correct: 353, exact_binomial_p_value: 0.02786 } },
  },
  paired_vs_e2_m1: {
    full_test: { n_rows: 6826, delta_e2m2_minus_comp: { exact_accuracy_pp: -4.3803, adjacent_accuracy_pp: -0.4102, three_tier_accuracy_pp: -2.2854, macro_f1: -0.0476, ordinal_mae: 0.0554, qwk: -0.0243, multiclass_log_loss: 0.0677 }, mcnemar: { both_correct: 2369, both_incorrect: 2678, only_e2_m2_correct: 740, only_comparator_correct: 1039, exact_binomial_p_value: 1.425e-12 } },
    test_name_unseen: { n_rows: 4650, delta_e2m2_minus_comp: { exact_accuracy_pp: -5.2473, adjacent_accuracy_pp: -1.5699, three_tier_accuracy_pp: -3.3763, macro_f1: -0.0488, ordinal_mae: 0.0802, qwk: -0.0387, multiclass_log_loss: 0.1015 }, mcnemar: { both_correct: 1435, both_incorrect: 1845, only_e2_m2_correct: 563, only_comparator_correct: 807, exact_binomial_p_value: 4.636e-11 } },
    test_name_seen: { n_rows: 2154, delta_e2m2_minus_comp: { exact_accuracy_pp: -2.5534, adjacent_accuracy_pp: 2.0891, three_tier_accuracy_pp: 0.0464, macro_f1: -0.0430, ordinal_mae: 0.0023, qwk: 0.0039, multiclass_log_loss: -0.0048 }, mcnemar: { both_correct: 931, both_incorrect: 814, only_e2_m2_correct: 177, only_comparator_correct: 232, exact_binomial_p_value: 0.00751 } },
  },
  paired_vs_e2_m2: {
    full_test: { n_rows: 6826, delta_e2m2_minus_comp: { exact_accuracy_pp: -1.0401, adjacent_accuracy_pp: 3.2376, three_tier_accuracy_pp: 1.4357, macro_f1: -0.0080, ordinal_mae: -0.0426, qwk: 0.0386, multiclass_log_loss: -0.1012 }, mcnemar: { both_correct: 2304, both_incorrect: 2841, only_e2_m2_correct: 805, only_comparator_correct: 876, exact_binomial_p_value: 0.08773 } },
    test_name_unseen: { n_rows: 4650, delta_e2m2_minus_comp: { exact_accuracy_pp: -1.5054, adjacent_accuracy_pp: 2.4086, three_tier_accuracy_pp: 0.6237, macro_f1: -0.0042, ordinal_mae: -0.0282, qwk: 0.0327, multiclass_log_loss: -0.0639 }, mcnemar: { both_correct: 1394, both_incorrect: 1978, only_e2_m2_correct: 604, only_comparator_correct: 674, exact_binomial_p_value: 0.05355 } },
    test_name_seen: { n_rows: 2154, delta_e2m2_minus_comp: { exact_accuracy_pp: -0.0464, adjacent_accuracy_pp: 5.0604, three_tier_accuracy_pp: 3.2033, macro_f1: -0.0133, ordinal_mae: -0.0743, qwk: 0.0501, multiclass_log_loss: -0.1830 }, mcnemar: { both_correct: 907, both_incorrect: 844, only_e2_m2_correct: 201, only_comparator_correct: 202, exact_binomial_p_value: 1.0 } },
  },
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.5652, recall: 0.5615, f1: 0.5633, support: 1081, predicted_count: 1074 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.4380, recall: 0.4280, f1: 0.4329, support: 1229, predicted_count: 1201 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.4413, recall: 0.3798, f1: 0.4083, support: 1327, predicted_count: 1142 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4007, recall: 0.5459, f1: 0.4622, support: 1209, predicted_count: 1647 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4190, recall: 0.4058, f1: 0.4123, support: 1077, predicted_count: 1043 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.4966, recall: 0.4315, f1: 0.4618, support: 679, predicted_count: 590 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.6357, recall: 0.3661, f1: 0.4646, support: 224, predicted_count: 129 },
  ],
  timings_sec: { embedding_sec: 51.57, total_fit_sec: 72.10, total_execution_sec: 151.28 },
  peak_rss_mb: 1905.28,
}

export function E2ProductM3Panel({ e2m3 }: { e2m3: Phase2aE2M3Result }) {
  const [cmScope, setCmScope] = useState<'full' | 'unseen'>('full')
  const ft = e2m3.full_test_metrics
  const un = e2m3.test_name_unseen_metrics
  const sn = e2m3.test_name_seen_metrics
  const emp = e2m3.empty_name_metrics

  const perClassChart = e2m3.per_class_metrics.map((r) => ({
    grade: r.display,
    Precision: Number((r.precision * 100).toFixed(2)),
    Recall: Number((r.recall * 100).toFixed(2)),
    F1: Number((r.f1 * 100).toFixed(2)),
  }))

  const cm = cmScope === 'full' ? ft.confusion_matrix_7class_counts : un.confusion_matrix_7class_counts

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2 mb-1">
            <Badge variant="emerald">Product-Name Only (E2)</Badge>
            <Badge variant="info">Model 3 of 5 · Completed</Badge>
            <Badge variant="info">Dropout {e2m3.config.selected_dropout} · Blend w={e2m3.config.selected_w_coral} CORAL · T={e2m3.config.selected_temperature.toFixed(3)}</Badge>
          </div>
          <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
            Product-Only LaBSE + Dual CORAL &amp; Softmax MLP (5-Seed Ensemble)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Input: <code>product_name_normalized</code> → Frozen LaBSE (<code>768-d</code>, L2-norm, max 256) → Shared MLP (<code>768→512→256</code>) → Dual CORAL + Softmax (`0` monotonicity violations)
          </p>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
        {[
          {
            label: 'Ensemble Full Test Acc',
            val: `${(ft.exact_accuracy * 100).toFixed(2)}%`,
            sub: ft.bootstrap_95_ci ? `95% CI [${(ft.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(ft.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]` : 'n=6,826',
          },
          {
            label: 'Unseen Names (n=4,650)',
            val: `${(un.exact_accuracy * 100).toFixed(2)}%`,
            sub: `Adj ±1 ${(un.adjacent_accuracy_pm1 * 100).toFixed(2)}% · QWK ${un.qwk.toFixed(4)}`,
          },
          {
            label: 'Seen Names (n=2,154)',
            val: `${(sn.exact_accuracy * 100).toFixed(2)}%`,
            sub: `Adj ±1 ${(sn.adjacent_accuracy_pm1 * 100).toFixed(2)}% · QWK ${sn.qwk.toFixed(4)}`,
          },
          {
            label: 'Ordinal Adj ±1 / 3-Tier',
            val: `${(ft.adjacent_accuracy_pm1 * 100).toFixed(2)}%`,
            sub: `3-Tier ${(ft.three_tier_accuracy * 100).toFixed(2)}% · MAE ${ft.ordinal_mae.toFixed(4)}`,
          },
          {
            label: 'Macro-F1 / QWK',
            val: ft.macro_f1.toFixed(4),
            sub: `QWK ${ft.qwk.toFixed(4)} · Seed ± ${(e2m3.per_seed_summary_stats.test_blend_exact_accuracy.std * 100).toFixed(2)}%`,
          },
          {
            label: 'Log Loss / ECE (10-bin)',
            val: ft.multiclass_log_loss.toFixed(4),
            sub: `ECE ${ft.ece.toFixed(4)} · Brier ${ft.multiclass_brier_score.toFixed(4)}`,
          },
        ].map((kpi) => (
          <Card key={kpi.label}>
            <CardContent className="p-4">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">{kpi.label}</p>
              <p className="mt-1 text-xl font-extrabold font-mono text-slate-900 dark:text-white">{kpi.val}</p>
              <p className="mt-0.5 text-[11px] text-slate-500">{kpi.sub}</p>
            </CardContent>
          </Card>
        ))}
      </div>

      {/* Head Diagnostics: CORAL vs Softmax vs Blend */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-cyan-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Dual-Head Diagnostics: CORAL vs. Softmax vs. Selected Blend (Full Test 5-Seed Ensemble)</h3>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-2">Head / Output</th>
                  <th className="py-2 px-2 text-right">Exact Acc</th>
                  <th className="py-2 px-2 text-right">Adj ±1</th>
                  <th className="py-2 px-2 text-right">3-Tier</th>
                  <th className="py-2 px-2 text-right">Macro-F1</th>
                  <th className="py-2 px-2 text-right">MAE ↓</th>
                  <th className="py-2 px-2 text-right">QWK ↑</th>
                  <th className="py-2 px-2 text-right">Log Loss ↓</th>
                  <th className="py-2 pl-2 text-right">ECE ↓</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                {(['coral', 'softmax', 'blend'] as const).map((h) => {
                  const m = e2m3.head_diagnostics_test[h]
                  return (
                    <tr key={h} className={h === 'blend' ? 'bg-emerald-500/10 font-bold' : ''}>
                      <td className="py-2 pr-2 font-sans capitalize">
                        {h === 'coral' ? 'CORAL Ordinal Head' : h === 'softmax' ? 'Softmax Head' : `Blended (w=${e2m3.config.selected_w_coral}, T=${e2m3.config.selected_temperature.toFixed(3)})`}
                      </td>
                      <td className="py-2 px-2 text-right">{(m.exact_accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2 px-2 text-right">{(m.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                      <td className="py-2 px-2 text-right">{(m.three_tier_accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2 px-2 text-right">{m.macro_f1.toFixed(4)}</td>
                      <td className="py-2 px-2 text-right">{m.ordinal_mae.toFixed(4)}</td>
                      <td className="py-2 px-2 text-right">{m.qwk.toFixed(4)}</td>
                      <td className="py-2 px-2 text-right">{m.log_loss.toFixed(4)}</td>
                      <td className="py-2 pl-2 text-right">{m.ece.toFixed(4)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="text-[11px] text-slate-500">
            <strong>Honest head finding:</strong> Softmax alone achieves higher exact accuracy (45.74% vs. CORAL 41.33%) and lower ECE (0.0198), so validation selected <code>w=0.1</code> (90% Softmax + 10% CORAL), which nudges Adjacent ±1 (84.47%) and ordinal MAE (0.7531) slightly better. Temperature scaling (T={e2m3.config.selected_temperature.toFixed(3)}) keeps pre/post Log Loss ~1.311 → 1.310 on test.
          </p>
        </CardContent>
      </Card>

      {/* Generalization Breakdown */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Overlap Generalization &amp; Empty-Name LaBSE Diagnostic</h3>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto space-y-3">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <th className="py-2 pr-2">Slice</th>
                <th className="py-2 px-2 text-right">Rows</th>
                <th className="py-2 px-2 text-right">Exact Acc</th>
                <th className="py-2 px-2 text-right">Adj ±1</th>
                <th className="py-2 px-2 text-right">3-Tier</th>
                <th className="py-2 px-2 text-right">Macro-F1</th>
                <th className="py-2 px-2 text-right">MAE ↓</th>
                <th className="py-2 px-2 text-right">QWK ↑</th>
                <th className="py-2 pl-2 text-right">ECE ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
              {[
                { label: 'Full Test', m: ft },
                { label: 'test_name_unseen', m: un },
                { label: 'test_name_seen', m: sn },
              ].map(({ label, m }) => (
                <tr key={label}>
                  <td className="py-2 pr-2 font-sans font-semibold">{label}</td>
                  <td className="py-2 px-2 text-right">{m.n_samples.toLocaleString()}</td>
                  <td className="py-2 px-2 text-right font-bold">{(m.exact_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{(m.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{(m.three_tier_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{m.macro_f1.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{m.ordinal_mae.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{m.qwk.toFixed(4)}</td>
                  <td className="py-2 pl-2 text-right">{m.ece.toFixed(4)}</td>
                </tr>
              ))}
              <tr className="text-slate-500">
                <td className="py-2 pr-2 font-sans font-semibold">Empty Names (constant non-zero LaBSE)</td>
                <td className="py-2 px-2 text-right">{emp.n_rows}</td>
                <td className="py-2 px-2 text-right">{(emp.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(emp.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(emp.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">—</td>
                <td className="py-2 px-2 text-right">—</td>
                <td className="py-2 px-2 text-right">—</td>
                <td className="py-2 pl-2 text-right">—</td>
              </tr>
            </tbody>
          </table>
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/[0.05] p-3 text-[11px] flex items-start gap-2 text-slate-700 dark:text-slate-200">
            <AlertTriangle className="h-4 w-4 text-amber-500 shrink-0 mt-0.5" />
            <span>
              <strong>Empty String Embedding Check:</strong> Unlike TF-IDF all-zero vectors, LaBSE maps <code>&quot;&quot;</code> to an identical non-zero L2-normalized vector (<code>norm = {e2m3.embedding_metadata.empty_string_embedding_diagnostic.normalized_l2_norm}</code>) from BERT&apos;s <code>[CLS]/[SEP]</code> representation, yielding constant predictions (all 22 predicted Grade <code>B</code>).
            </span>
          </div>
        </CardContent>
      </Card>

      {/* Paired Comparisons + Individual Seeds */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <GitCompare className="h-4 w-4 text-cyan-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Paired Comparisons vs. E1 M1, E2 M1, and E2 M2</h3>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-2">Comparator (Slice)</th>
                  <th className="py-2 px-2 text-right">Δ Acc (pp)</th>
                  <th className="py-2 px-2 text-right">Δ Adj ±1</th>
                  <th className="py-2 px-2 text-right">Δ QWK</th>
                  <th className="py-2 pl-2 text-right">McNemar p</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                {[
                  { label: 'vs E1 M1 · Full Test', s: e2m3.paired_vs_e1_m1.full_test },
                  { label: 'vs E2 M1 (Product LogReg) · Full Test', s: e2m3.paired_vs_e2_m1.full_test },
                  { label: 'vs E2 M1 (Product LogReg) · Unseen', s: e2m3.paired_vs_e2_m1.test_name_unseen },
                  { label: 'vs E2 M2 (Product XGBoost) · Full Test', s: e2m3.paired_vs_e2_m2.full_test },
                  { label: 'vs E2 M2 (Product XGBoost) · Unseen', s: e2m3.paired_vs_e2_m2.test_name_unseen },
                ].map(({ label, s }) => (
                  <tr key={label}>
                    <td className="py-2 pr-2 font-sans font-semibold">{label}</td>
                    <td className={`py-2 px-2 text-right font-bold ${s.delta_e2m2_minus_comp.exact_accuracy_pp >= 0 ? 'text-emerald-500' : 'text-rose-500'}`}>
                      {s.delta_e2m2_minus_comp.exact_accuracy_pp >= 0 ? '+' : ''}{s.delta_e2m2_minus_comp.exact_accuracy_pp.toFixed(2)} pp
                    </td>
                    <td className={`py-2 px-2 text-right ${s.delta_e2m2_minus_comp.adjacent_accuracy_pp >= 0 ? 'text-emerald-500' : 'text-slate-500'}`}>
                      {s.delta_e2m2_minus_comp.adjacent_accuracy_pp >= 0 ? '+' : ''}{s.delta_e2m2_minus_comp.adjacent_accuracy_pp.toFixed(2)} pp
                    </td>
                    <td className={`py-2 px-2 text-right ${s.delta_e2m2_minus_comp.qwk >= 0 ? 'text-emerald-500' : 'text-slate-500'}`}>
                      {s.delta_e2m2_minus_comp.qwk >= 0 ? '+' : ''}{s.delta_e2m2_minus_comp.qwk.toFixed(4)}
                    </td>
                    <td className="py-2 pl-2 text-right">{s.mcnemar.exact_binomial_p_value.toExponential(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Five-Seed Breakdown (Seeds 0–4)</h3>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-2">Seed</th>
                  <th className="py-2 px-2 text-right">Best Ep</th>
                  <th className="py-2 px-2 text-right">Blend Acc</th>
                  <th className="py-2 px-2 text-right">Adj ±1</th>
                  <th className="py-2 px-2 text-right">QWK</th>
                  <th className="py-2 pl-2 text-right">Softmax / CORAL</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                {e2m3.per_seed_runs.map((r) => (
                  <tr key={r.seed}>
                    <td className="py-2 pr-2">Seed {r.seed}</td>
                    <td className="py-2 px-2 text-right">{r.best_epoch}</td>
                    <td className="py-2 px-2 text-right font-bold">{(r.test_blend_exact_accuracy * 100).toFixed(2)}%</td>
                    <td className="py-2 px-2 text-right">{(r.test_blend_adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                    <td className="py-2 px-2 text-right">{r.test_blend_qwk.toFixed(4)}</td>
                    <td className="py-2 pl-2 text-right">{(r.test_softmax_exact_accuracy * 100).toFixed(2)}% / {(r.test_coral_exact_accuracy * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </div>

      {/* Per-Class Chart & Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Full Test Per-Class Performance (A+ through F)</h3>
          </CardHeader>
          <CardContent>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={perClassChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="grade" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Precision" fill="#06b6d4" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Recall" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="F1" fill="#10b981" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              7-Class Confusion Matrix ({cmScope === 'full' ? 'Full Test n=6,826' : 'test_name_unseen n=4,650'})
            </h3>
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => setCmScope('full')}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold ${cmScope === 'full' ? 'bg-cyan-500 text-white' : 'bg-slate-200/70 dark:bg-slate-800 text-slate-600 dark:text-slate-300'}`}
              >
                Full Test
              </button>
              <button
                type="button"
                onClick={() => setCmScope('unseen')}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold ${cmScope === 'unseen' ? 'bg-cyan-500 text-white' : 'bg-slate-200/70 dark:bg-slate-800 text-slate-600 dark:text-slate-300'}`}
              >
                Unseen Only
              </button>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-[11px] text-center font-mono">
              <thead>
                <tr className="text-slate-500 border-b border-slate-200 dark:border-slate-800">
                  <th className="py-1.5 text-left">True \ Pred</th>
                  {SEVEN_GRADES.map((g) => (
                    <th key={g} className="py-1.5 px-1.5">{g}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                {cm.map((row, ri) => (
                  <tr key={ri}>
                    <td className="py-1.5 pr-2 text-left font-sans font-bold text-slate-700 dark:text-slate-200">{SEVEN_GRADES[ri]}</td>
                    {row.map((val, ci) => (
                      <td
                        key={ci}
                        className={`py-1.5 px-1.5 rounded ${ri === ci ? 'font-bold bg-emerald-500/15 text-emerald-600 dark:text-emerald-400' : ''}`}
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
      </div>

      {/* Organic Cue & Multilingual Limitations */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Organic Cues &amp; Multilingual Limitation Summary</h3>
          </div>
        </CardHeader>
        <CardContent className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4 space-y-1.5">
            <p className="font-bold text-slate-900 dark:text-white">Organic Cue Subgroup</p>
            <p className="text-slate-600 dark:text-slate-300">
              Organic cue present (<code>n={e2m3.organic_cue_analysis.test_organic_cue_present.n}</code>): <strong>{(e2m3.organic_cue_analysis.test_organic_cue_present.exact_accuracy * 100).toFixed(2)}%</strong> Acc (Adj ±1 <strong>{(e2m3.organic_cue_analysis.test_organic_cue_present.adjacent_accuracy_pm1 * 100).toFixed(2)}%</strong>) vs. absent (<code>n={e2m3.organic_cue_analysis.test_organic_cue_absent.n}</code>): <strong>{(e2m3.organic_cue_analysis.test_organic_cue_absent.exact_accuracy * 100).toFixed(2)}%</strong> Acc.
            </p>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4 space-y-1 text-slate-600 dark:text-slate-300">
            <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
              Interpretation
            </p>
            <p>Frozen LaBSE gives strong ordinal calibration (+3.24 pp Adj ±1 and +0.0386 QWK over E2 M2 XGBoost), while sparse lexical TF-IDF LogReg (E2 M1) retains higher exact accuracy (+4.38 pp) on short brand/product tokens.</p>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
