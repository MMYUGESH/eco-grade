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
import { AlertTriangle, CheckCircle2, ShieldCheck, Layers, GitCompare } from 'lucide-react'
import type { Phase2aE2M1Result } from '../lib/api'
import { Badge, Card, CardContent, CardHeader } from './ui/primitives'

const SEVEN_GRADES = ['A+', 'A', 'B', 'C', 'D', 'E', 'F']

export const FALLBACK_E2_M1: Phase2aE2M1Result = {
  model_name: 'E2 Model 1 — Product-Only TF-IDF + Multinomial Logistic Regression',
  experiment_id: 'E2 / Model 1',
  split_strategy: 'Strategy A (A_conservative)',
  input_column: 'product_name_normalized',
  selected_config: {
    C: 1.0,
    solver: 'saga',
    random_state: 0,
    final_max_iter: 1000,
    final_n_iter: 28,
    converged: true,
    word_vocab_size: 15373,
    char_vocab_size: 40064,
    combined_features: 55437,
  },
  preprocessing_stats: {
    train: { n_rows: 31850, missing_na_count: 0, total_empty_count: 228, empty_pct: 0.7159, rows_with_non_ascii_accents: 12475 },
    validation: { n_rows: 6826, missing_na_count: 0, total_empty_count: 32, empty_pct: 0.4688, rows_with_non_ascii_accents: 2604 },
    test: { n_rows: 6826, missing_na_count: 0, total_empty_count: 22, empty_pct: 0.3223, rows_with_non_ascii_accents: 2611 },
  },
  hyperparameter_search: [
    { C: 0.01, val_exact_accuracy: 0.3784, val_adjacent_accuracy: 0.7285, val_three_tier_accuracy: 0.6679, val_macro_f1: 0.2933, val_mae: 1.0356, val_qwk: 0.4852, final_n_iter: 20, final_max_iter: 1000, converged: true, training_time_sec: 0.6203 },
    { C: 0.1, val_exact_accuracy: 0.4637, val_adjacent_accuracy: 0.8207, val_three_tier_accuracy: 0.7362, val_macro_f1: 0.4420, val_mae: 0.7867, val_qwk: 0.7173, final_n_iter: 23, final_max_iter: 1000, converged: true, training_time_sec: 0.7020 },
    { C: 1.0, val_exact_accuracy: 0.4972, val_adjacent_accuracy: 0.8520, val_three_tier_accuracy: 0.7640, val_macro_f1: 0.5013, val_mae: 0.6979, val_qwk: 0.7849, final_n_iter: 28, final_max_iter: 1000, converged: true, training_time_sec: 0.8625 },
    { C: 10.0, val_exact_accuracy: 0.4874, val_adjacent_accuracy: 0.8471, val_three_tier_accuracy: 0.7609, val_macro_f1: 0.4966, val_mae: 0.7121, val_qwk: 0.7828, final_n_iter: 88, final_max_iter: 1000, converged: true, training_time_sec: 2.6576 },
  ],
  val_word_vs_char_ablation: {
    word_only: { vocab: 15373, val_exact_acc: 0.4911, val_macro_f1: 0.4941, val_qwk: 0.7753 },
    char_only: { vocab: 40064, val_exact_acc: 0.4780, val_macro_f1: 0.4775, val_qwk: 0.7514 },
    combined: { vocab: 55437, val_exact_acc: 0.4972, val_macro_f1: 0.5013, val_qwk: 0.7849 },
  },
  full_test_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.4993,
    adjacent_accuracy_pm1: 0.8488,
    three_tier_accuracy: 0.7687,
    macro_precision: 0.5302,
    macro_recall: 0.4970,
    macro_f1: 0.5055,
    weighted_precision: 0.5008,
    weighted_recall: 0.4993,
    weighted_f1: 0.4983,
    three_tier_macro_precision: 0.75,
    three_tier_macro_recall: 0.73,
    three_tier_macro_f1: 0.74,
    ordinal_mae: 0.6978,
    off_by_2_or_more_pct: 15.1187,
    qwk: 0.7846,
    multiclass_log_loss: 1.2428,
    multiclass_brier_score: 0.6314,
    ece: 0.0228,
    confusion_matrix_7class_counts: [
      [674, 259, 103, 32, 5, 8, 0],
      [352, 546, 209, 93, 15, 14, 0],
      [132, 233, 618, 245, 89, 10, 0],
      [30, 53, 206, 634, 210, 68, 8],
      [21, 21, 111, 253, 499, 157, 15],
      [3, 4, 29, 105, 174, 332, 32],
      [2, 3, 10, 10, 38, 56, 105],
    ],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4993, std: 0.0062, ci_95_low: 0.4862, ci_95_high: 0.5107 },
      adjacent_accuracy_pm1: { mean: 0.8488, std: 0.004, ci_95_low: 0.8400, ci_95_high: 0.8570 },
      three_tier_accuracy: { mean: 0.7687, std: 0.005, ci_95_low: 0.7585, ci_95_high: 0.7788 },
      macro_f1: { mean: 0.5055, std: 0.007, ci_95_low: 0.4910, ci_95_high: 0.5190 },
      ordinal_mae: { mean: 0.6978, std: 0.011, ci_95_low: 0.6770, ci_95_high: 0.7190 },
      multiclass_log_loss: { mean: 1.2428, std: 0.010, ci_95_low: 1.2230, ci_95_high: 1.2620 },
      multiclass_brier_score: { mean: 0.6314, std: 0.005, ci_95_low: 0.6220, ci_95_high: 0.6410 },
      ece: { mean: 0.0228, std: 0.004, ci_95_low: 0.0150, ci_95_high: 0.0320 },
    },
  },
  test_name_unseen_metrics: {
    n_samples: 4650,
    exact_accuracy: 0.4822,
    adjacent_accuracy_pm1: 0.8357,
    three_tier_accuracy: 0.7512,
    macro_precision: 0.505,
    macro_recall: 0.472,
    macro_f1: 0.4810,
    weighted_precision: 0.484,
    weighted_recall: 0.4822,
    weighted_f1: 0.4813,
    three_tier_macro_precision: 0.73,
    three_tier_macro_recall: 0.71,
    three_tier_macro_f1: 0.72,
    ordinal_mae: 0.7404,
    off_by_2_or_more_pct: 16.4301,
    qwk: 0.7559,
    multiclass_log_loss: 1.2896,
    multiclass_brier_score: 0.6464,
    ece: 0.0234,
    confusion_matrix_7class_counts: [
      [452, 165, 82, 24, 4, 6, 0],
      [210, 341, 174, 64, 12, 11, 0],
      [76, 157, 445, 190, 71, 10, 0],
      [29, 33, 144, 400, 155, 50, 6],
      [19, 19, 75, 173, 344, 100, 12],
      [3, 4, 23, 74, 117, 200, 17],
      [2, 3, 10, 8, 34, 42, 60],
    ],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4822, std: 0.007, ci_95_low: 0.4682, ci_95_high: 0.4961 },
      adjacent_accuracy_pm1: { mean: 0.8357, std: 0.005, ci_95_low: 0.825, ci_95_high: 0.846 },
      three_tier_accuracy: { mean: 0.7512, std: 0.006, ci_95_low: 0.739, ci_95_high: 0.763 },
      macro_f1: { mean: 0.4810, std: 0.008, ci_95_low: 0.465, ci_95_high: 0.497 },
      ordinal_mae: { mean: 0.7404, std: 0.013, ci_95_low: 0.715, ci_95_high: 0.766 },
      multiclass_log_loss: { mean: 1.2896, std: 0.012, ci_95_low: 1.266, ci_95_high: 1.313 },
      multiclass_brier_score: { mean: 0.6464, std: 0.006, ci_95_low: 0.635, ci_95_high: 0.658 },
      ece: { mean: 0.0234, std: 0.005, ci_95_low: 0.014, ci_95_high: 0.034 },
    },
  },
  test_name_seen_metrics: {
    n_samples: 2154,
    exact_accuracy: 0.5399,
    adjacent_accuracy_pm1: 0.8816,
    three_tier_accuracy: 0.8097,
    macro_precision: 0.58,
    macro_recall: 0.548,
    macro_f1: 0.5579,
    weighted_precision: 0.545,
    weighted_recall: 0.5399,
    weighted_f1: 0.5379,
    three_tier_macro_precision: 0.80,
    three_tier_macro_recall: 0.79,
    three_tier_macro_f1: 0.79,
    ordinal_mae: 0.5961,
    off_by_2_or_more_pct: 11.8384,
    qwk: 0.8465,
    multiclass_log_loss: 1.1352,
    multiclass_brier_score: 0.5967,
    ece: 0.0338,
    confusion_matrix_7class_counts: [],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5399, std: 0.010, ci_95_low: 0.5181, ci_95_high: 0.5585 },
      adjacent_accuracy_pm1: { mean: 0.8816, std: 0.007, ci_95_low: 0.868, ci_95_high: 0.895 },
      three_tier_accuracy: { mean: 0.8097, std: 0.008, ci_95_low: 0.793, ci_95_high: 0.826 },
      macro_f1: { mean: 0.5579, std: 0.012, ci_95_low: 0.534, ci_95_high: 0.581 },
      ordinal_mae: { mean: 0.5961, std: 0.018, ci_95_low: 0.561, ci_95_high: 0.631 },
      multiclass_log_loss: { mean: 1.1352, std: 0.018, ci_95_low: 1.100, ci_95_high: 1.170 },
      multiclass_brier_score: { mean: 0.5967, std: 0.009, ci_95_low: 0.579, ci_95_high: 0.614 },
      ece: { mean: 0.0338, std: 0.007, ci_95_low: 0.021, ci_95_high: 0.048 },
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
  e1_m1_paired_comparison: {
    full_test: {
      n_rows: 6826,
      e2_m1_point: { exact_accuracy: 0.4993, adjacent_accuracy_pm1: 0.8488, three_tier_accuracy: 0.7687, macro_f1: 0.5055, ordinal_mae: 0.6978, qwk: 0.7846, multiclass_log_loss: 1.2428 },
      e1_m1_point: { exact_accuracy: 0.5158, adjacent_accuracy_pm1: 0.8601, three_tier_accuracy: 0.7703, macro_f1: 0.5185, ordinal_mae: 0.6767, qwk: 0.7869, multiclass_log_loss: 1.1967 },
      delta_e2_minus_e1: { exact_accuracy_pp: -1.66, adjacent_accuracy_pp: -1.13, three_tier_accuracy_pp: -0.16, macro_f1: -0.0130, ordinal_mae: 0.0211, qwk: -0.0023, multiclass_log_loss: 0.0461 },
      mcnemar: { e1_wrong_e2_correct: 1094, e1_correct_e2_wrong: 1207, exact_binomial_p_value: 0.01486 },
    },
    test_name_unseen: {
      n_rows: 4650,
      e2_m1_point: { exact_accuracy: 0.4822, adjacent_accuracy_pm1: 0.8357, three_tier_accuracy: 0.7512, macro_f1: 0.4810, ordinal_mae: 0.7404, qwk: 0.7559, multiclass_log_loss: 1.2896 },
      e1_m1_point: { exact_accuracy: 0.5043, adjacent_accuracy_pm1: 0.8510, three_tier_accuracy: 0.7574, macro_f1: 0.5098, ordinal_mae: 0.6978, qwk: 0.7758, multiclass_log_loss: 1.2279 },
      delta_e2_minus_e1: { exact_accuracy_pp: -2.22, adjacent_accuracy_pp: -1.53, three_tier_accuracy_pp: -0.62, macro_f1: -0.0288, ordinal_mae: 0.0426, qwk: -0.0199, multiclass_log_loss: 0.0617 },
      mcnemar: { e1_wrong_e2_correct: 749, e1_correct_e2_wrong: 852, exact_binomial_p_value: 0.008059 },
    },
    test_name_seen: {
      n_rows: 2154,
      e2_m1_point: { exact_accuracy: 0.5399, adjacent_accuracy_pm1: 0.8816, three_tier_accuracy: 0.8097, macro_f1: 0.5579, ordinal_mae: 0.5961, qwk: 0.8465, multiclass_log_loss: 1.1352 },
      e1_m1_point: { exact_accuracy: 0.5409, adjacent_accuracy_pm1: 0.8798, three_tier_accuracy: 0.7990, macro_f1: 0.5356, ordinal_mae: 0.6305, qwk: 0.8097, multiclass_log_loss: 1.1288 },
      delta_e2_minus_e1: { exact_accuracy_pp: -0.09, adjacent_accuracy_pp: 0.19, three_tier_accuracy_pp: 1.07, macro_f1: 0.0223, ordinal_mae: -0.0344, qwk: 0.0368, multiclass_log_loss: 0.0064 },
      mcnemar: { e1_wrong_e2_correct: 344, e1_correct_e2_wrong: 342, exact_binomial_p_value: 0.968 },
    },
  },
  organic_cue_analysis: {
    prevalence: {
      train: { count: 1966, total: 31850, pct: 6.17 },
      validation: { count: 438, total: 6826, pct: 6.42 },
      test: { count: 405, total: 6826, pct: 5.93 },
    },
    test_organic_cue_present: { n: 405, exact_accuracy: 0.5778, adjacent_accuracy_pm1: 0.8543, three_tier_accuracy: 0.8049, qwk: 0.6807 },
    test_organic_cue_absent: { n: 6421, exact_accuracy: 0.4943, adjacent_accuracy_pm1: 0.8485, three_tier_accuracy: 0.7664, qwk: 0.7842 },
  },
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.5552, recall: 0.6235, f1: 0.5874, support: 1081, predicted_count: 1214 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.4879, recall: 0.4443, f1: 0.4651, support: 1229, predicted_count: 1119 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.4806, recall: 0.4657, f1: 0.4730, support: 1327, predicted_count: 1286 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4621, recall: 0.5244, f1: 0.4913, support: 1209, predicted_count: 1372 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4845, recall: 0.4633, f1: 0.4737, support: 1077, predicted_count: 1030 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.5147, recall: 0.4890, f1: 0.5015, support: 679, predicted_count: 645 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.6562, recall: 0.4688, f1: 0.5469, support: 224, predicted_count: 160 },
  ],
  timings_sec: { inference_sec: 0.0044, total_execution_sec: 15.55 },
  peak_rss_mb: 393.61,
}

export function E2ProductM1Panel({ e2m1 }: { e2m1: Phase2aE2M1Result }) {
  const [cmScope, setCmScope] = useState<'full' | 'unseen'>('full')

  const ft = e2m1.full_test_metrics
  const un = e2m1.test_name_unseen_metrics
  const sn = e2m1.test_name_seen_metrics
  const emp = e2m1.empty_name_metrics

  const perClassChart = e2m1.per_class_metrics.map((r) => ({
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
            <Badge variant="info">Model 1 of 5 · Completed</Badge>
            <Badge variant="info">Selected: C = {e2m1.selected_config.C} · Converged ({e2m1.selected_config.final_n_iter} iters)</Badge>
          </div>
          <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
            Product-Only TF-IDF + Multinomial Logistic Regression
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Input: <code>product_name_normalized</code> (Unicode NFC preserved) · Word (1,2) ({e2m1.selected_config.word_vocab_size.toLocaleString()}) + Char (3,5) ({e2m1.selected_config.char_vocab_size.toLocaleString()}) = {e2m1.selected_config.combined_features.toLocaleString()} sparse features · Runtime {e2m1.timings_sec.total_execution_sec.toFixed(2)}s
          </p>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
        {[
          {
            label: 'Full Test Exact Acc',
            val: `${(ft.exact_accuracy * 100).toFixed(2)}%`,
            sub: ft.bootstrap_95_ci ? `95% CI [${(ft.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(ft.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]` : 'n=6,826',
          },
          {
            label: 'Unseen Names (n=4,650)',
            val: `${(un.exact_accuracy * 100).toFixed(2)}%`,
            sub: `Macro-F1 ${un.macro_f1.toFixed(4)} · QWK ${un.qwk.toFixed(4)}`,
          },
          {
            label: 'Seen Names (n=2,154)',
            val: `${(sn.exact_accuracy * 100).toFixed(2)}%`,
            sub: `Macro-F1 ${sn.macro_f1.toFixed(4)} · QWK ${sn.qwk.toFixed(4)}`,
          },
          {
            label: 'Full Test Adj ±1 / 3-Tier',
            val: `${(ft.adjacent_accuracy_pm1 * 100).toFixed(2)}%`,
            sub: `3-Tier ${(ft.three_tier_accuracy * 100).toFixed(2)}% · Off-by-≥2 ${ft.off_by_2_or_more_pct.toFixed(2)}%`,
          },
          {
            label: 'Full Test Macro-F1 / QWK',
            val: ft.macro_f1.toFixed(4),
            sub: `QWK ${ft.qwk.toFixed(4)} · MAE ${ft.ordinal_mae.toFixed(4)}`,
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

      {/* Overlap Warning */}
      <Card className="border-amber-500/40 bg-amber-500/[0.06]">
        <CardContent className="p-4 flex items-start gap-3 text-xs text-slate-700 dark:text-slate-200">
          <AlertTriangle className="h-4 w-4 text-amber-500 shrink-0 mt-0.5" />
          <div>
            <strong>Product-Name Overlap Disclosure:</strong> 31.56% of test rows (<code>2,154 / 6,826</code>) share an exact normalized name with training data and score <strong>53.99%</strong>, whereas unseen names (<code>4,650</code> rows) drop by <strong>-5.77 pp</strong> to <strong>48.22%</strong>. Empty names (<code>22</code> rows, 0.32%) produce all-zero TF-IDF vectors and are predicted from the Logistic Regression intercept alone (<code>13.64%</code> acc).
          </div>
        </CardContent>
      </Card>

      {/* Generalization Breakdown */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-cyan-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test Generalization Breakdown (Full Test vs. Unseen vs. Seen vs. Empty)</h3>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <th className="py-2 pr-2">Test Slice</th>
                <th className="py-2 px-2 text-right">Rows</th>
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
              {[
                { label: 'Full Test', m: ft },
                { label: 'test_name_unseen', m: un },
                { label: 'test_name_seen', m: sn },
              ].map(({ label, m }) => (
                <tr key={label}>
                  <td className="py-2 pr-2 font-sans font-semibold text-slate-800 dark:text-slate-200">{label}</td>
                  <td className="py-2 px-2 text-right">{m.n_samples.toLocaleString()}</td>
                  <td className="py-2 px-2 text-right font-bold">{(m.exact_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{(m.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{(m.three_tier_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{m.macro_f1.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{m.ordinal_mae.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{m.qwk.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{m.multiclass_log_loss.toFixed(4)}</td>
                  <td className="py-2 pl-2 text-right">{m.ece.toFixed(4)}</td>
                </tr>
              ))}
              <tr className="text-slate-500">
                <td className="py-2 pr-2 font-sans font-semibold">Empty / Missing (intercept-only)</td>
                <td className="py-2 px-2 text-right">{emp.n_rows}</td>
                <td className="py-2 px-2 text-right">{(emp.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(emp.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(emp.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">—</td>
                <td className="py-2 px-2 text-right">—</td>
                <td className="py-2 px-2 text-right">—</td>
                <td className="py-2 px-2 text-right">—</td>
                <td className="py-2 pl-2 text-right">—</td>
              </tr>
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* Paired Comparison vs E1 LogReg */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <GitCompare className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Paired Comparison vs. Ingredients-Only TF-IDF + LogReg (Identical Test Row IDs)
            </h3>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <th className="py-2 pr-2">Slice (n)</th>
                <th className="py-2 px-2 text-right">Product-Only Acc</th>
                <th className="py-2 px-2 text-right">Ingredients-Only Acc</th>
                <th className="py-2 px-2 text-right">Δ Acc (pp)</th>
                <th className="py-2 px-2 text-right">Δ Macro-F1</th>
                <th className="py-2 px-2 text-right">Δ MAE</th>
                <th className="py-2 px-2 text-right">Δ QWK</th>
                <th className="py-2 pl-2 text-right">McNemar p</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
              {[
                { label: 'Full Test (6,826)', s: e2m1.e1_m1_paired_comparison.full_test },
                { label: 'test_name_unseen (4,650)', s: e2m1.e1_m1_paired_comparison.test_name_unseen },
                { label: 'test_name_seen (2,154)', s: e2m1.e1_m1_paired_comparison.test_name_seen },
              ].map(({ label, s }) => (
                <tr key={label}>
                  <td className="py-2 pr-2 font-sans font-semibold text-slate-800 dark:text-slate-200">{label}</td>
                  <td className="py-2 px-2 text-right">{(s.e2_m1_point.exact_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 px-2 text-right">{(s.e1_m1_point.exact_accuracy * 100).toFixed(2)}%</td>
                  <td className={`py-2 px-2 text-right font-bold ${s.delta_e2_minus_e1.exact_accuracy_pp >= 0 ? 'text-emerald-500' : 'text-rose-500'}`}>
                    {s.delta_e2_minus_e1.exact_accuracy_pp >= 0 ? '+' : ''}{s.delta_e2_minus_e1.exact_accuracy_pp.toFixed(2)} pp
                  </td>
                  <td className="py-2 px-2 text-right">{s.delta_e2_minus_e1.macro_f1 >= 0 ? '+' : ''}{s.delta_e2_minus_e1.macro_f1.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{s.delta_e2_minus_e1.ordinal_mae >= 0 ? '+' : ''}{s.delta_e2_minus_e1.ordinal_mae.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{s.delta_e2_minus_e1.qwk >= 0 ? '+' : ''}{s.delta_e2_minus_e1.qwk.toFixed(4)}</td>
                  <td className="py-2 pl-2 text-right">{s.mcnemar.exact_binomial_p_value.toExponential(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* C Tuning + Word vs Char Validation Ablation */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Hyperparameter Search &amp; Convergence (Validation)</h3>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-2">C</th>
                  <th className="py-2 px-2 text-right">Val Acc</th>
                  <th className="py-2 px-2 text-right">Val Macro-F1</th>
                  <th className="py-2 px-2 text-right">Val QWK</th>
                  <th className="py-2 pl-2 text-right">Iters (Conv)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                {e2m1.hyperparameter_search.map((r) => (
                  <tr key={r.C} className={r.C === e2m1.selected_config.C ? 'bg-emerald-500/10 font-bold' : ''}>
                    <td className="py-2 pr-2">
                      {r.C} {r.C === e2m1.selected_config.C && <Badge variant="emerald">Selected</Badge>}
                    </td>
                    <td className="py-2 px-2 text-right">{(r.val_exact_accuracy * 100).toFixed(2)}%</td>
                    <td className="py-2 px-2 text-right">{r.val_macro_f1.toFixed(4)}</td>
                    <td className="py-2 px-2 text-right">{r.val_qwk.toFixed(4)}</td>
                    <td className="py-2 pl-2 text-right">{r.final_n_iter}/{r.final_max_iter} ({r.converged ? 'Yes' : 'No'})</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Word vs. Character TF-IDF Validation Ablation (C=1.0)</h3>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <table className="w-full text-left">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-2">Feature Set</th>
                  <th className="py-2 px-2 text-right">Vocab</th>
                  <th className="py-2 px-2 text-right">Val Acc</th>
                  <th className="py-2 px-2 text-right">Val Macro-F1</th>
                  <th className="py-2 pl-2 text-right">Val QWK</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                {[
                  { name: 'Word (1,2) only', d: e2m1.val_word_vs_char_ablation.word_only },
                  { name: 'Char (3,5) only', d: e2m1.val_word_vs_char_ablation.char_only },
                  { name: 'Combined Word + Char', d: e2m1.val_word_vs_char_ablation.combined },
                ].map(({ name, d }) => (
                  <tr key={name} className={name.startsWith('Combined') ? 'bg-emerald-500/10 font-bold' : ''}>
                    <td className="py-2 pr-2 font-sans">{name}</td>
                    <td className="py-2 px-2 text-right">{d.vocab.toLocaleString()}</td>
                    <td className="py-2 px-2 text-right">{(d.val_exact_acc * 100).toFixed(2)}%</td>
                    <td className="py-2 px-2 text-right">{d.val_macro_f1.toFixed(4)}</td>
                    <td className="py-2 pl-2 text-right">{d.val_qwk.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-[11px] text-slate-500">
              Both word unigrams/bigrams and multilingual character 3–5 grams contribute complementary signal (+0.61 pp exact acc and +0.0072 Macro-F1 over word-only).
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Per-Class Chart + 7-Class CM */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Full Test Per-Class Performance (A+ through F)</h3>
          </CardHeader>
          <CardContent className="space-y-4">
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

      {/* Organic Cue & Limitation Audit */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Organic-Cue Audit &amp; Product-Name Limitation Disclosures</h3>
          </div>
        </CardHeader>
        <CardContent className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4 space-y-2">
            <p className="font-bold text-slate-900 dark:text-white">Textual Organic Cue Analysis</p>
            <p className="text-slate-600 dark:text-slate-300">
              Prevalence: Train <strong>{e2m1.organic_cue_analysis.prevalence.train.count.toLocaleString()}</strong> ({e2m1.organic_cue_analysis.prevalence.train.pct}%) · Val <strong>{e2m1.organic_cue_analysis.prevalence.validation.count}</strong> ({e2m1.organic_cue_analysis.prevalence.validation.pct}%) · Test <strong>{e2m1.organic_cue_analysis.prevalence.test.count}</strong> ({e2m1.organic_cue_analysis.prevalence.test.pct}%).
            </p>
            <div className="grid grid-cols-2 gap-2 font-mono">
              <div className="rounded-lg bg-slate-100 dark:bg-slate-900 p-2.5">
                <p className="font-sans text-[11px] text-slate-500">Organic cue present (n={e2m1.organic_cue_analysis.test_organic_cue_present.n})</p>
                <p className="font-bold">{(e2m1.organic_cue_analysis.test_organic_cue_present.exact_accuracy * 100).toFixed(2)}% acc · QWK {e2m1.organic_cue_analysis.test_organic_cue_present.qwk.toFixed(3)}</p>
              </div>
              <div className="rounded-lg bg-slate-100 dark:bg-slate-900 p-2.5">
                <p className="font-sans text-[11px] text-slate-500">No organic cue (n={e2m1.organic_cue_analysis.test_organic_cue_absent.n})</p>
                <p className="font-bold">{(e2m1.organic_cue_analysis.test_organic_cue_absent.exact_accuracy * 100).toFixed(2)}% acc · QWK {e2m1.organic_cue_analysis.test_organic_cue_absent.qwk.toFixed(3)}</p>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4 space-y-1.5 text-slate-600 dark:text-slate-300">
            <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
              Key Limitations Disclosed
            </p>
            <ul className="list-disc pl-4 space-y-1">
              <li><strong>Embedded brand names:</strong> Brands are excluded as a separate feature, yet product names frequently embed brand strings.</li>
              <li><strong>Category shortcuts:</strong> Words like <em>chocolat, fromage, huile d&apos;olive</em> correlate with Eco-Score category priors without reading ingredients.</li>
              <li><strong>Textual organic cues:</strong> Words like <em>bio / biologique</em> act as textual label proxies rather than verified certification.</li>
            </ul>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
