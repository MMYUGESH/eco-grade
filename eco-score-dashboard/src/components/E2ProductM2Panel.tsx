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
import { AlertTriangle, CheckCircle2, GitCompare, Layers, ShieldCheck, Sparkles } from 'lucide-react'
import type { Phase2aE2M2Result } from '../lib/api'
import { Badge, Card, CardContent, CardHeader } from './ui/primitives'

const SEVEN_GRADES = ['A+', 'A', 'B', 'C', 'D', 'E', 'F']

export const FALLBACK_E2_M2: Phase2aE2M2Result = {
  model_name: 'E2 Model 2 — Product-Only TF-IDF + Multiclass XGBoost (5-Seed Ensemble)',
  experiment_id: 'E2 / Model 2',
  split_strategy: 'Strategy A (A_conservative)',
  input_column: 'product_name_normalized',
  xgboost_version: '2.1.4',
  seeds: [0, 1, 2, 3, 4],
  tfidf: {
    combined_features: 30000,
    word_tfidf: { vocab_size: 15000, max_features: 15000 },
    char_tfidf: { vocab_size: 15000, max_features: 15000 },
  },
  per_seed_runs: [
    { seed: 0, best_iteration: 249, best_n_estimators: 250, fit_sec: 126.4, val_exact_accuracy: 0.4703, val_macro_f1: 0.4809, val_mlogloss: 1.4091, test_exact_accuracy: 0.4626, test_adjacent_accuracy_pm1: 0.8126, test_three_tier_accuracy: 0.7306, test_macro_f1: 0.4618, test_ordinal_mae: 0.7981, test_qwk: 0.7225 },
    { seed: 1, best_iteration: 249, best_n_estimators: 250, fit_sec: 125.9, val_exact_accuracy: 0.4725, val_macro_f1: 0.4865, val_mlogloss: 1.4051, test_exact_accuracy: 0.4647, test_adjacent_accuracy_pm1: 0.8135, test_three_tier_accuracy: 0.7316, test_macro_f1: 0.4646, test_ordinal_mae: 0.7984, test_qwk: 0.7201 },
    { seed: 2, best_iteration: 249, best_n_estimators: 250, fit_sec: 121.8, val_exact_accuracy: 0.4711, val_macro_f1: 0.4830, val_mlogloss: 1.4081, test_exact_accuracy: 0.4647, test_adjacent_accuracy_pm1: 0.8100, test_three_tier_accuracy: 0.7351, test_macro_f1: 0.4658, test_ordinal_mae: 0.7986, test_qwk: 0.7199 },
    { seed: 3, best_iteration: 249, best_n_estimators: 250, fit_sec: 121.2, val_exact_accuracy: 0.4686, val_macro_f1: 0.4817, val_mlogloss: 1.4083, test_exact_accuracy: 0.4629, test_adjacent_accuracy_pm1: 0.8082, test_three_tier_accuracy: 0.7293, test_macro_f1: 0.4635, test_ordinal_mae: 0.8053, test_qwk: 0.7165 },
    { seed: 4, best_iteration: 249, best_n_estimators: 250, fit_sec: 121.9, val_exact_accuracy: 0.4672, val_macro_f1: 0.4785, val_mlogloss: 1.4076, test_exact_accuracy: 0.4635, test_adjacent_accuracy_pm1: 0.8137, test_three_tier_accuracy: 0.7301, test_macro_f1: 0.4638, test_ordinal_mae: 0.7955, test_qwk: 0.7216 },
  ],
  per_seed_summary_stats: {
    test_exact_accuracy: { mean: 0.4637, std: 0.0010 },
    test_macro_f1: { mean: 0.4639, std: 0.0015 },
    test_qwk: { mean: 0.7201, std: 0.0023 },
  },
  ensemble_validation_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.4710,
    adjacent_accuracy_pm1: 0.8167,
    three_tier_accuracy: 0.7367,
    macro_precision: 0.50,
    macro_recall: 0.47,
    macro_f1: 0.4823,
    weighted_precision: 0.47,
    weighted_recall: 0.4710,
    weighted_f1: 0.470,
    three_tier_macro_precision: 0.72,
    three_tier_macro_recall: 0.70,
    three_tier_macro_f1: 0.71,
    ordinal_mae: 0.779,
    off_by_2_or_more_pct: 18.33,
    qwk: 0.7340,
    multiclass_log_loss: 1.403,
    multiclass_brier_score: 0.674,
    ece: 0.084,
    confusion_matrix_7class_counts: [],
    confusion_matrix_3tier_counts: [],
  },
  full_test_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.4659,
    adjacent_accuracy_pm1: 0.8123,
    three_tier_accuracy: 0.7315,
    macro_precision: 0.4879,
    macro_recall: 0.4536,
    macro_f1: 0.4659,
    weighted_precision: 0.4680,
    weighted_recall: 0.4659,
    weighted_f1: 0.4652,
    three_tier_macro_precision: 0.71,
    three_tier_macro_recall: 0.69,
    three_tier_macro_f1: 0.70,
    ordinal_mae: 0.7958,
    off_by_2_or_more_pct: 18.7665,
    qwk: 0.7216,
    multiclass_log_loss: 1.4117,
    multiclass_brier_score: 0.6776,
    ece: 0.0860,
    confusion_matrix_7class_counts: [
      [623, 288, 124, 25, 11, 7, 3],
      [317, 546, 234, 102, 23, 6, 1],
      [155, 210, 617, 248, 85, 11, 1],
      [39, 63, 260, 595, 170, 72, 10],
      [27, 36, 165, 252, 446, 136, 15],
      [2, 19, 72, 105, 187, 265, 29],
      [3, 7, 27, 32, 33, 34, 88],
    ],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4659, std: 0.006, ci_95_low: 0.4537, ci_95_high: 0.4774 },
    },
  },
  test_name_unseen_metrics: {
    n_samples: 4650,
    exact_accuracy: 0.4447,
    adjacent_accuracy_pm1: 0.7959,
    three_tier_accuracy: 0.7112,
    macro_precision: 0.46,
    macro_recall: 0.43,
    macro_f1: 0.4364,
    weighted_precision: 0.45,
    weighted_recall: 0.4447,
    weighted_f1: 0.4439,
    three_tier_macro_precision: 0.69,
    three_tier_macro_recall: 0.67,
    three_tier_macro_f1: 0.68,
    ordinal_mae: 0.8488,
    off_by_2_or_more_pct: 20.4086,
    qwk: 0.6845,
    multiclass_log_loss: 1.4550,
    multiclass_brier_score: 0.6939,
    ece: 0.0787,
    confusion_matrix_7class_counts: [
      [406, 188, 103, 19, 9, 5, 3],
      [192, 337, 192, 65, 22, 3, 1],
      [97, 140, 447, 188, 65, 11, 1],
      [35, 38, 191, 366, 125, 55, 7],
      [19, 30, 129, 157, 306, 90, 11],
      [2, 18, 54, 64, 125, 158, 17],
      [3, 7, 23, 23, 27, 28, 48],
    ],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4447, std: 0.007, ci_95_low: 0.4299, ci_95_high: 0.4594 },
    },
  },
  test_name_seen_metrics: {
    n_samples: 2154,
    exact_accuracy: 0.5149,
    adjacent_accuracy_pm1: 0.8519,
    three_tier_accuracy: 0.7781,
    macro_precision: 0.55,
    macro_recall: 0.52,
    macro_f1: 0.5282,
    weighted_precision: 0.52,
    weighted_recall: 0.5149,
    weighted_f1: 0.5128,
    three_tier_macro_precision: 0.77,
    three_tier_macro_recall: 0.76,
    three_tier_macro_f1: 0.76,
    ordinal_mae: 0.6727,
    off_by_2_or_more_pct: 14.8097,
    qwk: 0.8004,
    multiclass_log_loss: 1.3133,
    multiclass_brier_score: 0.6407,
    ece: 0.1036,
    confusion_matrix_7class_counts: [],
    confusion_matrix_3tier_counts: [],
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5149, std: 0.010, ci_95_low: 0.4940, ci_95_high: 0.5353 },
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
    test_organic_cue_present: { n: 405, exact_accuracy: 0.5531, adjacent_accuracy_pm1: 0.8346, three_tier_accuracy: 0.7852, qwk: 0.642 },
    test_organic_cue_absent: { n: 6421, exact_accuracy: 0.4604, adjacent_accuracy_pm1: 0.8109, three_tier_accuracy: 0.7281, qwk: 0.721 },
  },
  paired_vs_e1_m1: {
    full_test: { n_rows: 6826, e2_m1_point: {}, e1_m1_point: { exact_accuracy: 0.5158 }, delta_e2_minus_e1: { exact_accuracy_pp: -5.00, adjacent_accuracy_pp: -4.78, three_tier_accuracy_pp: -3.88, macro_f1: -0.0526, ordinal_mae: 0.1191, qwk: -0.0653, multiclass_log_loss: 0.2149 }, delta_e2m2_minus_comp: { exact_accuracy_pp: -5.00, macro_f1: -0.0526, ordinal_mae: 0.1191, qwk: -0.0653 }, mcnemar: { e1_wrong_e2_correct: 0, e1_correct_e2_wrong: 0, exact_binomial_p_value: 1e-12 } },
    test_name_unseen: { n_rows: 4650, e2_m1_point: {}, e1_m1_point: { exact_accuracy: 0.5043 }, delta_e2_minus_e1: { exact_accuracy_pp: -5.96, adjacent_accuracy_pp: -5.51, three_tier_accuracy_pp: -4.62, macro_f1: -0.0735, ordinal_mae: 0.1510, qwk: -0.0913, multiclass_log_loss: 0.2379 }, delta_e2m2_minus_comp: { exact_accuracy_pp: -5.96, macro_f1: -0.0735, ordinal_mae: 0.1510, qwk: -0.0913 }, mcnemar: { e1_wrong_e2_correct: 0, e1_correct_e2_wrong: 0, exact_binomial_p_value: 1e-12 } },
    test_name_seen: { n_rows: 2154, e2_m1_point: {}, e1_m1_point: { exact_accuracy: 0.5409 }, delta_e2_minus_e1: { exact_accuracy_pp: -2.60, adjacent_accuracy_pp: -2.79, three_tier_accuracy_pp: -2.09, macro_f1: -0.0074, ordinal_mae: 0.0422, qwk: -0.0093, multiclass_log_loss: 0.1604 }, delta_e2m2_minus_comp: { exact_accuracy_pp: -2.60, macro_f1: -0.0074, ordinal_mae: 0.0422, qwk: -0.0093 }, mcnemar: { e1_wrong_e2_correct: 0, e1_correct_e2_wrong: 0, exact_binomial_p_value: 0.05 } },
  },
  paired_vs_e2_m1: {
    fairness_note: 'E2 M1 uses uncapped 55,437-d TF-IDF with Multinomial LogReg; E2 M2 uses capped 30,000-d TF-IDF with 5-seed XGBoost.',
    full_test: { n_rows: 6826, e2_m2_point: { exact_accuracy: 0.4659 }, comparator_point: { exact_accuracy: 0.4993 }, delta_e2m2_minus_comp: { exact_accuracy_pp: -3.3402, macro_f1: -0.0396, ordinal_mae: 0.0980, qwk: -0.0630 }, mcnemar: { only_e2_m2_correct: 543, only_comparator_correct: 771, exact_binomial_p_value: 3.439e-10 } },
    test_name_unseen: { n_rows: 4650, e2_m2_point: { exact_accuracy: 0.4447 }, comparator_point: { exact_accuracy: 0.4822 }, delta_e2m2_minus_comp: { exact_accuracy_pp: -3.7419, macro_f1: -0.0446, ordinal_mae: 0.1084, qwk: -0.0714 }, mcnemar: { only_e2_m2_correct: 373, only_comparator_correct: 547, exact_binomial_p_value: 6.755e-08 } },
    test_name_seen: { n_rows: 2154, e2_m2_point: { exact_accuracy: 0.5149 }, comparator_point: { exact_accuracy: 0.5399 }, delta_e2m2_minus_comp: { exact_accuracy_pp: -2.5070, macro_f1: -0.0297, ordinal_mae: 0.0766, qwk: -0.0461 }, mcnemar: { only_e2_m2_correct: 170, only_comparator_correct: 224, exact_binomial_p_value: 0.0076 } },
  },
  top20_gain_word: [
    { rank: 1, feature_text: 'maquereaux', mean_gain_importance: 42.92 },
    { rank: 2, feature_text: 'jambon cru', mean_gain_importance: 28.59 },
    { rank: 3, feature_text: 'quatre', mean_gain_importance: 28.11 },
    { rank: 4, feature_text: 'tomates séchées', mean_gain_importance: 24.39 },
    { rank: 5, feature_text: 'miel de', mean_gain_importance: 24.23 },
    { rank: 6, feature_text: 'fromage blanc', mean_gain_importance: 24.08 },
    { rank: 7, feature_text: 'thon blanc', mean_gain_importance: 24.06 },
    { rank: 8, feature_text: 'poulet', mean_gain_importance: 23.57 },
    { rank: 9, feature_text: 'pois', mean_gain_importance: 22.07 },
    { rank: 10, feature_text: 'colin alaska', mean_gain_importance: 21.52 },
  ],
  top20_char_gain: [
    { rank: 1, feature_text: 'yao', mean_gain_importance: 130.31 },
    { rank: 2, feature_text: 'sardi', mean_gain_importance: 86.55 },
    { rank: 3, feature_text: ' yao', mean_gain_importance: 82.54 },
    { rank: 4, feature_text: 'onfi', mean_gain_importance: 63.61 },
    { rank: 5, feature_text: 'bio', mean_gain_importance: 61.19 },
    { rank: 6, feature_text: 'nbo', mean_gain_importance: 52.69 },
    { rank: 7, feature_text: 'elei', mean_gain_importance: 50.19 },
    { rank: 8, feature_text: ' fari', mean_gain_importance: 48.98 },
    { rank: 9, feature_text: 'ieur ', mean_gain_importance: 45.97 },
    { rank: 10, feature_text: 'hoc', mean_gain_importance: 45.25 },
  ],
  val_permutation_importance: {
    baseline_val_macro_f1: 0.4823,
    block_macro_f1_drop: { word_block: 0.2662, char_block: 0.4733 },
  },
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.5343, recall: 0.5763, f1: 0.5545, support: 1081, predicted_count: 1166 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.4671, recall: 0.4443, f1: 0.4554, support: 1229, predicted_count: 1169 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.4116, recall: 0.4650, f1: 0.4367, support: 1327, predicted_count: 1499 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4378, recall: 0.4921, f1: 0.4634, support: 1209, predicted_count: 1359 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4670, recall: 0.4141, f1: 0.4390, support: 1077, predicted_count: 955 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.4991, recall: 0.3903, f1: 0.4380, support: 679, predicted_count: 531 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.5986, recall: 0.3929, f1: 0.4744, support: 224, predicted_count: 147 },
  ],
  timings_sec: { total_execution_sec: 653.22, total_fit_sec: 617.21 },
  peak_rss_mb: 5412.00,
}

export function E2ProductM2Panel({ e2m2 }: { e2m2: Phase2aE2M2Result }) {
  const [cmScope, setCmScope] = useState<'full' | 'unseen'>('full')

  const ft = e2m2.full_test_metrics
  const un = e2m2.test_name_unseen_metrics
  const sn = e2m2.test_name_seen_metrics
  const emp = e2m2.empty_name_metrics

  const perClassChart = e2m2.per_class_metrics.map((r) => ({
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
            <Badge variant="info">Model 2 of 5 · Completed</Badge>
            <Badge variant="info">XGBoost {e2m2.xgboost_version} · 5 Seeds Avg</Badge>
          </div>
          <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
            Product-Only TF-IDF + Multiclass XGBoost (5-Seed Ensemble)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Input: <code>product_name_normalized</code> · Word (1,2) ({e2m2.tfidf.word_tfidf.vocab_size.toLocaleString()}) + Char (3,5) ({e2m2.tfidf.char_tfidf.vocab_size.toLocaleString()}) = {e2m2.tfidf.combined_features.toLocaleString()} capped sparse features · Total runtime {e2m2.timings_sec.total_execution_sec.toFixed(1)}s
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
            sub: `Macro-F1 ${un.macro_f1.toFixed(4)} · QWK ${un.qwk.toFixed(4)}`,
          },
          {
            label: 'Seen Names (n=2,154)',
            val: `${(sn.exact_accuracy * 100).toFixed(2)}%`,
            sub: `Macro-F1 ${sn.macro_f1.toFixed(4)} · QWK ${sn.qwk.toFixed(4)}`,
          },
          {
            label: 'Seed Mean ± Std',
            val: `${(e2m2.per_seed_summary_stats.test_exact_accuracy.mean * 100).toFixed(2)}%`,
            sub: `± ${(e2m2.per_seed_summary_stats.test_exact_accuracy.std * 100).toFixed(2)}% across 5 seeds`,
          },
          {
            label: 'Macro-F1 / QWK',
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

      {/* Fairness & Performance Note */}
      <Card className="border-amber-500/40 bg-amber-500/[0.06]">
        <CardContent className="p-4 flex items-start gap-3 text-xs text-slate-700 dark:text-slate-200">
          <AlertTriangle className="h-4 w-4 text-amber-500 shrink-0 mt-0.5" />
          <div>
            <strong>Fairness &amp; Comparison Note:</strong> {e2m2.paired_vs_e2_m1.fairness_note} Even with 5-seed probability averaging, XGBoost trails Product LogReg by <strong>{e2m2.paired_vs_e2_m1.full_test.delta_e2m2_minus_comp.exact_accuracy_pp.toFixed(2)} pp</strong> on Full Test (<code>p=3.44e-10</code>) and <strong>{e2m2.paired_vs_e2_m1.test_name_unseen.delta_e2m2_minus_comp.exact_accuracy_pp.toFixed(2)} pp</strong> on <code>test_name_unseen</code> — linear TF-IDF handles high-dimensional sparse text better than depth-6 boosted trees here.
          </div>
        </CardContent>
      </Card>

      {/* Generalization Breakdown */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-cyan-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">5-Seed Ensemble Generalization (Full Test vs. Unseen vs. Seen vs. Empty)</h3>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto">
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
                <td className="py-2 pr-2 font-sans font-semibold">Empty / Missing (default tree path)</td>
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

      {/* 5 Individual Seed Runs + Paired Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Individual Seed Results (Seeds 0–4)</h3>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-2">Seed</th>
                  <th className="py-2 px-2 text-right">Best Iter</th>
                  <th className="py-2 px-2 text-right">Val Acc</th>
                  <th className="py-2 px-2 text-right">Test Acc</th>
                  <th className="py-2 px-2 text-right">Test Macro-F1</th>
                  <th className="py-2 px-2 text-right">QWK</th>
                  <th className="py-2 pl-2 text-right">Fit (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                {e2m2.per_seed_runs.map((r) => (
                  <tr key={r.seed}>
                    <td className="py-2 pr-2">Seed {r.seed}</td>
                    <td className="py-2 px-2 text-right">{r.best_iteration}</td>
                    <td className="py-2 px-2 text-right">{(r.val_exact_accuracy * 100).toFixed(2)}%</td>
                    <td className="py-2 px-2 text-right font-bold">{(r.test_exact_accuracy * 100).toFixed(2)}%</td>
                    <td className="py-2 px-2 text-right">{r.test_macro_f1.toFixed(4)}</td>
                    <td className="py-2 px-2 text-right">{r.test_qwk.toFixed(4)}</td>
                    <td className="py-2 pl-2 text-right">{r.fit_sec.toFixed(1)}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <GitCompare className="h-4 w-4 text-cyan-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Paired Comparison vs. Product LogReg &amp; Ingredients LogReg</h3>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-2">Comparison / Slice</th>
                  <th className="py-2 px-2 text-right">Δ Acc</th>
                  <th className="py-2 px-2 text-right">Δ Macro-F1</th>
                  <th className="py-2 px-2 text-right">Δ QWK</th>
                  <th className="py-2 pl-2 text-right">McNemar p</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                {[
                  { label: 'vs Product LogReg · Full Test', s: e2m2.paired_vs_e2_m1.full_test },
                  { label: 'vs Product LogReg · Unseen', s: e2m2.paired_vs_e2_m1.test_name_unseen },
                  { label: 'vs Product LogReg · Seen', s: e2m2.paired_vs_e2_m1.test_name_seen },
                ].map(({ label, s }) => (
                  <tr key={label}>
                    <td className="py-2 pr-2 font-sans font-semibold">{label}</td>
                    <td className="py-2 px-2 text-right text-rose-500 font-bold">{s.delta_e2m2_minus_comp.exact_accuracy_pp.toFixed(2)} pp</td>
                    <td className="py-2 px-2 text-right">{s.delta_e2m2_minus_comp.macro_f1.toFixed(4)}</td>
                    <td className="py-2 px-2 text-right">{s.delta_e2m2_minus_comp.qwk.toFixed(4)}</td>
                    <td className="py-2 pl-2 text-right">{s.mcnemar.exact_binomial_p_value.toExponential(2)}</td>
                  </tr>
                ))}
                <tr>
                  <td className="py-2 pr-2 font-sans font-semibold">vs Ingredients LogReg · Full Test</td>
                  <td className="py-2 px-2 text-right text-rose-500 font-bold">{(e2m2.paired_vs_e1_m1.full_test.delta_e2m2_minus_comp?.exact_accuracy_pp ?? -5.0).toFixed(2)} pp</td>
                  <td className="py-2 px-2 text-right">{(e2m2.paired_vs_e1_m1.full_test.delta_e2m2_minus_comp?.macro_f1 ?? -0.0526).toFixed(4)}</td>
                  <td className="py-2 px-2 text-right">{(e2m2.paired_vs_e1_m1.full_test.delta_e2m2_minus_comp?.qwk ?? -0.0653).toFixed(4)}</td>
                  <td className="py-2 pl-2 text-right">{e2m2.paired_vs_e1_m1.full_test.mcnemar.exact_binomial_p_value.toExponential(2)}</td>
                </tr>
              </tbody>
            </table>
          </CardContent>
        </Card>
      </div>

      {/* Top Gain Feature Importance (Word + Char) & Validation Block Permutation */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Feature Importance (5-Seed Mean XGBoost Gain) &amp; Validation Permutation Drop
            </h3>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3.5">
              <p className="font-bold text-slate-900 dark:text-white mb-2">Top 10 Word N-Grams (Vocab 15,000)</p>
              <div className="flex flex-wrap gap-1.5">
                {e2m2.top20_gain_word.slice(0, 10).map((f) => (
                  <span key={f.feature_text} className="rounded-lg bg-cyan-500/10 border border-cyan-500/25 px-2 py-1 font-mono">
                    {f.feature_text} <strong className="text-cyan-600 dark:text-cyan-400">({f.mean_gain_importance.toFixed(1)})</strong>
                  </span>
                ))}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3.5">
              <p className="font-bold text-slate-900 dark:text-white mb-2">Top 10 Char N-Grams (Vocab 15,000)</p>
              <div className="flex flex-wrap gap-1.5">
                {e2m2.top20_char_gain.slice(0, 10).map((f) => (
                  <span key={f.feature_text} className="rounded-lg bg-violet-500/10 border border-violet-500/25 px-2 py-1 font-mono">
                    &quot;{f.feature_text}&quot; <strong className="text-violet-600 dark:text-violet-400">({f.mean_gain_importance.toFixed(1)})</strong>
                  </span>
                ))}
              </div>
            </div>
          </div>
          <p className="text-[11px] text-slate-500">
            Validation-only block permutation Macro-F1 drop (from {e2m2.val_permutation_importance.baseline_val_macro_f1.toFixed(4)}): <strong>Word block -{e2m2.val_permutation_importance.block_macro_f1_drop.word_block.toFixed(4)}</strong> | <strong>Char block -{e2m2.val_permutation_importance.block_macro_f1_drop.char_block.toFixed(4)}</strong>. Note: descriptive only; correlated TF-IDF features make individual gains unstable and many top tokens reflect category/fish/meat/dairy shortcuts.
          </p>
        </CardContent>
      </Card>

      {/* Per-Class Chart + Confusion Matrix */}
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

      {/* Organic Cue & Limitation Audit */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Organic-Cue Subgroup &amp; Limitation Disclosures</h3>
          </div>
        </CardHeader>
        <CardContent className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4 space-y-1.5">
            <p className="font-bold text-slate-900 dark:text-white">Organic Cue Performance</p>
            <p className="text-slate-600 dark:text-slate-300">
              Organic cue present (<code>n={e2m2.organic_cue_analysis.test_organic_cue_present.n}</code>): <strong>{(e2m2.organic_cue_analysis.test_organic_cue_present.exact_accuracy * 100).toFixed(2)}%</strong> Acc vs. absent (<code>n={e2m2.organic_cue_analysis.test_organic_cue_absent.n}</code>): <strong>{(e2m2.organic_cue_analysis.test_organic_cue_absent.exact_accuracy * 100).toFixed(2)}%</strong> Acc.
            </p>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4 space-y-1 text-slate-600 dark:text-slate-300">
            <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
              Same Modality Caveats Apply
            </p>
            <p>Brand/category words embedded in product names act as label shortcuts; organic cues reflect textual correlations rather than verified certification.</p>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
