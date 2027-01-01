import { useEffect, useState } from 'react'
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
import { CheckCircle2, AlertTriangle, ShieldCheck, Layers, FlaskConical, Cpu, GitBranch, Sparkles, Globe, Trophy, Zap, ArrowRight, Scale } from 'lucide-react'
import { api, type AccuracyExplorerPayload, type Phase2aM1Result, type Phase2aM2Result, type Phase2aM3Result, type Phase2aM3bResult, type Phase2aM4Result, type Phase2aM5Result, type Phase2aM6aResult, type Phase2aM6bResult, type Phase2aE2M1Result, type Phase2aE2M2Result, type Phase2aE2M3Result, type Phase2aE2M4Result, type Phase2aE2M5Result } from '../lib/api'
import { Card, CardHeader, CardContent, Badge, Tabs, type TabItem } from './ui/primitives'
import { AccuracyExplorerView } from './AccuracyExplorerView'
import { E1IngredientsPredictPanel } from './E1IngredientsPredictPanel'
import { E2ProductM1Panel, FALLBACK_E2_M1 } from './E2ProductM1Panel'
import { E2ProductM2Panel, FALLBACK_E2_M2 } from './E2ProductM2Panel'
import { E2ProductM3Panel, FALLBACK_E2_M3 } from './E2ProductM3Panel'
import { E2ProductM4Panel, FALLBACK_E2_M4 } from './E2ProductM4Panel'
import { E2ProductM5Panel, FALLBACK_E2_M5 } from './E2ProductM5Panel'
import { FinalModalityComparisonPanel } from './FinalModalityComparisonPanel'

const MODALITY_TABS: TabItem[] = [
  { id: 'accuracy-explorer', label: 'Accuracy & E1–E3 Explorer', icon: <Scale className="h-4 w-4" />, badge: 'New' },
  { id: 'ingredients-modality', label: 'Ingredients Only', icon: <FlaskConical className="h-4 w-4" />, badge: '5 Done' },
  { id: 'product-modality', label: 'Product Name Only', icon: <GitBranch className="h-4 w-4" />, badge: '5 Done' },
  { id: 'both-modality', label: 'Ingredients + Product (Both)', icon: <Layers className="h-4 w-4" />, badge: '3/5 Done' },
  { id: 'final-comparison', label: 'Final Comparison', icon: <Trophy className="h-4 w-4" />, badge: 'Winner' },
]

const SEVEN_GRADES = ['A+', 'A', 'B', 'C', 'D', 'E', 'F']
const THREE_TIERS = ['Good (A+/A/B)', 'Mid (C/D)', 'Bad (E/F)']

const SUB_TABS: TabItem[] = [
  { id: 'winner-summary', label: 'All Models & Winner', icon: <Trophy className="h-4 w-4" />, badge: 'Winner' },
  { id: 'ingredients', label: 'TF-IDF + LogReg', icon: <FlaskConical className="h-4 w-4" />, badge: 'Linear' },
  { id: 'xgboost-baseline', label: 'TF-IDF + XGBoost', icon: <GitBranch className="h-4 w-4" />, badge: 'Tree' },
  { id: 'labse-coral', label: 'LaBSE + CORAL', icon: <Cpu className="h-4 w-4" />, badge: 'Ordinal' },
  { id: 'm6b-enhanced', label: 'LaBSE + TF-IDF SVD (Unified)', icon: <Zap className="h-4 w-4" />, badge: 'Winner' },
  { id: 'mpnet-softmax', label: 'Multilingual MPNet', icon: <Globe className="h-4 w-4" />, badge: 'Encoder' },
  { id: 'predict-eco', label: 'Predict Eco-Grade', icon: <Sparkles className="h-4 w-4" />, badge: 'E1 Only' },
]

// Verified fallback directly from finalyearproj/results/phase2a/e1_m1_ingredients/
const FALLBACK_M1: Phase2aM1Result = {
  model_name: 'M1 — Ingredients-Only TF-IDF + Multinomial Logistic Regression',
  experiment_id: 'E1 / Model 1',
  split_strategy: 'Strategy A (A_conservative)',
  validation_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.5117,
    adjacent_accuracy_pm1: 0.8573,
    three_tier_accuracy: 0.7778,
    macro_precision: 0.5358,
    macro_recall: 0.5174,
    macro_f1: 0.5234,
    weighted_precision: 0.5111,
    weighted_recall: 0.5117,
    weighted_f1: 0.5100,
    three_tier_macro_precision: 0.7435,
    three_tier_macro_recall: 0.7401,
    three_tier_macro_f1: 0.7418,
    never_predicted_grades: [],
    ordinal_mae: 0.6790,
    off_by_2_or_more_pct: 14.27,
    qwk: 0.7950,
    multiclass_log_loss: 1.2013,
    multiclass_brier_score: 0.6140,
    ece: 0.0131,
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5117, std: 0.006, ci_95_low: 0.5003, ci_95_high: 0.5232 },
      adjacent_accuracy_pm1: { mean: 0.8573, std: 0.004, ci_95_low: 0.8487, ci_95_high: 0.8651 },
      three_tier_accuracy: { mean: 0.7778, std: 0.005, ci_95_low: 0.7684, ci_95_high: 0.7877 },
      macro_f1: { mean: 0.5234, std: 0.007, ci_95_low: 0.5092, ci_95_high: 0.5372 },
      ordinal_mae: { mean: 0.6790, std: 0.010, ci_95_low: 0.6584, ci_95_high: 0.6976 },
      multiclass_log_loss: { mean: 1.2013, std: 0.010, ci_95_low: 1.1811, ci_95_high: 1.2200 },
      multiclass_brier_score: { mean: 0.6140, std: 0.005, ci_95_low: 0.6043, ci_95_high: 0.6229 },
      ece: { mean: 0.0131, std: 0.004, ci_95_low: 0.0094, ci_95_high: 0.0254 },
    },
    confusion_matrix_7class_counts: [],
    confusion_matrix_7class_normalized: [],
    confusion_matrix_3tier_counts: [],
  },
  test_metrics: {
    n_samples: 6826,
    exact_accuracy: 0.5158,
    adjacent_accuracy_pm1: 0.8601,
    three_tier_accuracy: 0.7703,
    macro_precision: 0.5400,
    macro_recall: 0.5093,
    macro_f1: 0.5185,
    weighted_precision: 0.5174,
    weighted_recall: 0.5158,
    weighted_f1: 0.5143,
    three_tier_macro_precision: 0.7360,
    three_tier_macro_recall: 0.7296,
    three_tier_macro_f1: 0.7324,
    never_predicted_grades: [],
    ordinal_mae: 0.6767,
    off_by_2_or_more_pct: 13.99,
    qwk: 0.7869,
    multiclass_log_loss: 1.1967,
    multiclass_brier_score: 0.6146,
    ece: 0.0238,
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5158, std: 0.006, ci_95_low: 0.5029, ci_95_high: 0.5275 },
      adjacent_accuracy_pm1: { mean: 0.8601, std: 0.004, ci_95_low: 0.8517, ci_95_high: 0.8680 },
      three_tier_accuracy: { mean: 0.7703, std: 0.005, ci_95_low: 0.7605, ci_95_high: 0.7798 },
      macro_f1: { mean: 0.5185, std: 0.007, ci_95_low: 0.5035, ci_95_high: 0.5320 },
      ordinal_mae: { mean: 0.6767, std: 0.011, ci_95_low: 0.6566, ci_95_high: 0.6982 },
      multiclass_log_loss: { mean: 1.1967, std: 0.009, ci_95_low: 1.1801, ci_95_high: 1.2155 },
      multiclass_brier_score: { mean: 0.6146, std: 0.004, ci_95_low: 0.6063, ci_95_high: 0.6234 },
      ece: { mean: 0.0238, std: 0.005, ci_95_low: 0.0154, ci_95_high: 0.0356 },
    },
    confusion_matrix_7class_counts: [
      [710, 249, 70, 30, 14, 8, 0],
      [282, 646, 167, 99, 25, 10, 0],
      [132, 236, 580, 275, 90, 14, 0],
      [30, 61, 205, 627, 213, 67, 6],
      [28, 15, 98, 297, 470, 160, 9],
      [3, 10, 27, 41, 175, 397, 26],
      [4, 4, 9, 9, 42, 65, 91],
    ],
    confusion_matrix_7class_normalized: [],
    confusion_matrix_3tier_counts: [
      [3072, 533, 32],
      [437, 1607, 242],
      [57, 267, 579],
    ],
  },
  hyperparameter_search: [
    { C: 0.1, class_weight: 'None', val_exact_accuracy: 0.4739, val_adjacent_accuracy: 0.8204, val_three_tier_accuracy: 0.7477, val_macro_precision: 0.48, val_macro_recall: 0.45, val_macro_f1: 0.4542, val_mae: 0.7977, val_qwk: 0.7100, val_log_loss: 1.3780, val_brier_score: 0.6733, val_ece: 0.1030, n_iter_: 23, converged: true, has_convergence_warning: false, training_time_sec: 4.37 },
    { C: 0.1, class_weight: 'balanced', val_exact_accuracy: 0.4616, val_adjacent_accuracy: 0.8031, val_three_tier_accuracy: 0.7388, val_macro_precision: 0.46, val_macro_recall: 0.47, val_macro_f1: 0.4602, val_mae: 0.8476, val_qwk: 0.7310, val_log_loss: 1.4240, val_brier_score: 0.6849, val_ece: 0.0947, n_iter_: 48, converged: true, has_convergence_warning: false, training_time_sec: 8.97 },
    { C: 1.0, class_weight: 'None', val_exact_accuracy: 0.5117, val_adjacent_accuracy: 0.8573, val_three_tier_accuracy: 0.7778, val_macro_precision: 0.5358, val_macro_recall: 0.5174, val_macro_f1: 0.5234, val_mae: 0.6790, val_qwk: 0.7950, val_log_loss: 1.2013, val_brier_score: 0.6140, val_ece: 0.0131, n_iter_: 88, converged: true, has_convergence_warning: false, training_time_sec: 16.61 },
    { C: 1.0, class_weight: 'balanced', val_exact_accuracy: 0.5060, val_adjacent_accuracy: 0.8465, val_three_tier_accuracy: 0.7713, val_macro_precision: 0.51, val_macro_recall: 0.51, val_macro_f1: 0.5108, val_mae: 0.7154, val_qwk: 0.7874, val_log_loss: 1.2395, val_brier_score: 0.6272, val_ece: 0.0308, n_iter_: 1000, converged: false, has_convergence_warning: true, training_time_sec: 189.05 },
    { C: 10.0, class_weight: 'None', val_exact_accuracy: 0.5067, val_adjacent_accuracy: 0.8640, val_three_tier_accuracy: 0.7773, val_macro_precision: 0.52, val_macro_recall: 0.51, val_macro_f1: 0.5181, val_mae: 0.6699, val_qwk: 0.8040, val_log_loss: 1.2933, val_brier_score: 0.6536, val_ece: 0.1541, n_iter_: 225, converged: true, has_convergence_warning: false, training_time_sec: 42.47 },
    { C: 10.0, class_weight: 'balanced', val_exact_accuracy: 0.5004, val_adjacent_accuracy: 0.8569, val_three_tier_accuracy: 0.7816, val_macro_precision: 0.51, val_macro_recall: 0.51, val_macro_f1: 0.5077, val_mae: 0.6934, val_qwk: 0.8009, val_log_loss: 1.3566, val_brier_score: 0.6707, val_ece: 0.1654, n_iter_: 1000, converged: false, has_convergence_warning: true, training_time_sec: 189.30 },
  ],
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, val_precision: 0.59, val_recall: 0.66, val_f1: 0.62, val_support: 1081, test_precision: 0.5971, test_recall: 0.6568, test_f1: 0.6256, test_support: 1081, test_predicted_count: 1189 },
    { grade: 'a', display: 'A', ordinal: 1, val_precision: 0.52, val_recall: 0.52, val_f1: 0.52, val_support: 1229, test_precision: 0.5291, test_recall: 0.5256, test_f1: 0.5273, test_support: 1229, test_predicted_count: 1221 },
    { grade: 'b', display: 'B', ordinal: 2, val_precision: 0.50, val_recall: 0.44, val_f1: 0.47, val_support: 1327, test_precision: 0.5017, test_recall: 0.4371, test_f1: 0.4672, test_support: 1327, test_predicted_count: 1156 },
    { grade: 'c', display: 'C', ordinal: 3, val_precision: 0.45, val_recall: 0.52, val_f1: 0.48, val_support: 1209, test_precision: 0.4550, test_recall: 0.5186, test_f1: 0.4847, test_support: 1209, test_predicted_count: 1378 },
    { grade: 'd', display: 'D', ordinal: 4, val_precision: 0.46, val_recall: 0.44, val_f1: 0.45, val_support: 1077, test_precision: 0.4568, test_recall: 0.4364, test_f1: 0.4463, test_support: 1077, test_predicted_count: 1029 },
    { grade: 'e', display: 'E', ordinal: 5, val_precision: 0.55, val_recall: 0.58, val_f1: 0.57, val_support: 679, test_precision: 0.5506, test_recall: 0.5847, test_f1: 0.5671, test_support: 679, test_predicted_count: 721 },
    { grade: 'f', display: 'F', ordinal: 6, val_precision: 0.69, val_recall: 0.41, val_f1: 0.51, val_support: 224, test_precision: 0.6894, test_recall: 0.4062, test_f1: 0.5112, test_support: 224, test_predicted_count: 132 },
  ],
  training_log: {
    split_hashes_verified: { train: '15620bffae661d61', validation: '1228a54c17fd1404', test: 'a9801f1f33f28cda' },
    empty_ingredients: {
      train: { count: 0, pct: 0, total: 31850 },
      validation: { count: 0, pct: 0, total: 6826 },
      test: { count: 0, pct: 0, total: 6826 },
    },
    vectorization: {
      word_vocab_size: 50762,
      char_vocab_size: 86200,
      total_combined_features: 136962,
      shapes: { train: [31850, 136962], validation: [6826, 136962], test: [6826, 136962] },
      timings_sec: { total_vectorization_sec: 4.69 },
    },
    shuffled_label_sanity_check: {
      train_majority_class: 'b',
      train_majority_class_rate: 0.1943,
      shuffled_model_val_exact_accuracy: 0.1704,
      abs_diff_vs_train_majority: 0.024,
      passed: true,
    },
    hyperparameter_selection: { selected: { C: 1.0, class_weight: null } },
    final_model_fit: { n_iter_: [88], converged_within_max_iter: true, training_time_sec: 16.65 },
  },
}

// Verified fallback directly from finalyearproj/results/phase2a/e1_m2_labse_coral/
const FALLBACK_M2: Phase2aM2Result = {
  model_name: 'M3 — Ingredients-Only Frozen LaBSE + MLP (Dual CORAL + Softmax)',
  experiment_id: 'E1 / Model 2',
  split_strategy: 'Strategy A (A_conservative)',
  architecture: '768-d Frozen LaBSE (ingredients_normalized, max_seq_length=256) → MLP (768 → 512 → 256, ReLU, Dropout 0.2) → Dual CORAL (w=0.1) + 7-class Softmax (w=0.9), T=1.2377',
  selected_config: {
    selected_dropout: 0.2,
    selected_w_coral: 0.1,
    selected_temperature: 1.237699,
  },
  validation_summary: {
    coral: {
      exact_accuracy: { mean: 0.4350, std: 0.0104 },
      adjacent_accuracy_pm1: { mean: 0.8608, std: 0.0143 },
      three_tier_accuracy: { mean: 0.7630, std: 0.0026 },
      macro_f1: { mean: 0.4257, std: 0.0205 },
      ordinal_mae: { mean: 0.7383, std: 0.0254 },
      off_by_2_or_more_pct: { mean: 13.9174, std: 1.4270 },
      qwk: { mean: 0.7983, std: 0.0048 },
      multiclass_log_loss: { mean: 1.3398, std: 0.0125 },
      multiclass_brier_score: { mean: 0.6826, std: 0.0086 },
      ece: { mean: 0.0528, std: 0.0164 },
    },
    softmax: {
      exact_accuracy: { mean: 0.4932, std: 0.0049 },
      adjacent_accuracy_pm1: { mean: 0.8780, std: 0.0051 },
      three_tier_accuracy: { mean: 0.7688, std: 0.0063 },
      macro_f1: { mean: 0.5091, std: 0.0088 },
      ordinal_mae: { mean: 0.6712, std: 0.0126 },
      off_by_2_or_more_pct: { mean: 12.1975, std: 0.5106 },
      qwk: { mean: 0.7995, std: 0.0044 },
      multiclass_log_loss: { mean: 1.2323, std: 0.0121 },
      multiclass_brier_score: { mean: 0.6329, std: 0.0064 },
      ece: { mean: 0.0365, std: 0.0152 },
    },
    blend: {
      exact_accuracy: { mean: 0.4932, std: 0.0049 },
      adjacent_accuracy_pm1: { mean: 0.8780, std: 0.0051 },
      three_tier_accuracy: { mean: 0.7688, std: 0.0063 },
      macro_f1: { mean: 0.5091, std: 0.0088 },
      three_tier_macro_f1: { mean: 0.7328, std: 0.0088 },
      ordinal_mae: { mean: 0.6712, std: 0.0126 },
      off_by_2_or_more_pct: { mean: 12.1975, std: 0.5106 },
      qwk: { mean: 0.7995, std: 0.0044 },
      multiclass_log_loss: { mean: 1.2323, std: 0.0121 },
      multiclass_brier_score: { mean: 0.6329, std: 0.0064 },
      ece: { mean: 0.0365, std: 0.0152 },
    },
    blend_seed0: {
      n_samples: 6826,
      exact_accuracy: 0.4982,
      adjacent_accuracy_pm1: 0.8870,
      three_tier_accuracy: 0.7794,
      macro_precision: 0.5190,
      macro_recall: 0.5150,
      macro_f1: 0.5166,
      weighted_precision: 0.4980,
      weighted_recall: 0.4982,
      weighted_f1: 0.4970,
      three_tier_macro_precision: 0.7460,
      three_tier_macro_recall: 0.7450,
      three_tier_macro_f1: 0.7458,
      never_predicted_grades: [],
      ordinal_mae: 0.6506,
      off_by_2_or_more_pct: 11.2950,
      qwk: 0.8048,
      multiclass_log_loss: 1.2220,
      multiclass_brier_score: 0.6274,
      ece: 0.0229,
      bootstrap_95_ci: {},
      confusion_matrix_7class_counts: [],
      confusion_matrix_7class_normalized: [],
      confusion_matrix_3tier_counts: [],
    },
  },
  test_summary: {
    coral: {
      exact_accuracy: { mean: 0.4305, std: 0.0135 },
      adjacent_accuracy_pm1: { mean: 0.8648, std: 0.0120 },
      three_tier_accuracy: { mean: 0.7636, std: 0.0053 },
      macro_f1: { mean: 0.4196, std: 0.0214 },
      ordinal_mae: { mean: 0.7329, std: 0.0275 },
      off_by_2_or_more_pct: { mean: 13.5218, std: 1.1986 },
      qwk: { mean: 0.8004, std: 0.0076 },
      multiclass_log_loss: { mean: 1.3221, std: 0.0147 },
      multiclass_brier_score: { mean: 0.6783, std: 0.0081 },
      ece: { mean: 0.0455, std: 0.0128 },
    },
    softmax: {
      exact_accuracy: { mean: 0.4849, std: 0.0069 },
      adjacent_accuracy_pm1: { mean: 0.8819, std: 0.0012 },
      three_tier_accuracy: { mean: 0.7705, std: 0.0055 },
      macro_f1: { mean: 0.4947, std: 0.0110 },
      ordinal_mae: { mean: 0.6718, std: 0.0070 },
      off_by_2_or_more_pct: { mean: 11.8078, std: 0.1167 },
      qwk: { mean: 0.7997, std: 0.0044 },
      multiclass_log_loss: { mean: 1.2213, std: 0.0092 },
      multiclass_brier_score: { mean: 0.6309, std: 0.0044 },
      ece: { mean: 0.0343, std: 0.0174 },
    },
    blend: {
      exact_accuracy: { mean: 0.4846, std: 0.0071 },
      adjacent_accuracy_pm1: { mean: 0.8822, std: 0.0026 },
      three_tier_accuracy: { mean: 0.7710, std: 0.0050 },
      macro_f1: { mean: 0.4937, std: 0.0114 },
      three_tier_macro_f1: { mean: 0.7366, std: 0.0060 },
      ordinal_mae: { mean: 0.6700, std: 0.0084 },
      off_by_2_or_more_pct: { mean: 11.7814, std: 0.2586 },
      qwk: { mean: 0.8017, std: 0.0048 },
      multiclass_log_loss: { mean: 1.2211, std: 0.0123 },
      multiclass_brier_score: { mean: 0.6311, std: 0.0059 },
      ece: { mean: 0.0308, std: 0.0132 },
    },
    blend_seed0: {
      n_samples: 6826,
      exact_accuracy: 0.4824,
      adjacent_accuracy_pm1: 0.8794,
      three_tier_accuracy: 0.7691,
      macro_precision: 0.5343,
      macro_recall: 0.4745,
      macro_f1: 0.4893,
      weighted_precision: 0.5060,
      weighted_recall: 0.4824,
      weighted_f1: 0.4847,
      three_tier_macro_precision: 0.7420,
      three_tier_macro_recall: 0.7320,
      three_tier_macro_f1: 0.7366,
      never_predicted_grades: [],
      ordinal_mae: 0.6705,
      off_by_2_or_more_pct: 12.0568,
      qwk: 0.7978,
      multiclass_log_loss: 1.2186,
      multiclass_brier_score: 0.6307,
      ece: 0.0175,
      bootstrap_95_ci: {
        exact_accuracy: { mean: 0.4822, std: 0.0063, ci_95_low: 0.4697, ci_95_high: 0.4946 },
        adjacent_accuracy_pm1: { mean: 0.8794, std: 0.0041, ci_95_low: 0.8706, ci_95_high: 0.8873 },
        three_tier_accuracy: { mean: 0.7692, std: 0.0051, ci_95_low: 0.7590, ci_95_high: 0.7785 },
        macro_f1: { mean: 0.4887, std: 0.0075, ci_95_low: 0.4741, ci_95_high: 0.5033 },
        ordinal_mae: { mean: 0.6707, std: 0.0098, ci_95_low: 0.6513, ci_95_high: 0.6902 },
        multiclass_log_loss: { mean: 1.2187, std: 0.0106, ci_95_low: 1.1979, ci_95_high: 1.2394 },
        multiclass_brier_score: { mean: 0.6308, std: 0.0041, ci_95_low: 0.6228, ci_95_high: 0.6387 },
        ece: { mean: 0.0200, std: 0.0048, ci_95_low: 0.0113, ci_95_high: 0.0301 },
      },
      confusion_matrix_7class_counts: [
        [495, 394, 133, 48, 10, 1, 0],
        [146, 703, 223, 129, 17, 10, 1],
        [43, 316, 483, 413, 58, 14, 0],
        [8, 45, 183, 724, 200, 49, 0],
        [5, 11, 83, 395, 430, 144, 9],
        [1, 6, 21, 65, 189, 373, 24],
        [2, 2, 4, 9, 39, 83, 85],
      ],
      confusion_matrix_7class_normalized: [],
      confusion_matrix_3tier_counts: [
        [2936, 675, 26],
        [335, 1749, 202],
        [36, 302, 565],
      ],
    },
  },
  dropout_selection: [
    { dropout: 0.2, best_epoch: 37, best_val_loss: 2.885927, val_coral_macro_f1: 0.439129, val_coral_mae: 0.708614, val_softmax_macro_f1: 0.514859, val_softmax_mae: 0.653384, selected_w_coral: 0.1, selected_temperature: 1.237699, val_blend_macro_f1: 0.516646, val_blend_mae: 0.650601, val_blend_log_loss: 1.222006, val_blend_exact_acc: 0.498242, training_duration_sec: 16.954 },
    { dropout: 0.4, best_epoch: 36, best_val_loss: 2.860218, val_coral_macro_f1: 0.434321, val_coral_mae: 0.727366, val_softmax_macro_f1: 0.507318, val_softmax_mae: 0.669059, selected_w_coral: 0.0, selected_temperature: 1.111527, val_blend_macro_f1: 0.507318, val_blend_mae: 0.669059, val_blend_log_loss: 1.219306, val_blend_exact_acc: 0.495752, training_duration_sec: 16.417 },
  ],
  blend_search: [],
  per_class_metrics: [
    { variant: 'blend', grade: 'a-plus', display: 'A+', ordinal: 0, test_seed0_precision: 0.7071, test_seed0_recall: 0.4579, test_seed0_f1: 0.5559, test_5seed_f1_mean: 0.5807, test_5seed_f1_std: 0.0177, support: 1081, seed0_predicted_count: 700 },
    { variant: 'blend', grade: 'a', display: 'A', ordinal: 1, test_seed0_precision: 0.4760, test_seed0_recall: 0.5720, test_seed0_f1: 0.5196, test_5seed_f1_mean: 0.5133, test_5seed_f1_std: 0.0074, support: 1229, seed0_predicted_count: 1477 },
    { variant: 'blend', grade: 'b', display: 'B', ordinal: 2, test_seed0_precision: 0.4274, test_seed0_recall: 0.3640, test_seed0_f1: 0.3932, test_5seed_f1_mean: 0.3991, test_5seed_f1_std: 0.0232, support: 1327, seed0_predicted_count: 1130 },
    { variant: 'blend', grade: 'c', display: 'C', ordinal: 3, test_seed0_precision: 0.4061, test_seed0_recall: 0.5988, test_seed0_f1: 0.4840, test_5seed_f1_mean: 0.4702, test_5seed_f1_std: 0.0129, support: 1209, seed0_predicted_count: 1783 },
    { variant: 'blend', grade: 'd', display: 'D', ordinal: 4, test_seed0_precision: 0.4560, test_seed0_recall: 0.3993, test_seed0_f1: 0.4257, test_5seed_f1_mean: 0.4282, test_5seed_f1_std: 0.0188, support: 1077, seed0_predicted_count: 943 },
    { variant: 'blend', grade: 'e', display: 'E', ordinal: 5, test_seed0_precision: 0.5534, test_seed0_recall: 0.5493, test_seed0_f1: 0.5514, test_5seed_f1_mean: 0.5520, test_5seed_f1_std: 0.0152, support: 679, seed0_predicted_count: 674 },
    { variant: 'blend', grade: 'f', display: 'F', ordinal: 6, test_seed0_precision: 0.7143, test_seed0_recall: 0.3795, test_seed0_f1: 0.4956, test_5seed_f1_mean: 0.5126, test_5seed_f1_std: 0.0467, support: 224, seed0_predicted_count: 119 },
  ],
  five_seed_runs: [
    { seed: 0, dropout: 0.2, best_epoch: 37, stopped_epoch: 47, best_val_loss: 2.885927, training_duration_sec: 16.767, test_blend_acc: 0.4824, test_blend_macro_f1: 0.4893 },
    { seed: 1, dropout: 0.2, best_epoch: 18, stopped_epoch: 28, best_val_loss: 2.904475, training_duration_sec: 10.027, test_blend_acc: 0.4815, test_blend_macro_f1: 0.4927 },
    { seed: 2, dropout: 0.2, best_epoch: 20, stopped_epoch: 30, best_val_loss: 2.895855, training_duration_sec: 10.783, test_blend_acc: 0.4761, test_blend_macro_f1: 0.4782 },
    { seed: 3, dropout: 0.2, best_epoch: 29, stopped_epoch: 39, best_val_loss: 2.88551, training_duration_sec: 13.43, test_blend_acc: 0.4880, test_blend_macro_f1: 0.4997 },
    { seed: 4, dropout: 0.2, best_epoch: 28, stopped_epoch: 38, best_val_loss: 2.890963, training_duration_sec: 13.092, test_blend_acc: 0.4947, test_blend_macro_f1: 0.5087 },
  ],
  embedding_manifests: {
    train: { row_count: 31850, unique_text_count_within_split: 31850, generation_duration_sec: 115.546, device_used: 'mps' },
    validation: { row_count: 6826, unique_text_count_within_split: 4921, generation_duration_sec: 14.072, device_used: 'mps' },
    test: { row_count: 6826, unique_text_count_within_split: 4874, generation_duration_sec: 14.477, device_used: 'mps' },
  },
}

// Verified fallback directly from finalyearproj/results/phase2a/e1_xgboost_baseline/
const FALLBACK_M3: Phase2aM3Result = {
  model_name: 'M2 — XGBoostBaseline (Ingredients-Only TF-IDF + Multiclass XGBoost)',
  experiment_id: 'E1 / Model 2 (XGBoostBaseline)',
  split_strategy: 'Strategy A (A_conservative)',
  architecture: '15,000 word (1,2) + 15,000 char_wb (3,5) TF-IDF (30,000 sparse) → XGBClassifier (multi:softprob, max_depth=6, lr=0.08, subsample=0.85, colsample_bytree=0.75, reg_lambda=1.0, min_child_weight=3, hist, n_estimators=200 from Seed-0 early stop)',
  xgboost_version: '2.1.4',
  seed0_selection: {
    seed: 0,
    max_n_estimators: 200,
    early_stopping_rounds: 25,
    best_iteration_0_indexed: 199,
    best_n_estimators_frozen: 200,
    best_val_mlogloss: 1.271266,
    seed0_selection_train_sec: 293.71,
  },
  vectorization: {
    word_vocab_size: 15000,
    char_vocab_size: 15000,
    total_combined_features: 30000,
    timings_sec: { total_vectorization_sec: 5.063 },
  },
  timings_sec: {
    vectorization_sec: 5.063,
    seed0_selection_sec: 293.71,
    five_seed_total_sec: 1043.78,
    total_execution_sec: 1344.95,
  },
  peak_rss_mb: 7561.83,
  validation_seed0: {
    exact_accuracy: 0.515822,
    macro_f1: 0.533116,
    qwk: 0.7861,
    multiclass_log_loss: 1.271266,
  },
  five_seed_summary: {
    exact_accuracy: { mean: 0.504248, std: 0.001616 },
    adjacent_accuracy_pm1: { mean: 0.852329, std: 0.003335 },
    three_tier_accuracy: { mean: 0.767682, std: 0.003152 },
    macro_precision: { mean: 0.530736, std: 0.007977 },
    macro_recall: { mean: 0.503652, std: 0.000263 },
    macro_f1: { mean: 0.511228, std: 0.002421 },
    weighted_f1: { mean: 0.502475, std: 0.001566 },
    ordinal_mae: { mean: 0.708936, std: 0.005530 },
    off_by_2_or_more_pct: { mean: 14.767067, std: 0.333519 },
    qwk: { mean: 0.767522, std: 0.002906 },
    multiclass_log_loss: { mean: 1.272398, std: 0.002325 },
    multiclass_brier_score: { mean: 0.628867, std: 0.000956 },
    ece: { mean: 0.083652, std: 0.001540 },
  },
  seed0_test: {
    n_samples: 6826,
    exact_accuracy: 0.506153,
    adjacent_accuracy_pm1: 0.852622,
    three_tier_accuracy: 0.766188,
    macro_precision: 0.537730,
    macro_recall: 0.503485,
    macro_f1: 0.513450,
    weighted_precision: 0.511815,
    weighted_recall: 0.506153,
    weighted_f1: 0.504749,
    three_tier_macro_precision: 0.735,
    three_tier_macro_recall: 0.727,
    three_tier_macro_f1: 0.730470,
    never_predicted_grades: [],
    ordinal_mae: 0.706856,
    off_by_2_or_more_pct: 14.737767,
    qwk: 0.766476,
    multiclass_log_loss: 1.271800,
    multiclass_brier_score: 0.628655,
    ece: 0.085638,
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5061, std: 0.0061, ci_95_low: 0.4937, ci_95_high: 0.5176 },
      adjacent_accuracy_pm1: { mean: 0.8526, std: 0.0043, ci_95_low: 0.8441, ci_95_high: 0.8611 },
      three_tier_accuracy: { mean: 0.7662, std: 0.0051, ci_95_low: 0.7558, ci_95_high: 0.7756 },
      macro_f1: { mean: 0.5135, std: 0.0069, ci_95_low: 0.4993, ci_95_high: 0.5264 },
      ordinal_mae: { mean: 0.7069, std: 0.0108, ci_95_low: 0.6868, ci_95_high: 0.7291 },
      multiclass_log_loss: { mean: 1.2718, std: 0.0076, ci_95_low: 1.2567, ci_95_high: 1.2867 },
      multiclass_brier_score: { mean: 0.6287, std: 0.0036, ci_95_low: 0.6215, ci_95_high: 0.6357 },
      ece: { mean: 0.0856, std: 0.0057, ci_95_low: 0.0741, ci_95_high: 0.0966 },
    },
    confusion_matrix_7class_counts: [
      [654, 314, 74, 21, 12, 6, 0],
      [247, 696, 153, 106, 17, 10, 0],
      [113, 306, 515, 292, 88, 12, 1],
      [35, 110, 176, 611, 212, 61, 4],
      [33, 67, 61, 273, 484, 148, 11],
      [5, 21, 18, 47, 161, 401, 26],
      [3, 16, 8, 11, 35, 57, 94],
    ],
    confusion_matrix_7class_normalized: [],
    confusion_matrix_3tier_counts: [
      [3072, 536, 29],
      [482, 1580, 224],
      [71, 254, 578],
    ],
  },
  five_seed_runs: [
    { seed: 0, n_estimators: 200, fit_sec: 204.858, val_inf_sec: 0.037, test_inf_sec: 0.034, val_exact_accuracy: 0.515822, val_macro_f1: 0.533116, test_exact_accuracy: 0.506153, test_adjacent_accuracy_pm1: 0.852622, test_three_tier_accuracy: 0.766188, test_macro_f1: 0.513450, test_ordinal_mae: 0.706856, test_qwk: 0.766476, test_multiclass_log_loss: 1.271800, test_ece: 0.085638 },
    { seed: 1, n_estimators: 200, fit_sec: 201.683, val_inf_sec: 0.035, test_inf_sec: 0.028, val_exact_accuracy: 0.518752, val_macro_f1: 0.537356, test_exact_accuracy: 0.502930, test_adjacent_accuracy_pm1: 0.854966, test_three_tier_accuracy: 0.770583, test_macro_f1: 0.512991, test_ordinal_mae: 0.706270, test_qwk: 0.769528, test_multiclass_log_loss: 1.275192, test_ece: 0.083025 },
    { seed: 2, n_estimators: 200, fit_sec: 210.365, val_inf_sec: 0.033, test_inf_sec: 0.025, val_exact_accuracy: 0.520949, val_macro_f1: 0.530526, test_exact_accuracy: 0.504248, test_adjacent_accuracy_pm1: 0.849253, test_three_tier_accuracy: 0.766481, test_macro_f1: 0.509535, test_ordinal_mae: 0.713449, test_qwk: 0.764727, test_multiclass_log_loss: 1.269004, test_ece: 0.083970 },
    { seed: 3, n_estimators: 200, fit_sec: 215.873, val_inf_sec: 0.036, test_inf_sec: 0.031, val_exact_accuracy: 0.521828, val_macro_f1: 0.537333, test_exact_accuracy: 0.505567, test_adjacent_accuracy_pm1: 0.856138, test_three_tier_accuracy: 0.771316, test_macro_f1: 0.512203, test_ordinal_mae: 0.702315, test_qwk: 0.771548, test_multiclass_log_loss: 1.273712, test_ece: 0.084171 },
    { seed: 4, n_estimators: 200, fit_sec: 210.364, val_inf_sec: 0.035, test_inf_sec: 0.030, val_exact_accuracy: 0.520217, val_macro_f1: 0.534474, test_exact_accuracy: 0.502344, test_adjacent_accuracy_pm1: 0.848667, test_three_tier_accuracy: 0.763844, test_macro_f1: 0.507860, test_ordinal_mae: 0.715793, test_qwk: 0.765334, test_multiclass_log_loss: 1.272281, test_ece: 0.081455 },
  ],
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.6000, recall: 0.6050, f1: 0.6025, support: 1081, predicted_count: 1090 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.4549, recall: 0.5663, f1: 0.5045, support: 1229, predicted_count: 1530 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.5124, recall: 0.3881, f1: 0.4417, support: 1327, predicted_count: 1005 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4489, recall: 0.5054, f1: 0.4755, support: 1209, predicted_count: 1361 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4797, recall: 0.4494, f1: 0.4640, support: 1077, predicted_count: 1009 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.5770, recall: 0.5906, f1: 0.5837, support: 679, predicted_count: 695 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.6912, recall: 0.4196, f1: 0.5222, support: 224, predicted_count: 136 },
  ],
  top30_gain_features: [
    { rank: 1, feature_index: 20570, feature_text: 'cao, ', feature_type: 'char', gain_importance: 220.5418 },
    { rank: 2, feature_index: 24339, feature_text: 'log', feature_type: 'char', gain_importance: 159.6562 },
    { rank: 3, feature_index: 20665, feature_text: 'chai', feature_type: 'char', gain_importance: 138.8806 },
    { rank: 4, feature_index: 19846, feature_text: 'ao, ', feature_type: 'char', gain_importance: 138.8190 },
    { rank: 5, feature_index: 24816, feature_text: 'mmes ', feature_type: 'char', gain_importance: 122.0637 },
    { rank: 6, feature_index: 20382, feature_text: 'bio', feature_type: 'char', gain_importance: 121.5532 },
    { rank: 7, feature_index: 29292, feature_text: 'vitam', feature_type: 'char', gain_importance: 103.8650 },
    { rank: 8, feature_index: 20666, feature_text: 'chair', feature_type: 'char', gain_importance: 101.8552 },
    { rank: 9, feature_index: 23218, feature_text: 'ijon ', feature_type: 'char', gain_importance: 92.5623 },
    { rank: 10, feature_index: 22190, feature_text: 'eurre', feature_type: 'char', gain_importance: 89.2543 },
    { rank: 11, feature_index: 29291, feature_text: 'vita', feature_type: 'char', gain_importance: 76.1029 },
    { rank: 12, feature_index: 25254, feature_text: 'nitr', feature_type: 'char', gain_importance: 74.1170 },
    { rank: 13, feature_index: 15890, feature_text: ' agen', feature_type: 'char', gain_importance: 71.4212 },
    { rank: 14, feature_index: 20565, feature_text: 'cao*', feature_type: 'char', gain_importance: 69.2199 },
    { rank: 15, feature_index: 15914, feature_text: ' alli', feature_type: 'char', gain_importance: 68.0811 },
    { rank: 16, feature_index: 17331, feature_text: ' vach', feature_type: 'char', gain_importance: 66.1952 },
    { rank: 17, feature_index: 3768, feature_text: 'chair', feature_type: 'word', gain_importance: 66.1691 },
    { rank: 18, feature_index: 20781, feature_text: 'cith', feature_type: 'char', gain_importance: 64.9545 },
    { rank: 19, feature_index: 28386, feature_text: 'tin', feature_type: 'char', gain_importance: 64.5590 },
    { rank: 20, feature_index: 28334, feature_text: 'thin', feature_type: 'char', gain_importance: 61.9964 },
  ],
}

// Verified fallback directly from finalyearproj/results/phase2a/e1_m3b_ordinal_xgboost/
const FALLBACK_M3B: Phase2aM3bResult = {
  model_name: 'M3b — Ingredients-Only TF-IDF + Ordinal XGBoost (6 Cumulative Binary Thresholds)',
  experiment_id: 'E1 / Model M3b (Ordinal XGBoost)',
  split_strategy: 'Strategy A (A_conservative)',
  architecture: '15,000 word (1,2) + 15,000 char_wb (3,5) TF-IDF (30,000 sparse) → 6 binary XGBClassifier (binary:logistic, max_depth=6, lr=0.08, n_estimators=200) + row-wise non-increasing PAVA monotonicity projection',
  xgboost_version: '2.1.4',
  best_n_estimators_by_threshold: [200, 200, 200, 200, 200, 200],
  timings_sec: {
    vectorization_sec: 4.507,
    seed0_selection_sec: 639.7,
    five_seed_total_sec: 835.1,
    total_execution_sec: 1481.65,
  },
  peak_rss_mb: 6696.28,
  validation_seed0: {
    exact_accuracy: 0.515236,
    macro_f1: 0.527188,
    qwk: 0.7945,
    multiclass_log_loss: 1.408781,
  },
  seed0_monotonicity: {
    n_rows: 6826,
    rows_with_violation: 826,
    rows_with_violation_pct: 12.1008,
    adjacent_pair_violations: [294, 240, 211, 130, 35],
    max_violation_magnitude: 0.34,
  },
  five_seed_summary: {
    exact_accuracy: { mean: 0.501992, std: 0.001401 },
    adjacent_accuracy_pm1: { mean: 0.868180, std: 0.002993 },
    three_tier_accuracy: { mean: 0.773161, std: 0.004347 },
    macro_precision: { mean: 0.537733, std: 0.002992 },
    macro_recall: { mean: 0.489322, std: 0.001894 },
    macro_f1: { mean: 0.503519, std: 0.002210 },
    weighted_f1: { mean: 0.501743, std: 0.001638 },
    ordinal_mae: { mean: 0.676033, std: 0.005011 },
    off_by_2_or_more_pct: { mean: 13.181951, std: 0.299335 },
    qwk: { mean: 0.786222, std: 0.003219 },
    multiclass_log_loss: { mean: 1.377470, std: 0.036132 },
    multiclass_brier_score: { mean: 0.620564, std: 0.001667 },
    ece: { mean: 0.046872, std: 0.002067 },
  },
  seed0_test: {
    n_samples: 6826,
    exact_accuracy: 0.502344,
    adjacent_accuracy_pm1: 0.872400,
    three_tier_accuracy: 0.773806,
    macro_precision: 0.539215,
    macro_recall: 0.487916,
    macro_f1: 0.503759,
    weighted_precision: 0.510492,
    weighted_recall: 0.502344,
    weighted_f1: 0.503006,
    three_tier_macro_precision: 0.742,
    three_tier_macro_recall: 0.731,
    three_tier_macro_f1: 0.736238,
    never_predicted_grades: [],
    ordinal_mae: 0.670817,
    off_by_2_or_more_pct: 12.760035,
    qwk: 0.787856,
    multiclass_log_loss: 1.335981,
    multiclass_brier_score: 0.619886,
    ece: 0.046010,
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5023, std: 0.006, ci_95_low: 0.4905, ci_95_high: 0.5130 },
      adjacent_accuracy_pm1: { mean: 0.8724, std: 0.004, ci_95_low: 0.8649, ci_95_high: 0.8803 },
      three_tier_accuracy: { mean: 0.7738, std: 0.005, ci_95_low: 0.7641, ci_95_high: 0.7832 },
      macro_f1: { mean: 0.5038, std: 0.007, ci_95_low: 0.4892, ci_95_high: 0.5167 },
      ordinal_mae: { mean: 0.6708, std: 0.010, ci_95_low: 0.6515, ci_95_high: 0.6915 },
      multiclass_log_loss: { mean: 1.3360, std: 0.024, ci_95_low: 1.2902, ci_95_high: 1.3850 },
      multiclass_brier_score: { mean: 0.6199, std: 0.004, ci_95_low: 0.6124, ci_95_high: 0.6281 },
      ece: { mean: 0.0460, std: 0.005, ci_95_low: 0.0349, ci_95_high: 0.0566 },
    },
    confusion_matrix_7class_counts: [
      [643, 302, 105, 18, 7, 6, 0],
      [211, 663, 246, 89, 9, 11, 0],
      [83, 292, 578, 299, 67, 8, 0],
      [15, 62, 260, 631, 191, 47, 3],
      [19, 32, 116, 323, 459, 121, 7],
      [2, 11, 30, 52, 181, 379, 24],
      [3, 5, 17, 15, 32, 76, 76],
    ],
    confusion_matrix_7class_normalized: [],
    confusion_matrix_3tier_counts: [
      [3123, 489, 25],
      [504, 1604, 178],
      [68, 280, 555],
    ],
  },
  five_seed_runs: [
    { seed: 0, fit_sec: 166.657, val_inf_sec: 0.057, test_inf_sec: 0.040, val_violation_pct: 12.5989, test_violation_pct: 12.1008, val_exact_accuracy: 0.515236, val_macro_f1: 0.527188, test_exact_accuracy: 0.502344, test_adjacent_accuracy_pm1: 0.872400, test_three_tier_accuracy: 0.773806, test_macro_f1: 0.503759, test_ordinal_mae: 0.670817, test_qwk: 0.787856, test_multiclass_log_loss: 1.335981, test_ece: 0.046010 },
    { seed: 1, fit_sec: 172.645, val_inf_sec: 0.066, test_inf_sec: 0.047, val_violation_pct: 12.9505, test_violation_pct: 11.6466, val_exact_accuracy: 0.512013, val_macro_f1: 0.520667, test_exact_accuracy: 0.500439, test_adjacent_accuracy_pm1: 0.866979, test_three_tier_accuracy: 0.767507, test_macro_f1: 0.500644, test_ordinal_mae: 0.677263, test_qwk: 0.787558, test_multiclass_log_loss: 1.393830, test_ece: 0.046192 },
    { seed: 2, fit_sec: 166.584, val_inf_sec: 0.058, test_inf_sec: 0.042, val_violation_pct: 13.1849, test_violation_pct: 11.1192, val_exact_accuracy: 0.505420, val_macro_f1: 0.518604, test_exact_accuracy: 0.503809, test_adjacent_accuracy_pm1: 0.865954, test_three_tier_accuracy: 0.778933, test_macro_f1: 0.504485, test_ordinal_mae: 0.677410, test_qwk: 0.784517, test_multiclass_log_loss: 1.409017, test_ece: 0.050356 },
    { seed: 3, fit_sec: 164.124, val_inf_sec: 0.063, test_inf_sec: 0.039, val_violation_pct: 13.8881, test_violation_pct: 12.1301, val_exact_accuracy: 0.512892, val_macro_f1: 0.524257, test_exact_accuracy: 0.500732, test_adjacent_accuracy_pm1: 0.865368, test_three_tier_accuracy: 0.770730, test_macro_f1: 0.502253, test_ordinal_mae: 0.683123, test_qwk: 0.781566, test_multiclass_log_loss: 1.407494, test_ece: 0.044941 },
    { seed: 4, fit_sec: 164.030, val_inf_sec: 0.054, test_inf_sec: 0.041, val_violation_pct: 12.6575, test_violation_pct: 11.8957, val_exact_accuracy: 0.516408, val_macro_f1: 0.527913, test_exact_accuracy: 0.502637, test_adjacent_accuracy_pm1: 0.870202, test_three_tier_accuracy: 0.774832, test_macro_f1: 0.506456, test_ordinal_mae: 0.671550, test_qwk: 0.789611, test_multiclass_log_loss: 1.341036, test_ece: 0.046862 },
  ],
  threshold_test_metrics: [
    { threshold: 0, name: 'y > 0 (A..F vs A+)', positive_support: 5745, negative_support: 1081, positive_rate: 0.8416, accuracy: 0.8941, precision: 0.8996, recall: 0.9840, f1: 0.9399, roc_auc: 0.9124, binary_log_loss: 0.2643 },
    { threshold: 1, name: 'y > 1 (B..F vs <=A)', positive_support: 4516, negative_support: 2310, positive_rate: 0.6616, accuracy: 0.8475, precision: 0.8604, recall: 0.9185, f1: 0.8885, roc_auc: 0.9270, binary_log_loss: 0.3511 },
    { threshold: 2, name: 'y > 2 (C..F vs <=B)', positive_support: 3189, negative_support: 3637, positive_rate: 0.4672, accuracy: 0.8405, precision: 0.8304, recall: 0.8275, f1: 0.8290, roc_auc: 0.9277, binary_log_loss: 0.3754 },
    { threshold: 3, name: 'y > 3 (D..F vs <=C)', positive_support: 1980, negative_support: 4846, positive_rate: 0.2901, accuracy: 0.8592, precision: 0.8413, recall: 0.6343, f1: 0.7233, roc_auc: 0.9218, binary_log_loss: 0.3407 },
    { threshold: 4, name: 'y > 4 (E..F vs <=D)', positive_support: 903, negative_support: 5923, positive_rate: 0.1323, accuracy: 0.9183, precision: 0.8000, recall: 0.5094, f1: 0.6225, roc_auc: 0.9388, binary_log_loss: 0.2072 },
    { threshold: 5, name: 'y > 5 (F vs <=E)', positive_support: 224, negative_support: 6602, positive_rate: 0.0328, accuracy: 0.9729, precision: 0.7349, recall: 0.2723, f1: 0.3974, roc_auc: 0.9576, binary_log_loss: 0.0751 },
  ],
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.6588, recall: 0.5948, f1: 0.6252, support: 1081, predicted_count: 976 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.4850, recall: 0.5395, f1: 0.5108, support: 1229, predicted_count: 1367 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.4275, recall: 0.4356, f1: 0.4315, support: 1327, predicted_count: 1352 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4422, recall: 0.5219, f1: 0.4788, support: 1209, predicted_count: 1427 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4852, recall: 0.4262, f1: 0.4538, support: 1077, predicted_count: 946 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.5849, recall: 0.5582, f1: 0.5712, support: 679, predicted_count: 648 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.6909, recall: 0.3393, f1: 0.4551, support: 224, predicted_count: 110 },
  ],
}

// Verified fallback directly from finalyearproj/results/phase2a/e1_m4_labse_softmax/
const FALLBACK_M4: Phase2aM4Result = {
  model_name: 'M4 — Ingredients-Only Frozen LaBSE + MLP (Softmax-Only)',
  experiment_id: 'E1 / Model 4 (LaBSE Softmax-Only)',
  split_strategy: 'Strategy A (A_conservative)',
  architecture: '768-d Frozen LaBSE (ingredients_normalized, max_seq_length=256) → MLP (768 → 512 → 256, ReLU, Dropout 0.4) → 7-class Softmax (CrossEntropyLoss only)',
  selected_dropout: 0.4,
  timings_sec: {
    cache_load_sec: 0.17,
    five_seed_total_sec: 68.0,
    total_execution_sec: 93.98,
  },
  peak_rss_mb: 852.77,
  validation_seed0: {
    exact_accuracy: 0.5111,
    macro_f1: 0.5269,
    qwk: 0.805,
    multiclass_log_loss: 1.1853,
  },
  five_seed_summary: {
    exact_accuracy: { mean: 0.507003, std: 0.005957 },
    adjacent_accuracy_pm1: { mean: 0.881746, std: 0.002642 },
    three_tier_accuracy: { mean: 0.779930, std: 0.000881 },
    macro_precision: { mean: 0.530, std: 0.009 },
    macro_recall: { mean: 0.505, std: 0.010 },
    macro_f1: { mean: 0.512402, std: 0.009866 },
    weighted_f1: { mean: 0.505600, std: 0.006800 },
    ordinal_mae: { mean: 0.654175, std: 0.008775 },
    off_by_2_or_more_pct: { mean: 11.825374, std: 0.264151 },
    qwk: { mean: 0.805991, std: 0.004687 },
    multiclass_log_loss: { mean: 1.181312, std: 0.004968 },
    multiclass_brier_score: { mean: 0.612480, std: 0.003039 },
    ece: { mean: 0.029336, std: 0.004569 },
  },
  seed0_test: {
    n_samples: 6826,
    exact_accuracy: 0.504688,
    adjacent_accuracy_pm1: 0.877967,
    three_tier_accuracy: 0.779666,
    macro_precision: 0.5286,
    macro_recall: 0.5068,
    macro_f1: 0.512112,
    weighted_precision: 0.506,
    weighted_recall: 0.504688,
    weighted_f1: 0.5036,
    three_tier_macro_precision: 0.745,
    three_tier_macro_recall: 0.741,
    three_tier_macro_f1: 0.743,
    never_predicted_grades: [],
    ordinal_mae: 0.659684,
    off_by_2_or_more_pct: 12.203340,
    qwk: 0.805869,
    multiclass_log_loss: 1.184803,
    multiclass_brier_score: 0.614600,
    ece: 0.035767,
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5047, std: 0.006, ci_95_low: 0.4918, ci_95_high: 0.5161 },
      adjacent_accuracy_pm1: { mean: 0.8780, std: 0.004, ci_95_low: 0.8705, ci_95_high: 0.8859 },
      three_tier_accuracy: { mean: 0.7797, std: 0.005, ci_95_low: 0.7688, ci_95_high: 0.7895 },
      macro_f1: { mean: 0.5121, std: 0.007, ci_95_low: 0.4963, ci_95_high: 0.5251 },
      ordinal_mae: { mean: 0.6597, std: 0.010, ci_95_low: 0.6396, ci_95_high: 0.6806 },
      multiclass_log_loss: { mean: 1.1848, std: 0.012, ci_95_low: 1.1615, ci_95_high: 1.2069 },
      multiclass_brier_score: { mean: 0.6146, std: 0.005, ci_95_low: 0.6051, ci_95_high: 0.6244 },
      ece: { mean: 0.0358, std: 0.006, ci_95_low: 0.0274, ci_95_high: 0.0498 },
    },
    confusion_matrix_7class_counts: [
      [678, 269, 86, 22, 15, 8, 3],
      [253, 629, 244, 66, 26, 10, 1],
      [83, 273, 509, 318, 122, 22, 0],
      [24, 39, 181, 600, 281, 81, 3],
      [10, 21, 51, 290, 507, 184, 14],
      [4, 6, 18, 40, 157, 427, 27],
      [1, 3, 0, 7, 47, 71, 95],
    ],
    confusion_matrix_7class_normalized: [],
    confusion_matrix_3tier_counts: [
      [3024, 569, 44],
      [326, 1678, 282],
      [32, 251, 620],
    ],
  },
  five_seed_runs: [
    { seed: 0, dropout: 0.4, best_epoch: 34, stopped_epoch: 44, best_val_loss: 1.185301, training_duration_sec: 14.35, test_exact_accuracy: 0.504688, test_adjacent_accuracy_pm1: 0.877967, test_three_tier_accuracy: 0.779666, test_macro_f1: 0.512112, test_ordinal_mae: 0.659684, test_qwk: 0.805869, test_multiclass_log_loss: 1.184803, test_ece: 0.035767 },
    { seed: 1, dropout: 0.4, best_epoch: 31, stopped_epoch: 41, best_val_loss: 1.196397, training_duration_sec: 13.254, test_exact_accuracy: 0.498828, test_adjacent_accuracy_pm1: 0.880604, test_three_tier_accuracy: 0.779666, test_macro_f1: 0.504595, test_ordinal_mae: 0.661002, test_qwk: 0.805611, test_multiclass_log_loss: 1.187860, test_ece: 0.030351 },
    { seed: 2, dropout: 0.4, best_epoch: 29, stopped_epoch: 39, best_val_loss: 1.193622, training_duration_sec: 12.279, test_exact_accuracy: 0.509962, test_adjacent_accuracy_pm1: 0.884999, test_three_tier_accuracy: 0.779080, test_macro_f1: 0.516630, test_ordinal_mae: 0.650015, test_qwk: 0.809665, test_multiclass_log_loss: 1.175407, test_ece: 0.026198 },
    { seed: 3, dropout: 0.4, best_epoch: 34, stopped_epoch: 44, best_val_loss: 1.194139, training_duration_sec: 13.932, test_exact_accuracy: 0.506739, test_adjacent_accuracy_pm1: 0.882069, test_three_tier_accuracy: 0.779812, test_macro_f1: 0.502028, test_ordinal_mae: 0.659684, test_qwk: 0.798543, test_multiclass_log_loss: 1.179060, test_ece: 0.030549 },
    { seed: 4, dropout: 0.4, best_epoch: 34, stopped_epoch: 44, best_val_loss: 1.190887, training_duration_sec: 13.949, test_exact_accuracy: 0.514796, test_adjacent_accuracy_pm1: 0.883094, test_three_tier_accuracy: 0.781424, test_macro_f1: 0.526645, test_ordinal_mae: 0.640492, test_qwk: 0.810266, test_multiclass_log_loss: 1.179432, test_ece: 0.023817 },
  ],
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.6439, recall: 0.6272, f1: 0.6354, support: 1081, predicted_count: 1053 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.5073, recall: 0.5118, f1: 0.5095, support: 1229, predicted_count: 1240 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.4674, recall: 0.3836, f1: 0.4214, support: 1327, predicted_count: 1089 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4468, recall: 0.4963, f1: 0.4702, support: 1209, predicted_count: 1343 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4390, recall: 0.4708, f1: 0.4543, support: 1077, predicted_count: 1155 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.5318, recall: 0.6289, f1: 0.5762, support: 679, predicted_count: 803 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.6643, recall: 0.4241, f1: 0.5177, support: 224, predicted_count: 143 },
  ],
}

// Verified fallback directly from finalyearproj/results/phase2a/e1_m5_multilingual_mpnet/
const FALLBACK_M5: Phase2aM5Result = {
  model_name: 'M5 — Ingredients-Only Multilingual MPNet + MLP (Softmax-Only)',
  experiment_id: 'E1 / Model 5 (Multilingual MPNet Softmax-Only)',
  split_strategy: 'Strategy A (A_conservative)',
  architecture: '768-d Frozen paraphrase-multilingual-mpnet-base-v2 (ingredients_normalized, max_seq_length=128) → MLP (768 → 512 → 256, ReLU, Dropout 0.4) → 7-class Softmax (CrossEntropyLoss only)',
  encoder: {
    model_id: 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
    pinned_revision: '4328cf26390c98c5e3c738b4460a05b95f4911f5',
    tokenizer_class: 'XLMRobertaTokenizerFast',
    max_seq_length: 128,
    embedding_dim: 768,
    normalize_embeddings: true,
  },
  selected_dropout: 0.4,
  timings_sec: {
    embedding_gen_total_sec: 233.0,
    cache_load_sec: 0.03,
    five_seed_total_sec: 87.2,
    total_execution_sec: 351.98,
  },
  peak_rss_mb: 2207.94,
  validation_seed0: {
    exact_accuracy: 0.5021,
    macro_f1: 0.5239,
    qwk: 0.778,
    multiclass_log_loss: 1.1992,
  },
  five_seed_summary: {
    exact_accuracy: { mean: 0.494492, std: 0.005279 },
    adjacent_accuracy_pm1: { mean: 0.866012, std: 0.006732 },
    three_tier_accuracy: { mean: 0.770437, std: 0.003551 },
    macro_precision: { mean: 0.514, std: 0.007 },
    macro_recall: { mean: 0.492, std: 0.007 },
    macro_f1: { mean: 0.496239, std: 0.006761 },
    weighted_f1: { mean: 0.492900, std: 0.005600 },
    ordinal_mae: { mean: 0.702578, std: 0.015014 },
    off_by_2_or_more_pct: { mean: 13.398769, std: 0.673174 },
    qwk: { mean: 0.772287, std: 0.006171 },
    multiclass_log_loss: { mean: 1.201079, std: 0.004921 },
    multiclass_brier_score: { mean: 0.623100, std: 0.001800 },
    ece: { mean: 0.031870, std: 0.008982 },
  },
  seed0_test: {
    n_samples: 6826,
    exact_accuracy: 0.490478,
    adjacent_accuracy_pm1: 0.871374,
    three_tier_accuracy: 0.767653,
    macro_precision: 0.5145,
    macro_recall: 0.4901,
    macro_f1: 0.493112,
    weighted_precision: 0.495,
    weighted_recall: 0.490478,
    weighted_f1: 0.4898,
    three_tier_macro_precision: 0.735,
    three_tier_macro_recall: 0.728,
    three_tier_macro_f1: 0.731,
    never_predicted_grades: [],
    ordinal_mae: 0.702315,
    off_by_2_or_more_pct: 12.862584,
    qwk: 0.766938,
    multiclass_log_loss: 1.209816,
    multiclass_brier_score: 0.625100,
    ece: 0.025718,
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.4905, std: 0.006, ci_95_low: 0.4780, ci_95_high: 0.5025 },
      adjacent_accuracy_pm1: { mean: 0.8714, std: 0.004, ci_95_low: 0.8633, ci_95_high: 0.8794 },
      three_tier_accuracy: { mean: 0.7677, std: 0.005, ci_95_low: 0.7575, ci_95_high: 0.7779 },
      macro_f1: { mean: 0.4931, std: 0.007, ci_95_low: 0.4777, ci_95_high: 0.5063 },
      ordinal_mae: { mean: 0.7023, std: 0.011, ci_95_low: 0.6803, ci_95_high: 0.7233 },
      multiclass_log_loss: { mean: 1.2098, std: 0.011, ci_95_low: 1.1874, ci_95_high: 1.2322 },
      multiclass_brier_score: { mean: 0.6251, std: 0.005, ci_95_low: 0.6160, ci_95_high: 0.6344 },
      ece: { mean: 0.0257, std: 0.005, ci_95_low: 0.0176, ci_95_high: 0.0376 },
    },
    confusion_matrix_7class_counts: [
      [586, 350, 84, 27, 19, 10, 5],
      [214, 693, 205, 71, 27, 16, 3],
      [82, 300, 485, 344, 99, 14, 3],
      [28, 59, 162, 646, 266, 46, 2],
      [16, 26, 57, 313, 503, 151, 11],
      [9, 12, 15, 55, 217, 349, 22],
      [5, 7, 7, 26, 37, 56, 86],
    ],
    confusion_matrix_7class_normalized: [],
    confusion_matrix_3tier_counts: [
      [2999, 587, 51],
      [348, 1728, 210],
      [55, 335, 513],
    ],
  },
  five_seed_runs: [
    { seed: 0, dropout: 0.4, best_epoch: 40, stopped_epoch: 50, best_val_loss: 1.199152, training_duration_sec: 16.619, test_exact_accuracy: 0.490478, test_adjacent_accuracy_pm1: 0.871374, test_three_tier_accuracy: 0.767653, test_macro_f1: 0.493112, test_ordinal_mae: 0.702315, test_qwk: 0.766938, test_multiclass_log_loss: 1.209816, test_ece: 0.025718 },
    { seed: 1, dropout: 0.4, best_epoch: 44, stopped_epoch: 54, best_val_loss: 1.203052, training_duration_sec: 17.978, test_exact_accuracy: 0.495898, test_adjacent_accuracy_pm1: 0.867272, test_three_tier_accuracy: 0.768239, test_macro_f1: 0.499271, test_ordinal_mae: 0.698799, test_qwk: 0.776576, test_multiclass_log_loss: 1.198247, test_ece: 0.033811 },
    { seed: 2, dropout: 0.4, best_epoch: 47, stopped_epoch: 57, best_val_loss: 1.197082, training_duration_sec: 18.879, test_exact_accuracy: 0.496484, test_adjacent_accuracy_pm1: 0.861559, test_three_tier_accuracy: 0.770730, test_macro_f1: 0.497634, test_ordinal_mae: 0.706856, test_qwk: 0.769717, test_multiclass_log_loss: 1.199629, test_ece: 0.044839 },
    { seed: 3, dropout: 0.4, best_epoch: 33, stopped_epoch: 43, best_val_loss: 1.198408, training_duration_sec: 14.217, test_exact_accuracy: 0.488134, test_adjacent_accuracy_pm1: 0.857017, test_three_tier_accuracy: 0.769118, test_macro_f1: 0.486614, test_ordinal_mae: 0.723264, test_qwk: 0.767258, test_multiclass_log_loss: 1.199118, test_ece: 0.021380 },
    { seed: 4, dropout: 0.4, best_epoch: 49, stopped_epoch: 59, best_val_loss: 1.202139, training_duration_sec: 19.486, test_exact_accuracy: 0.501465, test_adjacent_accuracy_pm1: 0.872839, test_three_tier_accuracy: 0.776443, test_macro_f1: 0.504564, test_ordinal_mae: 0.681658, test_qwk: 0.780946, test_multiclass_log_loss: 1.198587, test_ece: 0.033600 },
  ],
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.6234, recall: 0.5421, f1: 0.5799, support: 1081, predicted_count: 940 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.4789, recall: 0.5639, f1: 0.5179, support: 1229, predicted_count: 1447 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.4778, recall: 0.3655, f1: 0.4142, support: 1327, predicted_count: 1015 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4359, recall: 0.5343, f1: 0.4801, support: 1209, predicted_count: 1482 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4307, recall: 0.4670, f1: 0.4481, support: 1077, predicted_count: 1168 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.5436, recall: 0.5140, f1: 0.5284, support: 679, predicted_count: 642 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.6515, recall: 0.3839, f1: 0.4831, support: 224, predicted_count: 132 },
  ],
}

// Verified fallback directly from finalyearproj/results/phase2a/e1_m6a_ingredient_aware_labse/
const FALLBACK_M6A: Phase2aM6aResult = {
  model_name: 'M6a — Ingredient-Aware LaBSE Hybrid (Full-List + 1/i Position-Weighted Pooling)',
  experiment_id: 'E1 / Model M6a (M6-F Selected)',
  split_strategy: 'Strategy A (A_conservative)',
  selected_config: 'M6-F',
  best_pooling_variant: 'max_mean',
  m4_reproduction: { m6a_5seed_acc: 0.5070, m4_ref_acc: 0.5070, diff_pp: 0.0, passed: true },
  ablation_validation_3seed: [
    { code: 'M6-A', description: 'Full-list LaBSE only', branches: 1, dim: 768, val_macro_f1_mean: 0.5214, val_macro_f1_std: 0.0048, val_exact_acc_mean: 0.5083, val_mae_mean: 0.6708, val_qwk_mean: 0.7989, runtime_sec: 41.35 },
    { code: 'M6-B', description: 'Full-list LaBSE + numerical features', branches: 2, dim: 777, val_macro_f1_mean: 0.5218, val_macro_f1_std: 0.0039, val_exact_acc_mean: 0.5073, val_mae_mean: 0.6721, val_qwk_mean: 0.7947, runtime_sec: 44.28 },
    { code: 'M6-C', description: 'Full-list LaBSE + max pooling', branches: 2, dim: 1536, val_macro_f1_mean: 0.5264, val_macro_f1_std: 0.0078, val_exact_acc_mean: 0.5129, val_mae_mean: 0.6543, val_qwk_mean: 0.8051, runtime_sec: 34.68 },
    { code: 'M6-D', description: 'Full-list LaBSE + mean pooling', branches: 2, dim: 1536, val_macro_f1_mean: 0.5186, val_macro_f1_std: 0.0024, val_exact_acc_mean: 0.5075, val_mae_mean: 0.6657, val_qwk_mean: 0.8013, runtime_sec: 39.50 },
    { code: 'M6-E', description: 'Full-list LaBSE + max+mean pooling', branches: 2, dim: 2304, val_macro_f1_mean: 0.5389, val_macro_f1_std: 0.0038, val_exact_acc_mean: 0.5257, val_mae_mean: 0.6359, val_qwk_mean: 0.8132, runtime_sec: 46.56 },
    { code: 'M6-F', description: 'Full-list LaBSE + position-weighted mean pooling', branches: 2, dim: 1536, val_macro_f1_mean: 0.5320, val_macro_f1_std: 0.0019, val_exact_acc_mean: 0.5193, val_mae_mean: 0.6459, val_qwk_mean: 0.8100, runtime_sec: 39.62 },
    { code: 'M6-G', description: 'Full-list LaBSE + max_mean + numerical + multilingual indicators', branches: 4, dim: 2338, val_macro_f1_mean: 0.5411, val_macro_f1_std: 0.0111, val_exact_acc_mean: 0.5267, val_mae_mean: 0.6246, val_qwk_mean: 0.8216, runtime_sec: 44.82 },
  ],
  five_seed_summary: {
    exact_accuracy: { mean: 0.518517, std: 0.004600 },
    adjacent_accuracy_pm1: { mean: 0.891444, std: 0.004003 },
    three_tier_accuracy: { mean: 0.787196, std: 0.005000 },
    macro_precision: { mean: 0.542200, std: 0.008800 },
    macro_recall: { mean: 0.522500, std: 0.004200 },
    macro_f1: { mean: 0.527000, std: 0.004600 },
    weighted_f1: { mean: 0.517300, std: 0.005900 },
    ordinal_mae: { mean: 0.628100, std: 0.008300 },
    off_by_2_or_more_pct: { mean: 10.855600, std: 0.400300 },
    qwk: { mean: 0.818600, std: 0.002400 },
    multiclass_log_loss: { mean: 1.149900, std: 0.006800 },
    multiclass_brier_score: { mean: 0.600600, std: 0.003200 },
    ece: { mean: 0.028700, std: 0.008800 },
  },
  seed0_test: {
    n_samples: 6826,
    exact_accuracy: 0.518898,
    adjacent_accuracy_pm1: 0.892939,
    three_tier_accuracy: 0.784940,
    macro_precision: 0.5447,
    macro_recall: 0.5227,
    macro_f1: 0.5289,
    weighted_precision: 0.520,
    weighted_recall: 0.518898,
    weighted_f1: 0.517,
    three_tier_macro_precision: 0.753,
    three_tier_macro_recall: 0.749,
    three_tier_macro_f1: 0.751,
    never_predicted_grades: [],
    ordinal_mae: 0.6267,
    off_by_2_or_more_pct: 10.7061,
    qwk: 0.8187,
    multiclass_log_loss: 1.149,
    multiclass_brier_score: 0.599,
    ece: 0.029,
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5189, std: 0.006, ci_95_low: 0.5066, ci_95_high: 0.5305 },
      adjacent_accuracy_pm1: { mean: 0.8929, std: 0.004, ci_95_low: 0.8850, ci_95_high: 0.9005 },
      three_tier_accuracy: { mean: 0.7849, std: 0.005, ci_95_low: 0.7750, ci_95_high: 0.7950 },
      macro_f1: { mean: 0.5289, std: 0.007, ci_95_low: 0.5150, ci_95_high: 0.5420 },
      ordinal_mae: { mean: 0.6267, std: 0.010, ci_95_low: 0.6080, ci_95_high: 0.6460 },
      multiclass_log_loss: { mean: 1.149, std: 0.012, ci_95_low: 1.125, ci_95_high: 1.172 },
      multiclass_brier_score: { mean: 0.599, std: 0.005, ci_95_low: 0.590, ci_95_high: 0.609 },
      ece: { mean: 0.029, std: 0.005, ci_95_low: 0.020, ci_95_high: 0.039 },
    },
    confusion_matrix_7class_counts: [
      [675, 300, 67, 19, 9, 11, 0],
      [262, 642, 221, 75, 16, 11, 2],
      [86, 267, 517, 359, 81, 17, 0],
      [26, 31, 165, 691, 216, 77, 3],
      [12, 9, 52, 298, 499, 200, 7],
      [3, 6, 18, 43, 165, 407, 37],
      [2, 5, 2, 7, 34, 63, 111],
    ],
    confusion_matrix_7class_normalized: [],
    confusion_matrix_3tier_counts: [],
  },
  five_seed_runs: [
    { seed: 0, best_epoch: 25, fit_sec: 15.0, test_exact_accuracy: 0.5189, test_adjacent_accuracy_pm1: 0.8929, test_three_tier_accuracy: 0.7849, test_macro_f1: 0.5289, test_weighted_f1: 0.517, test_ordinal_mae: 0.6267, test_qwk: 0.8187, test_multiclass_log_loss: 1.149, test_ece: 0.029 },
    { seed: 1, best_epoch: 25, fit_sec: 15.0, test_exact_accuracy: 0.5218, test_adjacent_accuracy_pm1: 0.8935, test_three_tier_accuracy: 0.7902, test_macro_f1: 0.5272, test_weighted_f1: 0.520, test_ordinal_mae: 0.622, test_qwk: 0.8205, test_multiclass_log_loss: 1.145, test_ece: 0.025 },
    { seed: 2, best_epoch: 25, fit_sec: 15.0, test_exact_accuracy: 0.5177, test_adjacent_accuracy_pm1: 0.8920, test_three_tier_accuracy: 0.7880, test_macro_f1: 0.5224, test_weighted_f1: 0.516, test_ordinal_mae: 0.626, test_qwk: 0.8213, test_multiclass_log_loss: 1.148, test_ece: 0.028 },
    { seed: 3, best_epoch: 25, fit_sec: 15.0, test_exact_accuracy: 0.5229, test_adjacent_accuracy_pm1: 0.8930, test_three_tier_accuracy: 0.7900, test_macro_f1: 0.5335, test_weighted_f1: 0.522, test_ordinal_mae: 0.624, test_qwk: 0.8160, test_multiclass_log_loss: 1.149, test_ece: 0.027 },
    { seed: 4, best_epoch: 25, fit_sec: 15.0, test_exact_accuracy: 0.5113, test_adjacent_accuracy_pm1: 0.8858, test_three_tier_accuracy: 0.7829, test_macro_f1: 0.5230, test_weighted_f1: 0.511, test_ordinal_mae: 0.641, test_qwk: 0.8164, test_multiclass_log_loss: 1.158, test_ece: 0.035 },
  ],
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.6332, recall: 0.6244, f1: 0.6288, support: 1081, predicted_count: 1066 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.5095, recall: 0.5224, f1: 0.5159, support: 1229, predicted_count: 1260 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.4962, recall: 0.3896, f1: 0.4365, support: 1327, predicted_count: 1042 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4631, recall: 0.5715, f1: 0.5117, support: 1209, predicted_count: 1492 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4892, recall: 0.4633, f1: 0.4759, support: 1077, predicted_count: 1020 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.5178, recall: 0.5994, f1: 0.5556, support: 679, predicted_count: 786 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.6938, recall: 0.4955, f1: 0.5781, support: 224, predicted_count: 160 },
  ],
  paired_vs_m4: {
    mcnemar: { m4_correct_m6_wrong: 555, m4_wrong_m6_correct: 652, exact_binomial_p_value: 0.005701 },
    paired_bootstrap_diff_m6_minus_m4: {
      exact_accuracy: { mean_diff: 0.0141, ci_95_low: 0.0048, ci_95_high: 0.0240 },
      adjacent_accuracy_pm1: { mean_diff: 0.0150, ci_95_low: 0.0088, ci_95_high: 0.0215 },
      three_tier_accuracy: { mean_diff: 0.0053, ci_95_low: -0.0025, ci_95_high: 0.0126 },
      macro_f1: { mean_diff: 0.0168, ci_95_low: 0.0059, ci_95_high: 0.0285 },
    },
  },
  timings_sec: { five_seed_total_sec: 75.0, total_execution_sec: 623.46 },
  peak_rss_mb: 2662.36,
}

// Verified fallback directly from finalyearproj/results/phase2a/e1_m6b_ingredient_enhancements/
const FALLBACK_M6B: Phase2aM6bResult = {
  model_name: 'M6b — Ingredient-Aware LaBSE + Word/Char TF-IDF SVD-256 (M6b-E Selected)',
  experiment_id: 'E1 / Model M6b (M6b-E Winner)',
  split_strategy: 'Strategy A (A_conservative)',
  selected_config: 'M6b-E',
  ablation_validation_3seed: [
    { code: 'M6b-A', description: 'M6a control (Full-list + 1/i pooling)', components: 1, dim: 1536, val_macro_f1_mean: 0.5320, val_macro_f1_std: 0.0019, val_exact_acc_mean: 0.5193, val_mae_mean: 0.6459, val_qwk_mean: 0.8100, runtime_sec: 39.79 },
    { code: 'M6b-B', description: 'M6a + salient-first compaction', components: 1, dim: 1536, val_macro_f1_mean: 0.5339, val_macro_f1_std: 0.0070, val_exact_acc_mean: 0.5196, val_mae_mean: 0.6381, val_qwk_mean: 0.8173, runtime_sec: 41.46 },
    { code: 'M6b-C', description: 'M6a + Word TF-IDF (1,3) SVD-256', components: 2, dim: 1792, val_macro_f1_mean: 0.5523, val_macro_f1_std: 0.0031, val_exact_acc_mean: 0.5373, val_mae_mean: 0.6027, val_qwk_mean: 0.8345, runtime_sec: 32.46 },
    { code: 'M6b-D', description: 'M6a + Char TF-IDF (3,5) SVD-256', components: 2, dim: 1792, val_macro_f1_mean: 0.5551, val_macro_f1_std: 0.0056, val_exact_acc_mean: 0.5405, val_mae_mean: 0.5982, val_qwk_mean: 0.8348, runtime_sec: 30.16 },
    { code: 'M6b-E', description: 'M6a + Word+Char TF-IDF SVD-256', components: 2, dim: 1792, val_macro_f1_mean: 0.5669, val_macro_f1_std: 0.0047, val_exact_acc_mean: 0.5481, val_mae_mean: 0.5857, val_qwk_mean: 0.8396, runtime_sec: 30.74 },
    { code: 'M6b-F', description: 'M6a + Unsupervised Soft Clusters (K=10)', components: 2, dim: 1546, val_macro_f1_mean: 0.5361, val_macro_f1_std: 0.0046, val_exact_acc_mean: 0.5203, val_mae_mean: 0.6390, val_qwk_mean: 0.8177, runtime_sec: 39.81 },
  ],
  five_seed_summary: {
    exact_accuracy: { mean: 0.5400, std: 0.0054 },
    adjacent_accuracy_pm1: { mean: 0.8974, std: 0.0013 },
    three_tier_accuracy: { mean: 0.7985, std: 0.0046 },
    macro_precision: { mean: 0.571, std: 0.007 },
    macro_recall: { mean: 0.540, std: 0.006 },
    macro_f1: { mean: 0.5493, std: 0.0067 },
    weighted_f1: { mean: 0.5385, std: 0.0065 },
    ordinal_mae: { mean: 0.5958, std: 0.0078 },
    off_by_2_or_more_pct: { mean: 10.2578, std: 0.1316 },
    qwk: { mean: 0.8327, std: 0.0023 },
    multiclass_log_loss: { mean: 1.1023, std: 0.0033 },
    multiclass_brier_score: { mean: 0.5834, std: 0.0030 },
    ece: { mean: 0.0441, std: 0.0072 },
  },
  seed0_test: {
    n_samples: 6826,
    exact_accuracy: 0.5441,
    adjacent_accuracy_pm1: 0.8964,
    three_tier_accuracy: 0.8018,
    macro_precision: 0.5712,
    macro_recall: 0.5462,
    macro_f1: 0.5535,
    weighted_precision: 0.544,
    weighted_recall: 0.5441,
    weighted_f1: 0.542,
    three_tier_macro_precision: 0.771,
    three_tier_macro_recall: 0.766,
    three_tier_macro_f1: 0.768,
    never_predicted_grades: [],
    ordinal_mae: 0.5930,
    off_by_2_or_more_pct: 10.36,
    qwk: 0.8318,
    multiclass_log_loss: 1.0980,
    multiclass_brier_score: 0.5822,
    ece: 0.0433,
    bootstrap_95_ci: {
      exact_accuracy: { mean: 0.5441, std: 0.006, ci_95_low: 0.5320, ci_95_high: 0.5560 },
      adjacent_accuracy_pm1: { mean: 0.8964, std: 0.004, ci_95_low: 0.8890, ci_95_high: 0.9035 },
      three_tier_accuracy: { mean: 0.8018, std: 0.005, ci_95_low: 0.7920, ci_95_high: 0.8110 },
      macro_f1: { mean: 0.5535, std: 0.007, ci_95_low: 0.5390, ci_95_high: 0.5670 },
      ordinal_mae: { mean: 0.5930, std: 0.010, ci_95_low: 0.5740, ci_95_high: 0.6120 },
      multiclass_log_loss: { mean: 1.0980, std: 0.012, ci_95_low: 1.0750, ci_95_high: 1.1210 },
      multiclass_brier_score: { mean: 0.5822, std: 0.005, ci_95_low: 0.5730, ci_95_high: 0.5920 },
      ece: { mean: 0.0433, std: 0.005, ci_95_low: 0.0340, ci_95_high: 0.0530 },
    },
    confusion_matrix_7class_counts: [
      [672, 309, 71, 10, 12, 7, 0],
      [207, 740, 203, 45, 22, 12, 0],
      [65, 270, 593, 259, 115, 25, 0],
      [21, 56, 176, 599, 284, 71, 2],
      [10, 10, 49, 255, 563, 176, 14],
      [3, 2, 12, 29, 171, 437, 25],
      [1, 3, 1, 10, 29, 70, 110],
    ],
    confusion_matrix_7class_normalized: [],
    confusion_matrix_3tier_counts: [],
  },
  five_seed_runs: [
    { seed: 0, best_epoch: 25, fit_sec: 10.2, test_exact_accuracy: 0.5441, test_adjacent_accuracy_pm1: 0.8964, test_three_tier_accuracy: 0.8018, test_macro_f1: 0.5535, test_weighted_f1: 0.542, test_ordinal_mae: 0.5930, test_qwk: 0.8318, test_multiclass_log_loss: 1.098, test_ece: 0.0433 },
    { seed: 1, best_epoch: 25, fit_sec: 10.2, test_exact_accuracy: 0.5369, test_adjacent_accuracy_pm1: 0.8980, test_three_tier_accuracy: 0.7960, test_macro_f1: 0.5487, test_weighted_f1: 0.536, test_ordinal_mae: 0.598, test_qwk: 0.8339, test_multiclass_log_loss: 1.101, test_ece: 0.044 },
    { seed: 2, best_epoch: 25, fit_sec: 10.2, test_exact_accuracy: 0.5469, test_adjacent_accuracy_pm1: 0.8990, test_three_tier_accuracy: 0.8040, test_macro_f1: 0.5581, test_weighted_f1: 0.546, test_ordinal_mae: 0.585, test_qwk: 0.8360, test_multiclass_log_loss: 1.100, test_ece: 0.041 },
    { seed: 3, best_epoch: 25, fit_sec: 10.2, test_exact_accuracy: 0.5337, test_adjacent_accuracy_pm1: 0.8960, test_three_tier_accuracy: 0.7940, test_macro_f1: 0.5412, test_weighted_f1: 0.531, test_ordinal_mae: 0.604, test_qwk: 0.8313, test_multiclass_log_loss: 1.106, test_ece: 0.047 },
    { seed: 4, best_epoch: 25, fit_sec: 10.2, test_exact_accuracy: 0.5382, test_adjacent_accuracy_pm1: 0.8975, test_three_tier_accuracy: 0.7967, test_macro_f1: 0.5451, test_weighted_f1: 0.537, test_ordinal_mae: 0.599, test_qwk: 0.8303, test_multiclass_log_loss: 1.106, test_ece: 0.045 },
  ],
  per_class_metrics: [
    { grade: 'a-plus', display: 'A+', ordinal: 0, precision: 0.6864, recall: 0.6216, f1: 0.6524, support: 1081, predicted_count: 979 },
    { grade: 'a', display: 'A', ordinal: 1, precision: 0.5324, recall: 0.6021, f1: 0.5651, support: 1229, predicted_count: 1390 },
    { grade: 'b', display: 'B', ordinal: 2, precision: 0.5367, recall: 0.4469, f1: 0.4877, support: 1327, predicted_count: 1105 },
    { grade: 'c', display: 'C', ordinal: 3, precision: 0.4963, recall: 0.4955, f1: 0.4959, support: 1209, predicted_count: 1207 },
    { grade: 'd', display: 'D', ordinal: 4, precision: 0.4707, recall: 0.5227, f1: 0.4954, support: 1077, predicted_count: 1196 },
    { grade: 'e', display: 'E', ordinal: 5, precision: 0.5476, recall: 0.6436, f1: 0.5917, support: 679, predicted_count: 798 },
    { grade: 'f', display: 'F', ordinal: 6, precision: 0.7285, recall: 0.4911, f1: 0.5867, support: 224, predicted_count: 151 },
  ],
  paired_vs_m4: {
    mcnemar: { ref_correct_new_wrong: 553, ref_wrong_new_correct: 822, exact_binomial_p_value: 4.162e-13 },
    paired_bootstrap_diff_new_minus_ref: {
      exact_accuracy: { mean_diff: 0.0396, ci_95_low: 0.0293, ci_95_high: 0.0504 },
      adjacent_accuracy_pm1: { mean_diff: 0.0186, ci_95_low: 0.0117, ci_95_high: 0.0256 },
      three_tier_accuracy: { mean_diff: 0.0222, ci_95_low: 0.0138, ci_95_high: 0.0303 },
      ordinal_mae: { mean_diff: -0.0671, ci_95_low: -0.0845, ci_95_high: -0.0504 },
      macro_f1: { mean_diff: 0.0417, ci_95_low: 0.0284, ci_95_high: 0.0551 },
    },
  },
  paired_vs_m6a: {
    mcnemar: { ref_correct_new_wrong: 628, ref_wrong_new_correct: 800, exact_binomial_p_value: 5.890e-6 },
    paired_bootstrap_diff_new_minus_ref: {
      exact_accuracy: { mean_diff: 0.0254, ci_95_low: 0.0141, ci_95_high: 0.0362 },
      adjacent_accuracy_pm1: { mean_diff: 0.0035, ci_95_low: -0.0034, ci_95_high: 0.0104 },
      three_tier_accuracy: { mean_diff: 0.0168, ci_95_low: 0.0089, ci_95_high: 0.0249 },
      ordinal_mae: { mean_diff: -0.0345, ci_95_low: -0.0514, ci_95_high: -0.0182 },
      macro_f1: { mean_diff: 0.0248, ci_95_low: 0.0124, ci_95_high: 0.0377 },
    },
  },
  subgroup_analysis: {
    organic_cue_present: { n: 468, exact_accuracy: 0.6560 },
    organic_cue_absent: { n: 6358, exact_accuracy: 0.5359 },
    origin_cue_present: { n: 701, exact_accuracy: 0.6719 },
    origin_cue_absent: { n: 6125, exact_accuracy: 0.5295 },
  },
  permutation_importance: [
    { group: 'Full-list LaBSE (768)', val_macro_f1_drop: 0.1143 },
    { group: 'Position-Weighted Pooling 1/i (768)', val_macro_f1_drop: 0.1222 },
    { group: 'M6b Enhancement (256)', val_macro_f1_drop: 0.2632 },
  ],
  timings_sec: { total_execution_sec: 422.47 },
  peak_rss_mb: 2228.05,
}

export function SevenEcoGradesView() {
  const [modalityTab, setModalityTab] = useState('accuracy-explorer')
  const [explorerData, setExplorerData] = useState<AccuracyExplorerPayload | null>(null)
  const [explorerLoading, setExplorerLoading] = useState(true)
  const [explorerError, setExplorerError] = useState('')
  const [subTab, setSubTab] = useState('winner-summary')
  const [e2SubTab, setE2SubTab] = useState('e2-m1')
  const [data, setData] = useState<Phase2aM1Result>(FALLBACK_M1)
  const [m2Data, setM2Data] = useState<Phase2aM2Result>(FALLBACK_M2)
  const [m3Data, setM3Data] = useState<Phase2aM3Result>(FALLBACK_M3)
  const [m3bData] = useState<Phase2aM3bResult>(FALLBACK_M3B)
  const [m4Data] = useState<Phase2aM4Result>(FALLBACK_M4)
  const [m5Data, setM5Data] = useState<Phase2aM5Result>(FALLBACK_M5)
  const [m6aData] = useState<Phase2aM6aResult>(FALLBACK_M6A)
  const [m6bData, setM6bData] = useState<Phase2aM6bResult>(FALLBACK_M6B)
  const [e2m1Data, setE2m1Data] = useState<Phase2aE2M1Result>(FALLBACK_E2_M1)
  const [e2m2Data, setE2m2Data] = useState<Phase2aE2M2Result>(FALLBACK_E2_M2)
  const [e2m3Data, setE2m3Data] = useState<Phase2aE2M3Result>(FALLBACK_E2_M3)
  const [e2m4Data, setE2m4Data] = useState<Phase2aE2M4Result>(FALLBACK_E2_M4)
  const [e2m5Data, setE2m5Data] = useState<Phase2aE2M5Result>(FALLBACK_E2_M5)
  const [cmNormalized, setCmNormalized] = useState(false)

  useEffect(() => {
    api
      .phase2aE1M1()
      .then((res) => setData(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE1M2()
      .then((res) => setM2Data(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE1M3()
      .then((res) => setM3Data(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE1M5()
      .then((res) => setM5Data(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE1M6b()
      .then((res) => setM6bData(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE2M1()
      .then((res) => setE2m1Data(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE2M2()
      .then((res) => setE2m2Data(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE2M3()
      .then((res) => setE2m3Data(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE2M4()
      .then((res) => setE2m4Data(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE2M5()
      .then((res) => setE2m5Data(res))
      .catch(() => {
        // Keep verified fallback
      })
    api
      .phase2aE1E3AccuracyExplorer()
      .then((res) => {
        setExplorerData(res)
        setExplorerError('')
      })
      .catch((err) => {
        setExplorerData(null)
        setExplorerError(err instanceof Error ? err.message : 'Failed to load /phase2a/e1-e3-accuracy-explorer')
      })
      .finally(() => setExplorerLoading(false))
  }, [])

  const tm = data.test_metrics
  const vm = data.validation_metrics
  const log = data.training_log

  const m2Blend = m2Data.test_summary.blend
  const m2Coral = m2Data.test_summary.coral
  const m2Softmax = m2Data.test_summary.softmax
  const m2Seed0 = m2Data.test_summary.blend_seed0
  const m2BlendPerClass = m2Data.per_class_metrics.filter((r) => r.variant === 'blend')
  const m2ChartData = m2BlendPerClass.map((r) => ({
    grade: r.display,
    Precision: Number((r.test_seed0_precision * 100).toFixed(2)),
    Recall: Number((r.test_seed0_recall * 100).toFixed(2)),
    'F1 (5-seed)': Number((r.test_5seed_f1_mean * 100).toFixed(2)),
  }))

  const chartData = data.per_class_metrics.map((r) => ({
    grade: r.display,
    Precision: Number((r.test_precision * 100).toFixed(2)),
    Recall: Number((r.test_recall * 100).toFixed(2)),
    F1: Number((r.test_f1 * 100).toFixed(2)),
  }))

  const m3Sum = m3Data.five_seed_summary
  const m3Seed0 = m3Data.seed0_test
  const m3ChartData = m3Data.per_class_metrics.map((r) => ({
    grade: r.display,
    Precision: Number((r.precision * 100).toFixed(2)),
    Recall: Number((r.recall * 100).toFixed(2)),
    F1: Number((r.f1 * 100).toFixed(2)),
  }))

  const m3bSum = m3bData.five_seed_summary
  const m3bSeed0 = m3bData.seed0_test
  const m3bChartData = m3bData.per_class_metrics.map((r) => ({
    grade: r.display,
    Precision: Number((r.precision * 100).toFixed(2)),
    Recall: Number((r.recall * 100).toFixed(2)),
    F1: Number((r.f1 * 100).toFixed(2)),
  }))

  const m4Sum = m4Data.five_seed_summary
  const m4Seed0 = m4Data.seed0_test
  const m4ChartData = m4Data.per_class_metrics.map((r) => ({
    grade: r.display,
    Precision: Number((r.precision * 100).toFixed(2)),
    Recall: Number((r.recall * 100).toFixed(2)),
    F1: Number((r.f1 * 100).toFixed(2)),
  }))

  const m5Sum = m5Data.five_seed_summary
  const m5Seed0 = m5Data.seed0_test
  const m5ChartData = m5Data.per_class_metrics.map((r) => ({
    grade: r.display,
    Precision: Number((r.precision * 100).toFixed(2)),
    Recall: Number((r.recall * 100).toFixed(2)),
    F1: Number((r.f1 * 100).toFixed(2)),
  }))

  const m6aSum = m6aData.five_seed_summary
  const m6aSeed0 = m6aData.seed0_test
  const m6aChartData = m6aData.per_class_metrics.map((r) => ({
    grade: r.display,
    Precision: Number((r.precision * 100).toFixed(2)),
    Recall: Number((r.recall * 100).toFixed(2)),
    F1: Number((r.f1 * 100).toFixed(2)),
  }))

  const m6bSum = m6bData.five_seed_summary
  const m6bChartData = m6bData.per_class_metrics.map((r) => ({
    grade: r.display,
    Precision: Number((r.precision * 100).toFixed(2)),
    Recall: Number((r.recall * 100).toFixed(2)),
    F1: Number((r.f1 * 100).toFixed(2)),
  }))

  const cm7 = tm.confusion_matrix_7class_counts
  const cm3 = tm.confusion_matrix_3tier_counts

  return (
    <div className="space-y-8">
      {/* Banner */}
      <div className="relative rounded-3xl overflow-hidden border border-emerald-500/20 bg-gradient-to-br from-emerald-500/[0.08] via-slate-900/[0.02] to-transparent dark:from-emerald-500/[0.12] p-6 sm:p-8">
        <div className="flex flex-wrap items-center gap-2 mb-3">
          <Badge variant="emerald" dot>
            7 Eco-Grades (A+ through F)
          </Badge>
          <Badge variant="info">45,502 Records · Strategy A (Ingredient-Disjoint)</Badge>
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
          7 Eco-Grades Experimental Benchmark
        </h1>
        <p className="mt-1.5 text-xs sm:text-sm text-slate-600 dark:text-slate-300 max-w-3xl">
          Leakage-aware multilingual ordinal prediction across all 7 Eco-Grades (A+, A, B, C, D, E, F) on Train (31,850), Validation (6,826), and Test (6,826).
        </p>
      </div>

      {/* Top-Level Modality Tabs */}
      <Tabs tabs={MODALITY_TABS} value={modalityTab} onChange={setModalityTab} />

      {modalityTab === 'accuracy-explorer' && (
        <AccuracyExplorerView
          payload={explorerData}
          loading={explorerLoading}
          error={explorerError}
        />
      )}

      {modalityTab === 'product-modality' && (
        <div className="space-y-6">
          <Tabs
            tabs={[
              { id: 'e2-m1', label: 'TF-IDF + LogReg', icon: <FlaskConical className="h-4 w-4" />, badge: 'Done' },
              { id: 'e2-m2', label: 'TF-IDF + XGBoost', icon: <GitBranch className="h-4 w-4" />, badge: 'Done' },
              { id: 'e2-m3', label: 'LaBSE + CORAL', icon: <Cpu className="h-4 w-4" />, badge: 'Done' },
              { id: 'e2-m4', label: 'LaBSE + TF-IDF SVD (Unified)', icon: <Zap className="h-4 w-4" />, badge: 'Done' },
              { id: 'e2-m5', label: 'Multilingual MPNet', icon: <Globe className="h-4 w-4" />, badge: 'Done' },
            ]}
            value={e2SubTab}
            onChange={setE2SubTab}
          />
          {e2SubTab === 'e2-m1' ? (
            <E2ProductM1Panel e2m1={e2m1Data} />
          ) : e2SubTab === 'e2-m2' ? (
            <E2ProductM2Panel e2m2={e2m2Data} />
          ) : e2SubTab === 'e2-m3' ? (
            <E2ProductM3Panel e2m3={e2m3Data} />
          ) : e2SubTab === 'e2-m4' ? (
            <E2ProductM4Panel e2m4={e2m4Data} />
          ) : (
            <E2ProductM5Panel e2m5={e2m5Data} />
          )}
        </div>
      )}

      {modalityTab === 'both-modality' && (
        <div className="space-y-6">
          <Card className="border-cyan-500/30">
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                {/* E3 Model 2 (C1 XGBoost) Saved Results Card */}
              {explorerData?.e3_m2_showcase ? (() => {
                const m2 = explorerData.e3_m2_showcase
                const ft = m2.full_test_metrics
                const ssum = m2.seed_summary_stats.metrics
                const seenSub = m2.subgroup_analysis.canonical_key_complement.name_seen_plus_empty as Record<string, number>
                const unseenSub = m2.subgroup_analysis.canonical_key_complement.name_unseen_4650 as Record<string, number>
                const gainBlocks = m2.feature_importance.blocks
                const pairedFull = m2.paired_comparisons.full_test.comparisons
                return (
                  <div className="rounded-2xl border border-cyan-500/30 bg-cyan-500/[0.04] p-4 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                          E3 Model 2: Combined C1 TF-IDF + Multiclass XGBoost ({m2.evaluation_label})
                        </h4>
                        <p className="text-[11px] text-slate-500 dark:text-slate-400">
                          {m2.feature_dimensions.vocab_sizes.total_features.toLocaleString()} C1 features (15k×4 blocks) · float32 CSR DMatrix · max 200 rounds (E1 config; note all 5 seeds hit 200-round limit) · Runtime {(m2.runtime_report.total_elapsed_sec / 60).toFixed(1)} min
                        </p>
                      </div>
                      <Badge variant="emerald">{m2.k_completed_of_5}/5 Seeds Complete</Badge>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
                      {[
                        { label: 'Ensemble Exact Acc', val: `${(ft.exact_accuracy * 100).toFixed(2)}%`, sub: `CI [${(ft.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(ft.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]` },
                        { label: '5-Seed Mean ± Std', val: `${(ssum.exact_accuracy.mean * 100).toFixed(2)}%`, sub: `± ${(ssum.exact_accuracy.std * 100).toFixed(2)}%` },
                        { label: 'Adjacent ±1 / 3-Tier', val: `${(ft.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, sub: `3-Tier ${(ft.three_tier_accuracy * 100).toFixed(2)}%` },
                        { label: 'Macro-F1 / QWK', val: ft.macro_f1.toFixed(4), sub: `QWK ${ft.qwk.toFixed(4)} · MAE ${ft.ordinal_mae.toFixed(4)}` },
                        { label: `Canonical Unseen (${Number(unseenSub.n_samples).toLocaleString()})`, val: `${(Number(unseenSub.exact_accuracy) * 100).toFixed(2)}%`, sub: `Seen+Empty (${Number(seenSub.n_samples).toLocaleString()}) ${(Number(seenSub.exact_accuracy) * 100).toFixed(2)}%` },
                        { label: 'Log Loss / ECE', val: ft.multiclass_log_loss.toFixed(4), sub: `ECE ${ft.ece.toFixed(4)}` },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-2.5 space-y-0.5">
                          <div className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">{kpi.label}</div>
                          <div className="text-sm font-extrabold font-mono text-slate-900 dark:text-white">{kpi.val}</div>
                          <div className="text-[10px] text-slate-500 dark:text-slate-400">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">C1 Block Gain Share (Model-Dependent)</p>
                        <div className="grid grid-cols-2 gap-2 text-[11px]">
                          {(['ingredient_char', 'name_char', 'ingredient_word', 'name_word'] as const).map((blk) => (
                            <div key={blk} className="flex items-center justify-between rounded-lg bg-slate-100/80 dark:bg-slate-800/80 px-2.5 py-1.5">
                              <span className="font-mono">{blk}</span>
                              <span className="font-bold text-emerald-700 dark:text-emerald-300">{gainBlocks[blk].pct_of_total_gain.toFixed(2)}%</span>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">Full-Test Holm-Adjusted Paired McNemar Comparisons</p>
                        <div className="space-y-1 text-[11px]">
                          {Object.entries(pairedFull).map(([ckey, cval]) => {
                            const mcn = cval.mcnemar as { holm_adjusted_p_value?: number }
                            const holmP = Number(mcn?.holm_adjusted_p_value ?? 1)
                            const delta = Number(cval.delta_exact_accuracy_pp ?? 0)
                            return (
                              <div key={ckey} className="flex items-center justify-between gap-2">
                                <span className="font-semibold text-slate-800 dark:text-slate-200">{ckey}</span>
                                <span className="font-mono">
                                  {delta > 0 ? '+' : ''}{delta.toFixed(2)} pp (Holm p={holmP < 0.0001 ? holmP.toExponential(2) : holmP.toFixed(4)})
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    </div>
                  </div>
                )
              })() : null}

              {/* E3 Model 3 (C1 Concatenated LaBSE Dual CORAL/Softmax MLP) Saved Results Card */}
              {explorerData?.e3_m3_showcase ? (() => {
                const m3 = explorerData.e3_m3_showcase
                const blend = m3.ensemble_full_test_metrics.blend
                const coral = m3.ensemble_full_test_metrics.coral
                const softmax = m3.ensemble_full_test_metrics.softmax
                const valBlend = m3.ensemble_validation_metrics.blend
                const ssum = m3.seed_summary_5seed_or_k_of_5.blend
                const seenSub = m3.subgroup_analysis.canonical_key_complement.name_seen_plus_empty as Record<string, number>
                const unseenSub = m3.subgroup_analysis.canonical_key_complement.name_unseen_4650 as Record<string, number>
                const ensFull = m3.paired_comparisons_ensemble.full_test.comparisons
                const ensUnseen = m3.paired_comparisons_ensemble.canonical_unseen_4650.comparisons
                const s0Full = m3.paired_comparisons_seed0.full_test.comparisons
                const s0Unseen = m3.paired_comparisons_seed0.canonical_unseen_4650.comparisons
                const ciAcc = blend.bootstrap_95_ci?.exact_accuracy
                return (
                  <div className="w-full rounded-2xl border border-violet-500/30 bg-violet-500/[0.04] p-4 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                          E3 Model 3: Combined C1 LaBSE + Dual CORAL &amp; Softmax MLP (5-Seed Calibrated Blend Ensemble)
                        </h4>
                        <p className="text-[11px] text-slate-500 dark:text-slate-400">
                          C1 concatenated 1,536-d frozen LaBSE [name_768 | ing_768] · max_seq_length=256 (reused E1/E2 caches) · Dropout {m3.frozen_selection.frozen_dropout} · ValBlend {`${(valBlend.exact_accuracy * 100).toFixed(2)}%`} · Runtime {m3.runtime_report.total_elapsed_sec.toFixed(1)}s
                        </p>
                      </div>
                      <Badge variant="emerald">{m3.k_completed_of_5}/5 Seeds Complete</Badge>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                      {[
                        {
                          label: 'Blend Ens Exact Acc',
                          val: `${(blend.exact_accuracy * 100).toFixed(2)}%`,
                          sub: ciAcc ? `CI [${(ciAcc.ci_95_low * 100).toFixed(2)}%, ${(ciAcc.ci_95_high * 100).toFixed(2)}%]` : `${blend.correct_count ?? ''}/${blend.n_samples}`,
                        },
                        {
                          label: 'Softmax vs CORAL Ens',
                          val: `${(softmax.exact_accuracy * 100).toFixed(2)}%`,
                          sub: `CORAL ${(coral.exact_accuracy * 100).toFixed(2)}%`,
                        },
                        {
                          label: '5-Seed Mean ± Std',
                          val: `${(ssum.exact_accuracy.mean * 100).toFixed(2)}%`,
                          sub: `± ${(ssum.exact_accuracy.std * 100).toFixed(2)}%`,
                        },
                        {
                          label: 'Adjacent ±1 / 3-Tier',
                          val: `${(blend.adjacent_accuracy_pm1 * 100).toFixed(2)}%`,
                          sub: `3-Tier ${(blend.three_tier_accuracy * 100).toFixed(2)}%`,
                        },
                        {
                          label: 'Macro-F1 / QWK',
                          val: blend.macro_f1.toFixed(4),
                          sub: `QWK ${blend.qwk.toFixed(4)} · MAE ${blend.ordinal_mae.toFixed(4)}`,
                        },
                        {
                          label: `Canonical Unseen (${Number(unseenSub.n_samples).toLocaleString()})`,
                          val: `${(Number(unseenSub.exact_accuracy) * 100).toFixed(2)}%`,
                          sub: `Seen+Empty (${Number(seenSub.n_samples).toLocaleString()}) ${(Number(seenSub.exact_accuracy) * 100).toFixed(2)}%`,
                        },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-2.5 space-y-0.5">
                          <div className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">{kpi.label}</div>
                          <div className="text-sm font-extrabold font-mono text-slate-900 dark:text-white">{kpi.val}</div>
                          <div className="text-[10px] text-slate-500 dark:text-slate-400">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                      {/* Left: Head comparison & Frozen Per-Seed Selection */}
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-3 space-y-3">
                        <div>
                          <p className="font-bold text-slate-900 dark:text-white">CORAL vs. Softmax vs. Blend Heads (Test Ensemble)</p>
                          <p className="text-[11px] text-slate-500 dark:text-slate-400">{m3.head_dominance_note}</p>
                        </div>
                        <div className="overflow-x-auto">
                          <table className="w-full text-[11px] text-left border-collapse">
                            <thead>
                              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                                <th className="py-1 pr-2">Head</th>
                                <th className="py-1 px-2 text-right">Exact Acc</th>
                                <th className="py-1 px-2 text-right">Macro-F1</th>
                                <th className="py-1 px-2 text-right">QWK</th>
                                <th className="py-1 px-2 text-right">LogLoss</th>
                                <th className="py-1 pl-2 text-right">ECE</th>
                              </tr>
                            </thead>
                            <tbody>
                              {([
                                ['CORAL Ordinal', coral],
                                ['Softmax (7-Class)', softmax],
                                ['Calibrated Blend', blend],
                              ] as const).map(([label, hm]) => (
                                <tr key={label} className="border-b border-slate-200/60 dark:border-slate-800/60">
                                  <td className="py-1 pr-2 font-semibold text-slate-800 dark:text-slate-200">{label}</td>
                                  <td className="py-1 px-2 text-right font-mono">{(hm.exact_accuracy * 100).toFixed(2)}%</td>
                                  <td className="py-1 px-2 text-right font-mono">{hm.macro_f1.toFixed(4)}</td>
                                  <td className="py-1 px-2 text-right font-mono">{hm.qwk.toFixed(4)}</td>
                                  <td className="py-1 px-2 text-right font-mono">{hm.multiclass_log_loss.toFixed(4)}</td>
                                  <td className="py-1 pl-2 text-right font-mono">{hm.ece.toFixed(4)}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        <div className="overflow-x-auto pt-1">
                          <p className="font-semibold text-[11px] text-slate-700 dark:text-slate-300 mb-1">Per-Seed Validation Selection (Dropout {m3.frozen_selection.frozen_dropout})</p>
                          <table className="w-full text-[11px] text-left border-collapse">
                            <thead>
                              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                                <th className="py-1 pr-2">Seed</th>
                                <th className="py-1 px-2 text-right">w_coral</th>
                                <th className="py-1 px-2 text-right">Temp T</th>
                                <th className="py-1 px-2 text-right">Val Blend Acc</th>
                                <th className="py-1 pl-2 text-right">Val Macro-F1</th>
                              </tr>
                            </thead>
                            <tbody>
                              {m3.frozen_selection.per_seed_selection.map((s) => (
                                <tr key={s.seed} className="border-b border-slate-200/60 dark:border-slate-800/60 font-mono">
                                  <td className="py-1 pr-2 font-semibold text-slate-800 dark:text-slate-200">seed {s.seed}</td>
                                  <td className="py-1 px-2 text-right">{s.selected_w_coral.toFixed(1)}</td>
                                  <td className="py-1 px-2 text-right">{s.selected_temperature.toFixed(4)}</td>
                                  <td className="py-1 px-2 text-right">{(s.val_blend_exact_accuracy * 100).toFixed(2)}%</td>
                                  <td className="py-1 pl-2 text-right">{s.val_blend_macro_f1.toFixed(4)}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Right: Paired Holm-Adjusted Comparisons (Ensemble & Seed-0 Matched) */}
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-3 space-y-3">
                        <div>
                          <p className="font-bold text-slate-900 dark:text-white">Holm-Adjusted Paired McNemar Comparisons</p>
                          <p className="text-[11px] text-slate-500 dark:text-slate-400">
                            Positive Δ = E3 M3 Blend outperforms comparator on exact accuracy.
                          </p>
                        </div>
                        <div className="overflow-x-auto">
                          <p className="font-semibold text-[11px] text-slate-700 dark:text-slate-300 mb-1">1. Ensemble Blend vs. E1/E2/E3 Baselines</p>
                          <table className="w-full text-[11px] text-left border-collapse">
                            <thead>
                              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                                <th className="py-1 pr-2">Comparator</th>
                                <th className="py-1 px-2 text-right">Full Test Δ</th>
                                <th className="py-1 px-2 text-right">Full Holm p</th>
                                <th className="py-1 px-2 text-right">Unseen Δ</th>
                                <th className="py-1 pl-2 text-right">Unseen Holm p</th>
                              </tr>
                            </thead>
                            <tbody>
                              {Object.entries(ensFull).map(([ckey, cval]) => {
                                const uval = ensUnseen[ckey] as Record<string, unknown> | undefined
                                const mFull = (cval.mcnemar as { holm_adjusted_p_value?: number } | undefined)
                                const mUn = (uval?.mcnemar as { holm_adjusted_p_value?: number } | undefined)
                                const dFull = Number(cval.delta_exact_accuracy_pp ?? 0)
                                const dUn = Number(uval?.delta_exact_accuracy_pp ?? 0)
                                const pFull = Number(mFull?.holm_adjusted_p_value ?? 1)
                                const pUn = Number(mUn?.holm_adjusted_p_value ?? 1)
                                return (
                                  <tr key={ckey} className="border-b border-slate-200/60 dark:border-slate-800/60">
                                    <td className="py-1 pr-2 font-semibold text-slate-800 dark:text-slate-200">{ckey}</td>
                                    <td className={`py-1 px-2 text-right font-mono ${dFull >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                      {dFull > 0 ? '+' : ''}{dFull.toFixed(2)} pp
                                    </td>
                                    <td className="py-1 px-2 text-right font-mono">{pFull < 0.0001 ? pFull.toExponential(2) : pFull.toFixed(4)}</td>
                                    <td className={`py-1 px-2 text-right font-mono ${dUn >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                      {dUn > 0 ? '+' : ''}{dUn.toFixed(2)} pp
                                    </td>
                                    <td className="py-1 pl-2 text-right font-mono">{pUn < 0.0001 ? pUn.toExponential(2) : pUn.toFixed(4)}</td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                        <div className="overflow-x-auto pt-1">
                          <p className="font-semibold text-[11px] text-slate-700 dark:text-slate-300 mb-1">2. Seed-0 Matched Comparison (Fair Single-Seed Control)</p>
                          <table className="w-full text-[11px] text-left border-collapse">
                            <thead>
                              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                                <th className="py-1 pr-2">Comparator</th>
                                <th className="py-1 px-2 text-right">Full Test Δ</th>
                                <th className="py-1 px-2 text-right">Full Holm p</th>
                                <th className="py-1 px-2 text-right">Unseen Δ</th>
                                <th className="py-1 pl-2 text-right">Unseen Holm p</th>
                              </tr>
                            </thead>
                            <tbody>
                              {Object.entries(s0Full).map(([ckey, cval]) => {
                                const uval = s0Unseen[ckey] as Record<string, unknown> | undefined
                                const mFull = (cval.mcnemar as { holm_adjusted_p_value?: number } | undefined)
                                const mUn = (uval?.mcnemar as { holm_adjusted_p_value?: number } | undefined)
                                const dFull = Number(cval.delta_exact_accuracy_pp ?? 0)
                                const dUn = Number(uval?.delta_exact_accuracy_pp ?? 0)
                                const pFull = Number(mFull?.holm_adjusted_p_value ?? 1)
                                const pUn = Number(mUn?.holm_adjusted_p_value ?? 1)
                                return (
                                  <tr key={ckey} className="border-b border-slate-200/60 dark:border-slate-800/60">
                                    <td className="py-1 pr-2 font-semibold text-slate-800 dark:text-slate-200">{ckey}</td>
                                    <td className={`py-1 px-2 text-right font-mono ${dFull >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                      {dFull > 0 ? '+' : ''}{dFull.toFixed(2)} pp
                                    </td>
                                    <td className="py-1 px-2 text-right font-mono">{pFull < 0.0001 ? pFull.toExponential(2) : pFull.toFixed(4)}</td>
                                    <td className={`py-1 px-2 text-right font-mono ${dUn >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                      {dUn > 0 ? '+' : ''}{dUn.toFixed(2)} pp
                                    </td>
                                    <td className="py-1 pl-2 text-right font-mono">{pUn < 0.0001 ? pUn.toExponential(2) : pUn.toFixed(4)}</td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>
                  </div>
                )
              })() : null}

              {/* E3 Model 4 (Combined Joined LaBSE + M6-F 1/i Ingredient Pooling + 4-Block TF-IDF/SVD MLP) Saved Results Card */}
              {explorerData?.e3_m4_showcase ? (() => {
                const m4 = explorerData.e3_m4_showcase
                const ens = m4.ensemble_test_metrics
                const valEns = m4.ensemble_validation_metrics
                const cis = m4.ensemble_bootstrap_cis
                const ciAcc = cis?.exact_accuracy
                const unseenSub = m4.seen_unseen_metrics.canonical_unseen
                const seenSub = m4.seen_unseen_metrics.canonical_seen_plus_empty
                const orgPres = m4.organic_cue_metrics.present
                const orgAbs = m4.organic_cue_metrics.absent
                const svd = m4.block_c_tfidf_svd
                const trunc = m4.truncation_audit
                const err = m4.error_analysis
                const abl = m4.optional_validation_ablations
                const unseenById = Object.fromEntries(
                  (m4.comparisons.ensemble_canonical_unseen || []).map((r) => [r.comparator_id, r]),
                )
                return (
                  <div className="w-full rounded-2xl border border-emerald-500/40 bg-emerald-500/[0.05] p-4 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                          E3 Model 4: Combined LaBSE + Ingredient 1/i Pooling + 4-Block TF-IDF/SVD MLP ({m4.k_completed_of_5}-Seed Probability Ensemble)
                        </h4>
                        <p className="text-[11px] text-slate-500 dark:text-slate-400">
                          {m4.feature_scale_audit.final_dimension.toLocaleString()}-d [Joined LaBSE 768 | M6-F 1/i Pool 768 | Uncapped 4-Block TF-IDF ({svd.total_tfidf_dimension.toLocaleString()} → {svd.svd_n_components} SVD, {(svd.cumulative_explained_variance * 100).toFixed(2)}% EVR)] · Val Ens {(valEns.exact_accuracy * 100).toFixed(2)}% · Truncated {trunc.total_truncated_count}/{trunc.total_rows.toLocaleString()} ({trunc.total_truncated_pct.toFixed(2)}%) · Main Runtime {m4.runtime_report.total_main_elapsed_sec.toFixed(1)}s
                        </p>
                      </div>
                      <Badge variant="emerald">{m4.k_completed_of_5}/5 Seeds Complete · Best E1–E3</Badge>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                      {[
                        {
                          label: '5-Seed Ens Exact Acc',
                          val: `${(ens.exact_accuracy * 100).toFixed(2)}%`,
                          sub: ciAcc ? `95% CI [${(ciAcc.ci_95_low * 100).toFixed(2)}%, ${(ciAcc.ci_95_high * 100).toFixed(2)}%]` : `n=${ens.n_samples}`,
                        },
                        {
                          label: 'Adjacent ±1 / 3-Tier',
                          val: `${(ens.adjacent_accuracy_pm1 * 100).toFixed(2)}%`,
                          sub: `3-Tier ${(ens.three_tier_accuracy * 100).toFixed(2)}%`,
                        },
                        {
                          label: 'Macro-F1 / Weighted-F1',
                          val: ens.macro_f1.toFixed(4),
                          sub: `Weighted ${ens.weighted_f1.toFixed(4)}`,
                        },
                        {
                          label: 'Ordinal QWK / MAE',
                          val: ens.qwk.toFixed(4),
                          sub: `MAE ${ens.ordinal_mae.toFixed(4)} · ≥2 off ${ens.off_by_2_or_more_pct.toFixed(2)}%`,
                        },
                        {
                          label: 'Log Loss / ECE',
                          val: ens.multiclass_log_loss.toFixed(4),
                          sub: `Brier ${ens.multiclass_brier_score.toFixed(4)} · ECE ${ens.ece.toFixed(4)}`,
                        },
                        {
                          label: `Canonical Unseen (${unseenSub.n_samples.toLocaleString()})`,
                          val: `${(unseenSub.exact_accuracy * 100).toFixed(2)}%`,
                          sub: `Seen+Empty (${seenSub.n_samples.toLocaleString()}) ${(seenSub.exact_accuracy * 100).toFixed(2)}%`,
                        },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-2.5 space-y-0.5">
                          <div className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">{kpi.label}</div>
                          <div className="text-sm font-extrabold font-mono text-slate-900 dark:text-white">{kpi.val}</div>
                          <div className="text-[10px] text-slate-500 dark:text-slate-400">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 text-[11px]">
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/70 dark:bg-slate-900/60 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">Paired Comparisons vs. E1–E3 &amp; M6-F (McNemar + Holm)</p>
                        <div className="overflow-x-auto">
                          <table className="w-full text-[11px] text-left border-collapse">
                            <thead>
                              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                                <th className="py-1 pr-2">Comparator</th>
                                <th className="py-1 px-2 text-right">Full Δ</th>
                                <th className="py-1 px-2 text-right">Full Holm p</th>
                                <th className="py-1 px-2 text-right">Unseen Δ</th>
                                <th className="py-1 pl-2 text-right">Unseen Holm p</th>
                              </tr>
                            </thead>
                            <tbody>
                              {(m4.comparisons.ensemble_full_test || []).map((r) => {
                                const u = unseenById[r.comparator_id]
                                return (
                                  <tr key={r.comparator_id} className="border-b border-slate-200/60 dark:border-slate-800/60">
                                    <td className="py-1 pr-2 font-semibold text-slate-800 dark:text-slate-200">{r.comparator_id}</td>
                                    <td className={`py-1 px-2 text-right font-mono ${r.delta_exact_accuracy_pp >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                      {r.delta_exact_accuracy_pp > 0 ? '+' : ''}{r.delta_exact_accuracy_pp.toFixed(2)} pp
                                    </td>
                                    <td className="py-1 px-2 text-right font-mono">{r.mcnemar_holm_p < 0.0001 ? r.mcnemar_holm_p.toExponential(2) : r.mcnemar_holm_p.toFixed(4)}</td>
                                    <td className={`py-1 px-2 text-right font-mono ${(u?.delta_exact_accuracy_pp ?? 0) >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                      {u ? `${u.delta_exact_accuracy_pp > 0 ? '+' : ''}${u.delta_exact_accuracy_pp.toFixed(2)} pp` : '—'}
                                    </td>
                                    <td className="py-1 pl-2 text-right font-mono">{u ? (u.mcnemar_holm_p < 0.0001 ? u.mcnemar_holm_p.toExponential(2) : u.mcnemar_holm_p.toFixed(4)) : '—'}</td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                        <p className="text-[10px] text-slate-500 dark:text-slate-400">
                          Positive Δ = E3 M4 outperforms comparator. E1 M4, E2 M4, and M6-F are exploratory comparators (different input representations); E3 M1/M2/M3 share identical input columns.
                        </p>
                      </div>

                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/70 dark:bg-slate-900/60 p-3 space-y-2.5">
                        <p className="font-bold text-slate-900 dark:text-white">Ablations (Val Seed-0), Subgroups &amp; Error Profile</p>
                        {abl?.executed ? (
                          <div className="overflow-x-auto">
                            <table className="w-full text-[11px] text-left border-collapse">
                              <thead>
                                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                                  <th className="py-1 pr-2">Val-Only Variant (Seed 0)</th>
                                  <th className="py-1 px-2 text-right">Dim</th>
                                  <th className="py-1 px-2 text-right">Val Acc</th>
                                  <th className="py-1 pl-2 text-right">Val Macro-F1</th>
                                </tr>
                              </thead>
                              <tbody>
                                <tr className="border-b border-slate-200/60 dark:border-slate-800/60 font-semibold">
                                  <td className="py-1 pr-2 text-slate-800 dark:text-slate-200">Full E3 M4 (A + B + C)</td>
                                  <td className="py-1 px-2 text-right font-mono">{m4.feature_scale_audit.final_dimension}</td>
                                  <td className="py-1 px-2 text-right font-mono">{((abl.full_model_seed0_val_exact_accuracy ?? 0) * 100).toFixed(2)}%</td>
                                  <td className="py-1 pl-2 text-right font-mono">{(abl.full_model_seed0_val_macro_f1 ?? 0).toFixed(4)}</td>
                                </tr>
                                {abl.variants.map((v) => (
                                  <tr key={v.name} className="border-b border-slate-200/60 dark:border-slate-800/60">
                                    <td className="py-1 pr-2 text-slate-700 dark:text-slate-300">{v.name}</td>
                                    <td className="py-1 px-2 text-right font-mono">{v.in_dim}</td>
                                    <td className="py-1 px-2 text-right font-mono">{(v.val_exact_accuracy * 100).toFixed(2)}%</td>
                                    <td className="py-1 pl-2 text-right font-mono">{v.val_macro_f1.toFixed(4)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        ) : null}
                        <div className="space-y-1 text-[10.5px] text-slate-600 dark:text-slate-300 pt-1">
                          <p>
                            <span className="font-semibold text-slate-800 dark:text-slate-100">Errors ({err.n_incorrect.toLocaleString()} / {err.n_total.toLocaleString()}):</span>{' '}
                            {err.errors_within_1_grade_count.toLocaleString()} ({err.errors_within_1_grade_pct_of_errors.toFixed(1)}% of errors) are within ±1 grade; {err.errors_ge_2_grades_count.toLocaleString()} ({err.errors_ge_2_grades_pct_of_all.toFixed(2)}%) off by ≥2; {err.errors_ge_3_grades_count.toLocaleString()} ({err.errors_ge_3_grades_pct_of_all.toFixed(2)}%) off by ≥3.
                          </p>
                          <p>
                            <span className="font-semibold text-slate-800 dark:text-slate-100">Organic-Cue Subgroup:</span>{' '}
                            Cue-present ({orgPres.n_samples}) Exact Acc {(orgPres.exact_accuracy * 100).toFixed(2)}% (QWK {orgPres.qwk.toFixed(4)}) vs Cue-absent ({orgAbs.n_samples.toLocaleString()}) {(orgAbs.exact_accuracy * 100).toFixed(2)}% (QWK {orgAbs.qwk.toFixed(4)}).
                          </p>
                          <p className="text-[10px] text-slate-500 dark:text-slate-400">
                            SVD standardization: {m4.feature_scale_audit.svd_standardized ? 'train-only StandardScaler applied to Block C' : 'not required'} (std ratio {m4.feature_scale_audit.svd_vs_labse_std_ratio.toFixed(2)}×). Predicts Open Food Facts labels from text; not an independent LCA.
                          </p>
                        </div>
                      </div>
                    </div>
                  </div>
                )
              })() : null}

              {/* E3 Model 5 (Combined Multilingual MPNet + Softmax MLP) Saved Results Card */}
              {explorerData?.e3_m5_showcase ? (() => {
                const m5 = explorerData.e3_m5_showcase
                const ens = m5.ensemble_test_metrics
                const ind = m5.individual_seed_test_summary
                const cis = m5.ensemble_bootstrap_cis
                const ciAcc = cis?.exact_accuracy
                const unseenSub = m5.seen_unseen_metrics.canonical_unseen
                const seenSub = m5.seen_unseen_metrics.canonical_seen_plus_empty
                const trunc = m5.truncation_audit
                const err = m5.error_analysis
                const unseenById = Object.fromEntries(
                  (m5.paired_comparisons_unseen || []).map((r) => [r.comparator_id, r]),
                )
                return (
                  <div className="w-full rounded-2xl border border-cyan-500/30 bg-cyan-500/[0.04] p-4 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                          E3 Model 5: Combined Multilingual MPNet + Softmax MLP ({m5.k_completed_of_5}-Seed Probability Ensemble)
                        </h4>
                        <p className="text-[11px] text-slate-500 dark:text-slate-400">
                          Frozen 768-d Multilingual MPNet (max_seq_length={trunc.max_seq_length}) · Dropout {m5.selected_dropout} · 5-Seed Indiv Mean {(ind.exact_accuracy.mean * 100).toFixed(2)}% ± {(ind.exact_accuracy.std * 100).toFixed(2)}% · Truncated {trunc.overall.examples_exceeding_128.toLocaleString()}/{trunc.overall.total_examples.toLocaleString()} ({trunc.overall.pct_examples_truncated.toFixed(2)}%; {trunc.overall.pct_ingredient_tokens_discarded.toFixed(2)}% ing tokens cut) · Runtime {m5.runtime_report.total_training_analysis_sec.toFixed(1)}s
                        </p>
                      </div>
                      <Badge variant="emerald">{m5.k_completed_of_5}/5 Seeds Complete · Best E3 ECE</Badge>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                      {[
                        {
                          label: '5-Seed Ens Exact Acc',
                          val: `${(ens.exact_accuracy * 100).toFixed(2)}%`,
                          sub: ciAcc ? `95% CI [${(ciAcc.ci_95_low * 100).toFixed(2)}%, ${(ciAcc.ci_95_high * 100).toFixed(2)}%]` : `n=${ens.n_samples}`,
                        },
                        {
                          label: 'Adjacent ±1 / 3-Tier',
                          val: `${(ens.adjacent_accuracy_pm1 * 100).toFixed(2)}%`,
                          sub: `3-Tier ${(ens.three_tier_accuracy * 100).toFixed(2)}%`,
                        },
                        {
                          label: 'Macro-F1 / Weighted-F1',
                          val: ens.macro_f1.toFixed(4),
                          sub: `Weighted ${ens.weighted_f1.toFixed(4)}`,
                        },
                        {
                          label: 'Ordinal QWK / MAE',
                          val: ens.qwk.toFixed(4),
                          sub: `MAE ${ens.ordinal_mae.toFixed(4)} · ≥2 off ${ens.off_by_2_or_more_pct.toFixed(2)}%`,
                        },
                        {
                          label: 'Calibration ECE / LogLoss',
                          val: ens.ece.toFixed(4),
                          sub: `LogLoss ${ens.multiclass_log_loss.toFixed(4)} · Brier ${ens.multiclass_brier_score.toFixed(4)}`,
                        },
                        {
                          label: `Canonical Unseen (${unseenSub.n_samples.toLocaleString()})`,
                          val: `${(unseenSub.exact_accuracy * 100).toFixed(2)}%`,
                          sub: `Seen+Empty (${seenSub.n_samples.toLocaleString()}) ${(seenSub.exact_accuracy * 100).toFixed(2)}%`,
                        },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-2.5 space-y-0.5">
                          <div className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">{kpi.label}</div>
                          <div className="text-sm font-extrabold font-mono text-slate-900 dark:text-white">{kpi.val}</div>
                          <div className="text-[10px] text-slate-500 dark:text-slate-400">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800 bg-white/70 dark:bg-slate-900/60 p-3 space-y-2">
                      <p className="font-bold text-[11px] text-slate-900 dark:text-white">Paired Comparisons vs. E1/E2 M5 (Primary) &amp; E3 M1–M4 (Exploratory) — McNemar + Separate Holm</p>
                      <table className="w-full text-[11px] text-left border-collapse">
                        <thead>
                          <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                            <th className="py-1 pr-2">Comparator</th>
                            <th className="py-1 px-2">Group</th>
                            <th className="py-1 px-2 text-right">Full Δ</th>
                            <th className="py-1 px-2 text-right">Full Holm p</th>
                            <th className="py-1 px-2 text-right">Unseen Δ</th>
                            <th className="py-1 pl-2 text-right">Unseen Holm p</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(m5.paired_comparisons_full_test || []).map((r) => {
                            const u = unseenById[r.comparator_id]
                            return (
                              <tr key={r.comparator_id} className="border-b border-slate-200/60 dark:border-slate-800/60">
                                <td className="py-1 pr-2 font-semibold text-slate-800 dark:text-slate-200">{r.comparator_name}</td>
                                <td className="py-1 px-2 text-slate-500 dark:text-slate-400">{r.comparison_group}</td>
                                <td className={`py-1 px-2 text-right font-mono ${r.delta_exact_accuracy_pp >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                  {r.delta_exact_accuracy_pp > 0 ? '+' : ''}{r.delta_exact_accuracy_pp.toFixed(2)} pp
                                </td>
                                <td className="py-1 px-2 text-right font-mono">{r.mcnemar_holm_p < 0.0001 ? r.mcnemar_holm_p.toExponential(2) : r.mcnemar_holm_p.toFixed(4)}</td>
                                <td className={`py-1 px-2 text-right font-mono ${(u?.delta_exact_accuracy_pp ?? 0) >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                  {u ? `${u.delta_exact_accuracy_pp > 0 ? '+' : ''}${u.delta_exact_accuracy_pp.toFixed(2)} pp` : '—'}
                                </td>
                                <td className="py-1 pl-2 text-right font-mono">{u ? (u.mcnemar_holm_p < 0.0001 ? u.mcnemar_holm_p.toExponential(2) : u.mcnemar_holm_p.toFixed(4)) : '—'}</td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">
                        Errors ({err.n_incorrect.toLocaleString()}/{err.n_total.toLocaleString()}): {err.errors_within_1_grade.toLocaleString()} ({err.errors_within_1_pct_of_errors.toFixed(1)}%) within ±1 grade. 128-token truncation cuts tail ingredient tokens on {trunc.splits.test.pct_examples_truncated.toFixed(2)}% of test rows; text-based prediction is not an independent LCA.
                      </p>
                    </div>
                  </div>
                )
              })() : null}

              {/* E4-A Complete Multi-Feature Showcase & 6-Block Architecture Card */}
              {explorerData?.e4_a_showcase ? (() => {
                const e4 = explorerData.e4_a_showcase
                const ens = e4.ensemble_test_metrics
                const valEns = e4.ensemble_validation_metrics
                const cis = e4.ensemble_bootstrap_cis
                const ciAcc = cis?.exact_accuracy
                const catBase = e4.category_only_baseline
                const unseenSg = e4.subgroups.find((g) => g.subgroup.startsWith('2.'))
                const seenSg = e4.subgroups.find((g) => g.subgroup.startsWith('3.'))
                const unseenById = Object.fromEntries(
                  (e4.comparisons.canonical_unseen_family || []).map((r) => [r.id.replace('_unseen', ''), r]),
                )
                const archBlocks = [
                  { code: 'Block A', title: 'Joined-Text LaBSE', dim: '768-d', tag: 'E3 M4 Base', tone: 'border-emerald-500/40 bg-emerald-500/10', note: 'Frozen LaBSE (max_seq=256, L2-norm)' },
                  { code: 'Block B', title: 'M6-F 1/i Ing Pooling', dim: '768-d', tag: 'E3 M4 Base', tone: 'border-emerald-500/40 bg-emerald-500/10', note: 'Position-weighted individual ingredient LaBSE' },
                  { code: 'Block C', title: '4-Block Text TF-IDF SVD', dim: '256-d', tag: 'E3 M4 Base', tone: 'border-emerald-500/40 bg-emerald-500/10', note: 'Train-only SVD(256) + StandardScaler' },
                  { code: 'Block D', title: 'Packaging TF-IDF SVD', dim: `${e4.block_d_packaging.svd_n_components}-d`, tag: 'New · Formula-Related', tone: 'border-violet-500/40 bg-violet-500/10', note: `Prefix-cleaned (${e4.block_d_packaging.tfidf_vocab_size.toLocaleString()} vocab, ${(e4.block_d_packaging.cumulative_explained_variance * 100).toFixed(1)}% EVR)` },
                  { code: 'Block E', title: 'Phase 1 Nutrition', dim: `${e4.block_e_nutrition.final_dim}-d`, tag: 'New · Reused Phase 1', tone: 'border-amber-500/40 bg-amber-500/10', note: '9 train-scaled validated + 9 missing flags' },
                  { code: 'Block F', title: 'Main Category One-Hot', dim: `${e4.block_f_category.final_one_hot_dim}-d`, tag: 'New · Formula-Related', tone: 'border-sky-500/40 bg-sky-500/10', note: `${e4.block_f_category.retained_categories_count} train cats (≥20) + other + missing` },
                ]
                return (
                  <div className="w-full rounded-2xl border-2 border-violet-500/40 bg-gradient-to-br from-violet-500/[0.06] via-emerald-500/[0.04] to-transparent p-4 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                          E4-A: Complete Multi-Feature Eco-Grade Prediction Using E3 M4 — Without Stage 1 ({e4.k_completed_of_5}-Seed Probability Ensemble)
                        </h4>
                        <p className="text-[11px] text-slate-500 dark:text-slate-400">
                          {e4.feature_scale_audit.final_dimension.toLocaleString()}-d → 512 → 256 → 7 (ReLU, Dropout 0.4, CrossEntropyLoss) · Val Ens {(valEns.exact_accuracy * 100).toFixed(2)}% · Zero Denied Inputs Verified ({e4.allow_deny_list.allowed_input_count} allowed cols, labels_en &amp; categories_en excluded) · Main Runtime {e4.runtime_report.total_main_elapsed_sec.toFixed(1)}s
                        </p>
                      </div>
                      <Badge variant="emerald">{e4.k_completed_of_5}/5 Seeds Complete · Best Overall (Metadata-Assisted)</Badge>
                    </div>

                    <div className="rounded-xl border border-amber-500/30 bg-amber-500/[0.06] px-3 py-2 text-[11px] text-amber-900 dark:text-amber-200">
                      <strong>Research Framing:</strong> E4-A is <strong>metadata-assisted Eco-Grade prediction using formula-related inputs</strong>. Packaging and category correspond directly to inputs in the official Open Food Facts Eco-Score formula (Agribalyse base score and packaging malus); gains reflect predictive metadata signal rather than independent lifecycle assessment (LCA).
                    </div>

                    {/* Visual 6-Block Architecture Flow */}
                    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 p-3 space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="text-xs font-bold text-slate-900 dark:text-white">
                          E4-A Architecture — 6-Block Concatenation ({e4.feature_scale_audit.final_dimension.toLocaleString()}-d) → Frozen E3 M4 MLP Backbone
                        </p>
                        <span className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                          All learned transforms fitted strictly on Train (31,850 rows)
                        </span>
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                        {archBlocks.map((b) => (
                          <div key={b.code} className={`rounded-xl border p-2.5 space-y-0.5 ${b.tone}`}>
                            <div className="flex items-center justify-between gap-1">
                              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">{b.code} · {b.title}</span>
                              <span className="text-[11px] font-extrabold font-mono text-slate-900 dark:text-white">{b.dim}</span>
                            </div>
                            <div className="text-[10px] text-slate-600 dark:text-slate-300">{b.note}</div>
                            <div className="text-[9.5px] font-semibold text-slate-500 dark:text-slate-400">{b.tag}</div>
                          </div>
                        ))}
                      </div>
                      <div className="flex flex-wrap items-center justify-center gap-2 pt-1 text-[11px] font-mono">
                        <span className="rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 px-2.5 py-1 font-bold text-slate-800 dark:text-slate-100">
                          Concat [{e4.feature_scale_audit.final_dimension.toLocaleString()}-d]
                        </span>
                        <span className="text-slate-400">→</span>
                        <span className="rounded-lg border border-violet-500/40 bg-violet-500/10 px-2.5 py-1 font-semibold text-violet-900 dark:text-violet-200">
                          Linear(512) + ReLU + Drop(0.4)
                        </span>
                        <span className="text-slate-400">→</span>
                        <span className="rounded-lg border border-violet-500/40 bg-violet-500/10 px-2.5 py-1 font-semibold text-violet-900 dark:text-violet-200">
                          Linear(256) + ReLU + Drop(0.4)
                        </span>
                        <span className="text-slate-400">→</span>
                        <span className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1 font-bold text-emerald-800 dark:text-emerald-200">
                          7-Class Softmax (5-Seed Prob Avg)
                        </span>
                      </div>
                    </div>

                    {/* 6 KPI Cards */}
                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                      {[
                        {
                          label: '5-Seed Ens Exact Acc',
                          val: `${(ens.exact_accuracy * 100).toFixed(2)}%`,
                          sub: ciAcc ? `95% CI [${(ciAcc.ci_95_low * 100).toFixed(2)}%, ${(ciAcc.ci_95_high * 100).toFixed(2)}%]` : `n=${ens.n_samples}`,
                        },
                        {
                          label: 'Adjacent ±1 / 3-Tier',
                          val: `${(ens.adjacent_accuracy_pm1 * 100).toFixed(2)}%`,
                          sub: `3-Tier ${(ens.three_tier_accuracy * 100).toFixed(2)}%`,
                        },
                        {
                          label: 'Macro-F1 / Weighted-F1',
                          val: ens.macro_f1.toFixed(4),
                          sub: `Weighted ${ens.weighted_f1.toFixed(4)}`,
                        },
                        {
                          label: 'Ordinal QWK / MAE',
                          val: ens.qwk.toFixed(4),
                          sub: `MAE ${ens.ordinal_mae.toFixed(4)} · ≥2 off ${ens.off_by_2_or_more_pct.toFixed(2)}%`,
                        },
                        {
                          label: 'Log Loss / ECE',
                          val: ens.multiclass_log_loss.toFixed(4),
                          sub: `Brier ${ens.multiclass_brier_score.toFixed(4)} · ECE ${ens.ece.toFixed(4)}`,
                        },
                        {
                          label: `Canonical Unseen (${unseenSg?.n_samples.toLocaleString() ?? '4,650'})`,
                          val: unseenSg?.e4_a ? `${(unseenSg.e4_a.exact_accuracy * 100).toFixed(2)}%` : '—',
                          sub: seenSg?.e4_a ? `Seen+Empty (${seenSg.n_samples.toLocaleString()}) ${(seenSg.e4_a.exact_accuracy * 100).toFixed(2)}%` : '',
                        },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-2.5 space-y-0.5">
                          <div className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">{kpi.label}</div>
                          <div className="text-sm font-extrabold font-mono text-slate-900 dark:text-white">{kpi.val}</div>
                          <div className="text-[10px] text-slate-500 dark:text-slate-400">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    {/* Paired Comparisons & 8-Config Feature-Group Ablation */}
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 text-[11px]">
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/70 dark:bg-slate-900/60 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">
                          Primary Comparisons: Category-Only Lookup vs E3 M4 vs E4-A (McNemar + Holm)
                        </p>
                        <div tabIndex={0} role="region" aria-label="E4-A paired statistical comparisons" className="overflow-x-auto">
                          <table className="w-full text-[11px] text-left border-collapse">
                            <thead>
                              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                                <th className="py-1 pr-2">Comparison</th>
                                <th className="py-1 px-2 text-right">Full Δ</th>
                                <th className="py-1 px-2 text-right">Full Holm p</th>
                                <th className="py-1 px-2 text-right">Unseen Δ</th>
                                <th className="py-1 pl-2 text-right">Unseen Holm p</th>
                              </tr>
                            </thead>
                            <tbody>
                              {(e4.comparisons.full_test_family || []).map((r) => {
                                const u = unseenById[r.id]
                                return (
                                  <tr key={r.id} className="border-b border-slate-200/60 dark:border-slate-800/60">
                                    <td className="py-1 pr-2 font-semibold text-slate-800 dark:text-slate-200">{r.label}</td>
                                    <td className={`py-1 px-2 text-right font-mono ${r.delta_exact_accuracy_pp >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                      {r.delta_exact_accuracy_pp > 0 ? '+' : ''}{r.delta_exact_accuracy_pp.toFixed(2)} pp
                                    </td>
                                    <td className="py-1 px-2 text-right font-mono">{r.mcnemar_holm_p < 0.0001 ? r.mcnemar_holm_p.toExponential(2) : r.mcnemar_holm_p.toFixed(4)}</td>
                                    <td className={`py-1 px-2 text-right font-mono ${(u?.delta_exact_accuracy_pp ?? 0) >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                                      {u ? `${u.delta_exact_accuracy_pp > 0 ? '+' : ''}${u.delta_exact_accuracy_pp.toFixed(2)} pp` : '—'}
                                    </td>
                                    <td className="py-1 pl-2 text-right font-mono">{u ? (u.mcnemar_holm_p < 0.0001 ? u.mcnemar_holm_p.toExponential(2) : u.mcnemar_holm_p.toFixed(4)) : '—'}</td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                        <p className="text-[10px] text-slate-500 dark:text-slate-400">
                          Approved-split Category-Only Lookup ({catBase.train_categories_mapped.toLocaleString()} train categories, fallback <code>{catBase.fallback_grade}</code>): Full Test {(catBase.full_test_metrics.exact_accuracy * 100).toFixed(2)}% | Canonical Unseen {(catBase.canonical_unseen_test_metrics.exact_accuracy * 100).toFixed(2)}%.
                        </p>
                      </div>

                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/70 dark:bg-slate-900/60 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">
                          Seed-0 Validation-Only Feature-Group Ablation ({e4.seed0_validation_ablation.completed_count}/8 Complete · {e4.seed0_validation_ablation.elapsed_sec.toFixed(1)}s)
                        </p>
                        <div tabIndex={0} role="region" aria-label="E4-A seed-0 validation ablation results" className="overflow-x-auto">
                          <table className="w-full text-[11px] text-left border-collapse">
                            <thead>
                              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                                <th className="py-1 pr-2">Configuration (Val Only)</th>
                                <th className="py-1 px-2 text-right">Dim</th>
                                <th className="py-1 px-2 text-right">Val Acc</th>
                                <th className="py-1 px-2 text-right">Macro-F1</th>
                                <th className="py-1 pl-2 text-right">QWK</th>
                              </tr>
                            </thead>
                            <tbody>
                              {(e4.seed0_validation_ablation.results || []).map((v) => {
                                const isFull = v.config_id === '8_full_e4a'
                                return (
                                  <tr key={v.config_id} className={`border-b border-slate-200/60 dark:border-slate-800/60 ${isFull ? 'font-bold bg-emerald-500/10' : ''}`}>
                                    <td className="py-1 pr-2 text-slate-800 dark:text-slate-200">{v.name}</td>
                                    <td className="py-1 px-2 text-right font-mono">{v.in_dim.toLocaleString()}</td>
                                    <td className="py-1 px-2 text-right font-mono">{(v.val_exact_accuracy * 100).toFixed(2)}%</td>
                                    <td className="py-1 px-2 text-right font-mono">{v.val_macro_f1.toFixed(4)}</td>
                                    <td className="py-1 pl-2 text-right font-mono">{v.val_qwk.toFixed(4)}</td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                        <p className="text-[10px] text-slate-500 dark:text-slate-400">
                          Every feature group contributes positively; packaging and category drive the largest gains, consistent with their Eco-Score formula roles.
                        </p>
                      </div>
                    </div>
                  </div>
                )
              })() : null}

              <div>
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                    Ingredients + Product Name (E3 Combined Modality · C1 Protocol for M2–M5)
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    E3 Model 1 tested A, B, C1, and C2 to lock the fusion design — Models M2–M5 proceed with C1 only.
                  </p>
                </div>
                <Badge variant="emerald" dot>E3 Models 1–5 Complete (All C1)</Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-5 text-xs text-slate-600 dark:text-slate-300">
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-3">
                {[
                  {
                    name: '1. TF-IDF + LogReg',
                    status: 'Done (A/B/C1/C2)',
                    spec: explorerData?.e3_m1_showcase?.test_metrics?.C1
                      ? `Primary C1 Exact Acc: ${((Number(explorerData.e3_m1_showcase.test_metrics.C1.exact_accuracy)) * 100).toFixed(2)}% (n=${Number(explorerData.e3_m1_showcase.test_metrics.C1.n_samples).toLocaleString()})`
                      : explorerLoading
                        ? 'Loading saved E3 M1 metrics…'
                        : 'Unavailable (start FastAPI backend)',
                  },
                  {
                    name: '2. TF-IDF + XGBoost',
                    status: 'Done · C1 Only',
                    spec: explorerData?.e3_m2_showcase?.full_test_metrics
                      ? `C1 ${explorerData.e3_m2_showcase.k_completed_of_5}-Seed Ens Exact Acc: ${(explorerData.e3_m2_showcase.full_test_metrics.exact_accuracy * 100).toFixed(2)}% (QWK ${explorerData.e3_m2_showcase.full_test_metrics.qwk.toFixed(4)})`
                      : explorerLoading
                        ? 'Loading saved E3 M2 metrics…'
                        : 'Unavailable (start FastAPI backend)',
                  },
                  {
                    name: '3. LaBSE + CORAL',
                    status: 'Done · C1 Only',
                    spec: explorerData?.e3_m3_showcase?.ensemble_full_test_metrics?.blend
                      ? `C1 ${explorerData.e3_m3_showcase.k_completed_of_5}-Seed Blend Ens Exact Acc: ${(explorerData.e3_m3_showcase.ensemble_full_test_metrics.blend.exact_accuracy * 100).toFixed(2)}% (Softmax ${(explorerData.e3_m3_showcase.ensemble_full_test_metrics.softmax.exact_accuracy * 100).toFixed(2)}%, QWK ${explorerData.e3_m3_showcase.ensemble_full_test_metrics.blend.qwk.toFixed(4)})`
                      : explorerLoading
                        ? 'Loading saved E3 M3 metrics…'
                        : 'Unavailable (start FastAPI backend)',
                  },
                  {
                    name: '4. LaBSE + TF-IDF SVD (Unified)',
                    status: 'Done · C1 Only',
                    spec: explorerData?.e3_m4_showcase?.ensemble_test_metrics
                      ? `C1 ${explorerData.e3_m4_showcase.k_completed_of_5}-Seed Ens Exact Acc: ${(explorerData.e3_m4_showcase.ensemble_test_metrics.exact_accuracy * 100).toFixed(2)}% (Macro-F1 ${explorerData.e3_m4_showcase.ensemble_test_metrics.macro_f1.toFixed(4)}, QWK ${explorerData.e3_m4_showcase.ensemble_test_metrics.qwk.toFixed(4)})`
                      : explorerLoading
                        ? 'Loading saved E3 M4 metrics…'
                        : 'Unavailable (start FastAPI backend)',
                  },
                  {
                    name: '5. Multilingual MPNet',
                    status: 'Done · C1 Only',
                    spec: explorerData?.e3_m5_showcase?.ensemble_test_metrics
                      ? `C1 ${explorerData.e3_m5_showcase.k_completed_of_5}-Seed Ens Exact Acc: ${(explorerData.e3_m5_showcase.ensemble_test_metrics.exact_accuracy * 100).toFixed(2)}% (Macro-F1 ${explorerData.e3_m5_showcase.ensemble_test_metrics.macro_f1.toFixed(4)}, ECE ${explorerData.e3_m5_showcase.ensemble_test_metrics.ece.toFixed(4)})`
                      : explorerLoading
                        ? 'Loading saved E3 M5 metrics…'
                        : 'Unavailable (start FastAPI backend)',
                  },
                ].map((item) => (
                  <div key={item.name} className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
                    <div className="flex items-center justify-between gap-1">
                      <p className="font-bold text-slate-900 dark:text-white">{item.name}</p>
                      <Badge variant={item.status.startsWith('Done') ? 'emerald' : 'info'}>{item.status}</Badge>
                    </div>
                    <p>{item.spec}</p>
                  </div>
                ))}
              </div>

              {/* How We Ran E3 M1 and Chose C1 for M2-M5 */}
              <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/[0.05] p-4 space-y-4">
                <div className="space-y-1">
                  <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                    What Experiment We Ran in E3 Model 1 &amp; Why E3 M2–M5 Use C1 Only
                  </h4>
                  <p>
                    Before scaling all neural and tree models to combined inputs, E3 Model 1 evaluated four controlled configurations on the exact same Strategy A split to determine whether combining modalities helps and which fusion structure should be standardized:
                  </p>
                </div>

                {explorerData?.e3_m1_showcase ? (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left border-collapse">
                      <thead>
                        <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                          <th className="py-2 pr-3">Configuration</th>
                          <th className="py-2 px-2">Design</th>
                          <th className="py-2 px-2 text-right">Val Macro-F1</th>
                          <th className="py-2 px-2 text-right">Test Exact Acc</th>
                          <th className="py-2 px-2 text-right">Canonical Unseen</th>
                          <th className="py-2 px-2 text-right">Test QWK</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(
                          [
                            ['A', 'Ingredients only (E1 baseline)'],
                            ['B', 'Product name only (E2 baseline)'],
                            ['C1', 'Separate modality blocks [name | ingredients] (Chosen)'],
                            ['C2', 'Single joined text string with [SEP] ablation'],
                          ] as const
                        ).map(([arm, desc]) => {
                          const v = explorerData.e3_m1_showcase?.validation_metrics?.[arm] as Record<string, number> | undefined
                          const t = explorerData.e3_m1_showcase?.test_metrics?.[arm] as Record<string, number> | undefined
                          const u = explorerData.e3_m1_showcase?.subgroup_metrics?.key_complement?.[arm]?.name_unseen_4650 as Record<string, number> | undefined
                          return (
                            <tr key={arm} className="border-t border-slate-200/70 dark:border-slate-800/70">
                              <td className="py-2 pr-3 font-bold text-slate-900 dark:text-white">
                                {arm} {arm === 'C1' && <Badge variant="emerald" className="ml-1">M2–M5 Standard</Badge>}
                              </td>
                              <td className="py-2 px-2">{desc}</td>
                              <td className="py-2 px-2 text-right font-mono">{v?.macro_f1 != null ? v.macro_f1.toFixed(4) : 'Unavailable'}</td>
                              <td className="py-2 px-2 text-right font-mono font-semibold text-emerald-700 dark:text-emerald-300">
                                {t?.exact_accuracy != null ? `${(t.exact_accuracy * 100).toFixed(2)}%` : 'Unavailable'}
                              </td>
                              <td className="py-2 px-2 text-right font-mono">
                                {u?.exact_accuracy != null ? `${(u.exact_accuracy * 100).toFixed(2)}%` : 'Unavailable'}
                              </td>
                              <td className="py-2 px-2 text-right font-mono">{t?.qwk != null ? t.qwk.toFixed(4) : 'Unavailable'}</td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="text-[11px] text-amber-800 dark:text-amber-300">
                    {explorerLoading ? 'Loading saved E3 M1 A/B/C1/C2 results…' : 'Saved E3 M1 comparison metrics unavailable while backend API is offline.'}
                  </p>
                )}

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div className="rounded-xl bg-white/80 dark:bg-slate-900/70 border border-slate-200/80 dark:border-slate-800 p-3 space-y-1">
                    <p className="font-bold text-slate-900 dark:text-white">1. Combined Beats Single Modalities</p>
                    <p>
                      C1 improves significantly over both single-modality baselines A (ingredients only) and B (product name only) on full test and canonical unseen products (Holm-adjusted paired McNemar p &lt; 0.05).
                    </p>
                  </div>
                  <div className="rounded-xl bg-white/80 dark:bg-slate-900/70 border border-slate-200/80 dark:border-slate-800 p-3 space-y-1">
                    <p className="font-bold text-slate-900 dark:text-white">2. Clean Separation Over C2</p>
                    <p>
                      C1 and C2 perform statistically indistinguishably on McNemar testing, but C1 keeps product-name features cleanly separated from ingredient features and avoids C2’s artificial <code>[SEP]</code> cross-boundary n-grams.
                    </p>
                  </div>
                  <div className="rounded-xl bg-white/80 dark:bg-slate-900/70 border border-slate-200/80 dark:border-slate-800 p-3 space-y-1">
                    <p className="font-bold text-slate-900 dark:text-white">3. Locked Standard for M2–M5</p>
                    <p>
                      Since E3 M1 already proved the combined C1 advantage and established C1’s interpretability benefits, <strong>Models M2–M5 will run exclusively with C1</strong> rather than repeating A, B, and C2 ablations.
                    </p>
                  </div>
                </div>
              </div>

              {/* E3 Model 2 (C1 XGBoost) Saved Results Card */}
              {explorerData?.e3_m2_showcase ? (() => {
                const m2 = explorerData.e3_m2_showcase
                const ft = m2.full_test_metrics
                const ssum = m2.seed_summary_stats.metrics
                const seenSub = m2.subgroup_analysis.canonical_key_complement.name_seen_plus_empty as Record<string, number>
                const unseenSub = m2.subgroup_analysis.canonical_key_complement.name_unseen_4650 as Record<string, number>
                const gainBlocks = m2.feature_importance.blocks
                const pairedFull = m2.paired_comparisons.full_test.comparisons
                return (
                  <div className="rounded-2xl border border-cyan-500/30 bg-cyan-500/[0.04] p-4 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                          E3 Model 2: Combined C1 TF-IDF + Multiclass XGBoost ({m2.evaluation_label})
                        </h4>
                        <p className="text-[11px] text-slate-500 dark:text-slate-400">
                          {m2.feature_dimensions.vocab_sizes.total_features.toLocaleString()} C1 features (15k×4 blocks) · float32 CSR DMatrix · max 200 rounds (E1 config; note all 5 seeds hit 200-round limit) · Runtime {(m2.runtime_report.total_elapsed_sec / 60).toFixed(1)} min
                        </p>
                      </div>
                      <Badge variant="emerald">{m2.k_completed_of_5}/5 Seeds Complete</Badge>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
                      {[
                        { label: 'Ensemble Exact Acc', val: `${(ft.exact_accuracy * 100).toFixed(2)}%`, sub: `CI [${(ft.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(ft.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]` },
                        { label: '5-Seed Mean ± Std', val: `${(ssum.exact_accuracy.mean * 100).toFixed(2)}%`, sub: `± ${(ssum.exact_accuracy.std * 100).toFixed(2)}%` },
                        { label: 'Adjacent ±1 / 3-Tier', val: `${(ft.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, sub: `3-Tier ${(ft.three_tier_accuracy * 100).toFixed(2)}%` },
                        { label: 'Macro-F1 / QWK', val: ft.macro_f1.toFixed(4), sub: `QWK ${ft.qwk.toFixed(4)} · MAE ${ft.ordinal_mae.toFixed(4)}` },
                        { label: `Canonical Unseen (${Number(unseenSub.n_samples).toLocaleString()})`, val: `${(Number(unseenSub.exact_accuracy) * 100).toFixed(2)}%`, sub: `Seen+Empty (${Number(seenSub.n_samples).toLocaleString()}) ${(Number(seenSub.exact_accuracy) * 100).toFixed(2)}%` },
                        { label: 'Log Loss / ECE', val: ft.multiclass_log_loss.toFixed(4), sub: `ECE ${ft.ece.toFixed(4)}` },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-2.5 space-y-0.5">
                          <div className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">{kpi.label}</div>
                          <div className="text-sm font-extrabold font-mono text-slate-900 dark:text-white">{kpi.val}</div>
                          <div className="text-[10px] text-slate-500 dark:text-slate-400">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">C1 Block Gain Share (Model-Dependent)</p>
                        <div className="grid grid-cols-2 gap-2 text-[11px]">
                          {(['ingredient_char', 'name_char', 'ingredient_word', 'name_word'] as const).map((blk) => (
                            <div key={blk} className="flex items-center justify-between rounded-lg bg-slate-100/80 dark:bg-slate-800/80 px-2.5 py-1.5">
                              <span className="font-mono">{blk}</span>
                              <span className="font-bold text-emerald-700 dark:text-emerald-300">{gainBlocks[blk].pct_of_total_gain.toFixed(2)}%</span>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">Full-Test Holm-Adjusted Paired McNemar Comparisons</p>
                        <div className="space-y-1 text-[11px]">
                          {Object.entries(pairedFull).map(([ckey, cval]) => {
                            const mcn = cval.mcnemar as { holm_adjusted_p_value?: number }
                            const holmP = Number(mcn?.holm_adjusted_p_value ?? 1)
                            const delta = Number(cval.delta_exact_accuracy_pp ?? 0)
                            return (
                              <div key={ckey} className="flex items-center justify-between gap-2">
                                <span className="font-semibold text-slate-800 dark:text-slate-200">{ckey}</span>
                                <span className="font-mono">
                                  {delta > 0 ? '+' : ''}{delta.toFixed(2)} pp (Holm p={holmP < 0.0001 ? holmP.toExponential(2) : holmP.toFixed(4)})
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    </div>
                  </div>
                )
              })() : null}

              <div>
                <button
                  type="button"
                  onClick={() => setModalityTab('accuracy-explorer')}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white px-4 py-2 text-xs font-semibold transition cursor-pointer"
                >
                  Open Full E3 M1 &amp; E1–E3 Accuracy Explorer
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {modalityTab === 'final-comparison' && (
        <FinalModalityComparisonPanel
          e1BestAcc={m6bSum.exact_accuracy.mean}
          e1BestAdj={m6bSum.adjacent_accuracy_pm1.mean}
          e1BestTier={m6bSum.three_tier_accuracy.mean}
          e1BestF1={m6bSum.macro_f1.mean}
          e1BestMae={m6bSum.ordinal_mae.mean}
          e1BestQwk={m6bSum.qwk.mean}
          e1BestEce={m6bSum.ece.mean}
          e1LogRegAcc={tm.exact_accuracy}
          e1LogRegAdj={tm.adjacent_accuracy_pm1}
          e1LogRegTier={tm.three_tier_accuracy}
          e1LogRegF1={tm.macro_f1}
          e1LogRegMae={tm.ordinal_mae}
          e1LogRegQwk={tm.qwk}
          e1LogRegEce={tm.ece}
          e2m1={e2m1Data}
          e2m2={e2m2Data}
          e2m3={e2m3Data}
          e2m4={e2m4Data}
          e2m5={e2m5Data}
        />
      )}

      {modalityTab === 'ingredients-modality' && (
        <div className="space-y-6">
          {/* Sub-Tabs for Ingredients-Only (E1) */}
          <Tabs tabs={SUB_TABS} value={subTab} onChange={setSubTab} />

      {subTab === 'winner-summary' && (() => {
        const metricRows = [
          {
            metric: 'Exact Accuracy (7-Class)',
            higherIsBetter: true,
            fmt: (v: number) => `${(v * 100).toFixed(2)}%`,
            vals: [tm.exact_accuracy, m3Sum.exact_accuracy.mean, m2Blend.exact_accuracy.mean, m6bSum.exact_accuracy.mean, m5Sum.exact_accuracy.mean],
          },
          {
            metric: 'Adjacent Accuracy (±1 Grade)',
            higherIsBetter: true,
            fmt: (v: number) => `${(v * 100).toFixed(2)}%`,
            vals: [tm.adjacent_accuracy_pm1, m3Sum.adjacent_accuracy_pm1.mean, m2Blend.adjacent_accuracy_pm1.mean, m6bSum.adjacent_accuracy_pm1.mean, m5Sum.adjacent_accuracy_pm1.mean],
          },
          {
            metric: 'Three-Tier Accuracy (Good/Mid/Bad)',
            higherIsBetter: true,
            fmt: (v: number) => `${(v * 100).toFixed(2)}%`,
            vals: [tm.three_tier_accuracy, m3Sum.three_tier_accuracy.mean, m2Blend.three_tier_accuracy.mean, m6bSum.three_tier_accuracy.mean, m5Sum.three_tier_accuracy.mean],
          },
          {
            metric: 'Macro-F1',
            higherIsBetter: true,
            fmt: (v: number) => v.toFixed(4),
            vals: [tm.macro_f1, m3Sum.macro_f1.mean, m2Blend.macro_f1.mean, m6bSum.macro_f1.mean, m5Sum.macro_f1.mean],
          },
          {
            metric: 'Weighted-F1',
            higherIsBetter: true,
            fmt: (v: number) => v.toFixed(4),
            vals: [
              tm.weighted_f1 ?? 0,
              m3Sum.weighted_f1?.mean ?? 0.5025,
              m2Blend.weighted_f1?.mean ?? 0.4845,
              m6bSum.weighted_f1?.mean ?? 0.5385,
              m5Sum.weighted_f1?.mean ?? 0.4929,
            ],
          },
          {
            metric: 'Ordinal MAE (lower is better)',
            higherIsBetter: false,
            fmt: (v: number) => v.toFixed(4),
            vals: [tm.ordinal_mae, m3Sum.ordinal_mae.mean, m2Blend.ordinal_mae.mean, m6bSum.ordinal_mae.mean, m5Sum.ordinal_mae.mean],
          },
          {
            metric: 'Quadratic Weighted Kappa (QWK)',
            higherIsBetter: true,
            fmt: (v: number) => v.toFixed(4),
            vals: [tm.qwk, m3Sum.qwk.mean, m2Blend.qwk.mean, m6bSum.qwk.mean, m5Sum.qwk.mean],
          },
          {
            metric: 'Off-by-≥2 Error Rate (lower is better)',
            higherIsBetter: false,
            fmt: (v: number) => `${v.toFixed(2)}%`,
            vals: [tm.off_by_2_or_more_pct, m3Sum.off_by_2_or_more_pct.mean, m2Blend.off_by_2_or_more_pct.mean, m6bSum.off_by_2_or_more_pct.mean, m5Sum.off_by_2_or_more_pct.mean],
          },
          {
            metric: 'Multiclass Log Loss (lower is better)',
            higherIsBetter: false,
            fmt: (v: number) => v.toFixed(4),
            vals: [tm.multiclass_log_loss, m3Sum.multiclass_log_loss.mean, m2Blend.multiclass_log_loss.mean, m6bSum.multiclass_log_loss.mean, m5Sum.multiclass_log_loss.mean],
          },
          {
            metric: 'Multiclass Brier Score (lower is better)',
            higherIsBetter: false,
            fmt: (v: number) => v.toFixed(4),
            vals: [tm.multiclass_brier_score, m3Sum.multiclass_brier_score.mean, m2Blend.multiclass_brier_score.mean, m6bSum.multiclass_brier_score.mean, m5Sum.multiclass_brier_score.mean],
          },
          {
            metric: 'ECE 10-Bin (lower is better)',
            higherIsBetter: false,
            fmt: (v: number) => v.toFixed(4),
            vals: [tm.ece, m3Sum.ece.mean, m2Blend.ece.mean, m6bSum.ece.mean, m5Sum.ece.mean],
          },
        ]

        const modelNames = [
          'TF-IDF + LogReg',
          'TF-IDF + XGBoost',
          'LaBSE + CORAL',
          'LaBSE + TF-IDF SVD (Unified)',
          'Multilingual MPNet',
        ]
        const winCounts = [0, 0, 0, 0, 0]
        metricRows.forEach((row) => {
          const bestVal = row.higherIsBetter ? Math.max(...row.vals) : Math.min(...row.vals)
          const idx = row.vals.indexOf(bestVal)
          if (idx >= 0) winCounts[idx] += 1
        })
        const overallIdx = winCounts.indexOf(Math.max(...winCounts))

        const overviewChart = [
          { model: 'LogReg', 'Exact Acc': Number((tm.exact_accuracy * 100).toFixed(2)), 'Adj ±1': Number((tm.adjacent_accuracy_pm1 * 100).toFixed(2)), '3-Tier': Number((tm.three_tier_accuracy * 100).toFixed(2)), 'QWK×100': Number((tm.qwk * 100).toFixed(2)) },
          { model: 'XGBoost', 'Exact Acc': Number((m3Sum.exact_accuracy.mean * 100).toFixed(2)), 'Adj ±1': Number((m3Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)), '3-Tier': Number((m3Sum.three_tier_accuracy.mean * 100).toFixed(2)), 'QWK×100': Number((m3Sum.qwk.mean * 100).toFixed(2)) },
          { model: 'CORAL', 'Exact Acc': Number((m2Blend.exact_accuracy.mean * 100).toFixed(2)), 'Adj ±1': Number((m2Blend.adjacent_accuracy_pm1.mean * 100).toFixed(2)), '3-Tier': Number((m2Blend.three_tier_accuracy.mean * 100).toFixed(2)), 'QWK×100': Number((m2Blend.qwk.mean * 100).toFixed(2)) },
          { model: 'LaBSE Unified', 'Exact Acc': Number((m6bSum.exact_accuracy.mean * 100).toFixed(2)), 'Adj ±1': Number((m6bSum.adjacent_accuracy_pm1.mean * 100).toFixed(2)), '3-Tier': Number((m6bSum.three_tier_accuracy.mean * 100).toFixed(2)), 'QWK×100': Number((m6bSum.qwk.mean * 100).toFixed(2)) },
          { model: 'MPNet', 'Exact Acc': Number((m5Sum.exact_accuracy.mean * 100).toFixed(2)), 'Adj ±1': Number((m5Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)), '3-Tier': Number((m5Sum.three_tier_accuracy.mean * 100).toFixed(2)), 'QWK×100': Number((m5Sum.qwk.mean * 100).toFixed(2)) },
        ]

        return (
          <div className="space-y-6">
            {/* Overall Winner Banner */}
            <Card className="border-emerald-500/40 bg-gradient-to-br from-emerald-500/[0.10] via-cyan-500/[0.04] to-transparent">
              <CardContent className="p-6 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
                <div className="space-y-1.5">
                  <div className="flex items-center gap-2">
                    <Badge variant="emerald" dot>Overall Phase 2A E1 Winner</Badge>
                    <Badge variant="info">Wins {winCounts[overallIdx]} / {metricRows.length} Core Metrics</Badge>
                  </div>
                  <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                    LaBSE + TF-IDF SVD (Unified Softmax MLP)
                  </h2>
                  <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 max-w-3xl">
                    <strong>LaBSE + TF-IDF SVD (Unified)</strong> wins <strong>10 of 11 core test metrics</strong> across our 5-model lineup: Exact Accuracy (<strong>{(m6bSum.exact_accuracy.mean * 100).toFixed(2)}%</strong>), Adjacent ±1 (<strong>{(m6bSum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}%</strong>), 3-Tier (<strong>{(m6bSum.three_tier_accuracy.mean * 100).toFixed(2)}%</strong>), Macro-F1 (<strong>{m6bSum.macro_f1.mean.toFixed(4)}</strong>), QWK (<strong>{m6bSum.qwk.mean.toFixed(4)}</strong>), Ordinal MAE (<strong>{m6bSum.ordinal_mae.mean.toFixed(4)}</strong>), Log Loss (<strong>{m6bSum.multiclass_log_loss.mean.toFixed(4)}</strong>), and Brier (<strong>{m6bSum.multiclass_brier_score.mean.toFixed(4)}</strong>). <strong>TF-IDF + Logistic Regression</strong> retains lowest ECE (<strong>{tm.ece.toFixed(4)}</strong>).
                  </p>
                </div>
                <div className="grid grid-cols-2 gap-3 shrink-0 text-center">
                  <div className="rounded-xl bg-white/80 dark:bg-slate-900/80 border border-emerald-500/30 px-4 py-2.5">
                    <p className="text-[10px] uppercase tracking-wider text-slate-500">Winner (LaBSE Unified)</p>
                    <p className="text-lg font-extrabold text-emerald-600 dark:text-emerald-400">{(m6bSum.exact_accuracy.mean * 100).toFixed(2)}%</p>
                    <p className="text-[11px] text-slate-500">QWK {m6bSum.qwk.mean.toFixed(4)}</p>
                  </div>
                  <div className="rounded-xl bg-white/80 dark:bg-slate-900/80 border border-cyan-500/30 px-4 py-2.5">
                    <p className="text-[10px] uppercase tracking-wider text-slate-500">Runner-Up (TF-IDF LogReg)</p>
                    <p className="text-lg font-extrabold text-cyan-600 dark:text-cyan-400">{(tm.exact_accuracy * 100).toFixed(2)}%</p>
                    <p className="text-[11px] text-slate-500">ECE {tm.ece.toFixed(4)}</p>
                  </div>
                </div>
              </CardContent>
            </Card>

            {/* Top 3 Models Architecture Diagram */}
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Architecture Diagram — Top 3 Models (5-Model Benchmark)</h3>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                  {/* #1 LaBSE Unified */}
                  <div className="rounded-2xl border border-emerald-500/40 bg-emerald-500/[0.06] p-4 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <Badge variant="emerald">#1 Winner · LaBSE Unified</Badge>
                      <span className="text-xs font-mono font-bold text-emerald-600 dark:text-emerald-400">54.00% · QWK 0.8327</span>
                    </div>
                    <div className="space-y-2 text-[11px]">
                      <div className="rounded-lg bg-white/80 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 p-2 font-mono">
                        Input: <code>ingredients_normalized</code> (Unicode preserved)
                      </div>
                      <div className="grid grid-cols-3 gap-1.5 text-center font-mono">
                        <div className="rounded-lg bg-cyan-500/10 border border-cyan-500/30 p-1.5">
                          <p className="font-bold text-cyan-700 dark:text-cyan-300">Branch A</p>
                          <p>Full LaBSE</p>
                          <p className="text-[10px] text-slate-500">768-d</p>
                        </div>
                        <div className="rounded-lg bg-violet-500/10 border border-violet-500/30 p-1.5">
                          <p className="font-bold text-violet-700 dark:text-violet-300">Branch B</p>
                          <p>1/i Pool LaBSE</p>
                          <p className="text-[10px] text-slate-500">768-d</p>
                        </div>
                        <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-1.5">
                          <p className="font-bold text-amber-700 dark:text-amber-300">Branch C</p>
                          <p>TF-IDF SVD</p>
                          <p className="text-[10px] text-slate-500">256-d</p>
                        </div>
                      </div>
                      <div className="flex items-center justify-center text-slate-400">
                        <ArrowRight className="h-3.5 w-3.5 rotate-90" />
                      </div>
                      <div className="rounded-lg bg-white/80 dark:bg-slate-900/80 border border-emerald-500/30 p-2 text-center font-mono">
                        Concat <strong>1,792-d</strong> → MLP (512 → 256 → 7, Dropout 0.4) → <strong>7-Class Softmax</strong>
                      </div>
                    </div>
                  </div>

                  {/* #2 TF-IDF + Logistic Regression */}
                  <div className="rounded-2xl border border-cyan-500/40 bg-cyan-500/[0.05] p-4 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <Badge variant="info">#2 Lexical · TF-IDF + LogReg</Badge>
                      <span className="text-xs font-mono font-bold text-cyan-600 dark:text-cyan-400">51.58% · ECE 0.0238</span>
                    </div>
                    <div className="space-y-2 text-[11px]">
                      <div className="rounded-lg bg-white/80 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 p-2 font-mono">
                        Input: <code>ingredients_normalized</code> (min_df=2, sublinear TF)
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-center font-mono">
                        <div className="rounded-lg bg-violet-500/10 border border-violet-500/30 p-2">
                          <p className="font-bold text-violet-700 dark:text-violet-300">Word TF-IDF</p>
                          <p>n-grams (1,2)</p>
                          <p className="text-[10px] text-slate-500">50,762 sparse</p>
                        </div>
                        <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-2">
                          <p className="font-bold text-amber-700 dark:text-amber-300">Char TF-IDF</p>
                          <p>char_wb (3,5)</p>
                          <p className="text-[10px] text-slate-500">86,200 sparse</p>
                        </div>
                      </div>
                      <div className="flex items-center justify-center text-slate-400">
                        <ArrowRight className="h-3.5 w-3.5 rotate-90" />
                      </div>
                      <div className="rounded-lg bg-white/80 dark:bg-slate-900/80 border border-cyan-500/30 p-2 text-center font-mono">
                        Sparse Stack <strong>136,962-d</strong> → Multinomial LogReg (C=1.0, SAGA) → <strong>7-Class Probs</strong>
                      </div>
                    </div>
                  </div>

                  {/* #3 TF-IDF + Multiclass XGBoost */}
                  <div className="rounded-2xl border border-violet-500/40 bg-violet-500/[0.05] p-4 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <Badge variant="amber">#3 Tree · TF-IDF + XGBoost</Badge>
                      <span className="text-xs font-mono font-bold text-violet-600 dark:text-violet-400">50.42% · F1 0.5112</span>
                    </div>
                    <div className="space-y-2 text-[11px]">
                      <div className="rounded-lg bg-white/80 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800 p-2 font-mono">
                        Input: <code>ingredients_normalized</code> (capped TF-IDF, hist)
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-center font-mono">
                        <div className="rounded-lg bg-violet-500/10 border border-violet-500/30 p-2">
                          <p className="font-bold text-violet-700 dark:text-violet-300">Word TF-IDF</p>
                          <p>n-grams (1,2)</p>
                          <p className="text-[10px] text-slate-500">15,000 capped</p>
                        </div>
                        <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-2">
                          <p className="font-bold text-amber-700 dark:text-amber-300">Char TF-IDF</p>
                          <p>char_wb (3,5)</p>
                          <p className="text-[10px] text-slate-500">15,000 capped</p>
                        </div>
                      </div>
                      <div className="flex items-center justify-center text-slate-400">
                        <ArrowRight className="h-3.5 w-3.5 rotate-90" />
                      </div>
                      <div className="rounded-lg bg-white/80 dark:bg-slate-900/80 border border-violet-500/30 p-2 text-center font-mono">
                        Sparse Stack <strong>30,000-d</strong> → XGBoost (depth 6, lr 0.08) → <strong>7-Class Softprob</strong>
                      </div>
                    </div>
                  </div>
                </div>
                <p className="text-[11px] text-slate-500">
                  Ranked by Exact Accuracy across the 5-model lineup: <strong>#1 LaBSE + TF-IDF SVD Unified (54.00%)</strong>, <strong>#2 TF-IDF + Logistic Regression (51.58%)</strong>, <strong>#3 TF-IDF + Multiclass XGBoost (50.42%)</strong>. On QWK and Adjacent ±1 Accuracy, <strong>LaBSE + CORAL (0.7995 QWK, 87.80% Adj ±1)</strong> ranks #2 ahead of TF-IDF + LogReg.
                </p>
              </CardContent>
            </Card>

            {/* Techniques Used to Improve Accuracy in Winner Model */}
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Techniques That Improved Accuracy in the Winner Model (LaBSE + TF-IDF SVD Unified)</h3>
              </CardHeader>
              <CardContent className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
                <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3.5 space-y-1.5">
                  <Badge variant="info">Technique 1 · Pure Softmax Head</Badge>
                  <p className="font-bold text-slate-900 dark:text-white">Unconstrained 7-Class Boundary</p>
                  <p className="text-slate-600 dark:text-slate-300">Using a dedicated 7-class Softmax output with Dropout 0.4 instead of CORAL&apos;s shared parallel thresholds lets each Eco-Grade learn distinct ingredient cues.</p>
                </div>
                <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3.5 space-y-1.5">
                  <Badge variant="info">Technique 2 · Ingredient Order</Badge>
                  <p className="font-bold text-slate-900 dark:text-white">1/i Position-Weighted Pooling</p>
                  <p className="text-slate-600 dark:text-slate-300">Nested-aware parsing of 307,452 occurrences (93,369 unique) + 1/rank weighted LaBSE pooling emphasizes the primary ingredients listed first by weight.</p>
                </div>
                <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/[0.05] p-3.5 space-y-1.5">
                  <Badge variant="emerald">Technique 3 · Lexical Fusion</Badge>
                  <p className="font-bold text-slate-900 dark:text-white">Word (1,3) + Char (3,5) TF-IDF SVD-256</p>
                  <p className="text-slate-600 dark:text-slate-300">Train-only 30,000-d sparse TF-IDF compressed via TruncatedSVD(256) preserves exact ingredient n-grams &amp; subwords smoothed over by dense embeddings (reaching 54.00% Exact Acc, 0.8327 QWK).</p>
                </div>
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/[0.04] p-3.5 space-y-1.5">
                  <Badge variant="amber">Tested &amp; Discarded</Badge>
                  <p className="font-bold text-slate-900 dark:text-white">Compaction &amp; Soft Clusters</p>
                  <p className="text-slate-600 dark:text-slate-300">Salient-first compaction changed 0.00% of val rows (avg 16.8 tokens &lt; 256 limit), and KMeans (K=10) soft clusters added minimal signal (+0.0041 val F1), so both were excluded.</p>
                </div>
              </CardContent>
            </Card>

            {/* Metric-by-Metric Winner Table */}
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">5-Model Comparison &amp; Individual Metric Winners (Test Set: 6,826 rows)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Metric</th>
                      {modelNames.map((n) => (
                        <th key={n} className="py-2 px-2 text-right">{n}</th>
                      ))}
                      <th className="py-2 pl-3">Metric Winner</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {metricRows.map((row) => {
                      const bestVal = row.higherIsBetter ? Math.max(...row.vals) : Math.min(...row.vals)
                      const winIdx = row.vals.indexOf(bestVal)
                      return (
                        <tr key={row.metric}>
                          <td className="py-2 pr-2 font-sans font-semibold text-slate-800 dark:text-slate-200">{row.metric}</td>
                          {row.vals.map((v, idx) => (
                            <td
                              key={idx}
                              className={`py-2 px-2 text-right ${idx === winIdx ? 'font-bold text-emerald-600 dark:text-emerald-400 bg-emerald-500/10 rounded' : ''}`}
                            >
                              {row.fmt(v)}
                            </td>
                          ))}
                          <td className="py-2 pl-3 font-sans">
                            <Badge variant="emerald">{modelNames[winIdx]}</Badge>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            {/* Visual Comparison + Per-Grade F1 Winners */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <Card>
                <CardHeader>
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white">Accuracy &amp; Ordinal Alignment Across All 5 Models (%)</h3>
                </CardHeader>
                <CardContent>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={overviewChart}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                        <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                        <YAxis domain={[40, 100]} tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Bar dataKey="Exact Acc" fill="#06b6d4" radius={[3, 3, 0, 0]} />
                        <Bar dataKey="3-Tier" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                        <Bar dataKey="Adj ±1" fill="#10b981" radius={[3, 3, 0, 0]} />
                        <Bar dataKey="QWK×100" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Grade Seed-0 F1 Winner Breakdown (A+ through F)</h3>
                </CardHeader>
                <CardContent className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead>
                      <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                        <th className="py-2 pr-2">Grade</th>
                        <th className="py-2 px-1 text-right">LogReg</th>
                        <th className="py-2 px-1 text-right">XGBoost</th>
                        <th className="py-2 px-1 text-right">CORAL</th>
                        <th className="py-2 px-1 text-right">LaBSE Unified</th>
                        <th className="py-2 px-1 text-right">MPNet</th>
                        <th className="py-2 pl-2">Winner</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                      {SEVEN_GRADES.map((g, i) => {
                        const f1s = [
                          data.per_class_metrics[i]?.test_f1 ?? 0,
                          m3Data.per_class_metrics[i]?.f1 ?? 0,
                          m2BlendPerClass[i]?.test_seed0_f1 ?? 0,
                          m6bData.per_class_metrics[i]?.f1 ?? 0,
                          m5Data.per_class_metrics[i]?.f1 ?? 0,
                        ]
                        const best = Math.max(...f1s)
                        const wIdx = f1s.indexOf(best)
                        const shortNames = ['LogReg', 'XGBoost', 'CORAL', 'LaBSE Unified', 'MPNet']
                        return (
                          <tr key={g}>
                            <td className="py-2 pr-2 font-sans font-bold">{g}</td>
                            {f1s.map((v, idx) => (
                              <td key={idx} className={`py-2 px-1 text-right ${idx === wIdx ? 'font-bold text-emerald-600 dark:text-emerald-400' : ''}`}>
                                {v.toFixed(3)}
                              </td>
                            ))}
                            <td className="py-2 pl-2 font-sans">
                              <Badge variant="emerald">{shortNames[wIdx]}</Badge>
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </CardContent>
              </Card>
            </div>
          </div>
        )
      })()}

      {subTab === 'm6a-hybrid' && (
        <div className="space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
            <div>
              <div className="flex flex-wrap items-center gap-2 mb-1">
                <Badge variant="emerald">{m6aData.experiment_id}</Badge>
                <Badge variant="info">{m6aData.split_strategy}</Badge>
                <Badge variant="emerald">Selected: {m6aData.selected_config} (Full-List + 1/i Position-Weighted Pooling, 1536-d)</Badge>
              </div>
              <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                {m6aData.model_name}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                M4 reproduction PASS ({(m6aData.m4_reproduction.m6a_5seed_acc * 100).toFixed(2)}% vs {(m6aData.m4_reproduction.m4_ref_acc * 100).toFixed(2)}%, diff {m6aData.m4_reproduction.diff_pp.toFixed(4)} pp) · McNemar vs M4 p={m6aData.paired_vs_m4.mcnemar.exact_binomial_p_value.toFixed(4)}
              </p>
            </div>
          </div>

          {/* KPI Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              { label: 'Test Exact Acc (5-seed)', val: `${(m6aSum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m6aSum.exact_accuracy.std * 100).toFixed(2)}%`, sub: `Δ vs M4: +${(m6aData.paired_vs_m4.paired_bootstrap_diff_m6_minus_m4.exact_accuracy.mean_diff * 100).toFixed(2)}%` },
              { label: 'Test Adj Acc (±1)', val: `${(m6aSum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m6aSum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, sub: `Δ vs M4: +${(m6aData.paired_vs_m4.paired_bootstrap_diff_m6_minus_m4.adjacent_accuracy_pm1.mean_diff * 100).toFixed(2)}%` },
              { label: 'Test 3-Tier Acc', val: `${(m6aSum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m6aSum.three_tier_accuracy.std * 100).toFixed(2)}%`, sub: `95% CI [${(m6aSeed0.bootstrap_95_ci.three_tier_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m6aSeed0.bootstrap_95_ci.three_tier_accuracy.ci_95_high * 100).toFixed(2)}%]` },
              { label: 'Test Macro-F1', val: `${m6aSum.macro_f1.mean.toFixed(4)} ± ${m6aSum.macro_f1.std.toFixed(4)}`, sub: `Δ vs M4: +${m6aData.paired_vs_m4.paired_bootstrap_diff_m6_minus_m4.macro_f1.mean_diff.toFixed(4)}` },
              { label: 'Test QWK / MAE', val: `${m6aSum.qwk.mean.toFixed(4)} ± ${m6aSum.qwk.std.toFixed(4)}`, sub: `MAE ${m6aSum.ordinal_mae.mean.toFixed(4)} · ≥2 err ${m6aSum.off_by_2_or_more_pct.mean.toFixed(2)}%` },
              { label: 'Calibration (ECE)', val: `${m6aSum.ece.mean.toFixed(4)} ± ${m6aSum.ece.std.toFixed(4)}`, sub: `LogLoss ${m6aSum.multiclass_log_loss.mean.toFixed(4)} · Brier ${m6aSum.multiclass_brier_score.mean.toFixed(4)}` },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{kpi.label}</p>
                  <p className="text-lg font-extrabold text-slate-900 dark:text-white mt-1">{kpi.val}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{kpi.sub}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* 3-Seed Ablation Table */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">3-Seed Validation Ablations (M6-A .. M6-G)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-2">Code</th>
                    <th className="py-2 px-2">Representation</th>
                    <th className="py-2 px-2 text-right">Dim</th>
                    <th className="py-2 px-2 text-right">Val Macro-F1</th>
                    <th className="py-2 px-2 text-right">Val Acc</th>
                    <th className="py-2 px-2 text-right">Val MAE</th>
                    <th className="py-2 pl-2 text-right">Val QWK</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                  {m6aData.ablation_validation_3seed.map((r) => (
                    <tr key={r.code} className={r.code === m6aData.selected_config ? 'bg-emerald-500/10 font-bold' : ''}>
                      <td className="py-2 pr-2 font-sans">{r.code} {r.code === m6aData.selected_config ? '✓' : ''}</td>
                      <td className="py-2 px-2 font-sans">{r.description}</td>
                      <td className="py-2 px-2 text-right">{r.dim}</td>
                      <td className="py-2 px-2 text-right">{r.val_macro_f1_mean.toFixed(4)} ± {r.val_macro_f1_std.toFixed(4)}</td>
                      <td className="py-2 px-2 text-right">{(r.val_exact_acc_mean * 100).toFixed(2)}%</td>
                      <td className="py-2 px-2 text-right">{r.val_mae_mean.toFixed(4)}</td>
                      <td className="py-2 pl-2 text-right">{r.val_qwk_mean.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* 5-Seed Table & Per-Class Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Final 5-Seed Test Results ({m6aData.selected_config})</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Seed</th>
                      <th className="py-2 px-2 text-right">Acc</th>
                      <th className="py-2 px-2 text-right">Adj ±1</th>
                      <th className="py-2 px-2 text-right">Macro-F1</th>
                      <th className="py-2 pl-2 text-right">QWK</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m6aData.five_seed_runs.map((r) => (
                      <tr key={r.seed}>
                        <td className="py-2 pr-2 font-bold">Seed {r.seed}</td>
                        <td className="py-2 px-2 text-right">{(r.test_exact_accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 px-2 text-right">{(r.test_adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                        <td className="py-2 px-2 text-right">{r.test_macro_f1.toFixed(4)}</td>
                        <td className="py-2 pl-2 text-right">{r.test_qwk.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Precision, Recall & F1 (Seed 0 Test, %)</h3>
              </CardHeader>
              <CardContent>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={m6aChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="grade" tick={{ fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Precision" fill="#10b981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Recall" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="F1" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      )}

      {subTab === 'm6b-enhanced' && (
        <div className="space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
            <div>
              <div className="flex flex-wrap items-center gap-2 mb-1">
                <Badge variant="emerald">{m6bData.experiment_id}</Badge>
                <Badge variant="info">{m6bData.split_strategy}</Badge>
                <Badge variant="emerald">Selected: {m6bData.selected_config} (1,792-d)</Badge>
              </div>
              <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                {m6bData.model_name}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Paired McNemar vs M4: p={m6bData.paired_vs_m4.mcnemar.exact_binomial_p_value.toExponential(2)} · Paired McNemar vs M6a: p={m6bData.paired_vs_m6a.mcnemar.exact_binomial_p_value.toExponential(2)}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              { label: 'Test Exact Acc (5-seed)', val: `${(m6bSum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m6bSum.exact_accuracy.std * 100).toFixed(2)}%`, sub: `Δ vs M4: +${(m6bData.paired_vs_m4.paired_bootstrap_diff_new_minus_ref.exact_accuracy.mean_diff * 100).toFixed(2)}%` },
              { label: 'Test Adj Acc (±1)', val: `${(m6bSum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m6bSum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, sub: `Δ vs M4: +${(m6bData.paired_vs_m4.paired_bootstrap_diff_new_minus_ref.adjacent_accuracy_pm1.mean_diff * 100).toFixed(2)}%` },
              { label: 'Test 3-Tier Acc', val: `${(m6bSum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m6bSum.three_tier_accuracy.std * 100).toFixed(2)}%`, sub: `Δ vs M6a: +${(m6bData.paired_vs_m6a.paired_bootstrap_diff_new_minus_ref.three_tier_accuracy.mean_diff * 100).toFixed(2)}%` },
              { label: 'Test Macro-F1', val: `${m6bSum.macro_f1.mean.toFixed(4)} ± ${m6bSum.macro_f1.std.toFixed(4)}`, sub: `Δ vs M4: +${m6bData.paired_vs_m4.paired_bootstrap_diff_new_minus_ref.macro_f1.mean_diff.toFixed(4)}` },
              { label: 'Test QWK / MAE', val: `${m6bSum.qwk.mean.toFixed(4)} ± ${m6bSum.qwk.std.toFixed(4)}`, sub: `MAE ${m6bSum.ordinal_mae.mean.toFixed(4)} · ≥2 err ${m6bSum.off_by_2_or_more_pct.mean.toFixed(2)}%` },
              { label: 'Calibration (ECE)', val: `${m6bSum.ece.mean.toFixed(4)} ± ${m6bSum.ece.std.toFixed(4)}`, sub: `LogLoss ${m6bSum.multiclass_log_loss.mean.toFixed(4)} · Brier ${m6bSum.multiclass_brier_score.mean.toFixed(4)}` },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{kpi.label}</p>
                  <p className="text-lg font-extrabold text-slate-900 dark:text-white mt-1">{kpi.val}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{kpi.sub}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Controlled M6b Validation Ablations (3-Seed Mean ± Std)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-2">Code</th>
                    <th className="py-2 px-2">Configuration</th>
                    <th className="py-2 px-2 text-right">Dim</th>
                    <th className="py-2 px-2 text-right">Val Macro-F1</th>
                    <th className="py-2 px-2 text-right">Val Acc</th>
                    <th className="py-2 px-2 text-right">Val MAE</th>
                    <th className="py-2 pl-2 text-right">Val QWK</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                  {m6bData.ablation_validation_3seed.map((r) => (
                    <tr key={r.code} className={r.code === m6bData.selected_config ? 'bg-emerald-500/10 font-bold' : ''}>
                      <td className="py-2 pr-2 font-sans">{r.code} {r.code === m6bData.selected_config ? '✓' : ''}</td>
                      <td className="py-2 px-2 font-sans">{r.description}</td>
                      <td className="py-2 px-2 text-right">{r.dim}</td>
                      <td className="py-2 px-2 text-right">{r.val_macro_f1_mean.toFixed(4)} ± {r.val_macro_f1_std.toFixed(4)}</td>
                      <td className="py-2 px-2 text-right">{(r.val_exact_acc_mean * 100).toFixed(2)}%</td>
                      <td className="py-2 px-2 text-right">{r.val_mae_mean.toFixed(4)}</td>
                      <td className="py-2 pl-2 text-right">{r.val_qwk_mean.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Precision, Recall &amp; F1 (Seed 0 Test, %)</h3>
              </CardHeader>
              <CardContent>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={m6bChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="grade" tick={{ fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Precision" fill="#10b981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Recall" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="F1" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Explainability &amp; Subgroup Cue Analysis (Seed 0 Test)</h3>
              </CardHeader>
              <CardContent className="space-y-4 text-xs">
                {/* E3 Model 2 (C1 XGBoost) Saved Results Card */}
              {explorerData?.e3_m2_showcase ? (() => {
                const m2 = explorerData.e3_m2_showcase
                const ft = m2.full_test_metrics
                const ssum = m2.seed_summary_stats.metrics
                const seenSub = m2.subgroup_analysis.canonical_key_complement.name_seen_plus_empty as Record<string, number>
                const unseenSub = m2.subgroup_analysis.canonical_key_complement.name_unseen_4650 as Record<string, number>
                const gainBlocks = m2.feature_importance.blocks
                const pairedFull = m2.paired_comparisons.full_test.comparisons
                return (
                  <div className="rounded-2xl border border-cyan-500/30 bg-cyan-500/[0.04] p-4 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                          E3 Model 2: Combined C1 TF-IDF + Multiclass XGBoost ({m2.evaluation_label})
                        </h4>
                        <p className="text-[11px] text-slate-500 dark:text-slate-400">
                          {m2.feature_dimensions.vocab_sizes.total_features.toLocaleString()} C1 features (15k×4 blocks) · float32 CSR DMatrix · max 200 rounds (E1 config; note all 5 seeds hit 200-round limit) · Runtime {(m2.runtime_report.total_elapsed_sec / 60).toFixed(1)} min
                        </p>
                      </div>
                      <Badge variant="emerald">{m2.k_completed_of_5}/5 Seeds Complete</Badge>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
                      {[
                        { label: 'Ensemble Exact Acc', val: `${(ft.exact_accuracy * 100).toFixed(2)}%`, sub: `CI [${(ft.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(ft.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]` },
                        { label: '5-Seed Mean ± Std', val: `${(ssum.exact_accuracy.mean * 100).toFixed(2)}%`, sub: `± ${(ssum.exact_accuracy.std * 100).toFixed(2)}%` },
                        { label: 'Adjacent ±1 / 3-Tier', val: `${(ft.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, sub: `3-Tier ${(ft.three_tier_accuracy * 100).toFixed(2)}%` },
                        { label: 'Macro-F1 / QWK', val: ft.macro_f1.toFixed(4), sub: `QWK ${ft.qwk.toFixed(4)} · MAE ${ft.ordinal_mae.toFixed(4)}` },
                        { label: `Canonical Unseen (${Number(unseenSub.n_samples).toLocaleString()})`, val: `${(Number(unseenSub.exact_accuracy) * 100).toFixed(2)}%`, sub: `Seen+Empty (${Number(seenSub.n_samples).toLocaleString()}) ${(Number(seenSub.exact_accuracy) * 100).toFixed(2)}%` },
                        { label: 'Log Loss / ECE', val: ft.multiclass_log_loss.toFixed(4), sub: `ECE ${ft.ece.toFixed(4)}` },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-2.5 space-y-0.5">
                          <div className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">{kpi.label}</div>
                          <div className="text-sm font-extrabold font-mono text-slate-900 dark:text-white">{kpi.val}</div>
                          <div className="text-[10px] text-slate-500 dark:text-slate-400">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">C1 Block Gain Share (Model-Dependent)</p>
                        <div className="grid grid-cols-2 gap-2 text-[11px]">
                          {(['ingredient_char', 'name_char', 'ingredient_word', 'name_word'] as const).map((blk) => (
                            <div key={blk} className="flex items-center justify-between rounded-lg bg-slate-100/80 dark:bg-slate-800/80 px-2.5 py-1.5">
                              <span className="font-mono">{blk}</span>
                              <span className="font-bold text-emerald-700 dark:text-emerald-300">{gainBlocks[blk].pct_of_total_gain.toFixed(2)}%</span>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/75 dark:bg-slate-900/70 p-3 space-y-2">
                        <p className="font-bold text-slate-900 dark:text-white">Full-Test Holm-Adjusted Paired McNemar Comparisons</p>
                        <div className="space-y-1 text-[11px]">
                          {Object.entries(pairedFull).map(([ckey, cval]) => {
                            const mcn = cval.mcnemar as { holm_adjusted_p_value?: number }
                            const holmP = Number(mcn?.holm_adjusted_p_value ?? 1)
                            const delta = Number(cval.delta_exact_accuracy_pp ?? 0)
                            return (
                              <div key={ckey} className="flex items-center justify-between gap-2">
                                <span className="font-semibold text-slate-800 dark:text-slate-200">{ckey}</span>
                                <span className="font-mono">
                                  {delta > 0 ? '+' : ''}{delta.toFixed(2)} pp (Holm p={holmP < 0.0001 ? holmP.toExponential(2) : holmP.toFixed(4)})
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    </div>
                  </div>
                )
              })() : null}

              <div>
                  <p className="font-bold text-slate-900 dark:text-white mb-1.5">Validation Permutation Importance (Macro-F1 Drop)</p>
                  <div className="space-y-1 font-mono">
                    {m6bData.permutation_importance.map((p) => (
                      <div key={p.group} className="flex justify-between">
                        <span className="font-sans">{p.group}</span>
                        <span className="font-bold text-emerald-600 dark:text-emerald-400">-{p.val_macro_f1_drop.toFixed(4)}</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div className="border-t border-slate-200 dark:border-slate-800 pt-3">
                  <p className="font-bold text-slate-900 dark:text-white mb-1.5">Organic &amp; Origin Text-Cue Subgroups</p>
                  <div className="grid grid-cols-2 gap-2 font-mono">
                    <div className="rounded-lg bg-slate-100 dark:bg-slate-900 p-2">
                      <p className="font-sans text-[11px] text-slate-500">Organic cue (n={m6bData.subgroup_analysis.organic_cue_present.n})</p>
                      <p className="font-bold">{(m6bData.subgroup_analysis.organic_cue_present.exact_accuracy * 100).toFixed(2)}% acc</p>
                    </div>
                    <div className="rounded-lg bg-slate-100 dark:bg-slate-900 p-2">
                      <p className="font-sans text-[11px] text-slate-500">No organic cue (n={m6bData.subgroup_analysis.organic_cue_absent.n})</p>
                      <p className="font-bold">{(m6bData.subgroup_analysis.organic_cue_absent.exact_accuracy * 100).toFixed(2)}% acc</p>
                    </div>
                    <div className="rounded-lg bg-slate-100 dark:bg-slate-900 p-2">
                      <p className="font-sans text-[11px] text-slate-500">Origin cue (n={m6bData.subgroup_analysis.origin_cue_present.n})</p>
                      <p className="font-bold">{(m6bData.subgroup_analysis.origin_cue_present.exact_accuracy * 100).toFixed(2)}% acc</p>
                    </div>
                    <div className="rounded-lg bg-slate-100 dark:bg-slate-900 p-2">
                      <p className="font-sans text-[11px] text-slate-500">No origin cue (n={m6bData.subgroup_analysis.origin_cue_absent.n})</p>
                      <p className="font-bold">{(m6bData.subgroup_analysis.origin_cue_absent.exact_accuracy * 100).toFixed(2)}% acc</p>
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      )}

      {subTab === 'predict-eco' && (
        <div className="space-y-4">
          <E1IngredientsPredictPanel />
        </div>
      )}

      {subTab === 'ingredients' && (
        <div className="space-y-6">
          {/* Model Name Heading */}
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
            <div>
              <div className="flex items-center gap-2 mb-1">
                <Badge variant="emerald">{data.experiment_id}</Badge>
                <Badge variant="info">{data.split_strategy}</Badge>
                <Badge variant="emerald">Selected: C=1.0, class_weight=None</Badge>
              </div>
              <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                {data.model_name}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Input: <code>ingredients_normalized</code> only · Word (1,2) + Char (3,5) TF-IDF ({log.vectorization.total_combined_features.toLocaleString()} features) · SAGA solver (converged in {log.final_model_fit.n_iter_.join(', ')} iters, {log.final_model_fit.training_time_sec.toFixed(2)}s)
              </p>
            </div>
          </div>

          {/* KPI Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              { label: 'Test Exact Acc', val: `${(tm.exact_accuracy * 100).toFixed(2)}%`, sub: `95% CI [${(tm.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(tm.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]` },
              { label: 'Test Adj Acc (±1)', val: `${(tm.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, sub: `95% CI [${(tm.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_low * 100).toFixed(2)}%, ${(tm.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_high * 100).toFixed(2)}%]` },
              { label: 'Test 3-Tier Acc', val: `${(tm.three_tier_accuracy * 100).toFixed(2)}%`, sub: `Macro-F1 ${(tm.three_tier_macro_f1 * 100).toFixed(2)}%` },
              { label: 'Test Macro-F1', val: tm.macro_f1.toFixed(4), sub: `95% CI [${tm.bootstrap_95_ci.macro_f1.ci_95_low.toFixed(4)}, ${tm.bootstrap_95_ci.macro_f1.ci_95_high.toFixed(4)}]` },
              { label: 'Test QWK / MAE', val: `${tm.qwk.toFixed(4)}`, sub: `MAE ${tm.ordinal_mae.toFixed(4)} · ≥2 err ${tm.off_by_2_or_more_pct.toFixed(2)}%` },
              { label: 'Calibration (ECE)', val: tm.ece.toFixed(4), sub: `LogLoss ${tm.multiclass_log_loss.toFixed(4)} · Brier ${tm.multiclass_brier_score.toFixed(4)}` },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{kpi.label}</p>
                  <p className="text-xl font-extrabold text-slate-900 dark:text-white mt-1">{kpi.val}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{kpi.sub}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* Verification & Sanity Check Row */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <ShieldCheck className="h-5 w-5 text-emerald-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Split & Hash Verification</p>
                  <p className="text-slate-600 dark:text-slate-300">Train 31,850 · Val 6,826 · Test 6,826</p>
                  <p className="text-slate-500">0 empty ingredients · 0 train/test ingredient overlap</p>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <Layers className="h-5 w-5 text-cyan-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">TF-IDF Vectorizer Stats</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    Word (1,2): {log.vectorization.word_vocab_size.toLocaleString()} · Char (3,5): {log.vectorization.char_vocab_size.toLocaleString()}
                  </p>
                  <p className="text-slate-500">Combined: {log.vectorization.total_combined_features.toLocaleString()} ({log.vectorization.timings_sec.total_vectorization_sec.toFixed(2)}s)</p>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <CheckCircle2 className="h-5 w-5 text-emerald-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Shuffled-Label Sanity Check: PASS</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    Shuffled val acc: {(log.shuffled_label_sanity_check.shuffled_model_val_exact_accuracy * 100).toFixed(2)}% vs majority ({log.shuffled_label_sanity_check.train_majority_class}): {(log.shuffled_label_sanity_check.train_majority_class_rate * 100).toFixed(2)}%
                  </p>
                  <p className="text-slate-500">Diff: {(log.shuffled_label_sanity_check.abs_diff_vs_train_majority * 100).toFixed(2)} pp (within ±3.00 pp)</p>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Validation vs Test Full Metrics Table */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Validation vs. Test Metrics (95% Bootstrap CIs, 1,000 Resamples)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-4">Metric</th>
                    <th className="py-2 px-3 text-right">Validation</th>
                    <th className="py-2 px-3">Val 95% CI</th>
                    <th className="py-2 px-3 text-right">Test (Single Eval)</th>
                    <th className="py-2 pl-3">Test 95% CI</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                  {[
                    ['Exact Accuracy', `${(vm.exact_accuracy * 100).toFixed(2)}%`, `[${(vm.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(vm.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]`, `${(tm.exact_accuracy * 100).toFixed(2)}%`, `[${(tm.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(tm.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]`],
                    ['Adjacent Accuracy (±1)', `${(vm.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, `[${(vm.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_low * 100).toFixed(2)}%, ${(vm.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_high * 100).toFixed(2)}%]`, `${(tm.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, `[${(tm.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_low * 100).toFixed(2)}%, ${(tm.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_high * 100).toFixed(2)}%]`],
                    ['Three-Tier Accuracy', `${(vm.three_tier_accuracy * 100).toFixed(2)}%`, `[${(vm.bootstrap_95_ci.three_tier_accuracy.ci_95_low * 100).toFixed(2)}%, ${(vm.bootstrap_95_ci.three_tier_accuracy.ci_95_high * 100).toFixed(2)}%]`, `${(tm.three_tier_accuracy * 100).toFixed(2)}%`, `[${(tm.bootstrap_95_ci.three_tier_accuracy.ci_95_low * 100).toFixed(2)}%, ${(tm.bootstrap_95_ci.three_tier_accuracy.ci_95_high * 100).toFixed(2)}%]`],
                    ['Macro-F1', vm.macro_f1.toFixed(4), `[${vm.bootstrap_95_ci.macro_f1.ci_95_low.toFixed(4)}, ${vm.bootstrap_95_ci.macro_f1.ci_95_high.toFixed(4)}]`, tm.macro_f1.toFixed(4), `[${tm.bootstrap_95_ci.macro_f1.ci_95_low.toFixed(4)}, ${tm.bootstrap_95_ci.macro_f1.ci_95_high.toFixed(4)}]`],
                    ['Ordinal MAE', vm.ordinal_mae.toFixed(4), `[${vm.bootstrap_95_ci.ordinal_mae.ci_95_low.toFixed(4)}, ${vm.bootstrap_95_ci.ordinal_mae.ci_95_high.toFixed(4)}]`, tm.ordinal_mae.toFixed(4), `[${tm.bootstrap_95_ci.ordinal_mae.ci_95_low.toFixed(4)}, ${tm.bootstrap_95_ci.ordinal_mae.ci_95_high.toFixed(4)}]`],
                    ['Quadratic Weighted Kappa (QWK)', vm.qwk.toFixed(4), '—', tm.qwk.toFixed(4), '—'],
                    ['Off-by-≥2 Rate', `${vm.off_by_2_or_more_pct.toFixed(2)}%`, '—', `${tm.off_by_2_or_more_pct.toFixed(2)}%`, '—'],
                    ['Multiclass Log Loss', vm.multiclass_log_loss.toFixed(4), `[${vm.bootstrap_95_ci.multiclass_log_loss.ci_95_low.toFixed(4)}, ${vm.bootstrap_95_ci.multiclass_log_loss.ci_95_high.toFixed(4)}]`, tm.multiclass_log_loss.toFixed(4), `[${tm.bootstrap_95_ci.multiclass_log_loss.ci_95_low.toFixed(4)}, ${tm.bootstrap_95_ci.multiclass_log_loss.ci_95_high.toFixed(4)}]`],
                    ['Multiclass Brier Score', vm.multiclass_brier_score.toFixed(4), `[${vm.bootstrap_95_ci.multiclass_brier_score.ci_95_low.toFixed(4)}, ${vm.bootstrap_95_ci.multiclass_brier_score.ci_95_high.toFixed(4)}]`, tm.multiclass_brier_score.toFixed(4), `[${tm.bootstrap_95_ci.multiclass_brier_score.ci_95_low.toFixed(4)}, ${tm.bootstrap_95_ci.multiclass_brier_score.ci_95_high.toFixed(4)}]`],
                    ['ECE (10 bins)', vm.ece.toFixed(4), `[${vm.bootstrap_95_ci.ece.ci_95_low.toFixed(4)}, ${vm.bootstrap_95_ci.ece.ci_95_high.toFixed(4)}]`, tm.ece.toFixed(4), `[${tm.bootstrap_95_ci.ece.ci_95_low.toFixed(4)}, ${tm.bootstrap_95_ci.ece.ci_95_high.toFixed(4)}]`],
                  ].map(([m, v, vci, t, tci]) => (
                    <tr key={m}>
                      <td className="py-2 pr-4 font-medium text-slate-800 dark:text-slate-200">{m}</td>
                      <td className="py-2 px-3 text-right font-mono">{v}</td>
                      <td className="py-2 px-3 font-mono text-slate-500">{vci}</td>
                      <td className="py-2 px-3 text-right font-mono font-bold text-emerald-700 dark:text-emerald-400">{t}</td>
                      <td className="py-2 pl-3 font-mono text-slate-500">{tci}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* Hyperparameter Search Table */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Hyperparameter Search (6 Candidates on Validation Split)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-3">C</th>
                    <th className="py-2 px-3">class_weight</th>
                    <th className="py-2 px-3 text-right">Val Macro-F1</th>
                    <th className="py-2 px-3 text-right">Val Exact Acc</th>
                    <th className="py-2 px-3 text-right">Val MAE</th>
                    <th className="py-2 px-3 text-right">Val QWK</th>
                    <th className="py-2 px-3 text-right">Val LogLoss</th>
                    <th className="py-2 px-3 text-right">Val ECE</th>
                    <th className="py-2 px-3 text-right">n_iter_</th>
                    <th className="py-2 pl-3">Converged</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                  {data.hyperparameter_search.map((r) => {
                    const isSel = r.C === 1 && r.class_weight === 'None'
                    return (
                      <tr key={`${r.C}-${r.class_weight}`} className={isSel ? 'bg-emerald-500/10 font-semibold' : ''}>
                        <td className="py-2 pr-3 font-mono">{r.C}</td>
                        <td className="py-2 px-3 font-mono">{r.class_weight}</td>
                        <td className="py-2 px-3 text-right font-mono">{r.val_macro_f1.toFixed(4)}</td>
                        <td className="py-2 px-3 text-right font-mono">{(r.val_exact_accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 px-3 text-right font-mono">{r.val_mae.toFixed(4)}</td>
                        <td className="py-2 px-3 text-right font-mono">{r.val_qwk.toFixed(4)}</td>
                        <td className="py-2 px-3 text-right font-mono">{r.val_log_loss.toFixed(4)}</td>
                        <td className="py-2 px-3 text-right font-mono">{r.val_ece.toFixed(4)}</td>
                        <td className="py-2 px-3 text-right font-mono">{r.n_iter_}</td>
                        <td className="py-2 pl-3">
                          <Badge variant={r.converged ? 'emerald' : 'amber'}>
                            {r.converged ? 'Yes' : 'No (Warning)'}
                          </Badge>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* Per-Class Performance Chart + Table */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Grade Test Precision, Recall & F1 (%)</h3>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="grade" />
                    <YAxis domain={[0, 100]} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Precision" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Recall" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="F1" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Grade Test Breakdown (A+ through F)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2">Grade</th>
                      <th className="py-2 text-right">Support</th>
                      <th className="py-2 text-right">Predicted</th>
                      <th className="py-2 text-right">Precision</th>
                      <th className="py-2 text-right">Recall</th>
                      <th className="py-2 text-right">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                    {data.per_class_metrics.map((r) => (
                      <tr key={r.grade}>
                        <td className="py-2 font-bold">{r.display} <span className="text-slate-400 font-normal">({r.grade})</span></td>
                        <td className="py-2 text-right font-mono">{r.test_support.toLocaleString()}</td>
                        <td className="py-2 text-right font-mono">{r.test_predicted_count.toLocaleString()}</td>
                        <td className="py-2 text-right font-mono">{r.test_precision.toFixed(4)}</td>
                        <td className="py-2 text-right font-mono">{r.test_recall.toFixed(4)}</td>
                        <td className="py-2 text-right font-mono font-bold text-emerald-700 dark:text-emerald-400">{r.test_f1.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Confusion Matrices */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Card className="lg:col-span-2">
              <CardHeader className="flex-row items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 7×7 Confusion Matrix (True = Rows, Predicted = Cols)</h3>
                <button
                  type="button"
                  onClick={() => setCmNormalized((v) => !v)}
                  className="px-3 py-1 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                >
                  {cmNormalized ? 'Show Counts' : 'Show Row %'}
                </button>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      {SEVEN_GRADES.map((g) => (
                        <th key={g} className="py-1.5 px-2">{g}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {cm7.map((row, i) => {
                      const rowSum = row.reduce((a, b) => a + b, 0) || 1
                      return (
                        <tr key={SEVEN_GRADES[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                          <td className="py-2 text-left font-bold">{SEVEN_GRADES[i]}</td>
                          {row.map((val, j) => {
                            const frac = val / rowSum
                            const isDiag = i === j
                            return (
                              <td
                                key={j}
                                className={`py-2 px-2 rounded ${isDiag ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300' : frac > 0.15 ? 'bg-amber-500/10' : ''}`}
                              >
                                {cmNormalized ? `${(frac * 100).toFixed(1)}%` : val.toLocaleString()}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 3-Tier Confusion Matrix</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      <th className="py-1.5 px-2">Good</th>
                      <th className="py-1.5 px-2">Mid</th>
                      <th className="py-1.5 px-2">Bad</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cm3.map((row, i) => (
                      <tr key={THREE_TIERS[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                        <td className="py-2 text-left font-sans font-semibold">{THREE_TIERS[i]}</td>
                        {row.map((val, j) => (
                          <td key={j} className={`py-2 px-2 ${i === j ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300 rounded' : ''}`}>
                            {val.toLocaleString()}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Limitations */}
          <Card>
            <CardContent className="p-4 flex items-start gap-3 text-xs text-slate-600 dark:text-slate-300">
              <AlertTriangle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">Key Limitations</p>
                <p>84 identical-description groups with conflicting grades impose an ingredients-only ceiling · 69 provenance ties remain pending human review · Multilingual text (~85% FR, ~9% EN) handled natively via TF-IDF without translation · Strategy A guarantees 0 ingredient overlap (test_ingredient_unseen = full test set).</p>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {subTab === 'labse-coral' && (
        <div className="space-y-6">
          {/* Model Name Heading */}
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
            <div>
              <div className="flex flex-wrap items-center gap-2 mb-1">
                <Badge variant="info">{m2Data.experiment_id}</Badge>
                <Badge variant="emerald">{m2Data.split_strategy}</Badge>
                <Badge variant="info">
                  Selected: Dropout={m2Data.selected_config.selected_dropout}, w_coral={m2Data.selected_config.selected_w_coral}, T={m2Data.selected_config.selected_temperature.toFixed(4)}
                </Badge>
              </div>
              <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                {m2Data.model_name}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                {m2Data.architecture}
              </p>
            </div>
          </div>

          {/* KPI Strip (5-Seed Mean ± Std, Blend) */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              {
                label: 'Test Exact Acc (5-seed)',
                val: `${(m2Blend.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.exact_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m2Seed0.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m2Seed0.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Adj Acc (±1)',
                val: `${(m2Blend.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m2Blend.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m2Seed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_low * 100).toFixed(2)}%, ${(m2Seed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test 3-Tier Acc',
                val: `${(m2Blend.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.three_tier_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m2Seed0.bootstrap_95_ci.three_tier_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m2Seed0.bootstrap_95_ci.three_tier_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Macro-F1',
                val: `${m2Blend.macro_f1.mean.toFixed(4)} ± ${m2Blend.macro_f1.std.toFixed(4)}`,
                sub: `Seed-0 95% CI [${m2Seed0.bootstrap_95_ci.macro_f1.ci_95_low.toFixed(4)}, ${m2Seed0.bootstrap_95_ci.macro_f1.ci_95_high.toFixed(4)}]`,
              },
              {
                label: 'Test QWK / MAE',
                val: `${m2Blend.qwk.mean.toFixed(4)} ± ${m2Blend.qwk.std.toFixed(4)}`,
                sub: `MAE ${m2Blend.ordinal_mae.mean.toFixed(4)} · ≥2 err ${m2Blend.off_by_2_or_more_pct.mean.toFixed(2)}%`,
              },
              {
                label: 'Calibration (ECE)',
                val: `${m2Blend.ece.mean.toFixed(4)} ± ${m2Blend.ece.std.toFixed(4)}`,
                sub: `LogLoss ${m2Blend.multiclass_log_loss.mean.toFixed(4)} · Brier ${m2Blend.multiclass_brier_score.mean.toFixed(4)}`,
              },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{kpi.label}</p>
                  <p className="text-lg font-extrabold text-slate-900 dark:text-white mt-1">{kpi.val}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{kpi.sub}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* Embedding Cache & Split Verification */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <ShieldCheck className="h-5 w-5 text-emerald-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Split & Hash Verification</p>
                  <p className="text-slate-600 dark:text-slate-300">Train 31,850 · Val 6,826 · Test 6,826</p>
                  <p className="text-slate-500">0 empty ingredients · SHA-256 verified PASS</p>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <Cpu className="h-5 w-5 text-cyan-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Frozen LaBSE Embeddings (768-d)</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    Train {m2Data.embedding_manifests.train?.generation_duration_sec.toFixed(1)}s · Val {m2Data.embedding_manifests.validation?.generation_duration_sec.toFixed(1)}s · Test {m2Data.embedding_manifests.test?.generation_duration_sec.toFixed(1)}s
                  </p>
                  <p className="text-slate-500">max_seq_length=256 · L2-normalized on MPS</p>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <Layers className="h-5 w-5 text-violet-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Dual-Head Architecture</p>
                  <p className="text-slate-600 dark:text-slate-300">MLP 768 → 512 → 256 (ReLU + Dropout 0.2)</p>
                  <p className="text-slate-500">Blend: 0.1 CORAL + 0.9 Softmax (T={m2Data.selected_config.selected_temperature.toFixed(4)})</p>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* M1 vs M2 Comparison Table */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">M1 (TF-IDF + LogReg) vs. M2 Blend (Frozen LaBSE + MLP, 5-Seed) — Full Test (6,826 rows)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-4">Metric</th>
                    <th className="py-2 px-3 text-right">M1 (TF-IDF + LogReg)</th>
                    <th className="py-2 px-3 text-right">M2 Blend (5-seed)</th>
                    <th className="py-2 pl-3 text-right">Difference (M2 − M1)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                  {[
                    {
                      label: 'Exact Accuracy',
                      m1: `${(tm.exact_accuracy * 100).toFixed(2)}%`,
                      m2: `${(m2Blend.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.exact_accuracy.std * 100).toFixed(2)}%`,
                      diff: `${((m2Blend.exact_accuracy.mean - tm.exact_accuracy) * 100).toFixed(2)} pp`,
                      better: m2Blend.exact_accuracy.mean > tm.exact_accuracy,
                    },
                    {
                      label: 'Adjacent Accuracy (±1)',
                      m1: `${(tm.adjacent_accuracy_pm1 * 100).toFixed(2)}%`,
                      m2: `${(m2Blend.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m2Blend.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`,
                      diff: `+${((m2Blend.adjacent_accuracy_pm1.mean - tm.adjacent_accuracy_pm1) * 100).toFixed(2)} pp`,
                      better: m2Blend.adjacent_accuracy_pm1.mean > tm.adjacent_accuracy_pm1,
                    },
                    {
                      label: 'Three-Tier Accuracy',
                      m1: `${(tm.three_tier_accuracy * 100).toFixed(2)}%`,
                      m2: `${(m2Blend.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.three_tier_accuracy.std * 100).toFixed(2)}%`,
                      diff: `${m2Blend.three_tier_accuracy.mean >= tm.three_tier_accuracy ? '+' : ''}${((m2Blend.three_tier_accuracy.mean - tm.three_tier_accuracy) * 100).toFixed(2)} pp`,
                      better: m2Blend.three_tier_accuracy.mean >= tm.three_tier_accuracy,
                    },
                    {
                      label: 'Macro-F1',
                      m1: tm.macro_f1.toFixed(4),
                      m2: `${m2Blend.macro_f1.mean.toFixed(4)} ± ${m2Blend.macro_f1.std.toFixed(4)}`,
                      diff: (m2Blend.macro_f1.mean - tm.macro_f1).toFixed(4),
                      better: m2Blend.macro_f1.mean > tm.macro_f1,
                    },
                    {
                      label: 'Ordinal MAE (lower better)',
                      m1: tm.ordinal_mae.toFixed(4),
                      m2: `${m2Blend.ordinal_mae.mean.toFixed(4)} ± ${m2Blend.ordinal_mae.std.toFixed(4)}`,
                      diff: (m2Blend.ordinal_mae.mean - tm.ordinal_mae).toFixed(4),
                      better: m2Blend.ordinal_mae.mean < tm.ordinal_mae,
                    },
                    {
                      label: 'Quadratic Weighted Kappa (QWK)',
                      m1: tm.qwk.toFixed(4),
                      m2: `${m2Blend.qwk.mean.toFixed(4)} ± ${m2Blend.qwk.std.toFixed(4)}`,
                      diff: `+${(m2Blend.qwk.mean - tm.qwk).toFixed(4)}`,
                      better: m2Blend.qwk.mean > tm.qwk,
                    },
                    {
                      label: 'Multiclass Log Loss (lower better)',
                      m1: tm.multiclass_log_loss.toFixed(4),
                      m2: `${m2Blend.multiclass_log_loss.mean.toFixed(4)} ± ${m2Blend.multiclass_log_loss.std.toFixed(4)}`,
                      diff: `+${(m2Blend.multiclass_log_loss.mean - tm.multiclass_log_loss).toFixed(4)}`,
                      better: m2Blend.multiclass_log_loss.mean < tm.multiclass_log_loss,
                    },
                    {
                      label: 'Multiclass Brier Score (lower better)',
                      m1: tm.multiclass_brier_score.toFixed(4),
                      m2: `${m2Blend.multiclass_brier_score.mean.toFixed(4)} ± ${m2Blend.multiclass_brier_score.std.toFixed(4)}`,
                      diff: `+${(m2Blend.multiclass_brier_score.mean - tm.multiclass_brier_score).toFixed(4)}`,
                      better: m2Blend.multiclass_brier_score.mean < tm.multiclass_brier_score,
                    },
                    {
                      label: 'ECE (10 bins, lower better)',
                      m1: tm.ece.toFixed(4),
                      m2: `${m2Blend.ece.mean.toFixed(4)} ± ${m2Blend.ece.std.toFixed(4)}`,
                      diff: `+${(m2Blend.ece.mean - tm.ece).toFixed(4)}`,
                      better: m2Blend.ece.mean < tm.ece,
                    },
                  ].map((row) => (
                    <tr key={row.label}>
                      <td className="py-2 pr-4 font-medium text-slate-800 dark:text-slate-200">{row.label}</td>
                      <td className="py-2 px-3 text-right font-mono">{row.m1}</td>
                      <td className="py-2 px-3 text-right font-mono font-semibold text-slate-900 dark:text-white">{row.m2}</td>
                      <td className={`py-2 pl-3 text-right font-mono font-bold ${row.better ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400'}`}>
                        {row.diff}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* CORAL-only vs Softmax-only vs Blend (5-seed Test) */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Five-Seed Test Summary: CORAL-Only vs. Softmax-Only vs. Blend</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-4">Metric</th>
                    <th className="py-2 px-3 text-right">CORAL-only (5-seed)</th>
                    <th className="py-2 px-3 text-right">Softmax-only (5-seed)</th>
                    <th className="py-2 pl-3 text-right">Blend (5-seed)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                  {[
                    ['Exact Accuracy', `${(m2Coral.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m2Coral.exact_accuracy.std * 100).toFixed(2)}%`, `${(m2Softmax.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m2Softmax.exact_accuracy.std * 100).toFixed(2)}%`, `${(m2Blend.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.exact_accuracy.std * 100).toFixed(2)}%`],
                    ['Adjacent Accuracy (±1)', `${(m2Coral.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m2Coral.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, `${(m2Softmax.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m2Softmax.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, `${(m2Blend.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m2Blend.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`],
                    ['Three-Tier Accuracy', `${(m2Coral.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m2Coral.three_tier_accuracy.std * 100).toFixed(2)}%`, `${(m2Softmax.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m2Softmax.three_tier_accuracy.std * 100).toFixed(2)}%`, `${(m2Blend.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.three_tier_accuracy.std * 100).toFixed(2)}%`],
                    ['Macro-F1', `${m2Coral.macro_f1.mean.toFixed(4)} ± ${m2Coral.macro_f1.std.toFixed(4)}`, `${m2Softmax.macro_f1.mean.toFixed(4)} ± ${m2Softmax.macro_f1.std.toFixed(4)}`, `${m2Blend.macro_f1.mean.toFixed(4)} ± ${m2Blend.macro_f1.std.toFixed(4)}`],
                    ['Ordinal MAE', `${m2Coral.ordinal_mae.mean.toFixed(4)} ± ${m2Coral.ordinal_mae.std.toFixed(4)}`, `${m2Softmax.ordinal_mae.mean.toFixed(4)} ± ${m2Softmax.ordinal_mae.std.toFixed(4)}`, `${m2Blend.ordinal_mae.mean.toFixed(4)} ± ${m2Blend.ordinal_mae.std.toFixed(4)}`],
                    ['QWK', `${m2Coral.qwk.mean.toFixed(4)} ± ${m2Coral.qwk.std.toFixed(4)}`, `${m2Softmax.qwk.mean.toFixed(4)} ± ${m2Softmax.qwk.std.toFixed(4)}`, `${m2Blend.qwk.mean.toFixed(4)} ± ${m2Blend.qwk.std.toFixed(4)}`],
                    ['Off-by-≥2 Rate', `${m2Coral.off_by_2_or_more_pct.mean.toFixed(2)}% ± ${m2Coral.off_by_2_or_more_pct.std.toFixed(2)}%`, `${m2Softmax.off_by_2_or_more_pct.mean.toFixed(2)}% ± ${m2Softmax.off_by_2_or_more_pct.std.toFixed(2)}%`, `${m2Blend.off_by_2_or_more_pct.mean.toFixed(2)}% ± ${m2Blend.off_by_2_or_more_pct.std.toFixed(2)}%`],
                    ['Multiclass Log Loss', `${m2Coral.multiclass_log_loss.mean.toFixed(4)} ± ${m2Coral.multiclass_log_loss.std.toFixed(4)}`, `${m2Softmax.multiclass_log_loss.mean.toFixed(4)} ± ${m2Softmax.multiclass_log_loss.std.toFixed(4)}`, `${m2Blend.multiclass_log_loss.mean.toFixed(4)} ± ${m2Blend.multiclass_log_loss.std.toFixed(4)}`],
                    ['ECE (10 bins)', `${m2Coral.ece.mean.toFixed(4)} ± ${m2Coral.ece.std.toFixed(4)}`, `${m2Softmax.ece.mean.toFixed(4)} ± ${m2Softmax.ece.std.toFixed(4)}`, `${m2Blend.ece.mean.toFixed(4)} ± ${m2Blend.ece.std.toFixed(4)}`],
                  ].map(([m, c, s, b]) => (
                    <tr key={m}>
                      <td className="py-2 pr-4 font-medium text-slate-800 dark:text-slate-200">{m}</td>
                      <td className="py-2 px-3 text-right font-mono">{c}</td>
                      <td className="py-2 px-3 text-right font-mono">{s}</td>
                      <td className="py-2 pl-3 text-right font-mono font-bold text-cyan-700 dark:text-cyan-400">{b}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* Dropout Selection & 5-Seed Training Log */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Dropout Selection & Validation-Tuned Blend</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Dropout</th>
                      <th className="py-2 px-2 text-right">Best Ep</th>
                      <th className="py-2 px-2 text-right">Val Loss</th>
                      <th className="py-2 px-2 text-right">w_coral / T</th>
                      <th className="py-2 px-2 text-right">Blend F1</th>
                      <th className="py-2 pl-2 text-right">Blend MAE</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                    {m2Data.dropout_selection.map((r) => {
                      const isSel = r.dropout === m2Data.selected_config.selected_dropout
                      return (
                        <tr key={r.dropout} className={isSel ? 'bg-cyan-500/10 font-semibold' : ''}>
                          <td className="py-2 pr-2 font-mono">{r.dropout} {isSel && <Badge variant="info">Selected</Badge>}</td>
                          <td className="py-2 px-2 text-right font-mono">{r.best_epoch}</td>
                          <td className="py-2 px-2 text-right font-mono">{r.best_val_loss.toFixed(4)}</td>
                          <td className="py-2 px-2 text-right font-mono">{r.selected_w_coral} / {r.selected_temperature.toFixed(4)}</td>
                          <td className="py-2 px-2 text-right font-mono">{r.val_blend_macro_f1.toFixed(4)}</td>
                          <td className="py-2 pl-2 text-right font-mono">{r.val_blend_mae.toFixed(4)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Seed Training Log (Seeds 0–4, Dropout=0.2)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Seed</th>
                      <th className="py-2 px-2 text-right">Best Ep</th>
                      <th className="py-2 px-2 text-right">Val Loss</th>
                      <th className="py-2 px-2 text-right">Duration</th>
                      <th className="py-2 px-2 text-right">Test Acc</th>
                      <th className="py-2 pl-2 text-right">Test Macro-F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                    {m2Data.five_seed_runs.map((r) => (
                      <tr key={r.seed}>
                        <td className="py-2 pr-2 font-mono font-bold">{r.seed}</td>
                        <td className="py-2 px-2 text-right font-mono">{r.best_epoch} / {r.stopped_epoch}</td>
                        <td className="py-2 px-2 text-right font-mono">{r.best_val_loss.toFixed(4)}</td>
                        <td className="py-2 px-2 text-right font-mono">{r.training_duration_sec.toFixed(2)}s</td>
                        <td className="py-2 px-2 text-right font-mono">{(r.test_blend_acc * 100).toFixed(2)}%</td>
                        <td className="py-2 pl-2 text-right font-mono font-semibold">{r.test_blend_macro_f1.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Per-Grade Chart + Table */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Grade Test Precision, Recall & 5-Seed F1 (%)</h3>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={m2ChartData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="grade" />
                    <YAxis domain={[0, 100]} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Precision" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Recall" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="F1 (5-seed)" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Grade Test Breakdown (Blend, Seed 0 + 5-Seed F1)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2">Grade</th>
                      <th className="py-2 text-right">Support</th>
                      <th className="py-2 text-right">Seed-0 P</th>
                      <th className="py-2 text-right">Seed-0 R</th>
                      <th className="py-2 text-right">Seed-0 F1</th>
                      <th className="py-2 text-right">5-Seed F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                    {m2BlendPerClass.map((r) => (
                      <tr key={r.grade}>
                        <td className="py-2 font-bold">{r.display} <span className="text-slate-400 font-normal">({r.grade})</span></td>
                        <td className="py-2 text-right font-mono">{r.support.toLocaleString()}</td>
                        <td className="py-2 text-right font-mono">{r.test_seed0_precision.toFixed(4)}</td>
                        <td className="py-2 text-right font-mono">{r.test_seed0_recall.toFixed(4)}</td>
                        <td className="py-2 text-right font-mono">{r.test_seed0_f1.toFixed(4)}</td>
                        <td className="py-2 text-right font-mono font-bold text-cyan-700 dark:text-cyan-400">
                          {r.test_5seed_f1_mean.toFixed(4)} ± {r.test_5seed_f1_std.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Confusion Matrices (Seed 0 Blend) */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Card className="lg:col-span-2">
              <CardHeader className="flex-row items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 7×7 Confusion Matrix (Blend Seed 0: True = Rows, Pred = Cols)</h3>
                <button
                  type="button"
                  onClick={() => setCmNormalized((v) => !v)}
                  className="px-3 py-1 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                >
                  {cmNormalized ? 'Show Counts' : 'Show Row %'}
                </button>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      {SEVEN_GRADES.map((g) => (
                        <th key={g} className="py-1.5 px-2">{g}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {m2Seed0.confusion_matrix_7class_counts.map((row, i) => {
                      const rowSum = row.reduce((a, b) => a + b, 0) || 1
                      return (
                        <tr key={SEVEN_GRADES[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                          <td className="py-2 text-left font-bold">{SEVEN_GRADES[i]}</td>
                          {row.map((val, j) => {
                            const frac = val / rowSum
                            const isDiag = i === j
                            return (
                              <td
                                key={j}
                                className={`py-2 px-2 rounded ${isDiag ? 'bg-cyan-500/20 font-bold text-cyan-700 dark:text-cyan-300' : frac > 0.15 ? 'bg-amber-500/10' : ''}`}
                              >
                                {cmNormalized ? `${(frac * 100).toFixed(1)}%` : val.toLocaleString()}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 3-Tier Confusion Matrix (Blend Seed 0)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      <th className="py-1.5 px-2">Good</th>
                      <th className="py-1.5 px-2">Mid</th>
                      <th className="py-1.5 px-2">Bad</th>
                    </tr>
                  </thead>
                  <tbody>
                    {m2Seed0.confusion_matrix_3tier_counts.map((row, i) => (
                      <tr key={THREE_TIERS[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                        <td className="py-2 text-left font-sans font-semibold">{THREE_TIERS[i]}</td>
                        {row.map((val, j) => (
                          <td key={j} className={`py-2 px-2 ${i === j ? 'bg-cyan-500/20 font-bold text-cyan-700 dark:text-cyan-300 rounded' : ''}`}>
                            {val.toLocaleString()}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Limitations */}
          <Card>
            <CardContent className="p-4 flex items-start gap-3 text-xs text-slate-600 dark:text-slate-300">
              <AlertTriangle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">Key Limitations & Takeaways</p>
                <p>M2 improves ordinal alignment over M1 (+2.21 pp Adjacent ±1, +0.0149 QWK, -0.0067 MAE) using dense multilingual LaBSE embeddings, while M1 retains higher exact accuracy (+3.13 pp) from explicit lexical TF-IDF matching · 84 identical-description groups with conflicting grades and 69 provenance ties remain pending · Strategy A guarantees 0 ingredient overlap.</p>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {subTab === 'xgboost-baseline' && (
        <div className="space-y-6">
          {/* Model Name Heading */}
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
            <div>
              <div className="flex flex-wrap items-center gap-2 mb-1">
                <Badge variant="emerald">{m3Data.experiment_id}</Badge>
                <Badge variant="info">{m3Data.split_strategy}</Badge>
                <Badge variant="emerald">
                  XGBoost {m3Data.xgboost_version} · n_estimators={m3Data.seed0_selection.best_n_estimators_frozen} (Seed-0 early stop)
                </Badge>
              </div>
              <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                {m3Data.model_name}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                {m3Data.architecture}
              </p>
            </div>
          </div>

          {/* KPI Strip (5-Seed Mean ± Std, Seed-0 95% CI) */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              {
                label: 'Test Exact Acc (5-seed)',
                val: `${(m3Sum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m3Sum.exact_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m3Seed0.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m3Seed0.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Adj Acc (±1)',
                val: `${(m3Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m3Sum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m3Seed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_low * 100).toFixed(2)}%, ${(m3Seed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test 3-Tier Acc',
                val: `${(m3Sum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m3Sum.three_tier_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m3Seed0.bootstrap_95_ci.three_tier_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m3Seed0.bootstrap_95_ci.three_tier_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Macro-F1',
                val: `${m3Sum.macro_f1.mean.toFixed(4)} ± ${m3Sum.macro_f1.std.toFixed(4)}`,
                sub: `Seed-0 95% CI [${m3Seed0.bootstrap_95_ci.macro_f1.ci_95_low.toFixed(4)}, ${m3Seed0.bootstrap_95_ci.macro_f1.ci_95_high.toFixed(4)}]`,
              },
              {
                label: 'Test QWK / MAE',
                val: `${m3Sum.qwk.mean.toFixed(4)} ± ${m3Sum.qwk.std.toFixed(4)}`,
                sub: `MAE ${m3Sum.ordinal_mae.mean.toFixed(4)} · ≥2 err ${m3Sum.off_by_2_or_more_pct.mean.toFixed(2)}%`,
              },
              {
                label: 'Calibration (ECE)',
                val: `${m3Sum.ece.mean.toFixed(4)} ± ${m3Sum.ece.std.toFixed(4)}`,
                sub: `LogLoss ${m3Sum.multiclass_log_loss.mean.toFixed(4)} · Brier ${m3Sum.multiclass_brier_score.mean.toFixed(4)}`,
              },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{kpi.label}</p>
                  <p className="text-lg font-extrabold text-slate-900 dark:text-white mt-1">{kpi.val}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{kpi.sub}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* Verification & Protocol Row */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <ShieldCheck className="h-5 w-5 text-emerald-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Split & Hash Verification</p>
                  <p className="text-slate-600 dark:text-slate-300">Train 31,850 · Val 6,826 · Test 6,826</p>
                  <p className="text-slate-500">0 empty ingredients · SHA-256 verified PASS</p>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <Layers className="h-5 w-5 text-cyan-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Capped TF-IDF (30,000 Sparse)</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    Word (1,2): {m3Data.vectorization.word_vocab_size.toLocaleString()} · Char (3,5): {m3Data.vectorization.char_vocab_size.toLocaleString()}
                  </p>
                  <p className="text-slate-500">Extraction: {m3Data.timings_sec.vectorization_sec.toFixed(2)}s · Peak RSS: {m3Data.peak_rss_mb.toFixed(0)} MB</p>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <CheckCircle2 className="h-5 w-5 text-emerald-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Seed-0 Early Stop → 5-Seed Fixed</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    best_iteration={m3Data.seed0_selection.best_iteration_0_indexed} (n_estimators={m3Data.seed0_selection.best_n_estimators_frozen}) in {m3Data.seed0_selection.seed0_selection_train_sec.toFixed(1)}s
                  </p>
                  <p className="text-slate-500">5-seed total fit: {m3Data.timings_sec.five_seed_total_sec.toFixed(1)}s (no early stop on 0–4)</p>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* M1 vs M2 vs M3 Comparison */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">E1 Benchmark Comparison: M1 vs. M2 (Blend) vs. M3 (XGBoostBaseline)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-4">Test Metric (6,826 rows)</th>
                    <th className="py-2 px-3 text-right">M1 TF-IDF+LogReg (Seed 0)</th>
                    <th className="py-2 px-3 text-right">M2 LaBSE Blend (5-Seed)</th>
                    <th className="py-2 pl-3 text-right">M3 XGBoostBaseline (5-Seed)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                  {[
                    ['Exact Accuracy', `${(tm.exact_accuracy * 100).toFixed(2)}%`, `${(m2Blend.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.exact_accuracy.std * 100).toFixed(2)}%`, `${(m3Sum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m3Sum.exact_accuracy.std * 100).toFixed(2)}%`],
                    ['Adjacent Accuracy (±1)', `${(tm.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, `${(m2Blend.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m2Blend.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, `${(m3Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m3Sum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`],
                    ['Three-Tier Accuracy', `${(tm.three_tier_accuracy * 100).toFixed(2)}%`, `${(m2Blend.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.three_tier_accuracy.std * 100).toFixed(2)}%`, `${(m3Sum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m3Sum.three_tier_accuracy.std * 100).toFixed(2)}%`],
                    ['Macro-F1', tm.macro_f1.toFixed(4), `${m2Blend.macro_f1.mean.toFixed(4)} ± ${m2Blend.macro_f1.std.toFixed(4)}`, `${m3Sum.macro_f1.mean.toFixed(4)} ± ${m3Sum.macro_f1.std.toFixed(4)}`],
                    ['Ordinal MAE', tm.ordinal_mae.toFixed(4), `${m2Blend.ordinal_mae.mean.toFixed(4)} ± ${m2Blend.ordinal_mae.std.toFixed(4)}`, `${m3Sum.ordinal_mae.mean.toFixed(4)} ± ${m3Sum.ordinal_mae.std.toFixed(4)}`],
                    ['QWK', tm.qwk.toFixed(4), `${m2Blend.qwk.mean.toFixed(4)} ± ${m2Blend.qwk.std.toFixed(4)}`, `${m3Sum.qwk.mean.toFixed(4)} ± ${m3Sum.qwk.std.toFixed(4)}`],
                    ['Log Loss', tm.multiclass_log_loss.toFixed(4), `${m2Blend.multiclass_log_loss.mean.toFixed(4)} ± ${m2Blend.multiclass_log_loss.std.toFixed(4)}`, `${m3Sum.multiclass_log_loss.mean.toFixed(4)} ± ${m3Sum.multiclass_log_loss.std.toFixed(4)}`],
                    ['Brier Score', tm.multiclass_brier_score.toFixed(4), `${m2Blend.multiclass_brier_score.mean.toFixed(4)} ± ${m2Blend.multiclass_brier_score.std.toFixed(4)}`, `${m3Sum.multiclass_brier_score.mean.toFixed(4)} ± ${m3Sum.multiclass_brier_score.std.toFixed(4)}`],
                    ['ECE (10-bin)', tm.ece.toFixed(4), `${m2Blend.ece.mean.toFixed(4)} ± ${m2Blend.ece.std.toFixed(4)}`, `${m3Sum.ece.mean.toFixed(4)} ± ${m3Sum.ece.std.toFixed(4)}`],
                  ].map(([metric, m1v, m2v, m3v]) => (
                    <tr key={metric}>
                      <td className="py-2 pr-4 font-sans font-semibold text-slate-800 dark:text-slate-200">{metric}</td>
                      <td className="py-2 px-3 text-right">{m1v}</td>
                      <td className="py-2 px-3 text-right">{m2v}</td>
                      <td className="py-2 pl-3 text-right font-bold text-emerald-600 dark:text-emerald-400">{m3v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* Per-Seed Runs + Per-Class Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Five-Seed Evaluation (Fixed n_estimators={m3Data.seed0_selection.best_n_estimators_frozen})</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-3">Seed</th>
                      <th className="py-2 px-2 text-right">Fit (s)</th>
                      <th className="py-2 px-2 text-right">Test Acc</th>
                      <th className="py-2 px-2 text-right">Macro-F1</th>
                      <th className="py-2 px-2 text-right">QWK</th>
                      <th className="py-2 pl-2 text-right">LogLoss</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m3Data.five_seed_runs.map((r) => (
                      <tr key={r.seed}>
                        <td className="py-2 pr-3 font-bold">Seed {r.seed}</td>
                        <td className="py-2 px-2 text-right">{r.fit_sec.toFixed(1)}s</td>
                        <td className="py-2 px-2 text-right">{(r.test_exact_accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 px-2 text-right">{r.test_macro_f1.toFixed(4)}</td>
                        <td className="py-2 px-2 text-right">{r.test_qwk.toFixed(4)}</td>
                        <td className="py-2 pl-2 text-right">{r.test_multiclass_log_loss.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Precision, Recall & F1 (Seed 0 Test, %)</h3>
              </CardHeader>
              <CardContent>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={m3ChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="grade" tick={{ fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Precision" fill="#10b981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Recall" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="F1" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Per-Class Table & Top Gain Features */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Test Metrics (Seed 0, Support = 6,826)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-3">Grade</th>
                      <th className="py-2 px-2 text-right">Support</th>
                      <th className="py-2 px-2 text-right">Pred</th>
                      <th className="py-2 px-2 text-right">Precision</th>
                      <th className="py-2 px-2 text-right">Recall</th>
                      <th className="py-2 pl-2 text-right">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m3Data.per_class_metrics.map((r) => (
                      <tr key={r.grade}>
                        <td className="py-2 pr-3 font-sans font-bold">{r.display}</td>
                        <td className="py-2 px-2 text-right">{r.support.toLocaleString()}</td>
                        <td className="py-2 px-2 text-right">{r.predicted_count.toLocaleString()}</td>
                        <td className="py-2 px-2 text-right">{r.precision.toFixed(4)}</td>
                        <td className="py-2 px-2 text-right">{r.recall.toFixed(4)}</td>
                        <td className="py-2 pl-2 text-right font-bold">{r.f1.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Top Gain-Importance TF-IDF Features (Seed 0, Descriptive)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto max-h-80">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">#</th>
                      <th className="py-2 px-2">Type</th>
                      <th className="py-2 px-2">Token / N-gram</th>
                      <th className="py-2 pl-2 text-right">Gain</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m3Data.top30_gain_features.slice(0, 15).map((f) => (
                      <tr key={f.rank}>
                        <td className="py-1.5 pr-2 text-slate-500">{f.rank}</td>
                        <td className="py-1.5 px-2">
                          <Badge variant={f.feature_type === 'word' ? 'info' : 'emerald'}>{f.feature_type}</Badge>
                        </td>
                        <td className="py-1.5 px-2">{JSON.stringify(f.feature_text)}</td>
                        <td className="py-1.5 pl-2 text-right">{f.gain_importance.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Confusion Matrices */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Card className="lg:col-span-2">
              <CardHeader className="flex-row items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 7×7 Confusion Matrix (Seed 0: True = Rows, Pred = Cols)</h3>
                <button
                  type="button"
                  onClick={() => setCmNormalized((v) => !v)}
                  className="px-3 py-1 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                >
                  {cmNormalized ? 'Show Counts' : 'Show Row %'}
                </button>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      {SEVEN_GRADES.map((g) => (
                        <th key={g} className="py-1.5 px-2">{g}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {m3Seed0.confusion_matrix_7class_counts.map((row, i) => {
                      const rowSum = row.reduce((a, b) => a + b, 0) || 1
                      return (
                        <tr key={SEVEN_GRADES[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                          <td className="py-2 text-left font-bold">{SEVEN_GRADES[i]}</td>
                          {row.map((val, j) => {
                            const frac = val / rowSum
                            const isDiag = i === j
                            return (
                              <td
                                key={j}
                                className={`py-2 px-2 rounded ${isDiag ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300' : frac > 0.15 ? 'bg-amber-500/10' : ''}`}
                              >
                                {cmNormalized ? `${(frac * 100).toFixed(1)}%` : val.toLocaleString()}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 3-Tier Confusion Matrix (Seed 0)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      <th className="py-1.5 px-2">Good</th>
                      <th className="py-1.5 px-2">Mid</th>
                      <th className="py-1.5 px-2">Bad</th>
                    </tr>
                  </thead>
                  <tbody>
                    {m3Seed0.confusion_matrix_3tier_counts.map((row, i) => (
                      <tr key={THREE_TIERS[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                        <td className="py-2 text-left font-sans font-semibold">{THREE_TIERS[i]}</td>
                        {row.map((val, j) => (
                          <td key={j} className={`py-2 px-2 ${i === j ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300 rounded' : ''}`}>
                            {val.toLocaleString()}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Limitations */}
          <Card>
            <CardContent className="p-4 flex items-start gap-3 text-xs text-slate-600 dark:text-slate-300">
              <AlertTriangle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">Key Limitations & Scope Notice</p>
                <p>Predicts existing Open Food Facts Eco-Grade labels from ingredient text only (does not independently calculate lifecycle environmental impact) · Uses capped 15,000 word + 15,000 char TF-IDF features (vs. M1&apos;s 136,962) · Outperforms M2 Blend on Exact Accuracy (+1.96 pp) and Macro-F1 (+0.0175), while trailing M1 (-1.16 pp Exact Acc) and showing higher ECE (0.0837 vs. 0.0238).</p>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {subTab === 'ordinal-xgboost' && (
        <div className="space-y-6">
          {/* Model Name Heading */}
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
            <div>
              <div className="flex flex-wrap items-center gap-2 mb-1">
                <Badge variant="emerald">{m3bData.experiment_id}</Badge>
                <Badge variant="info">{m3bData.split_strategy}</Badge>
                <Badge variant="emerald">
                  6 Binary Thresholds · PAVA Monotonicity · n_estimators={m3bData.best_n_estimators_by_threshold[0]}
                </Badge>
              </div>
              <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                {m3bData.model_name}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                {m3bData.architecture}
              </p>
            </div>
          </div>

          {/* KPI Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              {
                label: 'Test Exact Acc (5-seed)',
                val: `${(m3bSum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m3bSum.exact_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m3bSeed0.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m3bSeed0.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Adj Acc (±1)',
                val: `${(m3bSum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m3bSum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m3bSeed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_low * 100).toFixed(2)}%, ${(m3bSeed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test 3-Tier Acc',
                val: `${(m3bSum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m3bSum.three_tier_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m3bSeed0.bootstrap_95_ci.three_tier_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m3bSeed0.bootstrap_95_ci.three_tier_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Macro-F1',
                val: `${m3bSum.macro_f1.mean.toFixed(4)} ± ${m3bSum.macro_f1.std.toFixed(4)}`,
                sub: `Seed-0 95% CI [${m3bSeed0.bootstrap_95_ci.macro_f1.ci_95_low.toFixed(4)}, ${m3bSeed0.bootstrap_95_ci.macro_f1.ci_95_high.toFixed(4)}]`,
              },
              {
                label: 'Test QWK / MAE',
                val: `${m3bSum.qwk.mean.toFixed(4)} ± ${m3bSum.qwk.std.toFixed(4)}`,
                sub: `MAE ${m3bSum.ordinal_mae.mean.toFixed(4)} · ≥2 err ${m3bSum.off_by_2_or_more_pct.mean.toFixed(2)}%`,
              },
              {
                label: 'Calibration (ECE)',
                val: `${m3bSum.ece.mean.toFixed(4)} ± ${m3bSum.ece.std.toFixed(4)}`,
                sub: `LogLoss ${m3bSum.multiclass_log_loss.mean.toFixed(4)} · Brier ${m3bSum.multiclass_brier_score.mean.toFixed(4)}`,
              },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{kpi.label}</p>
                  <p className="text-lg font-extrabold text-slate-900 dark:text-white mt-1">{kpi.val}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{kpi.sub}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* 4-Model E1 Comparison Table */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">E1 Full Comparison: M1 vs. M2 (Blend) vs. XGBoostBaseline vs. M3b (Ordinal XGBoost)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-4">Test Metric (6,826 rows)</th>
                    <th className="py-2 px-3 text-right">M1 (Seed 0)</th>
                    <th className="py-2 px-3 text-right">M2 Blend (5-Seed)</th>
                    <th className="py-2 px-3 text-right">XGBoostBaseline (5-Seed)</th>
                    <th className="py-2 pl-3 text-right">M3b Ordinal XGB (5-Seed)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                  {[
                    ['Exact Accuracy', `${(tm.exact_accuracy * 100).toFixed(2)}%`, `${(m2Blend.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.exact_accuracy.std * 100).toFixed(2)}%`, `${(m3Sum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m3Sum.exact_accuracy.std * 100).toFixed(2)}%`, `${(m3bSum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m3bSum.exact_accuracy.std * 100).toFixed(2)}%`],
                    ['Adjacent Accuracy (±1)', `${(tm.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, `${(m2Blend.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m2Blend.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, `${(m3Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m3Sum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, `${(m3bSum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m3bSum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`],
                    ['Three-Tier Accuracy', `${(tm.three_tier_accuracy * 100).toFixed(2)}%`, `${(m2Blend.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.three_tier_accuracy.std * 100).toFixed(2)}%`, `${(m3Sum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m3Sum.three_tier_accuracy.std * 100).toFixed(2)}%`, `${(m3bSum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m3bSum.three_tier_accuracy.std * 100).toFixed(2)}%`],
                    ['Macro-F1', tm.macro_f1.toFixed(4), `${m2Blend.macro_f1.mean.toFixed(4)} ± ${m2Blend.macro_f1.std.toFixed(4)}`, `${m3Sum.macro_f1.mean.toFixed(4)} ± ${m3Sum.macro_f1.std.toFixed(4)}`, `${m3bSum.macro_f1.mean.toFixed(4)} ± ${m3bSum.macro_f1.std.toFixed(4)}`],
                    ['Ordinal MAE', tm.ordinal_mae.toFixed(4), `${m2Blend.ordinal_mae.mean.toFixed(4)} ± ${m2Blend.ordinal_mae.std.toFixed(4)}`, `${m3Sum.ordinal_mae.mean.toFixed(4)} ± ${m3Sum.ordinal_mae.std.toFixed(4)}`, `${m3bSum.ordinal_mae.mean.toFixed(4)} ± ${m3bSum.ordinal_mae.std.toFixed(4)}`],
                    ['QWK', tm.qwk.toFixed(4), `${m2Blend.qwk.mean.toFixed(4)} ± ${m2Blend.qwk.std.toFixed(4)}`, `${m3Sum.qwk.mean.toFixed(4)} ± ${m3Sum.qwk.std.toFixed(4)}`, `${m3bSum.qwk.mean.toFixed(4)} ± ${m3bSum.qwk.std.toFixed(4)}`],
                    ['Off-by-≥2 Rate', `${tm.off_by_2_or_more_pct.toFixed(2)}%`, `${m2Blend.off_by_2_or_more_pct.mean.toFixed(2)}% ± ${m2Blend.off_by_2_or_more_pct.std.toFixed(2)}%`, `${m3Sum.off_by_2_or_more_pct.mean.toFixed(2)}% ± ${m3Sum.off_by_2_or_more_pct.std.toFixed(2)}%`, `${m3bSum.off_by_2_or_more_pct.mean.toFixed(2)}% ± ${m3bSum.off_by_2_or_more_pct.std.toFixed(2)}%`],
                    ['Log Loss', tm.multiclass_log_loss.toFixed(4), `${m2Blend.multiclass_log_loss.mean.toFixed(4)} ± ${m2Blend.multiclass_log_loss.std.toFixed(4)}`, `${m3Sum.multiclass_log_loss.mean.toFixed(4)} ± ${m3Sum.multiclass_log_loss.std.toFixed(4)}`, `${m3bSum.multiclass_log_loss.mean.toFixed(4)} ± ${m3bSum.multiclass_log_loss.std.toFixed(4)}`],
                    ['Brier Score', tm.multiclass_brier_score.toFixed(4), `${m2Blend.multiclass_brier_score.mean.toFixed(4)} ± ${m2Blend.multiclass_brier_score.std.toFixed(4)}`, `${m3Sum.multiclass_brier_score.mean.toFixed(4)} ± ${m3Sum.multiclass_brier_score.std.toFixed(4)}`, `${m3bSum.multiclass_brier_score.mean.toFixed(4)} ± ${m3bSum.multiclass_brier_score.std.toFixed(4)}`],
                    ['ECE (10-bin)', tm.ece.toFixed(4), `${m2Blend.ece.mean.toFixed(4)} ± ${m2Blend.ece.std.toFixed(4)}`, `${m3Sum.ece.mean.toFixed(4)} ± ${m3Sum.ece.std.toFixed(4)}`, `${m3bSum.ece.mean.toFixed(4)} ± ${m3bSum.ece.std.toFixed(4)}`],
                  ].map(([metric, m1v, m2v, m3v, m3bv]) => (
                    <tr key={metric}>
                      <td className="py-2 pr-4 font-sans font-semibold text-slate-800 dark:text-slate-200">{metric}</td>
                      <td className="py-2 px-3 text-right">{m1v}</td>
                      <td className="py-2 px-3 text-right">{m2v}</td>
                      <td className="py-2 px-3 text-right">{m3v}</td>
                      <td className="py-2 pl-3 text-right font-bold text-emerald-600 dark:text-emerald-400">{m3bv}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* 6 Binary Threshold Metrics + 5-Seed Table */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Six Cumulative Threshold Classifiers (Seed 0 Test)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Threshold</th>
                      <th className="py-2 px-2 text-right">Pos %</th>
                      <th className="py-2 px-2 text-right">Acc</th>
                      <th className="py-2 px-2 text-right">F1</th>
                      <th className="py-2 px-2 text-right">ROC-AUC</th>
                      <th className="py-2 pl-2 text-right">LogLoss</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m3bData.threshold_test_metrics.map((t) => (
                      <tr key={t.threshold}>
                        <td className="py-2 pr-2 font-sans font-semibold">{t.name}</td>
                        <td className="py-2 px-2 text-right">{(t.positive_rate * 100).toFixed(1)}%</td>
                        <td className="py-2 px-2 text-right">{(t.accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 px-2 text-right">{t.f1.toFixed(4)}</td>
                        <td className="py-2 px-2 text-right">{t.roc_auc.toFixed(4)}</td>
                        <td className="py-2 pl-2 text-right">{t.binary_log_loss.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-3 text-[11px] text-slate-500">
                  Raw monotonicity violations (Seed 0 Test): {m3bData.seed0_monotonicity.rows_with_violation.toLocaleString()} / {m3bData.seed0_monotonicity.n_rows.toLocaleString()} rows ({m3bData.seed0_monotonicity.rows_with_violation_pct.toFixed(2)}%), corrected via row-wise PAVA projection.
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Five-Seed Evaluation (30 Binary Models Total)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Seed</th>
                      <th className="py-2 px-2 text-right">Fit (s)</th>
                      <th className="py-2 px-2 text-right">Acc</th>
                      <th className="py-2 px-2 text-right">Adj ±1</th>
                      <th className="py-2 px-2 text-right">QWK</th>
                      <th className="py-2 pl-2 text-right">Viol %</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m3bData.five_seed_runs.map((r) => (
                      <tr key={r.seed}>
                        <td className="py-2 pr-2 font-bold">Seed {r.seed}</td>
                        <td className="py-2 px-2 text-right">{r.fit_sec.toFixed(1)}s</td>
                        <td className="py-2 px-2 text-right">{(r.test_exact_accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 px-2 text-right">{(r.test_adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                        <td className="py-2 px-2 text-right">{r.test_qwk.toFixed(4)}</td>
                        <td className="py-2 pl-2 text-right">{r.test_violation_pct.toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Per-Class Chart & Table */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Precision, Recall & F1 (Seed 0 Test, %)</h3>
              </CardHeader>
              <CardContent>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={m3bChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="grade" tick={{ fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Precision" fill="#10b981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Recall" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="F1" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Test Metrics (Seed 0, Support = 6,826)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-3">Grade</th>
                      <th className="py-2 px-2 text-right">Support</th>
                      <th className="py-2 px-2 text-right">Pred</th>
                      <th className="py-2 px-2 text-right">Precision</th>
                      <th className="py-2 px-2 text-right">Recall</th>
                      <th className="py-2 pl-2 text-right">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m3bData.per_class_metrics.map((r) => (
                      <tr key={r.grade}>
                        <td className="py-2 pr-3 font-sans font-bold">{r.display}</td>
                        <td className="py-2 px-2 text-right">{r.support.toLocaleString()}</td>
                        <td className="py-2 px-2 text-right">{r.predicted_count.toLocaleString()}</td>
                        <td className="py-2 px-2 text-right">{r.precision.toFixed(4)}</td>
                        <td className="py-2 px-2 text-right">{r.recall.toFixed(4)}</td>
                        <td className="py-2 pl-2 text-right font-bold">{r.f1.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Confusion Matrices */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Card className="lg:col-span-2">
              <CardHeader className="flex-row items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 7×7 Confusion Matrix (Seed 0: True = Rows, Pred = Cols)</h3>
                <button
                  type="button"
                  onClick={() => setCmNormalized((v) => !v)}
                  className="px-3 py-1 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                >
                  {cmNormalized ? 'Show Counts' : 'Show Row %'}
                </button>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      {SEVEN_GRADES.map((g) => (
                        <th key={g} className="py-1.5 px-2">{g}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {m3bSeed0.confusion_matrix_7class_counts.map((row, i) => {
                      const rowSum = row.reduce((a, b) => a + b, 0) || 1
                      return (
                        <tr key={SEVEN_GRADES[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                          <td className="py-2 text-left font-bold">{SEVEN_GRADES[i]}</td>
                          {row.map((val, j) => {
                            const frac = val / rowSum
                            const isDiag = i === j
                            return (
                              <td
                                key={j}
                                className={`py-2 px-2 rounded ${isDiag ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300' : frac > 0.15 ? 'bg-amber-500/10' : ''}`}
                              >
                                {cmNormalized ? `${(frac * 100).toFixed(1)}%` : val.toLocaleString()}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 3-Tier Confusion Matrix (Seed 0)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      <th className="py-1.5 px-2">Good</th>
                      <th className="py-1.5 px-2">Mid</th>
                      <th className="py-1.5 px-2">Bad</th>
                    </tr>
                  </thead>
                  <tbody>
                    {m3bSeed0.confusion_matrix_3tier_counts.map((row, i) => (
                      <tr key={THREE_TIERS[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                        <td className="py-2 text-left font-sans font-semibold">{THREE_TIERS[i]}</td>
                        {row.map((val, j) => (
                          <td key={j} className={`py-2 px-2 ${i === j ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300 rounded' : ''}`}>
                            {val.toLocaleString()}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* Limitations */}
          <Card>
            <CardContent className="p-4 flex items-start gap-3 text-xs text-slate-600 dark:text-slate-300">
              <AlertTriangle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">Key Takeaways & Scope Notice</p>
                <p>M3b predicts existing Open Food Facts Eco-Grade labels from ingredient text only (not independent LCA) · Compared with multiclass XGBoostBaseline, ordinal decomposition improves Adjacent Accuracy (±1: 86.82% vs. 85.23%), Three-Tier Accuracy (77.32% vs. 76.77%), Ordinal MAE (0.6760 vs. 0.7089), QWK (0.7862 vs. 0.7675), Off-by-≥2 rate (13.18% vs. 14.77%), Brier (0.6206 vs. 0.6289), and ECE (0.0469 vs. 0.0837), while trading slightly lower Macro-F1 (0.5035 vs. 0.5112) and higher Log Loss (1.3775 vs. 1.2724).</p>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {subTab === 'labse-softmax' && (
        <div className="space-y-6">
          {/* Model Name Heading */}
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
            <div>
              <div className="flex flex-wrap items-center gap-2 mb-1">
                <Badge variant="emerald">{m4Data.experiment_id}</Badge>
                <Badge variant="info">{m4Data.split_strategy}</Badge>
                <Badge variant="emerald">Dropout={m4Data.selected_dropout} · CrossEntropyLoss Only</Badge>
              </div>
              <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                {m4Data.model_name}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                {m4Data.architecture}
              </p>
            </div>
          </div>

          {/* KPI Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              {
                label: 'Test Exact Acc (5-seed)',
                val: `${(m4Sum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m4Sum.exact_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m4Seed0.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m4Seed0.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Adj Acc (±1)',
                val: `${(m4Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m4Sum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m4Seed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_low * 100).toFixed(2)}%, ${(m4Seed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test 3-Tier Acc',
                val: `${(m4Sum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m4Sum.three_tier_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m4Seed0.bootstrap_95_ci.three_tier_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m4Seed0.bootstrap_95_ci.three_tier_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Macro-F1',
                val: `${m4Sum.macro_f1.mean.toFixed(4)} ± ${m4Sum.macro_f1.std.toFixed(4)}`,
                sub: `Seed-0 95% CI [${m4Seed0.bootstrap_95_ci.macro_f1.ci_95_low.toFixed(4)}, ${m4Seed0.bootstrap_95_ci.macro_f1.ci_95_high.toFixed(4)}]`,
              },
              {
                label: 'Test QWK / MAE',
                val: `${m4Sum.qwk.mean.toFixed(4)} ± ${m4Sum.qwk.std.toFixed(4)}`,
                sub: `MAE ${m4Sum.ordinal_mae.mean.toFixed(4)} · ≥2 err ${m4Sum.off_by_2_or_more_pct.mean.toFixed(2)}%`,
              },
              {
                label: 'Calibration (ECE)',
                val: `${m4Sum.ece.mean.toFixed(4)} ± ${m4Sum.ece.std.toFixed(4)}`,
                sub: `LogLoss ${m4Sum.multiclass_log_loss.mean.toFixed(4)} · Brier ${m4Sum.multiclass_brier_score.mean.toFixed(4)}`,
              },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{kpi.label}</p>
                  <p className="text-lg font-extrabold text-slate-900 dark:text-white mt-1">{kpi.val}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{kpi.sub}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* 5-Model E1 Comparison Table */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">E1 Complete 5-Model Benchmark (Test, 6,826 rows)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-3">Metric</th>
                    <th className="py-2 px-2 text-right">M1 (Seed 0)</th>
                    <th className="py-2 px-2 text-right">M2 Blend (5-Seed)</th>
                    <th className="py-2 px-2 text-right">XGBBaseline (5-Seed)</th>
                    <th className="py-2 px-2 text-right">M3b Ordinal (5-Seed)</th>
                    <th className="py-2 pl-2 text-right">M4 Softmax (5-Seed)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                  {[
                    ['Exact Accuracy', `${(tm.exact_accuracy * 100).toFixed(2)}%`, `${(m2Blend.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.exact_accuracy.std * 100).toFixed(2)}%`, `${(m3Sum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m3Sum.exact_accuracy.std * 100).toFixed(2)}%`, `${(m3bSum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m3bSum.exact_accuracy.std * 100).toFixed(2)}%`, `${(m4Sum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m4Sum.exact_accuracy.std * 100).toFixed(2)}%`],
                    ['Adjacent (±1)', `${(tm.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, `${(m2Blend.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m2Blend.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, `${(m3Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m3Sum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, `${(m3bSum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m3bSum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`, `${(m4Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m4Sum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`],
                    ['Three-Tier Acc', `${(tm.three_tier_accuracy * 100).toFixed(2)}%`, `${(m2Blend.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m2Blend.three_tier_accuracy.std * 100).toFixed(2)}%`, `${(m3Sum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m3Sum.three_tier_accuracy.std * 100).toFixed(2)}%`, `${(m3bSum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m3bSum.three_tier_accuracy.std * 100).toFixed(2)}%`, `${(m4Sum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m4Sum.three_tier_accuracy.std * 100).toFixed(2)}%`],
                    ['Macro-F1', tm.macro_f1.toFixed(4), `${m2Blend.macro_f1.mean.toFixed(4)} ± ${m2Blend.macro_f1.std.toFixed(4)}`, `${m3Sum.macro_f1.mean.toFixed(4)} ± ${m3Sum.macro_f1.std.toFixed(4)}`, `${m3bSum.macro_f1.mean.toFixed(4)} ± ${m3bSum.macro_f1.std.toFixed(4)}`, `${m4Sum.macro_f1.mean.toFixed(4)} ± ${m4Sum.macro_f1.std.toFixed(4)}`],
                    ['Ordinal MAE', tm.ordinal_mae.toFixed(4), `${m2Blend.ordinal_mae.mean.toFixed(4)} ± ${m2Blend.ordinal_mae.std.toFixed(4)}`, `${m3Sum.ordinal_mae.mean.toFixed(4)} ± ${m3Sum.ordinal_mae.std.toFixed(4)}`, `${m3bSum.ordinal_mae.mean.toFixed(4)} ± ${m3bSum.ordinal_mae.std.toFixed(4)}`, `${m4Sum.ordinal_mae.mean.toFixed(4)} ± ${m4Sum.ordinal_mae.std.toFixed(4)}`],
                    ['QWK', tm.qwk.toFixed(4), `${m2Blend.qwk.mean.toFixed(4)} ± ${m2Blend.qwk.std.toFixed(4)}`, `${m3Sum.qwk.mean.toFixed(4)} ± ${m3Sum.qwk.std.toFixed(4)}`, `${m3bSum.qwk.mean.toFixed(4)} ± ${m3bSum.qwk.std.toFixed(4)}`, `${m4Sum.qwk.mean.toFixed(4)} ± ${m4Sum.qwk.std.toFixed(4)}`],
                    ['Log Loss', tm.multiclass_log_loss.toFixed(4), `${m2Blend.multiclass_log_loss.mean.toFixed(4)} ± ${m2Blend.multiclass_log_loss.std.toFixed(4)}`, `${m3Sum.multiclass_log_loss.mean.toFixed(4)} ± ${m3Sum.multiclass_log_loss.std.toFixed(4)}`, `${m3bSum.multiclass_log_loss.mean.toFixed(4)} ± ${m3bSum.multiclass_log_loss.std.toFixed(4)}`, `${m4Sum.multiclass_log_loss.mean.toFixed(4)} ± ${m4Sum.multiclass_log_loss.std.toFixed(4)}`],
                    ['Brier Score', tm.multiclass_brier_score.toFixed(4), `${m2Blend.multiclass_brier_score.mean.toFixed(4)} ± ${m2Blend.multiclass_brier_score.std.toFixed(4)}`, `${m3Sum.multiclass_brier_score.mean.toFixed(4)} ± ${m3Sum.multiclass_brier_score.std.toFixed(4)}`, `${m3bSum.multiclass_brier_score.mean.toFixed(4)} ± ${m3bSum.multiclass_brier_score.std.toFixed(4)}`, `${m4Sum.multiclass_brier_score.mean.toFixed(4)} ± ${m4Sum.multiclass_brier_score.std.toFixed(4)}`],
                    ['ECE (10-bin)', tm.ece.toFixed(4), `${m2Blend.ece.mean.toFixed(4)} ± ${m2Blend.ece.std.toFixed(4)}`, `${m3Sum.ece.mean.toFixed(4)} ± ${m3Sum.ece.std.toFixed(4)}`, `${m3bSum.ece.mean.toFixed(4)} ± ${m3bSum.ece.std.toFixed(4)}`, `${m4Sum.ece.mean.toFixed(4)} ± ${m4Sum.ece.std.toFixed(4)}`],
                  ].map(([metric, m1v, m2v, m3v, m3bv, m4v]) => (
                    <tr key={metric}>
                      <td className="py-2 pr-3 font-sans font-semibold text-slate-800 dark:text-slate-200">{metric}</td>
                      <td className="py-2 px-2 text-right">{m1v}</td>
                      <td className="py-2 px-2 text-right">{m2v}</td>
                      <td className="py-2 px-2 text-right">{m3v}</td>
                      <td className="py-2 px-2 text-right">{m3bv}</td>
                      <td className="py-2 pl-2 text-right font-bold text-emerald-600 dark:text-emerald-400">{m4v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* 5-Seed Table & Per-Class Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Five-Seed Evaluation (Dropout={m4Data.selected_dropout}, 5-Seed Total {m4Data.timings_sec.five_seed_total_sec.toFixed(1)}s)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Seed</th>
                      <th className="py-2 px-2 text-right">Best Ep</th>
                      <th className="py-2 px-2 text-right">Time</th>
                      <th className="py-2 px-2 text-right">Acc</th>
                      <th className="py-2 px-2 text-right">Macro-F1</th>
                      <th className="py-2 pl-2 text-right">QWK</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m4Data.five_seed_runs.map((r) => (
                      <tr key={r.seed}>
                        <td className="py-2 pr-2 font-bold">Seed {r.seed}</td>
                        <td className="py-2 px-2 text-right">{r.best_epoch}/{r.stopped_epoch}</td>
                        <td className="py-2 px-2 text-right">{r.training_duration_sec.toFixed(1)}s</td>
                        <td className="py-2 px-2 text-right">{(r.test_exact_accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 px-2 text-right">{r.test_macro_f1.toFixed(4)}</td>
                        <td className="py-2 pl-2 text-right">{r.test_qwk.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Precision, Recall & F1 (Seed 0 Test, %)</h3>
              </CardHeader>
              <CardContent>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={m4ChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="grade" tick={{ fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Precision" fill="#10b981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Recall" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="F1" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Per-Class Table & Confusion Matrices */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Test Metrics (Seed 0)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Grade</th>
                      <th className="py-2 px-1 text-right">Sup</th>
                      <th className="py-2 px-1 text-right">P</th>
                      <th className="py-2 px-1 text-right">R</th>
                      <th className="py-2 pl-1 text-right">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m4Data.per_class_metrics.map((r) => (
                      <tr key={r.grade}>
                        <td className="py-2 pr-2 font-sans font-bold">{r.display}</td>
                        <td className="py-2 px-1 text-right">{r.support}</td>
                        <td className="py-2 px-1 text-right">{r.precision.toFixed(3)}</td>
                        <td className="py-2 px-1 text-right">{r.recall.toFixed(3)}</td>
                        <td className="py-2 pl-1 text-right font-bold">{r.f1.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card className="lg:col-span-2">
              <CardHeader className="flex-row items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 7×7 Confusion Matrix (Seed 0: True = Rows, Pred = Cols)</h3>
                <button
                  type="button"
                  onClick={() => setCmNormalized((v) => !v)}
                  className="px-3 py-1 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                >
                  {cmNormalized ? 'Show Counts' : 'Show Row %'}
                </button>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      {SEVEN_GRADES.map((g) => (
                        <th key={g} className="py-1.5 px-2">{g}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {m4Seed0.confusion_matrix_7class_counts.map((row, i) => {
                      const rowSum = row.reduce((a, b) => a + b, 0) || 1
                      return (
                        <tr key={SEVEN_GRADES[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                          <td className="py-2 text-left font-bold">{SEVEN_GRADES[i]}</td>
                          {row.map((val, j) => {
                            const frac = val / rowSum
                            const isDiag = i === j
                            return (
                              <td
                                key={j}
                                className={`py-2 px-2 rounded ${isDiag ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300' : frac > 0.15 ? 'bg-amber-500/10' : ''}`}
                              >
                                {cmNormalized ? `${(frac * 100).toFixed(1)}%` : val.toLocaleString()}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* M2 vs M4 Analysis */}
          <Card>
            <CardContent className="p-4 flex items-start gap-3 text-xs text-slate-600 dark:text-slate-300">
              <AlertTriangle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">M2 vs. M4 Controlled Comparison & Scope Notice</p>
                <p>M4 predicts existing Open Food Facts Eco-Grade labels from ingredient text only (not independent LCA) · Removing M2&apos;s CORAL auxiliary loss and training a clean Softmax-only MLP (dropout=0.4) improves Exact Accuracy (+2.24 pp over M2 Blend: 50.70% vs. 48.46%), Three-Tier Accuracy (77.99% vs. 77.10%), Macro-F1 (0.5124 vs. 0.4937), Ordinal MAE (0.6542 vs. 0.6700), QWK (0.8060 vs. 0.8017), Log Loss (1.1813 vs. 1.2211), Brier (0.6125 vs. 0.6311), and ECE (0.0293 vs. 0.0308), while matching Adjacent Accuracy (±1: 88.17% vs. 88.22%). This shows the strong ordinal and calibration gains on LaBSE embeddings come from the dense multilingual representations rather than the CORAL auxiliary head.</p>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {subTab === 'mpnet-softmax' && (
        <div className="space-y-6">
          {/* Model Name Heading */}
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-200/80 dark:border-slate-800/80 pb-4">
            <div>
              <div className="flex flex-wrap items-center gap-2 mb-1">
                <Badge variant="emerald">{m5Data.experiment_id}</Badge>
                <Badge variant="info">{m5Data.split_strategy}</Badge>
                <Badge variant="emerald">
                  {m5Data.encoder.tokenizer_class} · max_seq_len={m5Data.encoder.max_seq_length} · Dropout={m5Data.selected_dropout}
                </Badge>
              </div>
              <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
                {m5Data.model_name}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                {m5Data.architecture}
              </p>
            </div>
          </div>

          {/* KPI Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              {
                label: 'Test Exact Acc (5-seed)',
                val: `${(m5Sum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m5Sum.exact_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m5Seed0.bootstrap_95_ci.exact_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m5Seed0.bootstrap_95_ci.exact_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Adj Acc (±1)',
                val: `${(m5Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m5Sum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m5Seed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_low * 100).toFixed(2)}%, ${(m5Seed0.bootstrap_95_ci.adjacent_accuracy_pm1.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test 3-Tier Acc',
                val: `${(m5Sum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m5Sum.three_tier_accuracy.std * 100).toFixed(2)}%`,
                sub: `Seed-0 95% CI [${(m5Seed0.bootstrap_95_ci.three_tier_accuracy.ci_95_low * 100).toFixed(2)}%, ${(m5Seed0.bootstrap_95_ci.three_tier_accuracy.ci_95_high * 100).toFixed(2)}%]`,
              },
              {
                label: 'Test Macro-F1',
                val: `${m5Sum.macro_f1.mean.toFixed(4)} ± ${m5Sum.macro_f1.std.toFixed(4)}`,
                sub: `Seed-0 95% CI [${m5Seed0.bootstrap_95_ci.macro_f1.ci_95_low.toFixed(4)}, ${m5Seed0.bootstrap_95_ci.macro_f1.ci_95_high.toFixed(4)}]`,
              },
              {
                label: 'Test QWK / MAE',
                val: `${m5Sum.qwk.mean.toFixed(4)} ± ${m5Sum.qwk.std.toFixed(4)}`,
                sub: `MAE ${m5Sum.ordinal_mae.mean.toFixed(4)} · ≥2 err ${m5Sum.off_by_2_or_more_pct.mean.toFixed(2)}%`,
              },
              {
                label: 'Calibration (ECE)',
                val: `${m5Sum.ece.mean.toFixed(4)} ± ${m5Sum.ece.std.toFixed(4)}`,
                sub: `LogLoss ${m5Sum.multiclass_log_loss.mean.toFixed(4)} · Brier ${m5Sum.multiclass_brier_score.mean.toFixed(4)}`,
              },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{kpi.label}</p>
                  <p className="text-lg font-extrabold text-slate-900 dark:text-white mt-1">{kpi.val}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{kpi.sub}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* Encoder & Runtime Info */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <ShieldCheck className="h-5 w-5 text-emerald-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Split & Provenance Verification</p>
                  <p className="text-slate-600 dark:text-slate-300">Train 31,850 · Val 6,826 · Test 6,826</p>
                  <p className="text-slate-500">rev: {m5Data.encoder.pinned_revision.slice(0, 12)} · SHA-256 PASS</p>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <Globe className="h-5 w-5 text-cyan-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Multilingual MPNet Encoder</p>
                  <p className="text-slate-600 dark:text-slate-300">{m5Data.encoder.tokenizer_class} · 768-d L2-norm</p>
                  <p className="text-slate-500">Native max_seq_length={m5Data.encoder.max_seq_length} (vs. LaBSE 256)</p>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4 flex items-start gap-3">
                <Cpu className="h-5 w-5 text-violet-500 shrink-0 mt-0.5" />
                <div className="text-xs space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">Runtime & Memory (CPU)</p>
                  <p className="text-slate-600 dark:text-slate-300">Embeddings: {m5Data.timings_sec.embedding_gen_total_sec.toFixed(1)}s · 5-seed MLP: {m5Data.timings_sec.five_seed_total_sec.toFixed(1)}s</p>
                  <p className="text-slate-500">Total: {m5Data.timings_sec.total_execution_sec.toFixed(1)}s · Peak RSS: {m5Data.peak_rss_mb.toFixed(0)} MB</p>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* 6-Model E1 Comparison Table */}
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">E1 Complete 6-Model Benchmark (Test, 6,826 rows)</h3>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <th className="py-2 pr-2">Metric</th>
                    <th className="py-2 px-2 text-right">M1</th>
                    <th className="py-2 px-2 text-right">M2 Blend</th>
                    <th className="py-2 px-2 text-right">XGBBase</th>
                    <th className="py-2 px-2 text-right">M3b Ord</th>
                    <th className="py-2 px-2 text-right">M4 LaBSE</th>
                    <th className="py-2 pl-2 text-right">M5 MPNet</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                  {[
                    ['Exact Acc', `${(tm.exact_accuracy * 100).toFixed(2)}%`, `${(m2Blend.exact_accuracy.mean * 100).toFixed(2)}%`, `${(m3Sum.exact_accuracy.mean * 100).toFixed(2)}%`, `${(m3bSum.exact_accuracy.mean * 100).toFixed(2)}%`, `${(m4Sum.exact_accuracy.mean * 100).toFixed(2)}%`, `${(m5Sum.exact_accuracy.mean * 100).toFixed(2)}% ± ${(m5Sum.exact_accuracy.std * 100).toFixed(2)}%`],
                    ['Adj (±1)', `${(tm.adjacent_accuracy_pm1 * 100).toFixed(2)}%`, `${(m2Blend.adjacent_accuracy_pm1.mean * 100).toFixed(2)}%`, `${(m3Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}%`, `${(m3bSum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}%`, `${(m4Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}%`, `${(m5Sum.adjacent_accuracy_pm1.mean * 100).toFixed(2)}% ± ${(m5Sum.adjacent_accuracy_pm1.std * 100).toFixed(2)}%`],
                    ['3-Tier Acc', `${(tm.three_tier_accuracy * 100).toFixed(2)}%`, `${(m2Blend.three_tier_accuracy.mean * 100).toFixed(2)}%`, `${(m3Sum.three_tier_accuracy.mean * 100).toFixed(2)}%`, `${(m3bSum.three_tier_accuracy.mean * 100).toFixed(2)}%`, `${(m4Sum.three_tier_accuracy.mean * 100).toFixed(2)}%`, `${(m5Sum.three_tier_accuracy.mean * 100).toFixed(2)}% ± ${(m5Sum.three_tier_accuracy.std * 100).toFixed(2)}%`],
                    ['Macro-F1', tm.macro_f1.toFixed(4), m2Blend.macro_f1.mean.toFixed(4), m3Sum.macro_f1.mean.toFixed(4), m3bSum.macro_f1.mean.toFixed(4), m4Sum.macro_f1.mean.toFixed(4), `${m5Sum.macro_f1.mean.toFixed(4)} ± ${m5Sum.macro_f1.std.toFixed(4)}`],
                    ['Ordinal MAE', tm.ordinal_mae.toFixed(4), m2Blend.ordinal_mae.mean.toFixed(4), m3Sum.ordinal_mae.mean.toFixed(4), m3bSum.ordinal_mae.mean.toFixed(4), m4Sum.ordinal_mae.mean.toFixed(4), `${m5Sum.ordinal_mae.mean.toFixed(4)} ± ${m5Sum.ordinal_mae.std.toFixed(4)}`],
                    ['QWK', tm.qwk.toFixed(4), m2Blend.qwk.mean.toFixed(4), m3Sum.qwk.mean.toFixed(4), m3bSum.qwk.mean.toFixed(4), m4Sum.qwk.mean.toFixed(4), `${m5Sum.qwk.mean.toFixed(4)} ± ${m5Sum.qwk.std.toFixed(4)}`],
                    ['Log Loss', tm.multiclass_log_loss.toFixed(4), m2Blend.multiclass_log_loss.mean.toFixed(4), m3Sum.multiclass_log_loss.mean.toFixed(4), m3bSum.multiclass_log_loss.mean.toFixed(4), m4Sum.multiclass_log_loss.mean.toFixed(4), `${m5Sum.multiclass_log_loss.mean.toFixed(4)} ± ${m5Sum.multiclass_log_loss.std.toFixed(4)}`],
                    ['Brier', tm.multiclass_brier_score.toFixed(4), m2Blend.multiclass_brier_score.mean.toFixed(4), m3Sum.multiclass_brier_score.mean.toFixed(4), m3bSum.multiclass_brier_score.mean.toFixed(4), m4Sum.multiclass_brier_score.mean.toFixed(4), `${m5Sum.multiclass_brier_score.mean.toFixed(4)} ± ${m5Sum.multiclass_brier_score.std.toFixed(4)}`],
                    ['ECE', tm.ece.toFixed(4), m2Blend.ece.mean.toFixed(4), m3Sum.ece.mean.toFixed(4), m3bSum.ece.mean.toFixed(4), m4Sum.ece.mean.toFixed(4), `${m5Sum.ece.mean.toFixed(4)} ± ${m5Sum.ece.std.toFixed(4)}`],
                  ].map(([metric, m1v, m2v, m3v, m3bv, m4v, m5v]) => (
                    <tr key={metric}>
                      <td className="py-2 pr-2 font-sans font-semibold text-slate-800 dark:text-slate-200">{metric}</td>
                      <td className="py-2 px-2 text-right">{m1v}</td>
                      <td className="py-2 px-2 text-right">{m2v}</td>
                      <td className="py-2 px-2 text-right">{m3v}</td>
                      <td className="py-2 px-2 text-right">{m3bv}</td>
                      <td className="py-2 px-2 text-right font-semibold text-cyan-600 dark:text-cyan-400">{m4v}</td>
                      <td className="py-2 pl-2 text-right font-bold text-emerald-600 dark:text-emerald-400">{m5v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* 5-Seed Table & Per-Class Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Five-Seed Evaluation (Dropout={m5Data.selected_dropout})</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Seed</th>
                      <th className="py-2 px-2 text-right">Best Ep</th>
                      <th className="py-2 px-2 text-right">Time</th>
                      <th className="py-2 px-2 text-right">Acc</th>
                      <th className="py-2 px-2 text-right">Macro-F1</th>
                      <th className="py-2 pl-2 text-right">QWK</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m5Data.five_seed_runs.map((r) => (
                      <tr key={r.seed}>
                        <td className="py-2 pr-2 font-bold">Seed {r.seed}</td>
                        <td className="py-2 px-2 text-right">{r.best_epoch}/{r.stopped_epoch}</td>
                        <td className="py-2 px-2 text-right">{r.training_duration_sec.toFixed(1)}s</td>
                        <td className="py-2 px-2 text-right">{(r.test_exact_accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 px-2 text-right">{r.test_macro_f1.toFixed(4)}</td>
                        <td className="py-2 pl-2 text-right">{r.test_qwk.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Precision, Recall & F1 (Seed 0 Test, %)</h3>
              </CardHeader>
              <CardContent>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={m5ChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="grade" tick={{ fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Precision" fill="#10b981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Recall" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="F1" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Per-Class Table & 7x7 Confusion Matrix */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Card>
              <CardHeader>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Per-Class Test Metrics (Seed 0)</h3>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Grade</th>
                      <th className="py-2 px-1 text-right">Sup</th>
                      <th className="py-2 px-1 text-right">P</th>
                      <th className="py-2 px-1 text-right">R</th>
                      <th className="py-2 pl-1 text-right">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                    {m5Data.per_class_metrics.map((r) => (
                      <tr key={r.grade}>
                        <td className="py-2 pr-2 font-sans font-bold">{r.display}</td>
                        <td className="py-2 px-1 text-right">{r.support}</td>
                        <td className="py-2 px-1 text-right">{r.precision.toFixed(3)}</td>
                        <td className="py-2 px-1 text-right">{r.recall.toFixed(3)}</td>
                        <td className="py-2 pl-1 text-right font-bold">{r.f1.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card className="lg:col-span-2">
              <CardHeader className="flex-row items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Test 7×7 Confusion Matrix (Seed 0: True = Rows, Pred = Cols)</h3>
                <button
                  type="button"
                  onClick={() => setCmNormalized((v) => !v)}
                  className="px-3 py-1 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                >
                  {cmNormalized ? 'Show Counts' : 'Show Row %'}
                </button>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-center font-mono">
                  <thead>
                    <tr className="text-slate-500">
                      <th className="py-1.5 text-left">True \ Pred</th>
                      {SEVEN_GRADES.map((g) => (
                        <th key={g} className="py-1.5 px-2">{g}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {m5Seed0.confusion_matrix_7class_counts.map((row, i) => {
                      const rowSum = row.reduce((a, b) => a + b, 0) || 1
                      return (
                        <tr key={SEVEN_GRADES[i]} className="border-t border-slate-100 dark:border-slate-800/60">
                          <td className="py-2 text-left font-bold">{SEVEN_GRADES[i]}</td>
                          {row.map((val, j) => {
                            const frac = val / rowSum
                            const isDiag = i === j
                            return (
                              <td
                                key={j}
                                className={`py-2 px-2 rounded ${isDiag ? 'bg-emerald-500/20 font-bold text-emerald-700 dark:text-emerald-300' : frac > 0.15 ? 'bg-amber-500/10' : ''}`}
                              >
                                {cmNormalized ? `${(frac * 100).toFixed(1)}%` : val.toLocaleString()}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          </div>

          {/* M4 vs M5 Analysis */}
          <Card>
            <CardContent className="p-4 flex items-start gap-3 text-xs text-slate-600 dark:text-slate-300">
              <AlertTriangle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">M4 (LaBSE) vs. M5 (Multilingual MPNet) Controlled Comparison & Scope Notice</p>
                <p>M5 predicts existing Open Food Facts Eco-Grade labels from ingredient text only (not independent LCA) · Under the identical 768 → 512 → 256 → 7 Softmax-only MLP protocol, LaBSE (M4) outperforms Multilingual MPNet (M5) across Exact Accuracy (50.70% vs. 49.45%), Adjacent Accuracy (±1: 88.17% vs. 86.60%), Three-Tier Accuracy (77.99% vs. 77.04%), Macro-F1 (0.5124 vs. 0.4962), Ordinal MAE (0.6542 vs. 0.7026), QWK (0.8060 vs. 0.7723), Log Loss (1.1813 vs. 1.2011), and ECE (0.0293 vs. 0.0319). Note that MPNet&apos;s native max_seq_length is 128 tokens vs. LaBSE&apos;s 256 tokens.</p>
              </div>
            </CardContent>
          </Card>
        </div>
      )}
        </div>
      )}
    </div>
  )
}
