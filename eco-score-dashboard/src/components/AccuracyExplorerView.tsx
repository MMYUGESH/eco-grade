import { useMemo, useState } from 'react'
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
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FlaskConical,
  GitBranch,
  HelpCircle,
  Info,
  Layers,
  Scale,
  ShieldCheck,
  Trophy,
} from 'lucide-react'
import type {
  AccuracyExplorerPayload,
  E3PairedComparisonEntry,
  ExplorerModelRecord,
  ExplorerSeenUnseenView,
} from '../lib/api'
import { Badge, Card, CardContent, CardHeader } from './ui/primitives'

type Props = {
  payload: AccuracyExplorerPayload | null
  loading: boolean
  error: string
}

type DefinitionMode = 'product_name_key' | 'exact_normalized'
type ComparisonSliceMode = 'all' | 'overall' | 'seen' | 'unseen'
type ExperimentFilter = 'ALL' | 'E1' | 'E2' | 'E3' | 'E4'

const METRIC_GLOSSARY = [
  {
    key: 'exact_accuracy',
    name: 'Exact Accuracy',
    summary: 'How often the exact Eco-Grade (A+ through F) is predicted correctly.',
    detail: 'Computed as Correct Predictions / Total Evaluated Products × 100 across all 7 grades.',
  },
  {
    key: 'adjacent_accuracy_pm1',
    name: 'Adjacent Accuracy (±1 Grade)',
    summary: 'How often the prediction is exact or within one neighboring grade (e.g., predicting B when true is A or C).',
    detail: 'Captures near-miss ordering errors across A+ → A → B → C → D → E → F.',
  },
  {
    key: 'three_tier_accuracy',
    name: 'Three-Tier Accuracy',
    summary: 'How often the prediction falls into the correct Good (A+/A/B), Mid (C/D), or Bad (E/F) sustainability group.',
    detail: 'Measures whether broad environmental classification is right even if fine sub-grades differ.',
  },
  {
    key: 'macro_f1',
    name: 'Macro-F1',
    summary: 'How well the model performs across all 7 grades, giving every grade equal importance.',
    detail: 'Unweighted mean of per-class F1 across A+ through F so rare grades (like F) count equally with common grades.',
  },
  {
    key: 'weighted_f1',
    name: 'Weighted-F1',
    summary: 'Average per-class F1 weighted by how many products belong to each grade.',
    detail: 'Reflects overall F1 weighted by test-set grade support.',
  },
  {
    key: 'ordinal_mae',
    name: 'Ordinal MAE (Mean Absolute Error)',
    summary: 'Average grade-step distance between predicted and actual ordered grades (lower is better).',
    detail: '0.0 means zero error; 1.0 means predictions are off by 1 grade step on average.',
  },
  {
    key: 'qwk',
    name: 'Quadratic Weighted Kappa (QWK)',
    summary: 'Agreement between predictions and actual grades accounting for ordinal distance.',
    detail: 'Penalizes large mistakes (e.g., A+ vs F) quadratically more than 1-grade misses.',
  },
  {
    key: 'multiclass_log_loss',
    name: 'Log Loss & Brier Score',
    summary: 'Probability prediction quality metrics (lower is better).',
    detail: 'Reward well-calibrated probabilities and penalize overconfident wrong predictions.',
  },
  {
    key: 'ece',
    name: 'Expected Calibration Error (ECE)',
    summary: 'How closely the model’s confidence matches actual correctness (lower is better).',
    detail: 'For example, among predictions made at 70% confidence, ~70% should be right.',
  },
] as const

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return 'Unavailable'
  return `${(v * 100).toFixed(2)}%`
}

function fmtNum(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return 'Unavailable'
  return v.toFixed(digits)
}

function fmtInt(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return 'Unavailable'
  return v.toLocaleString()
}

function fmtPp(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return 'Unavailable'
  const sign = v > 0 ? '+' : ''
  return `${sign}${v.toFixed(2)} pp`
}

function fmtPValue(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return 'Unavailable'
  if (v < 0.0001) return v.toExponential(2)
  return v.toFixed(4)
}

function resolveKeyView(model: ExplorerModelRecord): ExplorerSeenUnseenView | undefined {
  return model.seen_unseen?.product_name_key_three_way ?? model.seen_unseen?.product_name_key_complement
}

export function AccuracyExplorerView({ payload, loading, error }: Props) {
  const [selectedModelId, setSelectedModelId] = useState<string>('e3_m1_c1')
  const [calcDefinitionMode, setCalcDefinitionMode] = useState<DefinitionMode>('exact_normalized')
  const [tableDefinitionMode, setTableDefinitionMode] = useState<DefinitionMode>('product_name_key')
  const [sliceMode, setSliceMode] = useState<ComparisonSliceMode>('all')
  const [expFilter, setExpFilter] = useState<ExperimentFilter>('ALL')
  const [showSecondaryMetrics, setShowSecondaryMetrics] = useState(false)
  const [showMetricGuide, setShowMetricGuide] = useState(false)
  const [e3DefMode, setE3DefMode] = useState<DefinitionMode>('exact_normalized')
  const [pairedScope, setPairedScope] = useState<'full_test' | 'test_name_unseen'>('full_test')

  const models = useMemo(() => payload?.models ?? [], [payload])
  const availableModels = useMemo(() => models.filter((m) => m.available), [models])

  const selectedModel = useMemo(() => {
    const found = availableModels.find((m) => m.id === selectedModelId)
    return found ?? availableModels[0] ?? null
  }, [availableModels, selectedModelId])

  const selectedSeenUnseen: ExplorerSeenUnseenView | undefined = useMemo(() => {
    if (!selectedModel) return undefined
    if (calcDefinitionMode === 'exact_normalized') {
      const exact = selectedModel.seen_unseen?.exact_normalized_complement
      if (exact?.available) return exact
      const fallbackKey = resolveKeyView(selectedModel)
      return exact ?? fallbackKey
    }
    return resolveKeyView(selectedModel)
  }, [selectedModel, calcDefinitionMode])

  if (loading && !payload) {
    return (
      <Card>
        <CardContent className="p-8 text-center space-y-2">
          <p className="text-sm font-semibold text-slate-800 dark:text-slate-100">
            Loading verified E1–E3 experiment artifacts from backend…
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            All accuracies, sample counts, and statistical tests are read dynamically from saved JSON &amp; prediction files.
          </p>
        </CardContent>
      </Card>
    )
  }

  if (!payload || error) {
    return (
      <Card className="border-amber-500/40 bg-amber-500/5">
        <CardContent className="p-6 flex items-start gap-3 text-xs text-amber-900 dark:text-amber-200">
          <AlertCircle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
          <div className="space-y-1.5">
            <p className="font-bold text-sm">Saved Experiment Explorer Data Currently Unavailable</p>
            <p>
              {error ? `${error}. ` : 'Could not reach /api/phase2a/e1-e3-accuracy-explorer. '}
              Because this dashboard never hardcodes or estimates experiment metrics, values remain unavailable until the backend API serves the saved files.
            </p>
            <p className="opacity-80">
              Start the FastAPI backend: <code>python3 -m uvicorn api.main:app --reload --port 8000</code>
            </p>
          </div>
        </CardContent>
      </Card>
    )
  }

  const { dataset_overview: overview, e3_m1_showcase: e3, integrity_checks: integrity } = payload
  const splitCounts = overview.split_counts
  const auditRecomp = overview.seen_unseen_audit?.authoritative_recomputation as
    | {
        total_test_rows?: number
        empty_product_name_rows?: number
        exact_case_sensitive_nonempty?: { name_seen_count?: number; name_unseen_count?: number }
        product_name_key_canonical_unseen_parquet?: { name_seen_count?: number; name_unseen_count?: number }
      }
    | undefined
  const exactSeenCount = auditRecomp?.exact_case_sensitive_nonempty?.name_seen_count
  const exactUnseenCount = auditRecomp?.exact_case_sensitive_nonempty?.name_unseen_count
  const keySeenCount = auditRecomp?.product_name_key_canonical_unseen_parquet?.name_seen_count
  const keyUnseenCount = auditRecomp?.product_name_key_canonical_unseen_parquet?.name_unseen_count
  const emptyNameCount = auditRecomp?.empty_product_name_rows
  const keyComplementSeenCount =
    keySeenCount != null && emptyNameCount != null ? keySeenCount + emptyNameCount : null
  const auditPub = overview.seen_unseen_audit?.published_counts as
    | { primary_split_approval_json?: { implied_nonempty_unseen_count?: number } }
    | undefined
  const lowerUnseenCount = auditPub?.primary_split_approval_json?.implied_nonempty_unseen_count
  const totalTest = selectedModel?.full_test?.n_samples ?? splitCounts.test
  const totalCorrect = selectedModel?.full_test?.correct_count
  const totalIncorrect = selectedModel?.full_test?.incorrect_count
  const fullExactAcc = selectedModel?.full_test?.metrics?.exact_accuracy

  // Stacked breakdown bar data for Section 1
  const breakdownBars = (() => {
    if (!selectedModel || !selectedSeenUnseen?.available) return []
    const rows: Array<{ group: string; Correct: number; Incorrect: number; total: number; accPct: string }> = []
    if (selectedSeenUnseen.seen_count && selectedSeenUnseen.seen_correct !== null && selectedSeenUnseen.seen_correct !== undefined) {
      const sc = selectedSeenUnseen.seen_correct
      const sn = selectedSeenUnseen.seen_count
      rows.push({
        group: `Seen (${sn.toLocaleString()})`,
        Correct: sc,
        Incorrect: sn - sc,
        total: sn,
        accPct: fmtPct(selectedSeenUnseen.seen_accuracy),
      })
    }
    if (selectedSeenUnseen.unseen_count && selectedSeenUnseen.unseen_correct !== null && selectedSeenUnseen.unseen_correct !== undefined) {
      const uc = selectedSeenUnseen.unseen_correct
      const un = selectedSeenUnseen.unseen_count
      rows.push({
        group: `Unseen (${un.toLocaleString()})`,
        Correct: uc,
        Incorrect: un - uc,
        total: un,
        accPct: fmtPct(selectedSeenUnseen.unseen_accuracy),
      })
    }
    if (selectedSeenUnseen.empty_count && selectedSeenUnseen.empty_correct !== null && selectedSeenUnseen.empty_correct !== undefined) {
      const ec = selectedSeenUnseen.empty_correct
      const en = selectedSeenUnseen.empty_count
      rows.push({
        group: `Empty Name (${en.toLocaleString()})`,
        Correct: ec,
        Incorrect: en - ec,
        total: en,
        accPct: fmtPct(selectedSeenUnseen.empty_accuracy),
      })
    }
    if (totalTest && totalCorrect !== null && totalCorrect !== undefined) {
      rows.push({
        group: `Overall Test (${totalTest.toLocaleString()})`,
        Correct: totalCorrect,
        Incorrect: totalTest - totalCorrect,
        total: totalTest,
        accPct: fmtPct(fullExactAcc),
      })
    }
    return rows
  })()

  // Section 2: Seen vs Unseen comparison rows under strictly separated definition
  const seenUnseenRows = availableModels.map((m) => {
    const view =
      tableDefinitionMode === 'exact_normalized'
        ? m.seen_unseen?.exact_normalized_complement
        : resolveKeyView(m)
    return { model: m, view }
  })

  const seenUnseenChartData = seenUnseenRows
    .filter(({ view }) => view?.available && (view.unseen_accuracy !== null || view.seen_accuracy !== null))
    .map(({ model, view }) => ({
      name: `${model.experiment} ${model.short_name}`,
      Overall:
        model.full_test?.metrics?.exact_accuracy !== null && model.full_test?.metrics?.exact_accuracy !== undefined
          ? Number((model.full_test.metrics.exact_accuracy * 100).toFixed(2))
          : null,
      Seen:
        view?.seen_accuracy !== null && view?.seen_accuracy !== undefined
          ? Number((view.seen_accuracy * 100).toFixed(2))
          : null,
      Unseen:
        view?.unseen_accuracy !== null && view?.unseen_accuracy !== undefined
          ? Number((view.unseen_accuracy * 100).toFixed(2))
          : null,
    }))

  // Section 3: Filter E1-E3 comparison models
  const filteredModels = availableModels.filter((m) => expFilter === 'ALL' || m.experiment === expFilter)

  // Section 4: E3 Model 1 Arms A, B, C1, C2
  const e3Arms: Array<'A' | 'B' | 'C1' | 'C2'> = ['A', 'B', 'C1', 'C2']
  const e3ArmLabels: Record<'A' | 'B' | 'C1' | 'C2', { title: string; subtitle: string; badge: string }> = {
    A: {
      title: 'Arm A — Ingredients Only',
      subtitle: 'TF-IDF (word 1–2 + char_wb 3–5) on ingredients_normalized',
      badge: 'E1 Baseline',
    },
    B: {
      title: 'Arm B — Product Name Only',
      subtitle: 'TF-IDF (word 1–2 + char_wb 3–5) on product_name_normalized',
      badge: 'E2 Baseline',
    },
    C1: {
      title: 'Arm C1 — Separate Modality Blocks',
      subtitle: '4 separate fitted blocks: [name_word | name_char | ingredient_word | ingredient_char]',
      badge: 'Primary E3',
    },
    C2: {
      title: 'Arm C2 — Single Joined String',
      subtitle: 'Concatenated text "product_name: ... [SEP] ingredients: ..." before vectorization',
      badge: 'Ablation',
    },
  }

  const e3PairedBlock = e3?.paired_comparisons?.[pairedScope]
  const e3PairedRows: Array<{ label: string; entry: E3PairedComparisonEntry }> = Object.entries(
    e3PairedBlock?.comparisons ?? {},
  ).map(([k, entry]) => ({ label: k, entry }))
  const e3InternalRows: Array<{ label: string; entry: E3PairedComparisonEntry }> = Object.entries(
    e3?.paired_comparisons?.internal_c1_ablation ?? {},
  ).map(([k, entry]) => ({ label: k, entry }))

  // Section 5: Learning flow summaries computed dynamically from loaded models
  const bestByExp = (exp: 'E1' | 'E2' | 'E3' | 'E4') => {
    const list = availableModels.filter((m) => m.experiment === exp && m.full_test?.metrics?.exact_accuracy != null)
    if (!list.length) return null
    return list.reduce((best, cur) =>
      (cur.full_test?.metrics?.exact_accuracy ?? 0) > (best.full_test?.metrics?.exact_accuracy ?? 0) ? cur : best,
    )
  }
  const bestE1 = bestByExp('E1')
  const bestE2 = bestByExp('E2')
  const bestE3 = bestByExp('E3')
  const bestE4 = bestByExp('E4')
  const bestOverall = (() => {
    const list = availableModels.filter((m) => m.full_test?.metrics?.exact_accuracy != null)
    if (!list.length) return null
    return list.reduce((best, cur) =>
      (cur.full_test?.metrics?.exact_accuracy ?? 0) > (best.full_test?.metrics?.exact_accuracy ?? 0) ? cur : best,
    )
  })()
  const e3C1Model = availableModels.find((m) => m.id === 'e3_m1_c1') ?? bestE3

  const byId = Object.fromEntries(availableModels.map((m) => [m.id, m]))
  const unifiedFiveRows: Array<{
    slot: string
    family: string
    e1: ExplorerModelRecord | null
    e2: ExplorerModelRecord | null
    e3: ExplorerModelRecord | null
  }> = [
    { slot: 'M1', family: 'TF-IDF + Logistic Regression', e1: byId['e1_m1'] ?? null, e2: byId['e2_m1'] ?? null, e3: byId['e3_m1_c1'] ?? null },
    { slot: 'M2', family: 'TF-IDF + Multiclass XGBoost', e1: byId['e1_xgb'] ?? null, e2: byId['e2_m2'] ?? null, e3: byId['e3_m2'] ?? null },
    { slot: 'M3', family: 'LaBSE + Dual CORAL & Softmax MLP', e1: byId['e1_m2_coral'] ?? null, e2: byId['e2_m3'] ?? null, e3: byId['e3_m3'] ?? null },
    { slot: 'M4', family: 'LaBSE + TF-IDF SVD (Unified MLP)', e1: byId['e1_m6b_ensemble'] ?? byId['e1_m6b'] ?? null, e2: byId['e2_m4'] ?? null, e3: byId['e3_m4'] ?? null },
    { slot: 'M5', family: 'Multilingual MPNet + Softmax MLP', e1: byId['e1_m5_mpnet'] ?? null, e2: byId['e2_m5'] ?? null, e3: byId['e3_m5_mpnet'] ?? null },
  ]

  const auditDiscrepancy = overview.seen_unseen_audit?.exact_two_row_discrepancy_cause
  const e3PredCheck = integrity.e3_c1_predictions_verification

  return (
    <div className="space-y-10">
      {/* Top Educational Overview & Integrity Strip */}
      <Card className="border-emerald-500/30 bg-gradient-to-br from-emerald-500/[0.06] via-transparent to-cyan-500/[0.05]">
        <CardContent className="p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="emerald" dot>
                {overview.split_strategy ?? 'Split Audit Unavailable'} Verified
              </Badge>
              <Badge variant="info">
                Train {fmtInt(splitCounts.train)} · Val {fmtInt(splitCounts.validation)} · Test {fmtInt(splitCounts.test)}
              </Badge>
              <Badge variant="outline">Grades: {overview.grade_order.join(' → ')}</Badge>
            </div>
            {e3PredCheck?.available && (
              <div className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                <ShieldCheck className="h-3.5 w-3.5" />
                Live File Audit: {fmtInt(e3PredCheck.correct_rows)}/{fmtInt(e3PredCheck.total_rows)} exact match verified
              </div>
            )}
          </div>
          <div className="space-y-1">
            <h2 className="text-xl sm:text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white">
              Experiment Accuracy, Seen/Unseen &amp; E1–E3 Comparison Explorer
            </h2>
            <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 max-w-4xl leading-relaxed">
              Every percentage, integer prediction count, confidence interval, and p-value below is loaded dynamically from saved evaluation files under <code>finalyearproj/results/phase2a/</code> — never hardcoded or estimated.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* =================================================================== */}
      {/* UNIFIED 5-MODEL COMPARISON & WINNERS (E1, E2, E3 & OVERALL)         */}
      {/* =================================================================== */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <Badge variant="emerald" className="mb-1.5">Unified 5-Model Progression · E1 / E2 / E3 Winners</Badge>
            <h3 className="text-xl font-bold text-slate-900 dark:text-white">
              Winners Across E1, E2, E3 &amp; Overall (Aligned M1–M5 Matrix)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              All three experiments follow the same M1–M5 model progression. Winners are computed dynamically from saved Full Test exact accuracy.
            </p>
          </div>
        </div>

        {/* Winner KPI Cards (E1–E4 Progression) */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {[
            { title: 'Overall Best (E1–E4)', model: bestOverall, highlight: true },
            { title: 'E1 Winner (Ingredients)', model: bestE1, highlight: false },
            { title: 'E2 Winner (Product Name)', model: bestE2, highlight: false },
            { title: 'E3 Winner (Name + Ing)', model: bestE3, highlight: false },
            { title: 'E4-A (Metadata-Assisted)', model: bestE4, highlight: true },
          ].map(({ title, model, highlight }) => {
            const fm = model?.full_test?.metrics
            return (
              <Card
                key={title}
                className={
                  highlight
                    ? 'border-emerald-500/50 bg-gradient-to-br from-emerald-500/[0.10] via-emerald-500/[0.03] to-transparent'
                    : 'border-slate-200 dark:border-slate-800'
                }
              >
                <CardContent className="p-4 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                      <Trophy className={`h-3.5 w-3.5 ${highlight ? 'text-emerald-500' : 'text-amber-500'}`} />
                      {title}
                    </span>
                    {model && <Badge variant={highlight ? 'emerald' : 'info'}>{model.experiment}</Badge>}
                  </div>
                  <div className="text-2xl font-extrabold font-mono text-slate-900 dark:text-white">
                    {fmtPct(fm?.exact_accuracy)}
                  </div>
                  <div className="text-xs font-semibold text-slate-800 dark:text-slate-100 leading-snug">
                    {model?.short_name ?? 'Unavailable'}
                  </div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400 font-mono">
                    Macro-F1 {fmtNum(fm?.macro_f1)} · QWK {fmtNum(fm?.qwk)}
                  </div>
                </CardContent>
              </Card>
            )
          })}
        </div>

        {/* Side-by-Side M1-M5 Matrix Table */}
        <Card>
          <CardHeader className="pb-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                  Aligned 5-Model Side-by-Side Matrix (Full Test Exact Accuracy · Macro-F1 · QWK)
                </h4>
                <p className="text-[11px] text-slate-500 dark:text-slate-400">
                  M4 (LaBSE + TF-IDF SVD Unified MLP) is the winning model family across all three modalities (E1, E2, and E3).
                </p>
              </div>
              <Badge variant="emerald">All 5 Models (M1–M5) Complete Across E1–E3</Badge>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-3">Slot</th>
                  <th className="py-2 px-3">Unified Model Family</th>
                  <th className="py-2 px-3 text-right">E1 (Ingredients)</th>
                  <th className="py-2 px-3 text-right">E2 (Product Name)</th>
                  <th className="py-2 pl-3 text-right">E3 (Combined C1)</th>
                </tr>
              </thead>
              <tbody>
                {unifiedFiveRows.map((row) => {
                  const renderCell = (m: ExplorerModelRecord | null, expBest: ExplorerModelRecord | null, isPendingSlot = false) => {
                    if (!m) {
                      return isPendingSlot ? (
                        <Badge variant="info">Pending · C1 Only</Badge>
                      ) : (
                        <span className="text-slate-400">Unavailable</span>
                      )
                    }
                    const fm = m.full_test?.metrics
                    const isExpWinner = expBest?.id === m.id
                    const isAllWinner = bestOverall?.id === m.id
                    return (
                      <div className="inline-flex flex-col items-end">
                        <div className="flex items-center gap-1.5">
                          {isAllWinner && <Badge variant="emerald">Overall Best</Badge>}
                          {!isAllWinner && isExpWinner && <Badge variant="emerald">Best</Badge>}
                          <span className={`font-mono font-bold ${isExpWinner ? 'text-emerald-600 dark:text-emerald-400' : 'text-slate-900 dark:text-white'}`}>
                            {fmtPct(fm?.exact_accuracy)}
                          </span>
                        </div>
                        <span className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                          F1 {fmtNum(fm?.macro_f1)} · QWK {fmtNum(fm?.qwk)}
                        </span>
                      </div>
                    )
                  }
                  return (
                    <tr key={row.slot} className="border-b border-slate-200/70 dark:border-slate-800/70">
                      <td className="py-2.5 pr-3 font-mono font-bold text-slate-700 dark:text-slate-200">{row.slot}</td>
                      <td className="py-2.5 px-3 font-semibold text-slate-900 dark:text-white">{row.family}</td>
                      <td className="py-2.5 px-3 text-right">{renderCell(row.e1, bestE1)}</td>
                      <td className="py-2.5 px-3 text-right">{renderCell(row.e2, bestE2)}</td>
                      <td className="py-2.5 pl-3 text-right">{renderCell(row.e3, bestE3, row.slot === 'M5')}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </section>

      {/* =================================================================== */}
      {/* SECTION 2: HOW MODEL ACCURACY IS CALCULATED                         */}
      {/* =================================================================== */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <Badge variant="info" className="mb-1.5">Section 1 · Accuracy Anatomy</Badge>
            <h3 className="text-xl font-bold text-slate-900 dark:text-white">
              How Model Accuracy Is Calculated
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Inspect exact integer prediction counts and verify how Overall Accuracy equals the count-weighted combination of Seen and Unseen products.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label className="text-xs font-semibold text-slate-600 dark:text-slate-300" htmlFor="calc-model-select">
              Model:
            </label>
            <select
              id="calc-model-select"
              value={selectedModel?.id ?? ''}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-800 dark:text-slate-100"
            >
              {availableModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.experiment} · {m.short_name} ({m.evaluation_unit})
                </option>
              ))}
            </select>
            <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100/70 dark:bg-slate-900/70 text-[11px]">
              <button
                type="button"
                onClick={() => setCalcDefinitionMode('exact_normalized')}
                className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                  calcDefinitionMode === 'exact_normalized'
                    ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                Exact Name ({fmtInt(exactSeenCount)} / {fmtInt(exactUnseenCount)})
              </button>
              <button
                type="button"
                onClick={() => setCalcDefinitionMode('product_name_key')}
                className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                  calcDefinitionMode === 'product_name_key'
                    ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                Canonical Key ({fmtInt(keyUnseenCount)} Unseen)
              </button>
            </div>
          </div>
        </div>

        {/* Three Formula / Metric Breakdown Cards */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
                  1. Overall Exact Accuracy
                </span>
                <Badge variant="emerald">Full Test Set</Badge>
              </div>
              <p className="text-2xl font-extrabold text-slate-900 dark:text-white">
                {fmtPct(fullExactAcc)}
              </p>
            </CardHeader>
            <CardContent className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
              <p>
                Evaluated across <strong>all {fmtInt(totalTest)} test products</strong> (including both seen and unseen products). A prediction counts as correct only when the predicted grade exactly matches the actual Eco-Grade (A+ through F).
              </p>
              <div className="rounded-xl bg-slate-100 dark:bg-slate-800/80 p-3 font-mono text-[11px] space-y-1">
                <div>Overall Exact Accuracy = Correct / Total Test Products × 100</div>
                {totalCorrect !== null && totalCorrect !== undefined && totalTest ? (
                  <div className="text-emerald-700 dark:text-emerald-300 font-semibold space-y-0.5">
                    <div>
                      = {fmtInt(totalCorrect)} / {fmtInt(totalTest)} × 100 = {fmtPct(fullExactAcc)}
                    </div>
                    {totalIncorrect !== null && totalIncorrect !== undefined && (
                      <div className="text-[10px] text-slate-600 dark:text-slate-400">
                        Incorrect predictions: {fmtInt(totalIncorrect)}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="text-amber-700 dark:text-amber-300">
                    {selectedModel?.full_test?.count_note ?? 'Aggregated across 5 random seeds.'}
                  </div>
                )}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">
                  2. Seen Product Accuracy
                </span>
                <Badge variant="info">
                  {selectedSeenUnseen?.available && selectedSeenUnseen.seen_count
                    ? `${fmtInt(selectedSeenUnseen.seen_count)} rows`
                    : 'Not Saved'}
                </Badge>
              </div>
              <p className="text-2xl font-extrabold text-slate-900 dark:text-white">
                {selectedSeenUnseen?.available && selectedSeenUnseen.seen_accuracy !== null && selectedSeenUnseen.seen_accuracy !== undefined
                  ? fmtPct(selectedSeenUnseen.seen_accuracy)
                  : 'Unavailable'}
              </p>
            </CardHeader>
            <CardContent className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
              <p>
                A test product is <strong>seen</strong> if its normalized name matches a training product name under the selected audit definition.
              </p>
              {selectedSeenUnseen?.available && selectedSeenUnseen.seen_count ? (
                <div className="rounded-xl bg-slate-100 dark:bg-slate-800/80 p-3 space-y-1 text-[11px]">
                  <div><strong>Sample count:</strong> {fmtInt(selectedSeenUnseen.seen_count)}</div>
                  <div><strong>Correct predictions:</strong> {fmtInt(selectedSeenUnseen.seen_correct)}</div>
                  <div><strong>Normalization:</strong> {selectedSeenUnseen.definition_label}</div>
                </div>
              ) : (
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-[11px] text-amber-800 dark:text-amber-300">
                  {selectedSeenUnseen?.unavailable_reason ?? 'Seen slice was not saved under this definition for the selected model.'}
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-violet-600 dark:text-violet-400">
                  3. Unseen Product Accuracy
                </span>
                <Badge variant="outline">
                  {selectedSeenUnseen?.available && selectedSeenUnseen.unseen_count
                    ? `${fmtInt(selectedSeenUnseen.unseen_count)} rows`
                    : 'Not Saved'}
                </Badge>
              </div>
              <p className="text-2xl font-extrabold text-slate-900 dark:text-white">
                {selectedSeenUnseen?.available && selectedSeenUnseen.unseen_accuracy !== null && selectedSeenUnseen.unseen_accuracy !== undefined
                  ? fmtPct(selectedSeenUnseen.unseen_accuracy)
                  : 'Unavailable'}
              </p>
            </CardHeader>
            <CardContent className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
              <p>
                A test product is <strong>unseen</strong> when its normalized product name never appeared in training under the selected audit rule.
              </p>
              {selectedSeenUnseen?.available && selectedSeenUnseen.unseen_count ? (
                <div className="rounded-xl bg-slate-100 dark:bg-slate-800/80 p-3 space-y-1 text-[11px]">
                  <div><strong>Sample count:</strong> {fmtInt(selectedSeenUnseen.unseen_count)}</div>
                  <div><strong>Correct predictions:</strong> {fmtInt(selectedSeenUnseen.unseen_correct)}</div>
                  <div><strong>Normalization:</strong> {selectedSeenUnseen.definition_label}</div>
                </div>
              ) : (
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-[11px] text-amber-800 dark:text-amber-300">
                  {selectedSeenUnseen?.unavailable_reason ?? 'Unseen slice was not saved under this definition for the selected model.'}
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Relationship Between Overall, Seen and Unseen + Visual Breakdown */}
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                  Relationship Between Overall, Seen and Unseen Accuracy
                </h4>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Overall Accuracy is the <strong>count-weighted combination</strong> — never the simple average of Seen% and Unseen%.
                </p>
              </div>
              {selectedSeenUnseen?.weighted_verification?.verified && (
                <Badge variant="emerald" dot>
                  Weighted Sum Verified Against Saved Full-Test Metric
                </Badge>
              )}
            </div>
          </CardHeader>
          <CardContent className="space-y-5">
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60 p-4 text-xs space-y-2">
              <div className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                Overall Accuracy = (Seen Correct Predictions + Unseen Correct Predictions{selectedSeenUnseen?.empty_count ? ' + Empty Name Correct' : ''}) / Total Test Products × 100
              </div>
              {selectedSeenUnseen?.weighted_verification?.verified ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
                  <div className="text-emerald-700 dark:text-emerald-300 font-medium">
                    Verified Integer Math:{' '}
                    <code>
                      ({fmtInt(selectedSeenUnseen.seen_correct)} + {fmtInt(selectedSeenUnseen.unseen_correct)}
                      {selectedSeenUnseen.empty_count ? ` + ${fmtInt(selectedSeenUnseen.empty_correct)}` : ''}) / {fmtInt(totalTest)} ={' '}
                      {fmtInt(selectedSeenUnseen.weighted_verification.partition_sum_correct)} / {fmtInt(totalTest)} ={' '}
                      {fmtPct(selectedSeenUnseen.weighted_verification.saved_overall_accuracy)}
                    </code>
                  </div>
                  <div className="text-slate-600 dark:text-slate-400">
                    Compare against unweighted naive mean{' '}
                    {selectedSeenUnseen.seen_accuracy != null && selectedSeenUnseen.unseen_accuracy != null
                      ? `(${((selectedSeenUnseen.seen_accuracy + selectedSeenUnseen.unseen_accuracy) * 50).toFixed(2)}%)`
                      : ''}
                    : naive averaging gives the wrong answer because the unseen group is much larger than the seen group.
                  </div>
                </div>
              ) : (
                <p className="text-slate-500 dark:text-slate-400">
                  Switch to E3 M1 (Arms A/B/C1/C2) or an E2 model with Canonical Key view to inspect the live integer weighted reconstruction.
                </p>
              )}
            </div>

            {breakdownBars.length > 0 && (
              <div className="grid grid-cols-1 lg:grid-cols-5 gap-6 items-center">
                <div className="lg:col-span-3 h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={breakdownBars} layout="vertical" margin={{ top: 8, right: 24, left: 20, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis dataKey="group" type="category" width={145} tick={{ fontSize: 11 }} />
                      <Tooltip
                        formatter={(value, name) => [`${Number(value ?? 0).toLocaleString()} products`, String(name ?? '')]}
                        contentStyle={{ fontSize: '12px', borderRadius: '12px' }}
                      />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Bar dataKey="Correct" stackId="a" fill="#10b981" radius={[0, 0, 0, 0]} />
                      <Bar dataKey="Incorrect" stackId="a" fill="#64748b" radius={[0, 6, 6, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="lg:col-span-2 space-y-2 text-xs">
                  {breakdownBars.map((row) => (
                    <div
                      key={row.group}
                      className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-3 py-2"
                    >
                      <div>
                        <p className="font-bold text-slate-900 dark:text-white">{row.group}</p>
                        <p className="text-[11px] text-slate-500 dark:text-slate-400">
                          Correct: {row.Correct.toLocaleString()} · Incorrect: {row.Incorrect.toLocaleString()}
                        </p>
                      </div>
                      <Badge variant="emerald">{row.accPct}</Badge>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </section>

      {/* =================================================================== */}
      {/* SECTION 3: DOES THE MODEL GENERALIZE TO NEW PRODUCTS?               */}
      {/* =================================================================== */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <Badge variant="info" className="mb-1.5">Section 2 · Seen vs. Unseen Generalization</Badge>
            <h3 className="text-xl font-bold text-slate-900 dark:text-white">
              Does the Model Generalize to New Products?
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Strict definition-separated comparison views: canonical <code>product_name_key</code> ({fmtInt(keyUnseenCount)} unseen) and exact case-sensitive <code>product_name_normalized</code> ({fmtInt(exactSeenCount)} seen / {fmtInt(exactUnseenCount)} unseen) are never mixed.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100/70 dark:bg-slate-900/70 text-[11px]">
              <button
                type="button"
                onClick={() => setTableDefinitionMode('product_name_key')}
                className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                  tableDefinitionMode === 'product_name_key'
                    ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                View 1: Canonical product_name_key ({fmtInt(keyUnseenCount)} Unseen)
              </button>
              <button
                type="button"
                onClick={() => setTableDefinitionMode('exact_normalized')}
                className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                  tableDefinitionMode === 'exact_normalized'
                    ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                View 2: Exact product_name_normalized ({fmtInt(exactSeenCount)} / {fmtInt(exactUnseenCount)})
              </button>
            </div>
            <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100/70 dark:bg-slate-900/70 text-[11px]">
              {(['all', 'overall', 'seen', 'unseen'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setSliceMode(mode)}
                  className={`px-2.5 py-1 rounded-lg font-semibold capitalize transition cursor-pointer ${
                    sliceMode === mode
                      ? 'bg-white dark:bg-slate-800 text-cyan-700 dark:text-cyan-300 shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Chart comparing Overall / Seen / Unseen within consistent definition */}
        <Card>
          <CardHeader>
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">
              {tableDefinitionMode === 'product_name_key'
                ? `Canonical Key View (${fmtInt(keyUnseenCount)} Unseen Rows across E1/E2/E3)`
                : `Exact Case-Sensitive Normalized Name View (${fmtInt(exactSeenCount)} Seen / ${fmtInt(exactUnseenCount)} Unseen in E3 M1)`}
            </h4>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {tableDefinitionMode === 'product_name_key'
                ? `All models shown here evaluate unseen accuracy on the exact same ${fmtInt(keyUnseenCount)} canonical unseen row IDs. Note: E2 separates ${fmtInt(keySeenCount)} non-empty seen + ${fmtInt(emptyNameCount)} empty names (sum = ${fmtInt(splitCounts.test)}); E3 M1 reports both 3-way (${fmtInt(keySeenCount)} / ${fmtInt(keyUnseenCount)} / ${fmtInt(emptyNameCount)}) and 2-way complement (${fmtInt(keyComplementSeenCount)} / ${fmtInt(keyUnseenCount)}).`
                : `Only E3 M1 Arms (A, B, C1, C2) were partitioned using case-sensitive exact product_name_normalized (${fmtInt(exactSeenCount)} seen / ${fmtInt(exactUnseenCount)} unseen).`}
            </p>
          </CardHeader>
          <CardContent className="space-y-6">
            {seenUnseenChartData.length > 0 ? (
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={seenUnseenChartData} margin={{ top: 10, right: 16, left: 0, bottom: 32 }}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="name" angle={-15} textAnchor="end" interval={0} height={60} tick={{ fontSize: 10 }} />
                    <YAxis domain={[35, 65]} tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11 }} />
                    <Tooltip
                      formatter={(val) => `${Number(val ?? 0).toFixed(2)}%`}
                      contentStyle={{ fontSize: '12px', borderRadius: '12px' }}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    {(sliceMode === 'all' || sliceMode === 'overall') && (
                      <Bar dataKey="Overall" fill="#10b981" radius={[4, 4, 0, 0]} />
                    )}
                    {(sliceMode === 'all' || sliceMode === 'seen') && (
                      <Bar dataKey="Seen" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                    )}
                    {(sliceMode === 'all' || sliceMode === 'unseen') && (
                      <Bar dataKey="Unseen" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                    )}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : null}

            {/* Comparison Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                    <th className="py-2.5 pr-3">Experiment &amp; Model</th>
                    <th className="py-2.5 px-2">Modality</th>
                    {(sliceMode === 'all' || sliceMode === 'overall') && <th className="py-2.5 px-2 text-right">Overall</th>}
                    {(sliceMode === 'all' || sliceMode === 'seen') && <th className="py-2.5 px-2 text-right">Seen Acc (n)</th>}
                    {(sliceMode === 'all' || sliceMode === 'unseen') && <th className="py-2.5 px-2 text-right">Unseen Acc (n)</th>}
                    {sliceMode === 'all' && <th className="py-2.5 px-2 text-right">Seen − Unseen</th>}
                    <th className="py-2.5 pl-3">Normalization Definition / Availability</th>
                  </tr>
                </thead>
                <tbody>
                  {seenUnseenRows.map(({ model, view }) => (
                    <tr key={model.id} className="border-t border-slate-100 dark:border-slate-800/60">
                      <td className="py-2.5 pr-3 font-semibold text-slate-900 dark:text-white">
                        <span className="mr-1.5 text-[10px] font-bold px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300">
                          {model.experiment}
                        </span>
                        {model.short_name}
                      </td>
                      <td className="py-2.5 px-2 text-slate-600 dark:text-slate-400">{model.modality}</td>
                      {(sliceMode === 'all' || sliceMode === 'overall') && (
                        <td className="py-2.5 px-2 text-right font-mono font-semibold text-slate-900 dark:text-white">
                          {fmtPct(model.full_test?.metrics?.exact_accuracy)}
                        </td>
                      )}
                      {(sliceMode === 'all' || sliceMode === 'seen') && (
                        <td className="py-2.5 px-2 text-right font-mono">
                          {view?.available && view.seen_accuracy !== null && view.seen_accuracy !== undefined
                            ? `${fmtPct(view.seen_accuracy)} (${fmtInt(view.seen_count)})`
                            : 'Unavailable'}
                        </td>
                      )}
                      {(sliceMode === 'all' || sliceMode === 'unseen') && (
                        <td className="py-2.5 px-2 text-right font-mono font-semibold text-violet-700 dark:text-violet-300">
                          {view?.available && view.unseen_accuracy !== null && view.unseen_accuracy !== undefined
                            ? `${fmtPct(view.unseen_accuracy)} (${fmtInt(view.unseen_count)})`
                            : 'Unavailable'}
                        </td>
                      )}
                      {sliceMode === 'all' && (
                        <td className="py-2.5 px-2 text-right font-mono">
                          {view?.available && view.seen_minus_unseen_pp !== null && view.seen_minus_unseen_pp !== undefined
                            ? fmtPp(view.seen_minus_unseen_pp)
                            : '—'}
                        </td>
                      )}
                      <td className="py-2.5 pl-3 text-[11px] text-slate-500 dark:text-slate-400 max-w-xs">
                        {view?.available ? view.definition_label : (view?.unavailable_reason ?? 'Unavailable under this definition')}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>

        {/* Educational Explanation + 2-Row Audit Resolution */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Card>
            <CardHeader>
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">Why Seen &amp; Unseen Accuracy Differ</h4>
            </CardHeader>
            <CardContent className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
              <p><strong>Why seen accuracy is higher:</strong> Products that share a product name with training items (for example, line extensions or package-size variants from the same brand) carry familiar naming patterns the model observed during training.</p>
              <p><strong>Why unseen accuracy measures true generalization:</strong> In real deployment, new grocery items arrive with brand-new product names. Unseen accuracy tests whether the model learned genuine environmental cues rather than memorizing names.</p>
              <p><strong>What a large seen/unseen gap warns about:</strong> A large positive gap signals reliance on product-name familiarity rather than ingredient/material composition. Notice how ingredient-driven signals hold up more steadily on unseen products, so overall accuracy must never hide unseen performance.</p>
            </CardContent>
          </Card>

          <Card className="border-cyan-500/30">
            <CardHeader>
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                Audit Note: Resolving {fmtInt(keyUnseenCount)} vs. {fmtInt(lowerUnseenCount)} Unseen Rows
              </h4>
            </CardHeader>
            <CardContent className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
              <p>{auditDiscrepancy?.explanation ?? 'Saved audit confirms exact vs. canonical punctuation handling.'}</p>
              {auditDiscrepancy?.rows?.length ? (
                <div className="rounded-xl bg-slate-100 dark:bg-slate-800/80 p-3 space-y-1 text-[11px]">
                  {auditDiscrepancy.rows.map((r) => (
                    <div key={r.row_id}>
                      <code>row_id={r.row_id}</code>: <code>{r.product_name_normalized}</code> → key <code>{r.product_name_key}</code>
                    </div>
                  ))}
                </div>
              ) : null}
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                {overview.seen_unseen_audit?.primary_e3_complement_choice}
              </p>
            </CardContent>
          </Card>
        </div>
      </section>

      {/* =================================================================== */}
      {/* SECTION 4: E1 VS E2 VS E3 FULL METRIC BENCHMARK                     */}
      {/* =================================================================== */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <Badge variant="info" className="mb-1.5">Section 3 · Modality Progression</Badge>
            <h3 className="text-xl font-bold text-slate-900 dark:text-white">
              How Adding More Information Changes Prediction Accuracy
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Compare <strong>E1 (Ingredients only)</strong>, <strong>E2 (Product name only)</strong>, <strong>E3 (Product name + ingredients)</strong>, and <strong>E4-A (Metadata-assisted multi-feature)</strong> across ordering, probability quality, and calibration metrics.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100/70 dark:bg-slate-900/70 text-[11px]">
              {(['ALL', 'E1', 'E2', 'E3', 'E4'] as const).map((exp) => (
                <button
                  key={exp}
                  type="button"
                  onClick={() => setExpFilter(exp)}
                  className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                    expFilter === exp
                      ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {exp === 'ALL' ? 'All (E1–E4)' : exp}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => setShowSecondaryMetrics((v) => !v)}
              className="inline-flex items-center gap-1 rounded-xl border border-slate-300 dark:border-slate-700 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
            >
              {showSecondaryMetrics ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
              {showSecondaryMetrics ? 'Hide Secondary Metrics' : 'Show All 10 Metrics (Log Loss / Brier / ECE)'}
            </button>
            <button
              type="button"
              onClick={() => setShowMetricGuide((v) => !v)}
              className="inline-flex items-center gap-1 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-semibold text-cyan-700 dark:text-cyan-300 cursor-pointer"
            >
              <HelpCircle className="h-3.5 w-3.5" />
              {showMetricGuide ? 'Hide Metric Guide' : 'What Each Metric Means'}
            </button>
          </div>
        </div>

        {/* Expandable Plain-English Metric Glossary */}
        {showMetricGuide && (
          <Card className="border-cyan-500/30">
            <CardContent className="p-5 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
              {METRIC_GLOSSARY.map((item) => (
                <div key={item.key} className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                    <Info className="h-3.5 w-3.5 text-cyan-500 shrink-0" />
                    {item.name}
                  </p>
                  <p className="text-slate-700 dark:text-slate-200">{item.summary}</p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">{item.detail}</p>
                </div>
              ))}
            </CardContent>
          </Card>
        )}

        {/* E1 / E2 / E3 Modality Experiment Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <Card>
            <CardContent className="p-4 text-xs space-y-1">
              <Badge variant="emerald">E1 · Ingredients Only</Badge>
              <p className="font-bold text-slate-900 dark:text-white pt-1">input: <code>ingredients_normalized</code></p>
              <p className="text-slate-500 dark:text-slate-400">Measures composition signal alone on ingredient-disjoint splits (0% ingredient overlap between train and test).</p>
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-4 text-xs space-y-1">
              <Badge variant="info">E2 · Product Name Only</Badge>
              <p className="font-bold text-slate-900 dark:text-white pt-1">input: <code>product_name_normalized</code></p>
              <p className="text-slate-500 dark:text-slate-400">Measures what category/commodity keywords in titles alone can infer (excluding ingredients, packaging, and nutrition).</p>
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-4 text-xs space-y-1">
              <Badge variant="amber">E3 · Product Name + Ingredients</Badge>
              <p className="font-bold text-slate-900 dark:text-white pt-1">input: both normalized fields (Model 1 complete; M2–M5 pending)</p>
              <p className="text-slate-500 dark:text-slate-400">Tests whether combining title context with ingredient composition beats either single modality alone.</p>
            </CardContent>
          </Card>
        </div>

        {/* Full Comparison Table */}
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                Saved Test-Set Benchmark Across E1–E3 (Test n = {fmtInt(splitCounts.test)} · Val n = {fmtInt(splitCounts.validation)})
              </h4>
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                Hover headers for quick metric definitions
              </span>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                  <th className="py-2.5 pr-3">Model</th>
                  <th className="py-2.5 px-2">Evaluation Basis</th>
                  <th className="py-2.5 px-2 text-right" title="Exact 7-grade match">Exact Acc</th>
                  <th className="py-2.5 px-2 text-right" title="Correct or within ±1 grade">Adj ±1</th>
                  <th className="py-2.5 px-2 text-right" title="Good / Mid / Bad group accuracy">3-Tier</th>
                  <th className="py-2.5 px-2 text-right" title="Equal-weight F1 across all 7 grades">Macro-F1</th>
                  <th className="py-2.5 px-2 text-right" title="Ordinal distance in grades (lower better)">MAE ↓</th>
                  <th className="py-2.5 px-2 text-right" title="Quadratic Weighted Kappa">QWK</th>
                  {showSecondaryMetrics && (
                    <>
                      <th className="py-2.5 px-2 text-right" title="Support-weighted F1">Weighted-F1</th>
                      <th className="py-2.5 px-2 text-right" title="Probability log loss (lower better)">Log Loss ↓</th>
                      <th className="py-2.5 px-2 text-right" title="Brier probability error (lower better)">Brier ↓</th>
                      <th className="py-2.5 px-2 text-right" title="Expected Calibration Error (lower better)">ECE ↓</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {filteredModels.map((m) => {
                  const tm = m.full_test?.metrics
                  return (
                    <tr key={m.id} className="border-t border-slate-100 dark:border-slate-800/60 hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                      <td className="py-2.5 pr-3 font-semibold text-slate-900 dark:text-white">
                        <span className="mr-1.5 text-[10px] font-bold px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800">
                          {m.experiment}
                        </span>
                        {m.short_name}
                      </td>
                      <td className="py-2.5 px-2 text-[11px] text-slate-500 dark:text-slate-400">{m.evaluation_unit}</td>
                      <td className="py-2.5 px-2 text-right font-mono font-bold text-emerald-700 dark:text-emerald-300">
                        {fmtPct(tm?.exact_accuracy)}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtPct(tm?.adjacent_accuracy_pm1)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtPct(tm?.three_tier_accuracy)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(tm?.macro_f1)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(tm?.ordinal_mae)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(tm?.qwk)}</td>
                      {showSecondaryMetrics && (
                        <>
                          <td className="py-2.5 px-2 text-right font-mono">{fmtNum(tm?.weighted_f1)}</td>
                          <td className="py-2.5 px-2 text-right font-mono">{fmtNum(tm?.multiclass_log_loss)}</td>
                          <td className="py-2.5 px-2 text-right font-mono">{fmtNum(tm?.multiclass_brier_score)}</td>
                          <td className="py-2.5 px-2 text-right font-mono">{fmtNum(tm?.ece)}</td>
                        </>
                      )}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </section>

      {/* =================================================================== */}
      {/* SECTION 5: E3 MODEL 1 — COMPARING A, B, C1 AND C2                   */}
      {/* =================================================================== */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <Badge variant="amber" className="mb-1.5">Section 4 · E3 Model 1 Deep Dive</Badge>
            <h3 className="text-xl font-bold text-slate-900 dark:text-white">
              E3 Model 1: Comparing A, B, C1 and C2
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Hyperparameter regularization <code>C</code> was selected strictly on <strong>Validation Macro-F1</strong> (not test accuracy). Test metrics evaluate generalization afterward.
            </p>
          </div>
          <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100/70 dark:bg-slate-900/70 text-[11px]">
            <button
              type="button"
              onClick={() => setE3DefMode('exact_normalized')}
              className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                e3DefMode === 'exact_normalized'
                  ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Exact Name ({fmtInt(exactSeenCount)} / {fmtInt(exactUnseenCount)})
            </button>
            <button
              type="button"
              onClick={() => setE3DefMode('product_name_key')}
              className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                e3DefMode === 'product_name_key'
                  ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Key Complement ({fmtInt(keyComplementSeenCount)} / {fmtInt(keyUnseenCount)})
            </button>
          </div>
        </div>

        {/* C1 vs C2 Architectural Difference */}
        {!e3 ? (
          <Card className="border-amber-500/30">
            <CardContent className="p-5 text-xs text-amber-800 dark:text-amber-300">
              E3 Model 1 detailed showcase metrics are currently unavailable.
            </CardContent>
          </Card>
        ) : (
        <>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
          {e3Arms.map((arm) => {
            const dimInfo = e3.feature_dimensions?.experiments?.[arm]
            return (
              <Card key={arm} glowing={arm === 'C1'}>
                <CardContent className="p-4 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-bold text-slate-900 dark:text-white">{e3ArmLabels[arm].title}</span>
                    <Badge variant={arm === 'C1' ? 'emerald' : 'outline'}>{e3ArmLabels[arm].badge}</Badge>
                  </div>
                  <p className="text-slate-600 dark:text-slate-300">{e3ArmLabels[arm].subtitle}</p>
                  {dimInfo && (
                    <div className="rounded-lg bg-slate-100 dark:bg-slate-800/80 p-2 font-mono text-[11px] space-y-0.5">
                      <div>Features: {fmtInt(dimInfo.total_features)}</div>
                      <div>Word: {fmtInt(dimInfo.word_vocab_size)} · Char: {fmtInt(dimInfo.char_vocab_size)}</div>
                      {dimInfo.block_dimensions && (
                        <div className="text-[10px] text-emerald-700 dark:text-emerald-300">
                          Blocks: {fmtInt(dimInfo.block_dimensions.name_word)} | {fmtInt(dimInfo.block_dimensions.name_char)} | {fmtInt(dimInfo.block_dimensions.ingredient_word)} | {fmtInt(dimInfo.block_dimensions.ingredient_char)}
                        </div>
                      )}
                    </div>
                  )}
                </CardContent>
              </Card>
            )
          })}
        </div>

        {/* A, B, C1, C2 Validation + Test + Seen/Unseen Table */}
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                Validation Selection vs. Untouched Test Results (A, B, C1, C2)
              </h4>
              <Badge variant="outline">Balanced class_weight excluded cleanly (incomplete on C2; sensitivity check ran separately)</Badge>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-3">Arm</th>
                  <th className="py-2 px-2 text-right bg-cyan-500/5">Val Macro-F1 (Select)</th>
                  <th className="py-2 px-2 text-right bg-cyan-500/5">Val Exact</th>
                  <th className="py-2 px-2 text-right">Test Exact</th>
                  <th className="py-2 px-2 text-right">Adj ±1</th>
                  <th className="py-2 px-2 text-right">3-Tier</th>
                  <th className="py-2 px-2 text-right">Test F1</th>
                  <th className="py-2 px-2 text-right">QWK</th>
                  <th className="py-2 px-2 text-right">MAE ↓</th>
                  <th className="py-2 px-2 text-right">Log Loss ↓</th>
                  <th className="py-2 px-2 text-right">Brier ↓</th>
                  <th className="py-2 px-2 text-right">ECE ↓</th>
                  <th className="py-2 px-2 text-right">Seen Exact</th>
                  <th className="py-2 px-2 text-right">Unseen Exact</th>
                </tr>
              </thead>
              <tbody>
                {e3Arms.map((arm) => {
                  const v = e3.validation_metrics?.[arm] as Record<string, number> | undefined
                  const t = e3.test_metrics?.[arm] as Record<string, number> | undefined
                  const subExact = e3.subgroup_metrics?.exact_normalized_complement?.[arm]
                  const subKey = e3.subgroup_metrics?.key_complement?.[arm]
                  const seenAcc =
                    e3DefMode === 'exact_normalized'
                      ? (subExact?.name_seen?.exact_accuracy as number | undefined)
                      : (subKey?.name_seen_plus_empty?.exact_accuracy as number | undefined)
                  const unseenAcc =
                    e3DefMode === 'exact_normalized'
                      ? (subExact?.name_unseen?.exact_accuracy as number | undefined)
                      : (subKey?.name_unseen_4650?.exact_accuracy as number | undefined)

                  return (
                    <tr key={arm} className="border-t border-slate-100 dark:border-slate-800/60">
                      <td className="py-2.5 pr-3 font-bold text-slate-900 dark:text-white">{arm}</td>
                      <td className="py-2.5 px-2 text-right font-mono bg-cyan-500/5 font-semibold text-cyan-700 dark:text-cyan-300">
                        {fmtNum(v?.macro_f1)}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono bg-cyan-500/5">{fmtPct(v?.exact_accuracy)}</td>
                      <td className="py-2.5 px-2 text-right font-mono font-bold text-emerald-700 dark:text-emerald-300">
                        {fmtPct(t?.exact_accuracy)}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtPct(t?.adjacent_accuracy_pm1)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtPct(t?.three_tier_accuracy)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(t?.macro_f1)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(t?.qwk)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(t?.ordinal_mae)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(t?.multiclass_log_loss)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(t?.multiclass_brier_score)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtNum(t?.ece)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtPct(seenAcc)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{fmtPct(unseenAcc)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </CardContent>
        </Card>

        {/* Subsection: How Did We Check Whether the Improvement Was Real? */}
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h4 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                  <Scale className="h-4 w-4 text-emerald-500" />
                  How Did We Check Whether the Improvement Was Real?
                </h4>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Paired McNemar tests evaluate two models on the exact same test products, and Holm adjustment controls false positives across multiple comparisons.
                </p>
              </div>
              <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100/70 dark:bg-slate-900/70 text-[11px]">
                <button
                  type="button"
                  onClick={() => setPairedScope('full_test')}
                  className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                    pairedScope === 'full_test'
                      ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Full Test (n = {fmtInt(splitCounts.test)})
                </button>
                <button
                  type="button"
                  onClick={() => setPairedScope('test_name_unseen')}
                  className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                    pairedScope === 'test_name_unseen'
                      ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-300 shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Canonical Unseen Subset (n = {fmtInt(keyUnseenCount)})
                </button>
              </div>
            </div>
          </CardHeader>
          <CardContent className="space-y-5 text-xs">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">McNemar’s Paired Test</p>
                <p className="text-slate-600 dark:text-slate-300">Counts how many individual products Model A got right while Model B missed vs. vice versa. Much stronger than comparing standalone averages.</p>
              </div>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">Raw vs. Holm-Adjusted p-value</p>
                <p className="text-slate-600 dark:text-slate-300">Raw p-value reflects a single comparison; Holm adjustment tightens significance across all {fmtInt(e3PairedBlock?.n_comparisons_in_holm_family)} tested hypotheses so coincidental wins are filtered out.</p>
              </div>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">Significant vs. Indistinguishable</p>
                <p className="text-slate-600 dark:text-slate-300">When Holm p &lt; 0.05, the gap reflects real systematic differences on shared rows; when p ≥ 0.05, two models perform statistically indistinguishably on the test split.</p>
              </div>
            </div>

            {/* External + Same-Family Holm Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                    <th className="py-2 pr-3">C1 Compared Against (n={pairedScope === 'full_test' ? fmtInt(splitCounts.test) : fmtInt(keyUnseenCount)})</th>
                    <th className="py-2 px-2">Comparison Type</th>
                    <th className="py-2 px-2 text-right">Δ Exact Acc</th>
                    <th className="py-2 px-2 text-right">Δ Macro-F1</th>
                    <th className="py-2 px-2 text-right">Δ QWK</th>
                    <th className="py-2 px-2 text-right">Raw p-value</th>
                    <th className="py-2 px-2 text-right">Holm p-value</th>
                    <th className="py-2 pl-2">Verdict</th>
                  </tr>
                </thead>
                <tbody>
                  {e3PairedRows.map(({ label, entry }) => {
                    const holm = entry.mcnemar.holm_adjusted_p_value ?? entry.mcnemar.raw_p_value
                    const sig = holm < 0.05
                    const sameFam = entry.comparison_type === 'same_family_controlled'
                    return (
                      <tr key={label} className="border-t border-slate-100 dark:border-slate-800/60">
                        <td className="py-2 pr-3 font-semibold text-slate-900 dark:text-white">{label}</td>
                        <td className="py-2 px-2">
                          <Badge variant={sameFam ? 'emerald' : 'outline'}>
                            {sameFam ? 'Same-Family Controlled' : 'Exploratory Cross-Family'}
                          </Badge>
                        </td>
                        <td className="py-2 px-2 text-right font-mono">{fmtPp(entry.delta_c1_minus_comp?.exact_accuracy_pp)}</td>
                        <td className="py-2 px-2 text-right font-mono">{fmtNum(entry.delta_c1_minus_comp?.macro_f1, 4)}</td>
                        <td className="py-2 px-2 text-right font-mono">{fmtNum(entry.delta_c1_minus_comp?.qwk, 4)}</td>
                        <td className="py-2 px-2 text-right font-mono">{fmtPValue(entry.mcnemar.raw_p_value)}</td>
                        <td className="py-2 px-2 text-right font-mono font-semibold">{fmtPValue(holm)}</td>
                        <td className="py-2 pl-2">
                          <span className={`font-semibold ${sig ? 'text-emerald-700 dark:text-emerald-300' : 'text-slate-500 dark:text-slate-400'}`}>
                            {sig
                              ? (entry.delta_c1_minus_comp?.exact_accuracy_pp ?? 0) > 0
                                ? 'C1 higher (Holm p < 0.05)'
                                : 'Comparator higher (Holm p < 0.05)'
                              : 'Statistically indistinguishable'}
                          </span>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>

            {/* Internal C1 vs C2 / A / B Ablation Table */}
            <div className="space-y-2">
              <h5 className="font-bold text-slate-900 dark:text-white">
                Internal E3 Ablations (including C1 vs. C2 Paired Comparisons)
              </h5>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                      <th className="py-2 pr-3">Internal Comparison</th>
                      <th className="py-2 px-2 text-right">Rows</th>
                      <th className="py-2 px-2 text-right">Δ Exact Acc</th>
                      <th className="py-2 px-2 text-right">Δ Macro-F1</th>
                      <th className="py-2 px-2 text-right">Δ QWK</th>
                      <th className="py-2 px-2 text-right">C1✓ Only vs Comp✓ Only</th>
                      <th className="py-2 px-2 text-right">Raw p-value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {e3InternalRows.map(({ label, entry }) => (
                      <tr key={label} className="border-t border-slate-100 dark:border-slate-800/60">
                        <td className="py-2 pr-3 font-semibold text-slate-900 dark:text-white">{label}</td>
                        <td className="py-2 px-2 text-right font-mono">{fmtInt(entry.n_rows)}</td>
                        <td className="py-2 px-2 text-right font-mono">{fmtPp(entry.delta_c1_minus_comp?.exact_accuracy_pp)}</td>
                        <td className="py-2 px-2 text-right font-mono">{fmtNum(entry.delta_c1_minus_comp?.macro_f1, 4)}</td>
                        <td className="py-2 px-2 text-right font-mono">{fmtNum(entry.delta_c1_minus_comp?.qwk, 4)}</td>
                        <td className="py-2 px-2 text-right font-mono">
                          {entry.mcnemar.c1_correct_comp_wrong} vs {entry.mcnemar.comp_correct_c1_wrong}
                        </td>
                        <td className="py-2 px-2 text-right font-mono font-semibold">{fmtPValue(entry.mcnemar.raw_p_value)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Honest C1 Selection Explanation (4 Required Distinctions) */}
            <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/[0.06] p-4 space-y-3">
              <p className="font-bold text-sm text-slate-900 dark:text-white flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                Why C1 Was Selected as the Primary Combined Representation (Without Overclaiming)
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div className="rounded-xl bg-white/70 dark:bg-slate-900/70 p-3 space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">1. Best Numerical Metric vs. Architecture</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    C1 and C2 achieve nearly identical test scores: C2 is slightly higher on test exact accuracy and QWK/unseen, whereas C1 has slightly lower log loss and essentially tied full-test exact accuracy — their McNemar test confirms they are statistically indistinguishable.
                  </p>
                </div>
                <div className="rounded-xl bg-white/70 dark:bg-slate-900/70 p-3 space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">2. Best Validation-Selected Configuration</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    Inside every arm (A, B, C1, C2), the hyperparameter <code>C</code> was chosen strictly by Validation Macro-F1 before touching the test split.
                  </p>
                </div>
                <div className="rounded-xl bg-white/70 dark:bg-slate-900/70 p-3 space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">3. Primary Research Architecture (Interpretability)</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    C1 fits four independent TF-IDF blocks (<code>[name_word | name_char | ingredient_word | ingredient_char]</code>), keeping name weights cleanly separated from ingredient weights and avoiding C2’s artificial <code>[SEP]</code> boundary character n-grams.
                  </p>
                </div>
                <div className="rounded-xl bg-white/70 dark:bg-slate-900/70 p-3 space-y-1">
                  <p className="font-bold text-slate-900 dark:text-white">4. Statistically Supported Gain Over Single Modalities</p>
                  <p className="text-slate-600 dark:text-slate-300">
                    Both on the full test set ({fmtInt(splitCounts.test)}) and the common canonical unseen set ({fmtInt(keyUnseenCount)}), C1 significantly outperforms single-modality Arm A (ingredients only) and Arm B (product name only) after Holm multiple-comparison correction.
                  </p>
                </div>
              </div>
              <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-3 space-y-1">
                <p className="font-bold text-slate-900 dark:text-white">
                  5. Standardizing E3 Models M2–M5 on C1 Only
                </p>
                <p className="text-slate-700 dark:text-slate-200">
                  E3 Model 1 executed all four arms (A, B, C1, C2) specifically to settle two questions once: whether combining modalities outperforms individual modalities (A &amp; B), and which fusion structure to carry forward (C1 separate blocks vs. C2 joined string). Because C1 significantly beats A and B while keeping product-name and ingredient features strictly separated for attribution without statistical loss vs. C2, <strong>E3 Models M2 through M5 will run using C1 only</strong> instead of repeating A, B, and C2 ablations for each model family.
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
        </>
        )}
      </section>

      {/* =================================================================== */}
      {/* SECTION 6: WHAT DID WE LEARN FROM E1 TO E3?                         */}
      {/* =================================================================== */}
      <section className="space-y-4">
        <div>
          <Badge variant="emerald" className="mb-1.5">Section 5 · Research Story</Badge>
          <h3 className="text-xl font-bold text-slate-900 dark:text-white">
            What Did We Learn From E1 to E3?
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Why the experiments were executed in this sequence, and what each stage established.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-stretch">
          <Card>
            <CardContent className="p-5 flex flex-col justify-between h-full space-y-3 text-xs">
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Badge variant="emerald">Step 1 · E1</Badge>
                  <FlaskConical className="h-4 w-4 text-emerald-500" />
                </div>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">Ingredients-Only Baseline</h4>
                <p className="text-slate-600 dark:text-slate-300">
                  <strong>Question:</strong> How accurately can Eco-Grade be predicted using only what the food is made of, with zero product-name leakage?
                </p>
                <p className="text-slate-600 dark:text-slate-300">
                  <strong>Finding:</strong> Ingredient composition carries real environmental signal without relying on memorized titles. Adding position weighting (1/i) and TF-IDF SVD over LaBSE reached the strongest E1 score.
                </p>
              </div>
              {bestE1 && (
                <div className="rounded-xl bg-slate-100 dark:bg-slate-800/80 p-3 font-mono text-[11px]">
                  Strongest E1 ({bestE1.short_name}): <strong>{fmtPct(bestE1.full_test?.metrics?.exact_accuracy)}</strong> exact ({fmtPct(bestE1.full_test?.metrics?.adjacent_accuracy_pm1)} ±1)
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-5 flex flex-col justify-between h-full space-y-3 text-xs">
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Badge variant="info">Step 2 · E2</Badge>
                  <GitBranch className="h-4 w-4 text-cyan-500" />
                </div>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">Product-Name-Only Baseline</h4>
                <p className="text-slate-600 dark:text-slate-300">
                  <strong>Question:</strong> How much accuracy comes purely from product titles, and does it drop on brand-new unseen product names?
                </p>
                <p className="text-slate-600 dark:text-slate-300">
                  <strong>Finding:</strong> Product titles alone infer category clues, but score noticeably higher on previously seen names than on the {fmtInt(keyUnseenCount)} unseen test products—proving why seen vs. unseen tracking is vital.
                </p>
              </div>
              {bestE2 && (
                <div className="rounded-xl bg-slate-100 dark:bg-slate-800/80 p-3 font-mono text-[11px]">
                  Best E2 ({bestE2.short_name}): <strong>{fmtPct(bestE2.full_test?.metrics?.exact_accuracy)}</strong> full · <strong>{fmtPct(resolveKeyView(bestE2)?.unseen_accuracy)}</strong> unseen
                </div>
              )}
            </CardContent>
          </Card>

          <Card className="border-emerald-500/30">
            <CardContent className="p-5 flex flex-col justify-between h-full space-y-3 text-xs">
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Badge variant="amber">Step 3 · E3</Badge>
                  <Layers className="h-4 w-4 text-amber-500" />
                </div>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">Combined Product Name + Ingredients</h4>
                <p className="text-slate-600 dark:text-slate-300">
                  <strong>Question:</strong> Does combining product name and ingredients beat each modality alone on the exact same linear model family?
                </p>
                <p className="text-slate-600 dark:text-slate-300">
                  <strong>Finding:</strong> E3 Model 1 (C1 LogReg), E3 Model 2 (C1 XGBoost), and E3 Model 3 (C1 Concatenated LaBSE Dual CORAL/Softmax MLP) all significantly beat their corresponding single-modality E1/E2 baselines after Holm correction, while C1 LogReg and C1 XGBoost remain competitive across E3. E3 Models M4–M5 standardize directly on C1 only.
                </p>
              </div>
              {e3C1Model && (
                <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 p-3 font-mono text-[11px] text-emerald-800 dark:text-emerald-200">
                  E3 M1 Primary C1: <strong>{fmtPct(e3C1Model.full_test?.metrics?.exact_accuracy)}</strong> exact · <strong>{fmtPct(e3C1Model.seen_unseen?.product_name_key_complement?.unseen_accuracy)}</strong> canonical unseen
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </section>
    </div>
  )
}
