import { useState } from 'react'
import {
  Sparkles,
  Layers,
  BarChart3,
  Sliders,
  Target,
  ShieldAlert,
  Cpu,
  Zap,
  Activity,
} from 'lucide-react'
import {
  api,
  BASELINE_MODEL_DETAILS,
  type BaselineExplainResult,
} from '../lib/api'
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  GradeBadge,
  Input,
  StatCard,
  Tabs,
  Textarea,
  type TabItem,
} from './ui/primitives'

const REVIEW1_TABS: TabItem[] = [
  { id: 'overview', label: 'Overview (Baseline)', icon: <Activity className="h-4 w-4" /> },
  { id: 'predict', label: 'Predict & Explain', icon: <Sparkles className="h-4 w-4" />, badge: 'Baseline' },
  { id: 'model-details', label: 'Baseline Model Details', icon: <Cpu className="h-4 w-4" />, badge: 'Lowest Acc' },
  { id: 'product-compare', label: 'Product Comparison', icon: <BarChart3 className="h-4 w-4" /> },
  { id: 'metrics', label: 'Baseline Metrics', icon: <Target className="h-4 w-4" /> },
]

const PRESETS = [
  {
    name: 'Hazelnut Cocoa Spread',
    ingredients: 'sugar, palm oil, hazelnuts 13%, skimmed milk powder 8.7%, fat-reduced cocoa 7.4%, emulsifier (soya lecithin), vanillin',
    packaging: 'glass jar, plastic lid',
    category: 'Spreads / Chocolate spreads',
    baseline_grade: 'D',
    enhanced_grade: 'E',
    why_diff: 'Baseline blurs palm oil impact into dense vector; Enhanced detects high agricultural footprint and rates E.',
  },
  {
    name: 'Organic Rolled Oats',
    ingredients: '100% whole grain organic rolled oats',
    packaging: 'paper bag, recyclable paper sleeve',
    category: 'Cereals / Rolled oats',
    baseline_grade: 'B',
    enhanced_grade: 'A',
    why_diff: 'Baseline lacks structured organic certification features; Enhanced detects en:organic label and rates A.',
  },
  {
    name: 'Beef & Cheese Lasagna',
    ingredients: 'water, durum wheat semolina, minced beef 18%, tomatoes, mozzarella cheese, palm oil, modified starch, salt, spices',
    packaging: 'aluminium tray, plastic film',
    category: 'Prepared meals / Pasta dishes',
    baseline_grade: 'D',
    enhanced_grade: 'E',
    why_diff: 'Baseline underestimates beef + aluminum LCA impact; Enhanced triggers heavy penalty.',
  },
  {
    name: 'Plant-Based Oat Milk',
    ingredients: 'water, oats 10%, sunflower oil, sea salt, calcium carbonate, vitamin D2',
    packaging: 'tetra pak carton, plastic cap',
    category: 'Beverages / Plant-based milks',
    baseline_grade: 'B',
    enhanced_grade: 'A',
    why_diff: 'Baseline assigns general beverage prior; Enhanced recognizes plant-based formula & packaging.',
  },
]

export function Review1BaselineView() {
  const [tab, setTab] = useState('overview')

  // Predict state
  const [ingredients, setIngredients] = useState(PRESETS[0].ingredients)
  const [packaging, setPackaging] = useState(PRESETS[0].packaging)
  const [loading, setLoading] = useState(false)
  const [explainResult, setExplainResult] = useState<BaselineExplainResult | null>(null)
  const [error, setError] = useState('')

  const base = BASELINE_MODEL_DETAILS

  async function handlePredict(customIng?: string, customPkg?: string) {
    const ing = customIng ?? ingredients
    const pkg = customPkg ?? packaging
    setLoading(true)
    setError('')
    try {
      const res = await api.explainBaseline({ ingredients: ing, packaging: pkg })
      setExplainResult(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Baseline inference failed')
    } finally {
      setLoading(false)
    }
  }

  function applyPreset(p: typeof PRESETS[0]) {
    setIngredients(p.ingredients)
    setPackaging(p.packaging)
    handlePredict(p.ingredients, p.packaging)
  }

  return (
    <div className="space-y-8">
      {/* Review 1 Banner */}
      <div className="rounded-3xl border border-amber-500/30 bg-gradient-to-r from-amber-500/[0.08] via-slate-900/[0.02] to-transparent dark:from-amber-500/[0.12] dark:via-transparent dark:to-transparent p-6 sm:p-7 relative overflow-hidden">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1.5 max-w-2xl">
            <div className="flex items-center gap-2">
              <Badge variant="amber" dot>
                Review 1 Milestone
              </Badge>
              <span className="text-xs font-semibold text-slate-500 dark:text-slate-400">
                Baseline Architecture Evaluation
              </span>
            </div>
            <h2 className="text-xl sm:text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white">
              Baseline Model: Dense Embedding & Text-Only Architecture
            </h2>
            <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
              In Review 1, the baseline model was established using 768-d dense sentence embeddings (LaBSE) without structured packaging or category tokens, achieving <strong className="text-amber-700 dark:text-amber-400 font-mono font-bold">53.84% accuracy</strong> (the lowest accuracy baseline). All predictions and metrics on this page evaluate this initial model.
            </p>
          </div>
          <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-center shrink-0 min-w-[160px]">
            <p className="text-[10px] font-bold uppercase tracking-wider text-amber-800 dark:text-amber-300">
              Baseline Exact Match
            </p>
            <p className="text-3xl font-black font-mono text-amber-700 dark:text-amber-400">
              53.84%
            </p>
            <p className="text-[11px] text-amber-800/80 dark:text-amber-300/80 mt-0.5">
              -5.98 pp vs Enhanced
            </p>
          </div>
        </div>
      </div>

      {/* Navigation Sub-Tabs */}
      <Tabs tabs={REVIEW1_TABS} value={tab} onChange={setTab} />

      {/* =========================================================================
          TAB 1: OVERVIEW
         ========================================================================= */}
      {tab === 'overview' && (
        <div className="space-y-8">
          {/* Top KPI Cards for Baseline */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatCard
              label="Baseline 5-Class Accuracy"
              value={`${(base.accuracy * 100).toFixed(2)}%`}
              hint="Exact match on test set (lowest among 4 models)"
              badgeText="Baseline Lowest"
              icon={<ShieldAlert className="h-5 w-5 text-amber-500" />}
            />
            <StatCard
              label="Adjacent Accuracy (±1)"
              value={`${(base.adjacent_accuracy * 100).toFixed(2)}%`}
              hint="Within one Eco-Score grade"
              badgeText="87.6% Baseline"
              icon={<Target className="h-5 w-5" />}
            />
            <StatCard
              label="3-Tier Consumer Accuracy"
              value={`${(base.tier3_accuracy * 100).toFixed(2)}%`}
              hint="Good (A–B) / Mid (C) / Bad (D–E)"
              icon={<BarChart3 className="h-5 w-5" />}
            />
            <StatCard
              label="Structured Features"
              value="0 / 224"
              hint="Baseline lacks all packaging & nutrition tokens"
              icon={<Layers className="h-5 w-5" />}
            />
          </div>

          {/* Quick Presets for Baseline Trial */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                <Zap className="h-3.5 w-3.5 text-amber-500" />
                Test Real Products on Baseline Model
              </p>
              <span className="text-xs text-slate-500 dark:text-slate-400">Review 1 quick trial</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {PRESETS.map((p) => (
                <button
                  key={p.name}
                  type="button"
                  onClick={() => applyPreset(p)}
                  className="p-3.5 rounded-2xl border text-left transition-all duration-150 border-slate-200 dark:border-slate-800 bg-white/70 dark:bg-slate-900/70 hover:border-amber-500/40 hover:bg-white dark:hover:bg-slate-800 cursor-pointer space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-bold text-xs text-slate-900 dark:text-white line-clamp-1">
                      {p.name}
                    </span>
                    <Badge variant="amber">Base: {p.baseline_grade}</Badge>
                  </div>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug line-clamp-2">
                    {p.why_diff}
                  </p>
                </button>
              ))}
            </div>
          </div>

          {/* Live Baseline Prediction Playground */}
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                  <Sliders className="h-4 w-4 text-amber-500" />
                  Baseline Formulation Playground
                </h3>
                <Badge variant="amber">Review 1 Baseline Inference</Badge>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Run formulations through the LaBSE dense embedding baseline model
              </p>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Ingredients Text
                  </label>
                  <Textarea
                    rows={3}
                    value={ingredients}
                    onChange={(e) => setIngredients(e.target.value)}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Packaging Text (Ignored by Baseline Model)
                  </label>
                  <Input
                    value={packaging}
                    onChange={(e) => setPackaging(e.target.value)}
                    placeholder="e.g. plastic bottle, cardboard"
                  />
                  <p className="mt-1.5 text-[11px] text-amber-700 dark:text-amber-400">
                    ⚠️ Note: Baseline model does not have structured tokens for packaging, causing recipe conflict errors.
                  </p>
                </div>
              </div>
              <Button
                variant="glow"
                className="w-full"
                onClick={() => handlePredict()}
                isLoading={loading}
              >
                <Sparkles className="h-4 w-4" />
                {loading ? 'Running Baseline Inference…' : 'Predict Using Baseline Model'}
              </Button>

              {explainResult && (
                <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800 space-y-4">
                  <div className="flex flex-col sm:flex-row items-center justify-between gap-4 p-4 rounded-2xl bg-amber-500/[0.06] border border-amber-500/20">
                    <div className="flex items-center gap-4">
                      <GradeBadge grade={explainResult.prediction.grade} size="lg" />
                      <div>
                        <div className="flex items-baseline gap-2">
                          <span className="font-mono text-2xl font-black text-slate-900 dark:text-white">
                            {(explainResult.prediction.confidence * 100).toFixed(1)}%
                          </span>
                          <span className="text-xs font-semibold text-slate-500">
                            Baseline Confidence
                          </span>
                        </div>
                        <p className="text-xs text-slate-500">
                          3-Tier: {explainResult.prediction.tier.toUpperCase()}
                        </p>
                      </div>
                    </div>

                    <div className="rounded-xl bg-white/80 dark:bg-slate-900/80 p-3 border border-slate-200/80 dark:border-slate-800/80 text-xs max-w-sm space-y-1">
                      <span className="font-bold text-emerald-700 dark:text-emerald-400 block">
                        Enhanced Model Comparison:
                      </span>
                      <p className="text-slate-600 dark:text-slate-300">
                        {explainResult.enhanced_contrast.reason_for_difference}
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* =========================================================================
          TAB 2: PREDICT & EXPLAIN (BASELINE FOCUS)
         ========================================================================= */}
      {tab === 'predict' && (
        <div className="grid gap-6 lg:grid-cols-12 items-start">
          <div className="lg:col-span-5 space-y-4">
            <Card>
              <CardHeader>
                <div className="flex items-center justify-between">
                  <h3 className="text-base font-bold text-slate-900 dark:text-white">
                    Baseline Predictor
                  </h3>
                  <Badge variant="amber">Dense Text Only</Badge>
                </div>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  LaBSE multilingual embedding encoder without multi-hot features
                </p>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <label className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Ingredients Text
                  </label>
                  <Textarea
                    rows={4}
                    value={ingredients}
                    onChange={(e) => setIngredients(e.target.value)}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Packaging (Unindexed in Baseline)
                  </label>
                  <Input
                    value={packaging}
                    onChange={(e) => setPackaging(e.target.value)}
                  />
                </div>
                <Button
                  variant="glow"
                  className="w-full"
                  onClick={() => handlePredict()}
                  isLoading={loading}
                >
                  <Sparkles className="h-4 w-4" />
                  {loading ? 'Evaluating Baseline…' : 'Predict & Explain (Baseline)'}
                </Button>
                {error && (
                  <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-700 dark:text-rose-300">
                    {error}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          <div className="lg:col-span-7 space-y-5">
            {explainResult ? (
              <>
                <Card glowing className="border-amber-500/30">
                  <CardHeader>
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                        Baseline Prediction Result
                      </span>
                      <Badge variant="amber">Review 1 Baseline Output</Badge>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-5">
                    <div className="flex items-center gap-4 bg-slate-50 dark:bg-slate-900/60 p-4 rounded-xl border border-slate-200/60 dark:border-slate-800/60">
                      <GradeBadge grade={explainResult.prediction.grade} size="hero" />
                      <div>
                        <div className="flex items-baseline gap-2">
                          <span className="font-mono text-3xl font-black text-slate-900 dark:text-white">
                            {(explainResult.prediction.confidence * 100).toFixed(1)}%
                          </span>
                          <span className="text-xs font-semibold text-slate-500">
                            Confidence
                          </span>
                        </div>
                        <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                          Diffused probability across adjacent grades (uncertain threshold)
                        </p>
                      </div>
                    </div>

                    {/* Probability Distribution */}
                    <div className="space-y-2">
                      <p className="text-xs font-bold uppercase tracking-wider text-slate-500">
                        Baseline 5-Class Probability Distribution
                      </p>
                      <div className="grid grid-cols-5 gap-2">
                        {(['a', 'b', 'c', 'd', 'e'] as const).map((g) => {
                          const prob = explainResult.prediction.probabilities[g] ?? 0
                          const isWin = g === explainResult.prediction.grade.toLowerCase()
                          return (
                            <div
                              key={g}
                              className={`p-2 rounded-xl border flex flex-col items-center ${
                                isWin
                                  ? 'border-amber-500 bg-amber-500/10 ring-1 ring-amber-500/30'
                                  : 'border-slate-200 dark:border-slate-800 bg-white/40 dark:bg-slate-900/40'
                              }`}
                            >
                              <span className="text-xs font-bold font-mono uppercase">{g}</span>
                              <span className="font-mono text-xs font-extrabold mt-1 text-slate-900 dark:text-slate-100">
                                {(prob * 100).toFixed(1)}%
                              </span>
                            </div>
                          )
                        })}
                      </div>
                    </div>

                    {/* Comparison Delta vs Enhanced */}
                    <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/[0.06] p-4 space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-emerald-800 dark:text-emerald-300">
                          Enhanced Model Delta (Review 2 Target):
                        </span>
                        <Badge variant="emerald">
                          Grade {explainResult.enhanced_contrast.grade.toUpperCase()} ({(explainResult.enhanced_contrast.confidence * 100).toFixed(1)}%)
                        </Badge>
                      </div>
                      <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                        {explainResult.enhanced_contrast.reason_for_difference}
                      </p>
                    </div>
                  </CardContent>
                </Card>

                {/* Baseline SHAP Limitations */}
                <Card>
                  <CardHeader>
                    <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                      Baseline Token Drivers & Information Bottlenecks
                    </h3>
                  </CardHeader>
                  <CardContent className="space-y-3">
                    {explainResult.shap_features.map((f) => (
                      <div
                        key={f.feature}
                        className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-900/40 text-xs space-y-1"
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-semibold text-slate-900 dark:text-slate-100">
                            {f.label}
                          </span>
                          <Badge variant={f.direction === 'supports' ? 'emerald' : 'amber'}>
                            SHAP {f.shap_value > 0 ? '+' : ''}{f.shap_value.toFixed(3)}
                          </Badge>
                        </div>
                        <p className="text-slate-500 dark:text-slate-400">
                          {f.explanation}
                        </p>
                      </div>
                    ))}
                  </CardContent>
                </Card>
              </>
            ) : (
              <Card className="border-dashed border-2 py-12 text-center">
                <CardContent className="space-y-2">
                  <p className="text-xs font-semibold text-slate-500">
                    Click "Predict & Explain (Baseline)" to evaluate this formulation.
                  </p>
                </CardContent>
              </Card>
            )}
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 3: MODEL DETAILS (BASELINE ONLY)
         ========================================================================= */}
      {tab === 'model-details' && (
        <div className="space-y-8">
          <Card glowing className="border-amber-500/30">
            <CardHeader>
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                    <Cpu className="h-5 w-5 text-amber-500" />
                    {base.name} — Architecture Specifications
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">{base.role}</p>
                </div>
                <Badge variant="amber">Lowest Accuracy Baseline</Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-6 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              <p className="text-sm text-slate-800 dark:text-slate-200">
                {base.architecture_summary}
              </p>

              {/* Technical Specifications Grid */}
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div className="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    5-Class Test Accuracy
                  </p>
                  <p className="font-mono text-xl font-bold text-amber-600 dark:text-amber-400 mt-1">
                    {(base.accuracy * 100).toFixed(2)}%
                  </p>
                  <p className="text-[11px] text-slate-500 mt-0.5">Lowest across all models</p>
                </div>
                <div className="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    Dense Embedding Dim
                  </p>
                  <p className="font-mono text-xl font-bold text-slate-900 dark:text-white mt-1">
                    768-d Vector
                  </p>
                  <p className="text-[11px] text-slate-500 mt-0.5">LaBSE multilingual representation</p>
                </div>
                <div className="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    Structured Features
                  </p>
                  <p className="font-mono text-xl font-bold text-rose-600 dark:text-rose-400 mt-1">
                    0 Features
                  </p>
                  <p className="text-[11px] text-slate-500 mt-0.5">Missing all 224 packaging tokens</p>
                </div>
                <div className="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    Conflict Row Error
                  </p>
                  <p className="font-mono text-xl font-bold text-rose-600 dark:text-rose-400 mt-1">
                    46.2% Error
                  </p>
                  <p className="text-[11px] text-slate-500 mt-0.5">Fails on same-recipe conflict pairs</p>
                </div>
              </div>

              {/* 4 Critical Bottlenecks */}
              <div className="space-y-3 pt-2">
                <h4 className="font-bold text-sm text-slate-900 dark:text-white">
                  Why the Baseline Achieves Lowest Accuracy (Critical Failure Modes)
                </h4>
                <div className="space-y-2.5">
                  {base.key_bottlenecks.map((b, idx) => (
                    <div
                      key={idx}
                      className="p-3 rounded-xl border border-amber-500/20 bg-amber-500/[0.04] flex items-start gap-2.5"
                    >
                      <span className="font-mono font-bold text-amber-600 shrink-0 mt-0.5">
                        {idx + 1}.
                      </span>
                      <span>{b}</span>
                    </div>
                  ))}
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* =========================================================================
          TAB 4: PRODUCT COMPARISON (COMPARED TO BASELINE)
         ========================================================================= */}
      {tab === 'product-compare' && (
        <div className="space-y-8">
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-base font-bold text-slate-900 dark:text-white">
                    Product Classification Comparison: Baseline vs Enhanced Target
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Demonstrating where and why the baseline model misclassifies real food items
                  </p>
                </div>
                <Badge variant="amber">Review 1 Benchmark</Badge>
              </div>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                      <th className="py-3 px-3">Product Name</th>
                      <th className="py-3 px-3">Baseline Model Grade (Lowest Acc)</th>
                      <th className="py-3 px-3 text-emerald-700 dark:text-emerald-400 bg-emerald-500/5">
                        Enhanced Target Grade (Review 2)
                      </th>
                      <th className="py-3 px-3">Failure Mode / Explanation</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                    {PRESETS.map((p) => (
                      <tr key={p.name}>
                        <td className="py-3.5 px-3 font-semibold text-slate-900 dark:text-white">
                          {p.name}
                        </td>
                        <td className="py-3.5 px-3">
                          <Badge variant="amber">Grade {p.baseline_grade} (Uncertain)</Badge>
                        </td>
                        <td className="py-3.5 px-3 bg-emerald-500/5">
                          <Badge variant="emerald">Grade {p.enhanced_grade} (High Conf)</Badge>
                        </td>
                        <td className="py-3.5 px-3 text-slate-600 dark:text-slate-300">
                          {p.why_diff}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* =========================================================================
          TAB 5: METRICS
         ========================================================================= */}
      {tab === 'metrics' && (
        <div className="space-y-8">
          <Card>
            <CardHeader>
              <h3 className="text-base font-bold text-slate-900 dark:text-white">
                Review 1 Baseline Metric Analysis
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Understanding the baseline starting metrics and the gap to be bridged
              </p>
            </CardHeader>
            <CardContent className="space-y-4 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              <div className="grid gap-4 sm:grid-cols-3">
                <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60">
                  <p className="font-bold text-slate-900 dark:text-white mb-1">
                    5-Class Accuracy: 53.84%
                  </p>
                  <p className="text-slate-500">
                    Dense embeddings lose exact recipe constituent signals, making fine-grained 5-way discrimination noisy.
                  </p>
                </div>
                <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60">
                  <p className="font-bold text-slate-900 dark:text-white mb-1">
                    Adjacent Accuracy: 87.62%
                  </p>
                  <p className="text-slate-500">
                    CORAL ordinal constraints keep errors within ±1 grade, but still trail the enhanced 90.74% mark.
                  </p>
                </div>
                <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60">
                  <p className="font-bold text-slate-900 dark:text-white mb-1">
                    The +5.98 pp Accuracy Gap
                  </p>
                  <p className="text-slate-500">
                    Adding multi-stage semantic clustering and 224 structured packaging features lifts performance from 53.84% to 59.82%.
                  </p>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  )
}
