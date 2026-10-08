import { useEffect, useState } from 'react'
import {
  Sparkles,
  Trophy,
  CheckCircle2,
  AlertCircle,
  BarChart3,
  Layers,
  Zap,
} from 'lucide-react'
import { api, type ExplainResult, type ProductNameFixture, type ProductNameStudy, type V3ExplainResult } from '../lib/api'
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  GradeBadge,
  Input,
} from './ui/primitives'

function pct(v?: number) {
  if (v == null) return '—'
  return `${(v * 100).toFixed(2)}%`
}

function advantagePp(ing?: number, pn?: number) {
  if (ing == null || pn == null) return null
  return (ing - pn) * 100
}

function formatAdvantagePp(pp: number | null) {
  if (pp == null) return '—'
  const sign = pp >= 0 ? '+' : ''
  const abs = Math.abs(pp)
  const decimals = abs > 0 && abs < 0.1 ? 2 : 1
  return `${sign}${pp.toFixed(decimals)} pp`
}

type BenchmarkRow = {
  label: string
  ingKey: keyof NonNullable<ProductNameStudy['arms']['ingredients']>
  ingIsPct?: boolean
}

const BENCHMARK_ROWS: BenchmarkRow[] = [
  { label: 'Stage 1 Cluster Top-1 Accuracy', ingKey: 'stage1_test_top1' },
  { label: 'Stage 2 5-Class Exact Accuracy', ingKey: 'stage2_test_accuracy' },
  { label: 'Adjacent Accuracy (±1 Grade)', ingKey: 'stage2_adjacent_accuracy' },
  { label: '3-Tier Consumer Accuracy', ingKey: 'stage2_tier3_accuracy' },
]

function CompareBar({ ing, pn, label }: { ing: number; pn: number; label: string }) {
  const max = Math.max(ing, pn, 0.01)
  const ingW = (ing / max) * 100
  const pnW = (pn / max) * 100
  const ingWins = ing >= pn

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[10px] text-slate-500 dark:text-slate-400">
        <span className="font-semibold text-emerald-600 dark:text-emerald-400">Ingredients</span>
        <span>{(ing * 100).toFixed(2)}%</span>
      </div>
      <div className="h-2.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
        <div
          className="h-full bg-emerald-500 transition-all duration-500 rounded-full"
          style={{ width: `${ingW}%` }}
        />
      </div>
      <div className="flex items-center justify-between text-[10px] text-slate-500 dark:text-slate-400">
        <span>Product name</span>
        <span>{(pn * 100).toFixed(2)}%</span>
      </div>
      <div className="h-2.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
        <div
          className={`h-full transition-all duration-500 rounded-full ${ingWins ? 'bg-slate-400 dark:bg-slate-600' : 'bg-amber-500'}`}
          style={{ width: `${pnW}%` }}
        />
      </div>
      <p className="text-[10px] text-slate-400">{label}</p>
    </div>
  )
}

export function ProductNameStudyPanel({ variant = 'studio' }: { variant?: 'studio' | 'v3' }) {
  const [study, setStudy] = useState<ProductNameStudy | null>(null)
  const [loadError, setLoadError] = useState('')
  const [productName, setProductName] = useState('Miel d\'Acacia Bio')
  const [packaging, setPackaging] = useState('plastic, squeeze bottle')
  const [loading, setLoading] = useState(false)
  const [explainError, setExplainError] = useState('')
  const [result, setResult] = useState<ExplainResult | V3ExplainResult | null>(null)
  const [nameFixtures, setNameFixtures] = useState<ProductNameFixture[]>([])
  const [selectedName, setSelectedName] = useState<ProductNameFixture | null>(null)
  const [nutrition, setNutrition] = useState<Record<string, number>>({})

  useEffect(() => {
    const studyLoader = variant === 'v3' ? api.v3ProductNameStudy() : api.productNameStudy()
    studyLoader
      .then(setStudy)
      .catch((e) => setLoadError(e instanceof Error ? e.message : 'Study not ready'))
    api
      .fixtures()
      .then((f) => setNameFixtures(f.product_name_tests))
      .catch(() => setNameFixtures([]))
  }, [variant])

  const isV3 = variant === 'v3'
  const ing = study?.arms.ingredients
  const pn = study?.arms.product_name

  const benchmarkWins = BENCHMARK_ROWS.filter((row) => {
    const ingVal = ing?.[row.ingKey] as number | undefined
    const pnVal = pn?.[row.ingKey] as number | undefined
    const pp = advantagePp(ingVal, pnVal)
    return pp != null && pp > 0
  }).length

  async function run(
    nameToRun?: string,
    packToRun?: string,
    nutritionToRun?: Record<string, number>,
    categoryToRun?: string,
  ) {
    const pn = nameToRun ?? productName
    const pkg = packToRun ?? packaging
    const nutri = nutritionToRun ?? (Object.keys(nutrition).length ? nutrition : undefined)
    setLoading(true)
    setExplainError('')
    try {
      const res = variant === 'v3'
        ? await api.v3ExplainProductName({
            product_name: pn,
            packaging: pkg,
            category: categoryToRun,
            nutrition: nutri,
          })
        : await api.explainProductName({
            product_name: pn,
            packaging: pkg,
            category: categoryToRun,
            nutrition: nutri,
          })
      setResult(res)
    } catch (e) {
      setExplainError(e instanceof Error ? e.message : 'Product-name inference failed')
    } finally {
      setLoading(false)
    }
  }

  function applyNameFixture(p: ProductNameFixture) {
    setSelectedName(p)
    setProductName(p.product_name)
    setPackaging(p.packaging)
    setNutrition(p.nutrition ?? {})
    run(p.product_name, p.packaging, p.nutrition, p.category)
  }

  return (
    <div className="space-y-8">
      {loadError && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-300 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{loadError}</span>
        </div>
      )}

      {/* Architecture & Hypothesis Header */}
      <Card glowing className="overflow-hidden">
        <div className="ambient-glow-emerald absolute inset-0 pointer-events-none" />
        <CardHeader className="relative">
          <div className="flex flex-wrap items-center gap-2">
            <Sparkles className={`h-5 w-5 ${isV3 ? 'text-cyan-500' : 'text-emerald-500'}`} />
            <h2 className="text-lg font-bold text-slate-900 dark:text-white">
              {study?.study ?? 'Comparative Study: Product Name vs Fine-Grained Ingredients'}
            </h2>
            {isV3 && study?.model && (
              <Badge variant="info">{study.model} only</Badge>
            )}
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            {isV3
              ? 'Controlled ablation on v3 data: identical LaBSE + CORAL Stage 2 stack, only Stage 1 text input changes between arms.'
              : 'Identical Stage 1 → Stage 2 stack tested under controlled text inputs to prove the value of ingredient formulations.'}
          </p>
        </CardHeader>
        <CardContent className="relative space-y-3 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl bg-white/60 dark:bg-slate-900/60 p-3 border border-slate-200/60 dark:border-slate-800/60">
              <span className={`font-bold block mb-1 ${isV3 ? 'text-cyan-600 dark:text-cyan-400' : 'text-emerald-600 dark:text-emerald-400'}`}>
                Stage 1 (Text Embedding)
              </span>
              {study?.architecture.stage1 ??
                'MPNet embedding + MLP maps text into 30 food category clusters, outputting soft probabilities.'}
            </div>
            <div className="rounded-xl bg-white/60 dark:bg-slate-900/60 p-3 border border-slate-200/60 dark:border-slate-800/60">
              <span className={`font-bold block mb-1 ${isV3 ? 'text-cyan-600 dark:text-cyan-400' : 'text-emerald-600 dark:text-emerald-400'}`}>
                Stage 2 ({isV3 ? 'LaBSE + CORAL' : 'Ordinal XGBoost'})
              </span>
              {study?.stage2_model ??
                study?.architecture.stage2 ??
                'TF-IDF + soft cluster probabilities + 224 structured packaging & nutrition features.'}
            </div>
            <div className="rounded-xl bg-white/60 dark:bg-slate-900/60 p-3 border border-slate-200/60 dark:border-slate-800/60">
              <span className={`font-bold block mb-1 ${isV3 ? 'text-cyan-600 dark:text-cyan-400' : 'text-emerald-600 dark:text-emerald-400'}`}>
                Ablation Variable
              </span>
              {isV3
                ? `Arm A: ${ing?.stage1_input ?? 'ingredients + packaging'}. Arm B: ${pn?.stage1_input ?? 'product name + packaging'}. Same ${study?.architecture.structured ?? 'structured features'}.`
                : 'Arm A utilizes full recipe text. Arm B utilizes only the product title/marketing name.'}
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Head-to-Head Test Set Matrix */}
      {study && ing && pn && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {BENCHMARK_ROWS.map((row) => {
              const ingVal = ing[row.ingKey] as number | undefined
              const pnVal = pn[row.ingKey] as number | undefined
              const pp = advantagePp(ingVal, pnVal)
              const ingWins = pp != null && pp >= 0
              return (
                <div
                  key={row.label}
                  className={`rounded-xl border p-4 ${
                    ingWins
                      ? 'border-emerald-500/30 bg-emerald-500/[0.04] dark:bg-emerald-500/[0.08]'
                      : 'border-slate-200 dark:border-slate-800 bg-white/60 dark:bg-slate-900/60'
                  }`}
                >
                  <p className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 line-clamp-2">
                    {row.label}
                  </p>
                  {ingVal != null && pnVal != null ? (
                    <CompareBar ing={ingVal} pn={pnVal} label={formatAdvantagePp(pp)} />
                  ) : (
                    <p className="text-xs text-slate-400 mt-2">—</p>
                  )}
                </div>
              )
            })}
          </div>

          <Card>
            <CardHeader>
              <div className="flex items-center justify-between flex-wrap gap-2">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                  <BarChart3 className="h-4 w-4 text-emerald-500" />
                  Head-to-Head Test Set Benchmark
                </h3>
                <Badge variant="emerald">
                  Ingredients arm wins on {benchmarkWins} of {BENCHMARK_ROWS.length} metrics
                </Badge>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                Higher % = better. Green column is the ingredients pipeline; gray is product name only.
                Advantage is computed from these values (not confidence on a single product).
              </p>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs min-w-[640px]">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      <th className="py-3 px-3 w-[28%]">Evaluation Metric</th>
                      <th className="py-3 px-3 w-[22%] text-emerald-700 dark:text-emerald-400 bg-emerald-500/5 dark:bg-emerald-500/10 rounded-t-xl">
                        Ingredients + Packaging (Proposed) ✓
                      </th>
                      <th className="py-3 px-3 w-[22%] text-slate-600 dark:text-slate-400">
                        Product Name + Packaging (Baseline)
                      </th>
                      <th className="py-3 px-3 w-[28%] text-right">Ingredients advantage</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                    {BENCHMARK_ROWS.map((row, idx) => {
                      const ingVal = ing[row.ingKey] as number | undefined
                      const pnVal = pn[row.ingKey] as number | undefined
                      const pp = advantagePp(ingVal, pnVal)
                      const ingWins = pp != null && pp > 0
                      const isLast = idx === BENCHMARK_ROWS.length - 1
                      return (
                        <tr key={row.label}>
                          <td className="py-3.5 px-3 font-semibold text-slate-900 dark:text-white">
                            {row.label}
                          </td>
                          <td
                            className={`py-3.5 px-3 font-mono font-bold text-emerald-700 dark:text-emerald-400 bg-emerald-500/5 dark:bg-emerald-500/10 ${isLast ? 'rounded-b-xl' : ''}`}
                          >
                            {pct(ingVal)}
                            {ingWins && (
                              <span className="ml-2 text-[10px] font-bold text-emerald-600 dark:text-emerald-400">
                                WINNER
                              </span>
                            )}
                          </td>
                          <td className="py-3.5 px-3 font-mono text-slate-600 dark:text-slate-400">
                            {pct(pnVal)}
                          </td>
                          <td className="py-3.5 px-3 text-right font-mono font-bold text-emerald-600 dark:text-emerald-400">
                            {formatAdvantagePp(pp)}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed border-t border-slate-100 dark:border-slate-800 pt-3">
                <strong className="text-slate-700 dark:text-slate-300">Note:</strong>{' '}
                {isV3 ? (
                  <>
                    Benchmarks are <strong>LaBSE + CORAL v3 only</strong> on the v3 test split — not XGBoost enhanced.
                    Stage 2 scores are closer than Stage 1 because both arms share the same structured packaging and
                    nutrition features. The large Stage 1 gap ({pct(ing?.stage1_test_top1)} vs {pct(pn?.stage1_test_top1)})
                    shows ingredients carry far more signal for food-category alignment. Live demo confidence on one
                    product is not the same as test-set accuracy.
                  </>
                ) : (
                  <>
                    Stage 2 scores are close (~59% vs ~58%) because both arms share the same packaging and nutrition
                    features. The large gap on Stage 1 cluster accuracy ({pct(ing?.stage1_test_top1)} vs{' '}
                    {pct(pn?.stage1_test_top1)}) shows ingredients carry far more signal for food category alignment.
                    Live demo confidence on one product can look higher for product names — that is not the same as
                    test-set accuracy.
                  </>
                )}
              </p>
              {isV3 && study.adjacent_accuracy_note && (
                <p className="mt-3 text-[11px] text-cyan-800/90 dark:text-cyan-300/90 leading-relaxed rounded-xl border border-cyan-500/20 bg-cyan-500/5 p-3">
                  <strong className="text-cyan-900 dark:text-cyan-200">Why product-name adjacent can edge ingredients: </strong>
                  {study.adjacent_accuracy_note}
                </p>
              )}
            </CardContent>
          </Card>
        </>
      )}

      {/* Rationale Cards */}
      {study && (
        <div className="grid gap-6 md:grid-cols-2">
          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                <Trophy className="h-4 w-4 text-emerald-500" />
                Why the Ingredients Arm Wins
              </h3>
            </CardHeader>
            <CardContent>
              <ul className="space-y-2.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {study.why_ingredients_win.map((line) => (
                  <li key={line} className="flex items-start gap-2">
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500 shrink-0 mt-0.5" />
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-emerald-500" />
                Research Thesis Support
              </h3>
            </CardHeader>
            <CardContent>
              <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {study.what_this_supports}
              </p>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Interactive Product Name Playground */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
            <Zap className="h-3.5 w-3.5 text-emerald-500" />
            Quick pretest — 10 held-out product names
          </p>
          <span className="text-xs text-slate-500 dark:text-slate-400">Live test</span>
        </div>

        <p className="text-[11px] text-slate-500">
          Mix of plant foods, sweets, dairy, and meats. Nutrition per 100g is loaded with each name.
        </p>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
          {nameFixtures.map((p) => {
            const isSelected = selectedName?.id === p.id
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => applyNameFixture(p)}
                className={`text-left p-3 rounded-xl border transition-all duration-150 cursor-pointer select-none flex flex-col gap-1.5 ${
                  isSelected
                    ? 'border-emerald-500 bg-emerald-500/10 ring-2 ring-emerald-500/20'
                    : 'border-slate-200 dark:border-slate-800 bg-white/60 dark:bg-slate-900/60 hover:border-emerald-500/40'
                }`}
              >
                <span className="font-semibold text-xs text-slate-900 dark:text-slate-100 line-clamp-2">
                  {p.product_name}
                </span>
                <div className="text-[11px] text-slate-500 dark:text-slate-400 line-clamp-1">
                  {p.category}
                </div>
                <div className="text-[10px] text-slate-400 line-clamp-1">
                  {p.true_cluster_name}
                </div>
              </button>
            )
          })}
        </div>
        {selectedName && result?.prediction && (
          <p className="text-xs text-slate-600 dark:text-slate-300">
            Model predicted{' '}
            <span className="font-bold uppercase">{result.prediction.grade}</span>
            {selectedName.true_grade.toLowerCase() === result.prediction.grade.toLowerCase()
              ? ' on this held-out name'
              : ' on this held-out name (dataset label differs — name-only is weaker)'}
          </p>
        )}

        <div className="grid gap-6 lg:grid-cols-12 items-start">
          <Card className="lg:col-span-5">
            <CardHeader>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Product Name Input
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Simulate predictions when ingredient lists are missing
              </p>
            </CardHeader>
            <CardContent className="space-y-3.5">
              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Product Name / Title
                </label>
                <Input
                  value={productName}
                  onChange={(e) => setProductName(e.target.value)}
                  placeholder="e.g. Mini Babybel Original"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Packaging Materials
                </label>
                <Input
                  value={packaging}
                  onChange={(e) => setPackaging(e.target.value)}
                  placeholder="e.g. red wax, plastic net"
                />
              </div>
              <Button
                variant="glow"
                className="w-full"
                onClick={() => run()}
                isLoading={loading}
                disabled={!productName.trim()}
              >
                <Sparkles className="h-4 w-4" />
                {loading ? 'Inferring Eco-Score…' : 'Predict from Product Name'}
              </Button>

              {explainError && (
                <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-700 dark:text-rose-300 flex items-start gap-2">
                  <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{explainError}</span>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Results Side */}
          <div className="lg:col-span-7">
            {result?.prediction ? (
              <Card glowing className="space-y-4">
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      {isV3 ? 'LaBSE + CORAL v3 (Product Name Arm)' : 'Product Name Model Prediction'}
                    </span>
                    <Badge variant={result.prediction.tier === 'good' ? 'good' : result.prediction.tier === 'bad' ? 'bad' : 'mid'}>
                      {result.prediction.tier.toUpperCase()} Tier
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent className="space-y-5">
                  <div className="flex items-center gap-4 bg-slate-50 dark:bg-slate-900/60 p-4 rounded-xl border border-slate-200/60 dark:border-slate-800/60">
                    <GradeBadge grade={result.prediction.grade} size="lg" />
                    <div>
                      <div className="flex items-baseline gap-2">
                        <span className="font-mono text-2xl font-black text-slate-900 dark:text-white">
                          {(result.prediction.confidence * 100).toFixed(1)}%
                        </span>
                        <span className="text-xs font-semibold text-slate-500 dark:text-slate-400">
                          Confidence
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                        {isV3
                          ? 'LaBSE v3 — predicted from product title + packaging + structured features'
                          : 'Predicted solely from product title tokens + packaging'}
                      </p>
                    </div>
                  </div>

                  {/* Stage 1 Top Clusters */}
                  <div>
                    <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2 flex items-center gap-1.5">
                      <Layers className="h-3.5 w-3.5 text-emerald-500" />
                      Stage 1 Soft Clusters Assigned:
                    </p>
                    <div className="flex flex-wrap gap-2">
                      {(result.prediction.stage1_top_clusters ?? []).map((c) => (
                        <Badge key={c.cluster_id} variant="emerald">
                          {c.name ?? `Cluster ${c.cluster_id}`}: {(c.probability * 100).toFixed(1)}%
                        </Badge>
                      ))}
                    </div>
                  </div>

                  {/* SHAP Drivers */}
                  {(result.shap_top_features ?? []).length > 0 && (
                    <div className="space-y-2">
                      <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                        Top Text Token Influences:
                      </p>
                      <div className="space-y-2">
                        {(result.shap_top_features ?? []).slice(0, 4).map((f) => (
                          <div
                            key={f.feature}
                            className="p-2.5 rounded-lg border border-slate-200/70 dark:border-slate-800/70 bg-slate-50/50 dark:bg-slate-900/40 text-xs flex items-center justify-between gap-3"
                          >
                            <span className="font-semibold text-slate-900 dark:text-slate-100">
                              {f.label ?? f.feature}
                            </span>
                            <span className="text-slate-500 dark:text-slate-400 text-[11px]">
                              {f.explanation}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </CardContent>
              </Card>
            ) : (
              <Card className="border-dashed border-2 py-10 text-center">
                <CardContent className="space-y-2">
                  <p className="text-xs font-semibold text-slate-500 dark:text-slate-400">
                    Click "Predict from Product Name" to view live model results.
                  </p>
                </CardContent>
              </Card>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
