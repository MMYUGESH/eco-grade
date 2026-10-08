import { useEffect, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  GitCompare,
  Grid3x3,
  Info,
  Package,
  Target,
} from 'lucide-react'
import { api, type Review2ModelDetail, type Review2ModelsDetail } from '../lib/api'
import { ConfusionMatrixPanel } from './ConfusionMatrixPanel'
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  StatCard,
  Tabs,
  type TabItem,
} from './ui/primitives'

const REVIEW2_TABS: TabItem[] = [
  { id: 'all-models', label: 'All Models', icon: <Activity className="h-4 w-4" />, badge: '3 models' },
  { id: 'cross', label: 'Ingredients vs Name', icon: <GitCompare className="h-4 w-4" />, badge: 'Compare' },
  { id: 'matrices', label: 'Confusion Matrices', icon: <Grid3x3 className="h-4 w-4" />, badge: 'On demand' },
]

function pct(v: number | undefined | null) {
  return v != null ? `${(v * 100).toFixed(2)}%` : '—'
}

function ModelDetailCard({ model, rank }: { model: Review2ModelDetail; rank: number }) {
  const cross = model.cross_row
  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <Badge variant="amber">#{rank}</Badge>
              <h3 className="text-base font-bold text-slate-900 dark:text-white">{model.name}</h3>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400">{model.architecture}</p>
          </div>
          {cross && (
            <Badge variant={cross.winner === 'ingredients' ? 'emerald' : 'amber'}>
              {cross.winner === 'ingredients' ? 'Ingredients wins' : 'Product name wins'}
            </Badge>
          )}
        </div>
      </CardHeader>
      <CardContent className="space-y-5 text-xs">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800">
            <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Ingredients Acc</p>
            <p className="font-mono text-lg font-bold text-slate-900 dark:text-white mt-1">
              {pct(model.ingredients.accuracy)}
            </p>
            <p className="text-[11px] text-slate-500 mt-0.5">
              Adj {pct(model.ingredients.adjacent_accuracy)} · 3-tier {pct(model.ingredients.tier3_accuracy)}
            </p>
          </div>
          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800">
            <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Product Name Acc</p>
            <p className="font-mono text-lg font-bold text-slate-900 dark:text-white mt-1">
              {pct(model.product_name.accuracy)}
            </p>
            <p className="text-[11px] text-slate-500 mt-0.5">
              Adj {pct(model.product_name.adjacent_accuracy)} · 3-tier {pct(model.product_name.tier3_accuracy)}
            </p>
          </div>
          {cross && (
            <>
              <div className="p-3 rounded-xl bg-emerald-500/[0.06] border border-emerald-500/20">
                <p className="text-[10px] font-bold uppercase tracking-wider text-emerald-700 dark:text-emerald-400">
                  Accuracy Δ
                </p>
                <p className="font-mono text-lg font-bold text-emerald-800 dark:text-emerald-300 mt-1">
                  {cross.accuracy_delta_pp >= 0 ? '+' : ''}
                  {cross.accuracy_delta_pp.toFixed(2)} pp
                </p>
                <p className="text-[11px] text-slate-500 mt-0.5">Ingredients − product name</p>
              </div>
              <div className="p-3 rounded-xl bg-sky-500/[0.06] border border-sky-500/20">
                <p className="text-[10px] font-bold uppercase tracking-wider text-sky-700 dark:text-sky-400">
                  Adjacent Δ
                </p>
                <p className="font-mono text-lg font-bold text-sky-800 dark:text-sky-300 mt-1">
                  {cross.adjacent_delta_pp >= 0 ? '+' : ''}
                  {cross.adjacent_delta_pp.toFixed(2)} pp
                </p>
                <p className="text-[11px] text-slate-500 mt-0.5">Within ±1 grade</p>
              </div>
            </>
          )}
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <div className="space-y-2">
            <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
              <Info className="h-3.5 w-3.5 text-amber-500" />
              Performance vs other baselines (ingredients)
            </p>
            <p className="text-slate-600 dark:text-slate-300 leading-relaxed">
              {model.why_vs_others_ingredients}
            </p>
          </div>
          <div className="space-y-2">
            <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
              <Package className="h-3.5 w-3.5 text-amber-500" />
              Performance vs other baselines (product names)
            </p>
            <p className="text-slate-600 dark:text-slate-300 leading-relaxed">
              {model.why_vs_others_product_name}
            </p>
          </div>
        </div>

        {cross && (
          <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.05] p-4 space-y-1.5">
            <p className="font-bold text-emerald-800 dark:text-emerald-300">
              Why {cross.winner === 'ingredients' ? 'ingredients' : 'product names'} performed better
            </p>
            <p className="text-slate-600 dark:text-slate-300 leading-relaxed">{cross.why_winner}</p>
          </div>
        )}

        <div className="space-y-2">
          <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-500" />
            Key limitations
          </p>
          <ul className="space-y-1.5">
            {model.limitations.map((item) => (
              <li
                key={item}
                className="flex items-start gap-2 text-slate-600 dark:text-slate-300 leading-relaxed"
              >
                <span className="text-amber-500 shrink-0 mt-0.5">•</span>
                {item}
              </li>
            ))}
          </ul>
        </div>
      </CardContent>
    </Card>
  )
}

export function Review2ComparisonView() {
  const [tab, setTab] = useState('all-models')
  const [detail, setDetail] = useState<Review2ModelsDetail | null>(null)
  const [selectedModel, setSelectedModel] = useState('')
  const [selectedInput, setSelectedInput] = useState<'ingredients' | 'product_name'>('ingredients')
  const [showMatrix, setShowMatrix] = useState(false)

  useEffect(() => {
    api.review2ModelsDetail().then((d) => {
      setDetail(d)
      if (d.models.length > 0) setSelectedModel(d.models[0].id)
    }).catch(() => {})
  }, [])

  const sortedModels = detail
    ? [...detail.models].sort((a, b) => b.ingredients.accuracy - a.ingredients.accuracy)
    : []

  const activeModel = detail?.models.find((m) => m.id === selectedModel)
  const activeArm =
    selectedInput === 'ingredients' ? activeModel?.ingredients : activeModel?.product_name
  const cm = activeArm?.confusion_matrix

  return (
    <div className="space-y-8">
      <div className="rounded-3xl border border-amber-500/30 bg-gradient-to-r from-amber-500/[0.08] via-slate-900/[0.02] to-transparent dark:from-amber-500/[0.12] p-6 sm:p-7">
        <div className="space-y-1.5 max-w-3xl">
          <div className="flex items-center gap-2">
            <Badge variant="amber" dot>
              Review 2 — Baseline Model Study
            </Badge>
            <span className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              v3 preprocessed data
            </span>
          </div>
          <h2 className="text-xl sm:text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white">
            Alternative Architectures: Ingredients vs Product Names
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
            Three baseline Stage 2 stacks — XGBoost (text only), TF-IDF + Logistic Regression, and
            LaBSE + CORAL — evaluated on the same v3 splits using either ingredient text or product
            names as Stage 1 input.
          </p>
        </div>
      </div>

      <Tabs tabs={REVIEW2_TABS} value={tab} onChange={setTab} />

      {tab === 'all-models' && (
        <div className="space-y-6">
          {sortedModels.length > 0 && (
            <div className="grid gap-4 sm:grid-cols-3">
              {sortedModels.map((m, i) => (
                <StatCard
                  key={m.id}
                  label={m.name}
                  value={pct(m.ingredients.accuracy)}
                  hint={`Product name ${pct(m.product_name.accuracy)} · rank #${i + 1} on ingredients`}
                  icon={<Target className="h-5 w-5 text-amber-500" />}
                />
              ))}
            </div>
          )}
          {sortedModels.map((m, i) => (
            <ModelDetailCard key={m.id} model={m} rank={i + 1} />
          ))}
          {!detail && (
            <Card className="py-12 text-center text-xs text-slate-500">Loading model results…</Card>
          )}
        </div>
      )}

      {tab === 'cross' && (
        <div className="space-y-6">
          {sortedModels.length > 0 ? (
            <>
              <div className="grid gap-4 sm:grid-cols-3">
                <StatCard
                  label="Ingredients Wins"
                  value={`${sortedModels.filter((m) => m.cross_row?.winner === 'ingredients').length} / ${sortedModels.length}`}
                  hint="Models where ingredient text outperforms product name"
                  icon={<GitCompare className="h-5 w-5 text-emerald-500" />}
                />
                <StatCard
                  label="Largest Ingredients Gain"
                  value={
                    sortedModels.length
                      ? `+${Math.max(...sortedModels.map((m) => m.cross_row?.accuracy_delta_pp ?? 0)).toFixed(2)} pp`
                      : '—'
                  }
                  hint="Biggest accuracy advantage for ingredients"
                  icon={<Target className="h-5 w-5" />}
                />
                <StatCard
                  label="Models Compared"
                  value={String(sortedModels.length)}
                  hint="XGBoost baseline · TF-IDF + LogReg · LaBSE + CORAL"
                  icon={<Package className="h-5 w-5" />}
                />
              </div>
              <Card>
                <CardHeader>
                  <h3 className="text-base font-bold text-slate-900 dark:text-white">
                    Side-by-Side Comparison
                  </h3>
                </CardHeader>
                <CardContent>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 dark:border-slate-800 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                          <th className="py-3 px-3">Model</th>
                          <th className="py-3 px-3">Ingredients</th>
                          <th className="py-3 px-3">Product Name</th>
                          <th className="py-3 px-3">Winner</th>
                          <th className="py-3 px-3">Δ Acc</th>
                          <th className="py-3 px-3">Why winner</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                        {sortedModels.map((m) => {
                          const c = m.cross_row
                          if (!c) return null
                          return (
                            <tr key={m.id}>
                              <td className="py-3.5 px-3 font-semibold text-slate-900 dark:text-white">
                                {m.name}
                              </td>
                              <td className="py-3.5 px-3 font-mono">{pct(c.ingredients.accuracy)}</td>
                              <td className="py-3.5 px-3 font-mono">{pct(c.product_name.accuracy)}</td>
                              <td className="py-3.5 px-3">
                                <Badge variant={c.winner === 'ingredients' ? 'emerald' : 'amber'}>
                                  {c.winner === 'ingredients' ? 'Ingredients' : 'Product name'}
                                </Badge>
                              </td>
                              <td className="py-3.5 px-3 font-mono">
                                {c.accuracy_delta_pp >= 0 ? '+' : ''}
                                {c.accuracy_delta_pp.toFixed(2)} pp
                              </td>
                              <td className="py-3.5 px-3 text-slate-600 dark:text-slate-300 max-w-xs">
                                {c.why_winner}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </CardContent>
              </Card>
            </>
          ) : (
            <Card className="py-12 text-center text-xs text-slate-500">
              Cross-comparison not available. Run publish_review2_results.py after benchmarks.
            </Card>
          )}
        </div>
      )}

      {tab === 'matrices' && (
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                <Grid3x3 className="h-4 w-4 text-amber-500" />
                Confusion Matrix Viewer
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Select a model and input type, then reveal the test-set confusion matrix.
              </p>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <label className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Model
                  </label>
                  <select
                    value={selectedModel}
                    onChange={(e) => {
                      setSelectedModel(e.target.value)
                      setShowMatrix(false)
                    }}
                    className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs"
                  >
                    {sortedModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Input type
                  </label>
                  <select
                    value={selectedInput}
                    onChange={(e) => {
                      setSelectedInput(e.target.value as 'ingredients' | 'product_name')
                      setShowMatrix(false)
                    }}
                    className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs"
                  >
                    <option value="ingredients">Ingredients + packaging</option>
                    <option value="product_name">Product name + packaging</option>
                  </select>
                </div>
              </div>

              <Button
                variant="outline"
                className="w-full sm:w-auto"
                onClick={() => setShowMatrix((v) => !v)}
              >
                {showMatrix ? (
                  <>
                    <ChevronUp className="h-4 w-4" />
                    Hide confusion matrix
                  </>
                ) : (
                  <>
                    <ChevronDown className="h-4 w-4" />
                    Show confusion matrix
                  </>
                )}
              </Button>

              {showMatrix && cm?.labels && cm?.matrix ? (
                <div className="pt-4 border-t border-slate-200 dark:border-slate-800">
                  <ConfusionMatrixPanel
                    data={cm}
                    title={`${activeModel?.name} — ${selectedInput === 'ingredients' ? 'Ingredients' : 'Product name'} (test set, n=${cm.matrix.flat().reduce((a, b) => a + b, 0)})`}
                  />
                </div>
              ) : showMatrix ? (
                <p className="text-xs text-amber-700 dark:text-amber-400">
                  No confusion matrix data for this selection.
                </p>
              ) : null}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  )
}
