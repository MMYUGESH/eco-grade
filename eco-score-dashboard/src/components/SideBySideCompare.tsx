import { useEffect, useState } from 'react'
import {
  ArrowLeftRight,
  BarChart3,
  CheckCircle2,
  FlaskConical,
  Layers,
  Loader2,
  Trophy,
  Zap,
} from 'lucide-react'
import { api, type PairedFixture, type PredictResult, type ProductNameStudy } from '../lib/api'
import { Badge, Card, CardContent, CardHeader, GradeBadge } from './ui/primitives'

type SidePredict = Pick<PredictResult, 'grade' | 'confidence' | 'tier' | 'probabilities'> & {
  stage1_top_clusters?: PredictResult['stage1_top_clusters']
}

type SideResult = {
  ingredients?: SidePredict
  productName?: SidePredict
  error?: string
}

const GRADES = ['a', 'b', 'c', 'd', 'e'] as const

function gradeDistance(pred: string, trueGrade: string): number {
  const order = ['e', 'd', 'c', 'b', 'a']
  return Math.abs(order.indexOf(pred.toLowerCase()) - order.indexOf(trueGrade.toLowerCase()))
}

function pct(v?: number, digits = 1) {
  if (v == null) return '—'
  return `${(v * 100).toFixed(digits)}%`
}

function probOnTrueGrade(result: SidePredict, trueGrade: string): number {
  return result.probabilities[trueGrade.toLowerCase()] ?? 0
}

type ComparisonVerdict = {
  winner: 'ingredients' | 'product_name' | 'tie'
  dIng: number
  dName: number
  ingExact: boolean
  nameExact: boolean
  headline: string
  bullets: string[]
}

function buildVerdict(
  ing: SidePredict,
  name: SidePredict,
  trueGrade: string,
  study: ProductNameStudy | null,
): ComparisonVerdict {
  const trueU = trueGrade.toUpperCase()
  const dIng = gradeDistance(ing.grade, trueGrade)
  const dName = gradeDistance(name.grade, trueGrade)
  const ingExact = dIng === 0
  const nameExact = dName === 0
  const probTrueIng = probOnTrueGrade(ing, trueGrade)
  const probTrueName = probOnTrueGrade(name, trueGrade)

  const bullets: string[] = [
    `True dataset label: ${trueU} (${ing.tier} tier on good/mid/bad scale).`,
    `Ingredients → predicted ${ing.grade.toUpperCase()} (${pct(ing.confidence)} confidence on that class), ${dIng} grade(s) from truth, probability on true label ${trueU}: ${pct(probTrueIng)}.`,
    `Product name → predicted ${name.grade.toUpperCase()} (${pct(name.confidence)} confidence on that class), ${dName} grade(s) from truth, probability on true label ${trueU}: ${pct(probTrueName)}.`,
    `Winner rule: smaller distance to true grade wins; exact match beats near-miss. Confidence on the predicted class is shown separately — it does not decide the winner.`,
  ]

  if (dIng < dName) {
    return {
      winner: 'ingredients',
      dIng,
      dName,
      ingExact,
      nameExact,
      headline: `Ingredients arm wins — closer to true grade ${trueU}`,
      bullets: [
        ...bullets,
        `Reason: ingredients distance ${dIng} vs product name distance ${dName}.`,
        name.confidence > ing.confidence
          ? `Note: product name had higher peak confidence (${pct(name.confidence)} vs ${pct(ing.confidence)}) but predicted a grade farther from the truth.`
          : '',
      ].filter(Boolean),
    }
  }

  if (dName < dIng) {
    return {
      winner: 'product_name',
      dIng,
      dName,
      ingExact,
      nameExact,
      headline: `Product name was closer on this single product`,
      bullets: [
        ...bullets,
        `Reason: product name distance ${dName} vs ingredients distance ${dIng}.`,
        study
          ? `On the full held-out test set, ingredients still wins overall (${pct(study.arms.ingredients.stage2_test_accuracy)} vs ${pct(study.arms.product_name.stage2_test_accuracy)} exact accuracy).`
          : 'On the full held-out test set, ingredients arm still wins on aggregate accuracy.',
      ],
    }
  }

  // Same distance — tie on accuracy for this product
  const bothExact = ingExact && nameExact
  return {
    winner: 'tie',
    dIng,
    dName,
    ingExact,
    nameExact,
    headline: bothExact
      ? `Both arms exact match on grade ${trueU} — tie on accuracy for this product`
      : `Both arms equally far from true grade ${trueU}`,
    bullets: [
      ...bullets,
      bothExact
        ? `Both predicted ${trueU} correctly. Product name confidence ${pct(name.confidence)} vs ingredients ${pct(ing.confidence)} — higher confidence does not change the tie when grades match truth.`
        : `Both missed by ${dIng} grade(s). Ingredients proposed arm is still preferred on full-test benchmarks.`,
      study
        ? `Full test set: ingredients ${pct(study.arms.ingredients.stage2_test_accuracy)} exact accuracy vs product name ${pct(study.arms.product_name.stage2_test_accuracy)}; Stage 1 cluster top-1 ${pct(study.arms.ingredients.stage1_test_top1)} vs ${pct(study.arms.product_name.stage1_test_top1)}.`
        : '',
    ].filter(Boolean),
  }
}

function ProbabilityBars({
  result,
  trueGrade,
}: {
  result: SidePredict
  trueGrade: string
}) {
  return (
    <div className="space-y-1.5">
      <p className="text-[10px] font-bold uppercase tracking-wide text-slate-500 dark:text-slate-400 flex items-center gap-1">
        <BarChart3 className="h-3 w-3" />
        5-class probabilities
      </p>
      <div className="grid grid-cols-5 gap-1">
        {GRADES.map((g) => {
          const prob = result.probabilities[g] ?? 0
          const isPred = g === result.grade.toLowerCase()
          const isTrue = g === trueGrade.toLowerCase()
          return (
            <div
              key={g}
              className={`flex flex-col items-center p-1.5 rounded-lg border text-center ${
                isPred
                  ? 'border-emerald-500/40 bg-emerald-500/10'
                  : isTrue
                  ? 'border-amber-500/30 bg-amber-500/5'
                  : 'border-slate-200/70 dark:border-slate-800/70'
              }`}
            >
              <span className="text-[10px] font-bold uppercase">{g}</span>
              <span className="font-mono text-[10px] font-bold mt-0.5">{pct(prob, 1)}</span>
              <div className="w-full h-1 bg-slate-200 dark:bg-slate-800 rounded-full mt-1 overflow-hidden">
                <div className="h-full bg-emerald-500" style={{ width: `${Math.max(4, prob * 100)}%` }} />
              </div>
              {isPred && <span className="text-[8px] text-emerald-600 mt-0.5">pred</span>}
              {isTrue && !isPred && <span className="text-[8px] text-amber-600 mt-0.5">true</span>}
            </div>
          )
        })}
      </div>
    </div>
  )
}

function PredictionCell({
  label,
  text,
  result,
  trueGrade,
  isWinner,
  showWinnerBadge,
}: {
  label: string
  text: string
  result?: SidePredict
  trueGrade: string
  isWinner?: boolean
  showWinnerBadge?: boolean
}) {
  const exact = result?.grade.toLowerCase() === trueGrade.toLowerCase()
  const dist = result ? gradeDistance(result.grade, trueGrade) : null

  return (
    <div
      className={`rounded-xl border p-4 space-y-3 transition-all ${
        isWinner
          ? 'border-emerald-500/50 bg-emerald-500/[0.08] dark:bg-emerald-500/[0.12] ring-2 ring-emerald-500/20'
          : 'border-slate-200 dark:border-slate-800 bg-white/60 dark:bg-slate-900/50'
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-bold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          {label}
        </span>
        {showWinnerBadge && isWinner && (
          <Badge variant="emerald" className="text-[10px]">
            <CheckCircle2 className="h-3 w-3 mr-1" />
            Closer to truth
          </Badge>
        )}
      </div>
      <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">{text}</p>
      {result ? (
        <div className="pt-3 border-t border-slate-100 dark:border-slate-800 space-y-3">
          <div className="flex flex-wrap items-center gap-3">
            <GradeBadge grade={result.grade} size="lg" />
            <div>
              <p className="text-2xl font-bold text-slate-900 dark:text-white tabular-nums">
                {pct(result.confidence)}
              </p>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                confidence on predicted class ({result.grade.toUpperCase()})
              </p>
            </div>
            <Badge variant={result.tier === 'good' ? 'good' : result.tier === 'bad' ? 'bad' : 'mid'}>
              {result.tier} tier
            </Badge>
          </div>

          <div className="grid grid-cols-2 gap-2 text-[11px]">
            <div className="rounded-lg bg-slate-50 dark:bg-slate-900/60 p-2">
              <span className="text-slate-500">Distance to true grade</span>
              <p className="font-mono font-bold text-slate-900 dark:text-white">{dist}</p>
            </div>
            <div className="rounded-lg bg-slate-50 dark:bg-slate-900/60 p-2">
              <span className="text-slate-500">Prob. on true ({trueGrade.toUpperCase()})</span>
              <p className="font-mono font-bold text-slate-900 dark:text-white">
                {pct(probOnTrueGrade(result, trueGrade))}
              </p>
            </div>
          </div>

          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            {exact ? 'Exact match with dataset label ✓' : `Off by ${dist} grade(s) from true ${trueGrade.toUpperCase()}`}
          </p>

          <ProbabilityBars result={result} trueGrade={trueGrade} />

          {(result.stage1_top_clusters ?? []).length > 0 && (
            <div className="space-y-1.5">
              <p className="text-[10px] font-bold uppercase tracking-wide text-slate-500 flex items-center gap-1">
                <Layers className="h-3 w-3" />
                Stage 1 top clusters
              </p>
              <div className="flex flex-wrap gap-1.5">
                {(result.stage1_top_clusters ?? []).slice(0, 3).map((c) => (
                  <Badge key={c.cluster_id} variant="emerald" className="text-[10px]">
                    {c.name ?? `Cluster ${c.cluster_id}`}: {pct(c.probability)}
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : (
        <p className="text-xs text-slate-400 italic">Select a product below to compare…</p>
      )}
    </div>
  )
}

function ResultsTable({
  ing,
  name,
  trueGrade,
  verdict,
}: {
  ing: SidePredict
  name: SidePredict
  trueGrade: string
  verdict: ComparisonVerdict
}) {
  const trueU = trueGrade.toUpperCase()
  const rows = [
    { label: 'Predicted grade', ing: ing.grade.toUpperCase(), name: name.grade.toUpperCase() },
    { label: 'Confidence (on predicted class)', ing: pct(ing.confidence), name: pct(name.confidence) },
    { label: `Probability on true label (${trueU})`, ing: pct(probOnTrueGrade(ing, trueGrade)), name: pct(probOnTrueGrade(name, trueGrade)) },
    { label: 'Distance to true grade (0 = exact)', ing: String(verdict.dIng), name: String(verdict.dName) },
    { label: 'Exact match?', ing: verdict.ingExact ? 'Yes ✓' : 'No', name: verdict.nameExact ? 'Yes ✓' : 'No' },
    { label: 'Consumer tier', ing: ing.tier, name: name.tier },
    {
      label: 'Stage 1 top cluster',
      ing: ing.stage1_top_clusters?.[0]?.name ?? '—',
      name: name.stage1_top_clusters?.[0]?.name ?? '—',
    },
  ]

  return (
    <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
      <table className="w-full text-left text-xs">
        <thead>
          <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/80">
            <th className="py-2.5 px-3 font-semibold text-slate-600 dark:text-slate-400">Metric</th>
            <th className="py-2.5 px-3 font-semibold text-emerald-700 dark:text-emerald-400">Ingredients arm</th>
            <th className="py-2.5 px-3 font-semibold text-slate-600 dark:text-slate-400">Product name arm</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
          {rows.map((row) => (
            <tr key={row.label}>
              <td className="py-2 px-3 text-slate-600 dark:text-slate-400">{row.label}</td>
              <td className="py-2 px-3 font-mono font-semibold text-slate-900 dark:text-white">{row.ing}</td>
              <td className="py-2 px-3 font-mono text-slate-700 dark:text-slate-300">{row.name}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function SideBySideCompare({ variant = 'studio' }: { variant?: 'studio' | 'v3' }) {
  const [paired, setPaired] = useState<PairedFixture[]>([])
  const [study, setStudy] = useState<ProductNameStudy | null>(null)
  const [selected, setSelected] = useState<PairedFixture | null>(null)
  const [result, setResult] = useState<SideResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [loadError, setLoadError] = useState('')

  useEffect(() => {
    api
      .fixtures()
      .then((f) => setPaired(f.paired_tests ?? []))
      .catch((e) => setLoadError(e instanceof Error ? e.message : 'Failed to load fixtures'))
    const studyLoader = variant === 'v3' ? api.v3ProductNameStudy() : api.productNameStudy()
    studyLoader.then(setStudy).catch(() => setStudy(null))
  }, [])

  async function runComparison(item: PairedFixture) {
    setSelected(item)
    setLoading(true)
    setLoadError('')
    setResult(null)

    const payload = {
      packaging: item.packaging,
      category: item.category,
      labels: item.labels,
      nutrition: item.nutrition,
    }

    try {
      const [ingredients, productName] = await Promise.all([
        variant === 'v3'
          ? api.v3Predict({ ingredients: item.ingredients, ...payload })
          : api.predict({ ingredients: item.ingredients, ...payload }),
        variant === 'v3'
          ? api.v3PredictProductName({ product_name: item.product_name, ...payload })
          : api.predictProductName({ product_name: item.product_name, ...payload }),
      ])
      setResult({ ingredients, productName })
    } catch (e) {
      setResult({ error: e instanceof Error ? e.message : 'Prediction failed' })
    } finally {
      setLoading(false)
    }
  }

  const ing = result?.ingredients
  const name = result?.productName
  const verdict =
    ing && name && selected ? buildVerdict(ing, name, selected.true_grade, study) : null

  const ingWins = verdict?.winner === 'ingredients'
  const nameWins = verdict?.winner === 'product_name'
  const isTie = verdict?.winner === 'tie'

  return (
    <div className="space-y-6">
      <div className="space-y-2 max-w-3xl">
        <div className="flex items-center gap-2">
          <ArrowLeftRight className="h-5 w-5 text-emerald-500" />
          <h2 className="text-xl font-bold text-slate-900 dark:text-white">Ingredients vs Product Name</h2>
        </div>
        <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
          Same Stage 1 → Stage 2 architecture; only the text input differs. Both arms share packaging, category,
          labels, and nutrition. Compare <strong>distance to true grade</strong> and full probability vectors —
          not confidence alone.
        </p>
      </div>

      {study && (
        <Card glowing>
          <CardContent className="py-5 space-y-4">
            <div className="flex items-center gap-2">
              <Trophy className="h-4 w-4 text-emerald-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Full test set — ingredients arm wins all metrics
              </h3>
            </div>
            <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
              {[
                {
                  label: 'Stage 2 accuracy',
                  ing: pct(study.arms.ingredients.stage2_test_accuracy),
                  name: pct(study.arms.product_name.stage2_test_accuracy),
                  ingVal: study.arms.ingredients.stage2_test_accuracy,
                  nameVal: study.arms.product_name.stage2_test_accuracy,
                },
                {
                  label: 'Adjacent accuracy',
                  ing: pct(study.arms.ingredients.stage2_adjacent_accuracy),
                  name: pct(study.arms.product_name.stage2_adjacent_accuracy),
                  ingVal: study.arms.ingredients.stage2_adjacent_accuracy,
                  nameVal: study.arms.product_name.stage2_adjacent_accuracy,
                },
                {
                  label: 'Macro F1',
                  ing: pct(study.arms.ingredients.stage2_macro_f1),
                  name: pct(study.arms.product_name.stage2_macro_f1),
                  ingVal: study.arms.ingredients.stage2_macro_f1,
                  nameVal: study.arms.product_name.stage2_macro_f1,
                },
                {
                  label: 'Stage 1 cluster top-1',
                  ing: pct(study.arms.ingredients.stage1_test_top1),
                  name: pct(study.arms.product_name.stage1_test_top1),
                  ingVal: study.arms.ingredients.stage1_test_top1,
                  nameVal: study.arms.product_name.stage1_test_top1,
                },
              ].map((row) => {
                const rowIngWins = (row.ingVal ?? 0) >= (row.nameVal ?? 0)
                return (
                  <div
                    key={row.label}
                    className={`rounded-xl border p-3 ${
                      rowIngWins
                        ? 'border-emerald-500/30 bg-emerald-500/[0.04]'
                        : 'border-slate-200 dark:border-slate-800 bg-white/60 dark:bg-slate-900/50'
                    }`}
                  >
                    <p className="text-[11px] text-slate-500 dark:text-slate-400">{row.label}</p>
                    <div className="mt-2 space-y-1">
                      <p>
                        <span className="font-semibold text-emerald-600 dark:text-emerald-400">Ingredients:</span>{' '}
                        {row.ing}
                        {rowIngWins && <span className="text-[10px] text-emerald-600 ml-1">✓</span>}
                      </p>
                      <p>
                        <span className="text-slate-500">Product name:</span> {row.name}
                      </p>
                    </div>
                  </div>
                )
              })}
            </div>
          </CardContent>
        </Card>
      )}

      {loadError && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-700 dark:text-rose-300">
          {loadError}
        </div>
      )}

      <div className="space-y-2.5">
        <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
          <Zap className="h-3.5 w-3.5 text-emerald-500" />
          Select a product to compare (one at a time)
        </p>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
          {paired.map((p) => {
            const isSelected = selected?.id === p.id
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => runComparison(p)}
                disabled={loading}
                className={`text-left p-3 rounded-xl border transition-all duration-150 cursor-pointer select-none flex flex-col gap-1.5 disabled:opacity-60 ${
                  isSelected
                    ? 'border-emerald-500 bg-emerald-500/10 ring-2 ring-emerald-500/20'
                    : 'border-slate-200 dark:border-slate-800 bg-white/60 dark:bg-slate-900/60 hover:border-emerald-500/40'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <GradeBadge grade={p.true_grade} size="sm" />
                  <span className="text-[10px] text-slate-400">#{p.id}</span>
                </div>
                <span className="font-semibold text-xs text-slate-900 dark:text-slate-100 line-clamp-2">
                  {p.category}
                </span>
                <div className="text-[10px] text-slate-500 dark:text-slate-400 line-clamp-2">
                  {p.product_name}
                </div>
              </button>
            )
          })}
        </div>
      </div>

      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <FlaskConical className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              {selected ? `Comparison — ${selected.category}` : 'Live comparison'}
            </h3>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {selected
              ? `Dataset true label: ${selected.true_grade.toUpperCase()} · Shared packaging: ${selected.packaging || 'n/a'}`
              : 'Click a product above to run both pipelines'}
          </p>
        </CardHeader>
        <CardContent className="space-y-5">
          {loading && (
            <div className="flex items-center justify-center gap-2 py-12 text-sm text-slate-500">
              <Loader2 className="h-5 w-5 animate-spin text-emerald-500" />
              Running ingredients + product name predictions…
            </div>
          )}

          {!loading && !selected && (
            <div className="py-12 text-center text-xs text-slate-500">
              Select one of the 5 products above to compare pipelines side by side.
            </div>
          )}

          {!loading && selected && result?.error && (
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-700">
              {result.error}
            </div>
          )}

          {!loading && selected && ing && name && verdict && (
            <>
              <div
                className={`rounded-xl border p-4 space-y-2 text-xs leading-relaxed ${
                  ingWins
                    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-900 dark:text-emerald-200'
                    : nameWins
                    ? 'border-amber-500/30 bg-amber-500/10 text-amber-900 dark:text-amber-200'
                    : 'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900/50 text-slate-700 dark:text-slate-300'
                }`}
              >
                <p className="font-bold text-sm flex items-center gap-2">
                  {ingWins && <CheckCircle2 className="h-4 w-4" />}
                  {verdict.headline}
                </p>
                <ul className="space-y-1.5 list-none pl-0">
                  {verdict.bullets.map((b, i) => (
                    <li key={i} className="flex gap-2">
                      <span className="text-slate-400 shrink-0">•</span>
                      <span>{b}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div>
                <p className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2">
                  Results summary (this product)
                </p>
                <ResultsTable ing={ing} name={name} trueGrade={selected.true_grade} verdict={verdict} />
              </div>

              <div className="grid lg:grid-cols-2 gap-4">
                <PredictionCell
                  label="Ingredients + packaging"
                  text={selected.ingredients}
                  result={ing}
                  trueGrade={selected.true_grade}
                  isWinner={ingWins}
                  showWinnerBadge={!isTie && ingWins}
                />
                <PredictionCell
                  label="Product name + packaging"
                  text={selected.product_name}
                  result={name}
                  trueGrade={selected.true_grade}
                  isWinner={nameWins}
                  showWinnerBadge={!isTie && nameWins}
                />
              </div>
            </>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
