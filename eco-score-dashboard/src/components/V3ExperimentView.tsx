import { useEffect, useState } from 'react'
import {
  Sparkles,
  FlaskConical,
  AlertTriangle,
  BarChart2,
  Trophy,
  Layers,
  GitCompare,
  Plus,
  Minus,
  Cpu,
} from 'lucide-react'
import { api, type V2ExplainResult, type V2Results, type V3ComparisonSummary } from '../lib/api'
import { ModelComparison } from './ModelComparison'
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  GradeBadge,
  GradeSpectrum,
  StatCard,
  Textarea,
} from './ui/primitives'

const V3_MODEL_PALETTE: Record<string, string> = {
  'XGBoost enhanced v3': '#16a34a',
  'XGBoost baseline v3': '#22c55e',
  'TF-IDF + LogReg v3': '#3b82f6',
  'LaBSE + CORAL v3': '#a855f7',
}

export function V3ExperimentView() {
  const [results, setResults] = useState<V2Results | null>(null)
  const [comparison, setComparison] = useState<V3ComparisonSummary | null>(null)
  const [v3Online, setV3Online] = useState<boolean | null>(null)
  const [comparisonReady, setComparisonReady] = useState<boolean | null>(null)
  const [error, setError] = useState('')

  const [ingredients, setIngredients] = useState('water, palm kernel oil, sugar, emulsifier')
  const [packaging, setPackaging] = useState('plastic tray')
  const [loading, setLoading] = useState(false)
  const [explain, setExplain] = useState<V2ExplainResult | null>(null)

  useEffect(() => {
    api
      .v3Health()
      .then((h) => {
        setV3Online(h.model_available === true)
        setComparisonReady(h.comparison_available === true)
      })
      .catch(() => {
        setV3Online(false)
        setComparisonReady(false)
      })

    api
      .v3Results()
      .then(setResults)
      .catch(() => {})

    api
      .v3Comparison()
      .then(setComparison)
      .catch((e) => {
        if (!error) {
          setError(
            e instanceof Error
              ? e.message
              : 'Run python3 compare_all_models_v3.py for full model benchmark',
          )
        }
      })
  }, [error])

  async function runPredict() {
    setLoading(true)
    setError('')
    try {
      const res = await api.v3Explain({ ingredients, packaging })
      setExplain(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'V3 prediction failed')
      setExplain(null)
    } finally {
      setLoading(false)
    }
  }

  const testAcc = results?.test_metrics_5class?.accuracy
  const adjAcc = results?.test_metrics_5class?.adjacent_accuracy

  return (
    <div className="space-y-8">
      <div className="relative rounded-3xl overflow-hidden border border-cyan-500/25 bg-gradient-to-br from-cyan-500/[0.08] via-slate-900/[0.02] to-transparent dark:from-cyan-500/[0.12] p-6 sm:p-8">
        <div className="space-y-3 max-w-3xl">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="info" dot>
              V3 Experiment — all models on mtl_v3 data
            </Badge>
            {v3Online === true && <Badge variant="emerald">Model loaded</Badge>}
            {v3Online === false && (
              <Badge variant="amber">Model not available — train v3 first</Badge>
            )}
            {comparisonReady === true && (
              <Badge variant="emerald">4-model benchmark ready</Badge>
            )}
            {comparisonReady === false && (
              <Badge variant="amber">Run compare_all_models_v3.py</Badge>
            )}
          </div>
          <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
            Stage 2 v3: Trigrams + Ingredient Count + Full Model Benchmark
          </h2>
          <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
            Fair comparison on <code className="text-xs">data/mtl_v3</code>: TF-IDF + LogReg and LaBSE + CORAL
            now use the <strong>same structured packaging pipeline</strong> as XGBoost enhanced. Results in{' '}
            <code className="text-xs">results/v3/</code>.
          </p>
          {comparison?.fair_pipeline_note && (
            <p className="text-xs text-cyan-800/80 dark:text-cyan-300/80 leading-relaxed">
              {comparison.fair_pipeline_note}
            </p>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-800 dark:text-amber-300">
          {error}
        </div>
      )}

      {comparison && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard
              label="Best model (v3 data)"
              value={comparison.best_model}
              hint={`${(comparison.best_accuracy * 100).toFixed(1)}% exact accuracy`}
              accent
              icon={<Trophy className="h-5 w-5 text-amber-500" />}
            />
            <StatCard
              label="Best adjacent accuracy"
              value={`${((comparison.best_adjacent_accuracy ?? 0) * 100).toFixed(1)}%`}
              hint="Within ±1 grade on v3 test set"
              icon={<GitCompare className="h-5 w-5" />}
            />
            <StatCard
              label="Best 3-tier accuracy"
              value={`${((comparison.best_tier3_accuracy ?? 0) * 100).toFixed(1)}%`}
              hint="Good / Mid / Bad collapse"
              icon={<Layers className="h-5 w-5" />}
            />
            <StatCard
              label="Models compared"
              value={String(comparison.models_compared)}
              hint={comparison.preprocessing ?? 'v3 preprocessed data'}
              icon={<BarChart2 className="h-5 w-5" />}
            />
          </div>

          <ModelComparison data={comparison} />

          <Card>
            <CardHeader>Accuracy ranking on v3 test set</CardHeader>
            <CardContent>
              <div className="space-y-3">
                {comparison.ranking_by_accuracy.map((id, idx) => {
                  const name = Object.entries(comparison.comparison).find(([, m]) => m.id === id)?.[0]
                  const entry = name ? comparison.comparison[name] : null
                  if (!entry || !name) return null
                  const color = V3_MODEL_PALETTE[name] ?? '#64748b'
                  return (
                    <div
                      key={id}
                      className="flex items-center justify-between gap-4 rounded-xl border border-slate-200 dark:border-slate-800 p-3"
                    >
                      <div className="flex items-center gap-3">
                        <span
                          className="flex h-7 w-7 items-center justify-center rounded-lg text-xs font-bold text-white"
                          style={{ backgroundColor: color }}
                        >
                          {idx + 1}
                        </span>
                        <div>
                          <p className="text-sm font-semibold text-slate-900 dark:text-white">{name}</p>
                          <p className="text-xs text-slate-500">{entry.role}</p>
                        </div>
                      </div>
                      <div className="text-right text-xs">
                        <p className="font-bold text-slate-900 dark:text-white">
                          {(entry.accuracy * 100).toFixed(2)}%
                        </p>
                        <p className="text-slate-500">
                          adj {(entry.adjacent_accuracy * 100).toFixed(1)}% · F1{' '}
                          {(entry.macro_f1 * 100).toFixed(1)}%
                        </p>
                      </div>
                    </div>
                  )
                })}
              </div>
              {comparison.individual_results && (
                <p className="mt-4 text-xs text-slate-500">
                  Individual JSON:{' '}
                  {Object.entries(comparison.individual_results)
                    .map(([k, v]) => `${k} → ${v}`)
                    .join(' · ')}
                </p>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-cyan-500" />
                Architecture & pipeline — why each model ranks where it does
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                Same v3 data splits. TF-IDF + LogReg and LaBSE + CORAL use the full structured
                feature stack (packaging, category, labels, nutrition) as XGBoost enhanced.
              </p>
            </CardHeader>
            <CardContent className="space-y-6">
              {comparison.ranking_by_accuracy.map((id) => {
                const name = Object.entries(comparison.comparison).find(([, m]) => m.id === id)?.[0]
                const entry = name ? comparison.comparison[name] : null
                if (!entry || !name) return null
                const color = V3_MODEL_PALETTE[name] ?? '#64748b'
                const enhancedAcc = comparison.comparison['XGBoost enhanced v3']?.accuracy
                const gapPp =
                  enhancedAcc != null ? ((entry.accuracy - enhancedAcc) * 100).toFixed(2) : null
                return (
                  <div
                    key={id}
                    className="rounded-2xl border border-slate-200 dark:border-slate-800 p-4 sm:p-5 space-y-4"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="flex items-center gap-3">
                        <span
                          className="h-3 w-3 rounded-full shrink-0"
                          style={{ backgroundColor: color }}
                        />
                        <div>
                          <p className="text-sm font-bold text-slate-900 dark:text-white">{name}</p>
                          <p className="text-xs text-slate-500">{entry.role}</p>
                        </div>
                      </div>
                      <div className="text-right text-xs">
                        <p className="font-mono font-bold text-slate-900 dark:text-white">
                          {(entry.accuracy * 100).toFixed(2)}% exact
                        </p>
                        {gapPp != null && id !== 'xgboost_enhanced_v3' && (
                          <p className="text-slate-500">{gapPp} pp vs leader</p>
                        )}
                        {id === comparison.best_model_id && (
                          <Badge variant="emerald">Best overall</Badge>
                        )}
                      </div>
                    </div>

                    {entry.architecture && (
                      <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
                        <span className="font-semibold text-slate-800 dark:text-slate-200">Architecture: </span>
                        {entry.architecture}
                      </p>
                    )}

                    {entry.feature_pipeline && (
                      <p className="text-xs text-cyan-700 dark:text-cyan-400">
                        Feature pipeline: {entry.feature_pipeline}
                      </p>
                    )}

                    {entry.pipeline_steps && entry.pipeline_steps.length > 0 && (
                      <div>
                        <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500 mb-2">
                          Pipeline steps
                        </p>
                        <ol className="space-y-1 text-xs text-slate-600 dark:text-slate-300 list-decimal list-inside">
                          {entry.pipeline_steps.map((step) => (
                            <li key={step}>{step}</li>
                          ))}
                        </ol>
                      </div>
                    )}

                    <div className="grid gap-4 sm:grid-cols-2">
                      <div className="space-y-2">
                        <p className="text-[10px] font-bold uppercase tracking-wider text-emerald-600 dark:text-emerald-400 flex items-center gap-1">
                          <Plus className="h-3 w-3" /> Plus points
                        </p>
                        <ul className="space-y-1">
                          {(entry.plus_points ?? []).map((p) => (
                            <li key={p} className="text-xs text-slate-600 dark:text-slate-300 flex gap-1.5">
                              <span className="text-emerald-500 shrink-0">+</span>
                              {p}
                            </li>
                          ))}
                        </ul>
                      </div>
                      <div className="space-y-2">
                        <p className="text-[10px] font-bold uppercase tracking-wider text-rose-600 dark:text-rose-400 flex items-center gap-1">
                          <Minus className="h-3 w-3" /> Minus points / limitations
                        </p>
                        <ul className="space-y-1">
                          {(entry.minus_points ?? []).map((p) => (
                            <li key={p} className="text-xs text-slate-600 dark:text-slate-300 flex gap-1.5">
                              <span className="text-rose-500 shrink-0">−</span>
                              {p}
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>

                    {entry.training_notes && (
                      <p className="text-xs text-slate-500 dark:text-slate-400 border-t border-slate-200 dark:border-slate-800 pt-3">
                        <span className="font-semibold">How it was trained: </span>
                        {entry.training_notes}
                      </p>
                    )}

                    {entry.performance_reasons.length > 0 && (
                      <div className="rounded-xl bg-slate-50 dark:bg-slate-900/50 p-3 space-y-1">
                        <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                          Why this accuracy on v3 test set
                        </p>
                        {entry.performance_reasons.map((r) => (
                          <p key={r} className="text-xs text-slate-600 dark:text-slate-300">
                            {r}
                          </p>
                        ))}
                      </div>
                    )}
                  </div>
                )
              })}
            </CardContent>
          </Card>
        </>
      )}

      {results && !comparison && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <StatCard
            label="V3 test accuracy"
            value={`${((testAcc ?? 0) * 100).toFixed(1)}%`}
            hint="Single enhanced v3 model"
            accent
          />
          <StatCard
            label="Adjacent accuracy"
            value={`${((adjAcc ?? 0) * 100).toFixed(1)}%`}
            hint="Within ±1 grade"
          />
        </div>
      )}

      <Card>
        <CardHeader>
          <div className="flex items-center justify-between gap-2">
            <span>Live V3 Predict & Explain</span>
            <Sparkles className="h-4 w-4 text-cyan-500" />
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          <div>
            <label className="text-xs font-semibold text-slate-600 dark:text-slate-400">Ingredients</label>
            <Textarea value={ingredients} onChange={(e) => setIngredients(e.target.value)} rows={3} className="mt-1" />
          </div>
          <div>
            <label className="text-xs font-semibold text-slate-600 dark:text-slate-400">Packaging</label>
            <Textarea value={packaging} onChange={(e) => setPackaging(e.target.value)} rows={2} className="mt-1" />
          </div>
          <Button onClick={runPredict} disabled={loading || !ingredients.trim()}>
            {loading ? 'Running v3 model…' : 'Predict with V3'}
          </Button>

          {explain && (
            <div className="space-y-4 pt-4 border-t border-slate-200 dark:border-slate-800">
              <div className="flex flex-wrap items-center gap-3">
                <GradeBadge grade={explain.prediction.grade} size="lg" />
                <span className="text-sm font-semibold">
                  {(explain.prediction.confidence * 100).toFixed(1)}% confidence
                </span>
                {explain.prediction.low_confidence && (
                  <Badge variant="amber" className="flex items-center gap-1">
                    <AlertTriangle className="h-3 w-3" />
                    Low confidence
                  </Badge>
                )}
              </div>
              <p className="text-xs text-slate-600 dark:text-slate-400">{explain.summary}</p>
              <GradeSpectrum activeGrade={explain.prediction.grade} />
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <FlaskConical className="h-4 w-4 text-cyan-500" />
            How to reproduce the v3 benchmark
          </div>
        </CardHeader>
        <CardContent className="text-xs text-slate-600 dark:text-slate-300 space-y-2 font-mono">
          <p>python3 prepare_mtl_dataset_v3.py</p>
          <p>python3 compare_all_models_v3.py</p>
          <p className="font-sans text-slate-500">
            Outputs: results/v3/comparison_summary.json, results/v3/*_results.json, plots/v3/*.png
          </p>
        </CardContent>
      </Card>
    </div>
  )
}
