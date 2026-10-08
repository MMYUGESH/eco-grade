import { useEffect, useState } from 'react'
import {
  Sparkles,
  FlaskConical,
  AlertTriangle,
  Layers,
  Thermometer,
  GitCompare,
} from 'lucide-react'
import { api, type V2ExplainResult, type V2Results } from '../lib/api'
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

export function V2ExperimentView() {
  const [results, setResults] = useState<V2Results | null>(null)
  const [v2Online, setV2Online] = useState<boolean | null>(null)
  const [error, setError] = useState('')

  const [ingredients, setIngredients] = useState(
    'water, malted barley, hops',
  )
  const [packaging, setPackaging] = useState('glass, bottle')
  const [loading, setLoading] = useState(false)
  const [explain, setExplain] = useState<V2ExplainResult | null>(null)

  useEffect(() => {
    api
      .v2Health()
      .then((h) => setV2Online(h.model_available === true))
      .catch(() => setV2Online(false))

    api
      .v2Results()
      .then(setResults)
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load v2 results'))
  }, [])

  async function runPredict() {
    setLoading(true)
    setError('')
    try {
      const res = await api.v2Explain({ ingredients, packaging })
      setExplain(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'V2 prediction failed')
      setExplain(null)
    } finally {
      setLoading(false)
    }
  }

  const v1Acc = results?.comparison_vs_v1?.v1_test_accuracy
  const v2Acc = results?.comparison_vs_v1?.v2_test_accuracy
  const delta = results?.comparison_vs_v1?.delta_accuracy_pp

  return (
    <div className="space-y-8">
      <div className="relative rounded-3xl overflow-hidden border border-violet-500/25 bg-gradient-to-br from-violet-500/[0.08] via-slate-900/[0.02] to-transparent dark:from-violet-500/[0.12] p-6 sm:p-8">
        <div className="space-y-3 max-w-3xl">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="info" dot>
              V2 Experiment — isolated from production v1
            </Badge>
            {v2Online === true && (
              <Badge variant="emerald">Model loaded</Badge>
            )}
            {v2Online === false && (
              <Badge variant="amber">Model not available — train v2 first</Badge>
            )}
          </div>
          <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
            Stage 2 v2: Extended Nutrition + Phase 3 Confidence
          </h2>
          <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
            This route uses <code className="text-xs">/v2/*</code> API endpoints and{' '}
            <code className="text-xs">models/stage2_xgboost_eco_v2.pkl</code>. The main studio at{' '}
            <code className="text-xs">/</code> still runs the original 59.8% v1 model unchanged.
          </p>
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-800 dark:text-amber-300">
          {error}
        </div>
      )}

      {results && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <StatCard
            label="V2 test accuracy"
            value={`${((v2Acc ?? 0) * 100).toFixed(1)}%`}
            hint={delta != null ? `${delta >= 0 ? '+' : ''}${delta} pp vs v1` : 'Test set'}
            accent
          />
          <StatCard
            label="V1 baseline (unchanged)"
            value={`${((v1Acc ?? 0.5982) * 100).toFixed(1)}%`}
            hint="Production model at /"
          />
          <StatCard
            label="Adjacent accuracy"
            value={`${(results.test_metrics_5class.adjacent_accuracy * 100).toFixed(1)}%`}
            hint="Within ±1 grade"
          />
          <StatCard
            label="Low-confidence rate"
            value={`${(results.test_metrics_5class.low_confidence_rate * 100).toFixed(1)}%`}
            hint={`${results.test_metrics_5class.low_confidence_count} products flagged`}
          />
        </div>
      )}

      {results?.phase3 && (
        <Card>
          <CardHeader>Phase 3 improvements in v2</CardHeader>
          <CardContent>
            <div className="grid sm:grid-cols-2 gap-4 text-xs text-slate-600 dark:text-slate-300">
              <div className="flex gap-3">
                <Layers className="h-4 w-4 text-violet-500 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-slate-900 dark:text-white">3-way ensemble</p>
                  <p>
                    CORAL {results.phase3.three_way_ensemble.coral_weight} · multiclass{' '}
                    {results.phase3.three_way_ensemble.multiclass_weight} · alt XGB{' '}
                    {results.phase3.three_way_ensemble.alt_xgb_weight}
                  </p>
                </div>
              </div>
              <div className="flex gap-3">
                <GitCompare className="h-4 w-4 text-violet-500 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-slate-900 dark:text-white">Hierarchical refinement</p>
                  <p>Blend weight {results.phase3.hierarchical_refinement.hier_weight} — A/B and D/E heads</p>
                </div>
              </div>
              <div className="flex gap-3">
                <Thermometer className="h-4 w-4 text-violet-500 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-slate-900 dark:text-white">Temperature scaling</p>
                  <p>T = {results.phase3.temperature_scaling} (calibrated on validation)</p>
                </div>
              </div>
              <div className="flex gap-3">
                <AlertTriangle className="h-4 w-4 text-amber-500 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-slate-900 dark:text-white">Abstain flag</p>
                  <p>
                    low_confidence when margin &lt; {results.phase3.abstain_margin_threshold} — still returns best grade
                  </p>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {results?.structured_features?.nutrition_cols && (
        <Card>
          <CardHeader>Extra nutrition features (v2 only)</CardHeader>
          <CardContent>
            <div className="flex flex-wrap gap-2">
              {results.structured_features.nutrition_cols.map((col) => (
                <Badge key={col} variant="info">
                  {col}
                </Badge>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <div className="flex items-center justify-between gap-2">
            <span>Live V2 Predict & Explain</span>
            <Sparkles className="h-4 w-4 text-sky-500" />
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
            {loading ? 'Running v2 model…' : 'Predict with V2'}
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
                    Low confidence — review manually
                  </Badge>
                )}
              </div>
              <p className="text-xs text-slate-600 dark:text-slate-400">{explain.summary}</p>
              {explain.prediction.runner_up_grade && (
                <p className="text-xs text-slate-500">
                  Runner-up: <strong>{explain.prediction.runner_up_grade.toUpperCase()}</strong> · margin{' '}
                  {explain.prediction.confidence_margin.toFixed(3)}
                </p>
              )}
              <GradeSpectrum activeGrade={explain.prediction.grade} />
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div className="flex items-center justify-between gap-2">
            <span>How to open this view</span>
            <FlaskConical className="h-4 w-4 text-sky-500" />
          </div>
        </CardHeader>
        <CardContent className="text-xs text-slate-600 dark:text-slate-300 space-y-2">
          <p>
            <strong>Frontend:</strong> navigate to <code>/v2</code> in the dashboard URL (e.g.{' '}
            <code>http://localhost:5173/v2</code>).
          </p>
          <p>
            <strong>API:</strong> restart backend after pulling changes, then use{' '}
            <code>GET /v2/stats/results</code>, <code>POST /v2/predict</code>,{' '}
            <code>POST /v2/explain</code>.
          </p>
          <p>
            <strong>Revert:</strong> delete v2 artifacts listed in <code>STAGE2_V2_CHANGELOG.md</code> — v1 at{' '}
            <code>/</code> is unaffected.
          </p>
        </CardContent>
      </Card>
    </div>
  )
}
