import { useEffect, useState } from 'react'
import {
  Activity,
  Sparkles,
  Lightbulb,
  BarChart2,
  ArrowLeftRight,
  Layers,
  HelpCircle,
  GitBranch,
  AlertCircle,
  Cpu,
} from 'lucide-react'
import { api, type V3ComparisonSummary } from '../lib/api'
import { MetricBreakthrough, ModelComparison } from './ModelComparison'
import { PatternInsights } from './PatternInsights'
import { PredictPanel } from './PredictPanel'
import { ProductNameStudyPanel } from './ProductNameStudy'
import { SideBySideCompare } from './SideBySideCompare'
import { V3ArchitectureView } from './V3ArchitectureView'
import { Badge, Tabs, type TabItem } from './ui/primitives'

const V3_TABS: TabItem[] = [
  { id: 'overview', label: 'Overview', icon: <Activity className="h-4 w-4" /> },
  { id: 'predict', label: 'Predict & Explain', icon: <Sparkles className="h-4 w-4" />, badge: 'Live XAI' },
  { id: 'architecture', label: 'Architecture', icon: <Cpu className="h-4 w-4" />, badge: 'Pipeline' },
  { id: 'patterns', label: 'Pattern Insights', icon: <Lightbulb className="h-4 w-4" />, badge: 'New' },
  { id: 'compare', label: 'Model Battleground', icon: <BarChart2 className="h-4 w-4" /> },
  { id: 'side-by-side', label: 'Ingredients vs Name', icon: <ArrowLeftRight className="h-4 w-4" />, badge: 'Compare' },
  { id: 'product-name', label: 'Product Name Study', icon: <Layers className="h-4 w-4" /> },
  { id: 'metrics', label: 'Metric Breakthrough', icon: <HelpCircle className="h-4 w-4" /> },
]

type V3StudioViewProps = {
  onNavigateReview2?: () => void
}

export function V3StudioView({ onNavigateReview2 }: V3StudioViewProps) {
  const [tab, setTab] = useState('overview')
  const [comparison, setComparison] = useState<V3ComparisonSummary | null>(null)
  const [labseOnline, setLabseOnline] = useState<boolean | null>(null)
  const [isHybrid, setIsHybrid] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    api
      .v3Health()
      .then((h) => {
        setLabseOnline(h.model_available === true)
        setIsHybrid(h.hybrid_encoding === true || h.model.includes('hybrid'))
      })
      .catch(() => setLabseOnline(false))

    api
      .v3Comparison()
      .then(setComparison)
      .catch((e) =>
        setError(e instanceof Error ? e.message : 'Run python3 compare_all_models_v3.py'),
      )
  }, [])

  const bestAcc = comparison?.best_accuracy
  const bestModel = comparison?.best_model ?? 'LaBSE + CORAL v3'
  const labseEntry = comparison?.comparison?.['LaBSE + CORAL v3']
  const adjAcc = labseEntry?.adjacent_accuracy ?? comparison?.best_adjacent_accuracy
  const tier3Acc = labseEntry?.tier3_accuracy ?? comparison?.best_tier3_accuracy
  const hybridActive = isHybrid || comparison?.hybrid_encoding === true

  return (
    <div className="v3-studio-root space-y-0">
      <div className="mb-6 -mt-2">
        <Tabs tabs={V3_TABS} value={tab} onChange={setTab} />
      </div>

      {error && (
        <div className="mb-6 rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-800 dark:text-amber-300 flex items-start gap-3">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <p className="font-bold">V3 benchmark notice:</p>
            <p>{error}</p>
          </div>
        </div>
      )}

      {labseOnline === false && (
        <div className="mb-6 rounded-2xl border border-cyan-500/30 bg-cyan-500/10 p-4 text-xs text-cyan-900 dark:text-cyan-200">
          LaBSE v3 model not loaded. Train with:{' '}
          <code className="font-mono">python3 train_labse_hybrid_v3.py</code>
        </div>
      )}

      {tab === 'overview' && (
        <div className="space-y-10">
          <div className="relative rounded-3xl overflow-hidden border border-cyan-500/25 bg-gradient-to-br from-cyan-500/[0.08] via-slate-900/[0.02] to-transparent dark:from-cyan-500/[0.12] p-6 sm:p-8">
            <div className="relative max-w-3xl space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="info" dot>
                  V3 Studio — {bestModel} ({bestAcc != null ? `${(bestAcc * 100).toFixed(2)}%` : '—'} exact)
                </Badge>
                {hybridActive && <Badge variant="emerald">Hybrid encoding active</Badge>}
                {labseOnline && <Badge variant="emerald">LaBSE model live</Badge>}
                {onNavigateReview2 && (
                  <button
                    type="button"
                    onClick={onNavigateReview2}
                    className="text-xs text-amber-700 dark:text-amber-400 hover:underline flex items-center gap-1 cursor-pointer"
                  >
                    <GitBranch className="h-3 w-3" />
                    View baseline models (/review2) &rarr;
                  </button>
                )}
              </div>
              <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
                {hybridActive
                  ? 'LaBSE Hybrid v3 — Salient Ingredients + Max-Pool XAI'
                  : 'LaBSE + CORAL v3 — Full Structured Pipeline & Live XAI'}
              </h2>
              <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
                Production model for <code className="text-xs">/v3</code>:{' '}
                {hybridActive
                  ? 'sentence LaBSE + per-ingredient max-pool + Stage 1 soft_probs + 228 structured features.'
                  : 'LaBSE embeddings + Stage 1 soft_probs + 228 structured features on fair-pipeline v3 data.'}{' '}
                {adjAcc != null && tier3Acc != null && (
                  <>
                    <strong className="text-cyan-700 dark:text-cyan-400">
                      {(adjAcc * 100).toFixed(2)}% adjacent
                    </strong>{' '}
                    ·{' '}
                    <strong className="text-cyan-700 dark:text-cyan-400">
                      {(tier3Acc * 100).toFixed(2)}% 3-tier
                    </strong>{' '}
                    on the v3 test set.
                  </>
                )}
              </p>
              {comparison?.fair_pipeline_note && (
                <p className="text-xs text-cyan-800/80 dark:text-cyan-300/80">{comparison.fair_pipeline_note}</p>
              )}
            </div>
          </div>

          <div className="space-y-4">
            <div>
              <h3 className="text-lg font-bold text-slate-900 dark:text-white">
                Live LaBSE {hybridActive ? 'Hybrid ' : ''}Predictor
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Ingredient sensitivity, feature drivers, packaging optimization, and what-if removal
              </p>
            </div>
            <PredictPanel variant="v3" hybrid={hybridActive} />
          </div>

          {comparison && (
            <div className="space-y-4 pt-4 border-t border-slate-200/80 dark:border-slate-800/80">
              <div>
                <h3 className="text-lg font-bold text-slate-900 dark:text-white">V3 Benchmark Highlights</h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  All 4 models on <code className="text-xs">data/mtl_v3</code> — fair structured pipeline
                </p>
              </div>
              <ModelComparison data={comparison} variant="v3" />
            </div>
          )}
        </div>
      )}

      {tab === 'predict' && <PredictPanel variant="v3" hybrid={hybridActive} />}
      {tab === 'architecture' && (
        <V3ArchitectureView comparison={comparison} hybridActive={hybridActive} />
      )}
      {tab === 'patterns' && <PatternInsights />}
      {tab === 'compare' &&
        (comparison ? (
          <ModelComparison data={comparison} variant="v3" />
        ) : (
          <div className="py-20 text-center text-xs text-slate-500">Loading v3 benchmark…</div>
        ))}
      {tab === 'side-by-side' && <SideBySideCompare variant="v3" />}
      {tab === 'product-name' && <ProductNameStudyPanel variant="v3" />}
      {tab === 'metrics' &&
        (comparison ? (
          <MetricBreakthrough data={comparison} variant="v3" />
        ) : (
          <div className="py-20 text-center text-xs text-slate-500">Loading metrics…</div>
        ))}
    </div>
  )
}
