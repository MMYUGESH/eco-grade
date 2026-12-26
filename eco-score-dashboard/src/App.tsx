import { useEffect, useState } from 'react'
import {
  Leaf,
  Layers,
  Sparkles,
  BarChart2,
  HelpCircle,
  Activity,
  AlertCircle,
  GitBranch,
  Lightbulb,
  ArrowLeftRight,
  FlaskConical,
} from 'lucide-react'
import { api, type ComparisonSummary } from './lib/api'
import { MetricBreakthrough, ModelComparison } from './components/ModelComparison'
import { PredictPanel } from './components/PredictPanel'
import { ProductNameStudyPanel } from './components/ProductNameStudy'
import { Review2ComparisonView } from './components/Review2ComparisonView'
import { PatternInsights } from './components/PatternInsights'
import { SideBySideCompare } from './components/SideBySideCompare'
import { V2ExperimentView } from './components/V2ExperimentView'
import { V3StudioView } from './components/V3StudioView'
import { SevenEcoGradesView } from './components/SevenEcoGradesView'
import { Tabs, ThemeToggle, Badge, type TabItem } from './components/ui/primitives'
import { ThemeProvider } from './context/ThemeContext'

const TABS: TabItem[] = [
  { id: 'overview', label: 'Overview', icon: <Activity className="h-4 w-4" /> },
  { id: 'seven-grades', label: '7 Eco-Grades', icon: <FlaskConical className="h-4 w-4" />, badge: 'New' },
  { id: 'predict', label: 'Predict & Explain', icon: <Sparkles className="h-4 w-4" />, badge: 'Live XAI' },
  { id: 'patterns', label: 'Pattern Insights', icon: <Lightbulb className="h-4 w-4" />, badge: 'New' },
  { id: 'compare', label: 'Model Battleground', icon: <BarChart2 className="h-4 w-4" /> },
  { id: 'side-by-side', label: 'Ingredients vs Name', icon: <ArrowLeftRight className="h-4 w-4" />, badge: 'Compare' },
  { id: 'product-name', label: 'Product Name Study', icon: <Layers className="h-4 w-4" /> },
  { id: 'metrics', label: 'Metric Breakthrough', icon: <HelpCircle className="h-4 w-4" /> },
]

function AppContent() {
  const [currentPath, setCurrentPath] = useState(() => {
    return typeof window !== 'undefined' ? window.location.pathname : '/'
  })

  const [tab, setTab] = useState('overview')
  const [comparison, setComparison] = useState<ComparisonSummary | null>(null)
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    const handleLocationChange = () => {
      setCurrentPath(window.location.pathname)
    }

    window.addEventListener('popstate', handleLocationChange)
    return () => window.removeEventListener('popstate', handleLocationChange)
  }, [])

  function navigateTo(path: string) {
    if (path !== currentPath) {
      window.history.pushState(null, '', path)
      setCurrentPath(path)
    }
  }

  useEffect(() => {
    // Health check
    api.health().then((res) => {
      setApiOnline(res.status === 'ok')
    })

    // Load comparison data
    api
      .comparison()
      .then(setComparison)
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load comparison'))
  }, [])

  const isReview2 = currentPath === '/review2'
  const isV2 = currentPath === '/v2'
  const isV3 = currentPath === '/v3'
  const isSevenGrades = currentPath === '/7-eco-grades'

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-[#0b0f17] text-slate-900 dark:text-slate-100 transition-colors duration-200">
      {/* Top Header */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/80 dark:bg-[#0b0f17]/80 backdrop-blur-xl transition-colors">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-3.5 flex items-center justify-between gap-4">
          {/* Logo & Brand */}
          <div className="flex items-center gap-3">
            <div
              className={`h-10 w-10 rounded-2xl p-0.5 shadow-lg flex items-center justify-center text-white cursor-pointer transition-transform hover:scale-105 ${
                isReview2
                  ? 'bg-gradient-to-tr from-amber-600 via-amber-500 to-yellow-400 shadow-amber-500/20'
                  : isV2
                    ? 'bg-gradient-to-tr from-violet-600 via-violet-500 to-indigo-400 shadow-violet-500/20'
                    : isV3
                      ? 'bg-gradient-to-tr from-cyan-600 via-cyan-500 to-teal-400 shadow-cyan-500/20'
                      : isSevenGrades
                        ? 'bg-gradient-to-tr from-emerald-600 via-teal-500 to-cyan-400 shadow-emerald-500/20'
                        : 'bg-gradient-to-tr from-emerald-600 via-emerald-500 to-teal-400 shadow-emerald-500/20'
              }`}
              onClick={() => navigateTo('/')}
            >
              <Leaf className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1
                  className="text-base font-extrabold tracking-tight text-slate-900 dark:text-white cursor-pointer"
                  onClick={() => navigateTo('/')}
                >
                  Eco-Score Studio
                </h1>
                <Badge variant={isReview2 ? 'amber' : isV2 ? 'info' : isV3 ? 'info' : 'emerald'} className="hidden sm:inline-flex">
                  {isReview2
                    ? 'Review 2 (Model Alternatives)'
                    : isV2
                      ? 'V2 Experiment (isolated)'
                      : isV3
                      ? 'V3 Studio — LaBSE Hybrid'
                      : isSevenGrades
                        ? '7 Eco-Grades (Phase 2A E1)'
                        : 'Review 2 Final (v3 Enhanced)'}
                </Badge>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {isReview2
                  ? 'Baseline & Product-Name Model Comparison'
                  : isV2
                    ? 'V2 nutrition + Phase 3 confidence experiment'
                    : isSevenGrades
                      ? 'Multi-Modality 7 Eco-Grades Benchmark (Ingredients, Product, Both & Final Comparison)'
                      : 'AI Environmental Impact Intelligence & Multi-Stage XAI'}
              </p>
            </div>
          </div>

          {/* Route Switcher Pills & Theme Toggle */}
          <div className="flex items-center gap-2.5 sm:gap-3">
            {/* Review Route Switcher */}
            <div className="flex items-center p-1 rounded-xl bg-slate-200/70 dark:bg-slate-900/90 border border-slate-300/70 dark:border-slate-800/90 text-xs font-semibold">
              <button
                type="button"
                onClick={() => navigateTo('/')}
                className={`px-3 py-1.5 rounded-lg transition-all cursor-pointer ${
                  !isReview2 && !isV2 && !isV3 && !isSevenGrades
                    ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-400 shadow-sm border border-slate-200 dark:border-slate-700 font-bold'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                Enhanced Studio
              </button>
              <button
                type="button"
                onClick={() => navigateTo('/7-eco-grades')}
                className={`px-3 py-1.5 rounded-lg transition-all cursor-pointer flex items-center gap-1.5 ${
                  isSevenGrades
                    ? 'bg-emerald-500/20 text-emerald-800 dark:text-emerald-300 shadow-sm border border-emerald-500/30 font-bold'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <FlaskConical className="h-3 w-3" />
                /7-eco-grades
              </button>
              <button
                type="button"
                onClick={() => navigateTo('/review2')}
                className={`px-3 py-1.5 rounded-lg transition-all cursor-pointer flex items-center gap-1.5 ${
                  isReview2
                    ? 'bg-amber-500/20 text-amber-800 dark:text-amber-300 shadow-sm border border-amber-500/30 font-bold'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <GitBranch className="h-3 w-3" />
                /review2
              </button>
              <button
                type="button"
                onClick={() => navigateTo('/v2')}
                className={`px-3 py-1.5 rounded-lg transition-all cursor-pointer flex items-center gap-1.5 ${
                  isV2
                    ? 'bg-violet-500/20 text-violet-800 dark:text-violet-300 shadow-sm border border-violet-500/30 font-bold'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <FlaskConical className="h-3 w-3" />
                /v2
              </button>
              <button
                type="button"
                onClick={() => navigateTo('/v3')}
                className={`px-3 py-1.5 rounded-lg transition-all cursor-pointer flex items-center gap-1.5 ${
                  isV3
                    ? 'bg-cyan-500/20 text-cyan-800 dark:text-cyan-300 shadow-sm border border-cyan-500/30 font-bold'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <FlaskConical className="h-3 w-3" />
                /v3
              </button>
            </div>

            {/* Backend Status Indicator */}
            <div
              className={`hidden lg:flex items-center gap-2 px-3 py-1.5 rounded-xl text-xs font-semibold border ${
                apiOnline
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                  : 'border-amber-500/30 bg-amber-500/10 text-amber-800 dark:text-amber-300'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  apiOnline ? 'bg-emerald-500 animate-pulse' : 'bg-amber-500'
                }`}
              />
              <span>{apiOnline ? 'API Connected' : 'Demo Fallback'}</span>
            </div>

            <ThemeToggle />
          </div>
        </div>

        {/* Tab Navigation (Enhanced Studio only) */}
        {!isReview2 && !isV2 && !isV3 && !isSevenGrades && (
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 pb-3">
            <Tabs tabs={TABS} value={tab} onChange={setTab} />
          </div>
        )}
      </header>

      {/* Main Content Area */}
      <main className="flex-1 mx-auto max-w-7xl w-full px-4 sm:px-6 lg:px-8 py-8">
        {error && (
          <div className="mb-6 rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-800 dark:text-amber-300 flex items-start gap-3">
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
            <div>
              <p className="font-bold">Backend notice:</p>
              <p>{error}</p>
              <p className="mt-1 opacity-80">
                To enable live GPU/CPU inference, run: <code>python3 -m uvicorn api.main:app --reload --port 8000</code>
              </p>
            </div>
          </div>
        )}

        {/* /review1 ROUTE: Baseline Focused View */}
        {isReview2 ? (
          <Review2ComparisonView />
        ) : isV2 ? (
          <V2ExperimentView />
        ) : isV3 ? (
          <V3StudioView onNavigateReview2={() => navigateTo('/review2')} />
        ) : isSevenGrades ? (
          <SevenEcoGradesView />
        ) : (
          /* STANDARD / REVIEW 2 ROUTE */
          <>
            {tab === 'overview' && (
              <div className="space-y-10">
                {/* Hero Banner */}
                <div className="relative rounded-3xl overflow-hidden border border-emerald-500/20 bg-gradient-to-br from-emerald-500/[0.08] via-slate-900/[0.02] to-transparent dark:from-emerald-500/[0.12] dark:via-transparent dark:to-transparent p-6 sm:p-8">
                  <div className="ambient-glow-emerald absolute -top-24 -left-24 w-96 h-96 rounded-full blur-3xl pointer-events-none opacity-40" />
                  <div className="relative max-w-3xl space-y-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge variant="emerald" dot>
                        Final v3 Model — 61.54% Accuracy
                      </Badge>
                      <button
                        type="button"
                        onClick={() => navigateTo('/review2')}
                        className="text-xs text-amber-700 dark:text-amber-400 hover:underline flex items-center gap-1 cursor-pointer"
                      >
                        <GitBranch className="h-3 w-3" />
                        View baseline & product-name models (/review2) &rarr;
                      </button>
                    </div>
                    <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
                      Predicting & Explaining Food Environmental Footprints with Structured Multi-Stage AI
                    </h2>
                    <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
                      Moving beyond opaque black-box classifiers. Our v3 pipeline combines deep MPNet text representations, 30 semantic commodity clusters, 224 structured packaging & nutrition features, word trigrams, and CORAL ordinal loss to achieve <strong className="text-emerald-700 dark:text-emerald-400">91.16% adjacent accuracy</strong> and <strong className="text-emerald-700 dark:text-emerald-400">61.54% exact accuracy</strong>.
                    </p>
                  </div>
                </div>

                {/* Live Interactive Predictor */}
                <div className="space-y-4">
                  <div>
                    <h3 className="text-lg font-bold text-slate-900 dark:text-white">
                      Live Formulation Playground
                    </h3>
                    <p className="text-xs text-slate-500 dark:text-slate-400">
                      Test custom recipes or presets with real-time SHAP feature attribution
                    </p>
                  </div>
                  <PredictPanel />
                </div>

                {/* Model Comparison Summary */}
                {comparison && (
                  <div className="space-y-4 pt-4 border-t border-slate-200/80 dark:border-slate-800/80">
                    <div>
                      <h3 className="text-lg font-bold text-slate-900 dark:text-white">
                        Benchmark Highlights
                      </h3>
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        Comparison across 4 Stage 2 architectures
                      </p>
                    </div>
                    <ModelComparison data={comparison} />
                  </div>
                )}
              </div>
            )}

            {tab === 'predict' && <PredictPanel />}

            {tab === 'seven-grades' && <SevenEcoGradesView />}

            {tab === 'patterns' && <PatternInsights />}

            {tab === 'compare' &&
              (comparison ? (
                <ModelComparison data={comparison} />
              ) : (
                <div className="py-20 text-center text-xs text-slate-500">Loading benchmark telemetry…</div>
              ))}

            {tab === 'side-by-side' && <SideBySideCompare />}

            {tab === 'product-name' && <ProductNameStudyPanel />}

            {tab === 'metrics' &&
              (comparison ? (
                <MetricBreakthrough data={comparison} />
              ) : (
                <div className="py-20 text-center text-xs text-slate-500">Loading metrics documentation…</div>
              ))}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200/80 dark:border-slate-800/80 bg-white/50 dark:bg-[#0b0f17]/50 backdrop-blur-md py-6 text-xs text-slate-500 dark:text-slate-400 transition-colors">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-700 dark:text-slate-300">Eco-Score AI Studio</span>
            <span>·</span>
            <span>Agribalyse LCA & Open Food Facts Benchmark</span>
          </div>
          <div className="flex items-center gap-4">
            <span className="text-[11px]">
              {isReview2
                ? 'Review 2 — Baseline & Product-Name Models'
                : isV2
                  ? 'V2 experiment — isolated from v1 production'
                  : isV3
                    ? 'V3 Studio — LaBSE + CORAL production model'
                    : 'Stage 2 CORAL Ordinal Ensemble'}
            </span>
          </div>
        </div>
      </footer>
    </div>
  )
}

function App() {
  return (
    <ThemeProvider>
      <AppContent />
    </ThemeProvider>
  )
}

export default App
