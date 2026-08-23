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
} from 'lucide-react'
import { api, type ComparisonSummary } from './lib/api'
import { MetricBreakthrough, ModelComparison } from './components/ModelComparison'
import { PredictPanel } from './components/PredictPanel'
import { ProductNameStudyPanel } from './components/ProductNameStudy'
import { Review1BaselineView } from './components/Review1BaselineView'
import { PatternInsights } from './components/PatternInsights'
import { SideBySideCompare } from './components/SideBySideCompare'
import { Tabs, ThemeToggle, Badge, type TabItem } from './components/ui/primitives'
import { ThemeProvider } from './context/ThemeContext'

const TABS: TabItem[] = [
  { id: 'overview', label: 'Overview', icon: <Activity className="h-4 w-4" /> },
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

  const isReview1 = currentPath === '/review1'

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-[#0b0f17] text-slate-900 dark:text-slate-100 transition-colors duration-200">
      {/* Top Header */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/80 dark:bg-[#0b0f17]/80 backdrop-blur-xl transition-colors">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-3.5 flex items-center justify-between gap-4">
          {/* Logo & Brand */}
          <div className="flex items-center gap-3">
            <div
              className={`h-10 w-10 rounded-2xl p-0.5 shadow-lg flex items-center justify-center text-white cursor-pointer transition-transform hover:scale-105 ${
                isReview1
                  ? 'bg-gradient-to-tr from-amber-600 via-amber-500 to-yellow-400 shadow-amber-500/20'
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
                <Badge variant={isReview1 ? 'amber' : 'emerald'} className="hidden sm:inline-flex">
                  {isReview1 ? 'Review 1 (Baseline Focus)' : 'Review 2 (Proposed Stage 2)'}
                </Badge>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {isReview1
                  ? 'Baseline Dense Text Model Evaluation'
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
                  !isReview1
                    ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-400 shadow-sm border border-slate-200 dark:border-slate-700 font-bold'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                Enhanced Studio
              </button>
              <button
                type="button"
                onClick={() => navigateTo('/review1')}
                className={`px-3 py-1.5 rounded-lg transition-all cursor-pointer flex items-center gap-1.5 ${
                  isReview1
                    ? 'bg-amber-500/20 text-amber-800 dark:text-amber-300 shadow-sm border border-amber-500/30 font-bold'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <GitBranch className="h-3 w-3" />
                /review1 (Baseline)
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

        {/* Tab Navigation (Only on Main Route) */}
        {!isReview1 && (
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
        {isReview1 ? (
          <Review1BaselineView />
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
                        4-Model Stage 2 Benchmark Complete
                      </Badge>
                      <button
                        type="button"
                        onClick={() => navigateTo('/review1')}
                        className="text-xs text-amber-700 dark:text-amber-400 hover:underline flex items-center gap-1 cursor-pointer"
                      >
                        <GitBranch className="h-3 w-3" />
                        View Review 1 Baseline model (/review1) &rarr;
                      </button>
                    </div>
                    <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
                      Predicting & Explaining Food Environmental Footprints with Structured Multi-Stage AI
                    </h2>
                    <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
                      Moving beyond opaque black-box classifiers. Our pipeline combines deep MPNet text representations, 30 semantic commodity clusters, 224 structured packaging & nutrition features, and CORAL ordinal loss to achieve <strong className="text-emerald-700 dark:text-emerald-400">90.74% adjacent accuracy</strong> and full SHAP local explainability.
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
              {isReview1 ? 'Review 1 Baseline Mode (LaBSE + CORAL)' : 'Stage 2 CORAL Ordinal Ensemble'}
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
