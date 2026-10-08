import { useEffect, useState } from 'react'
import {
  Sparkles,
  ChevronDown,
  ChevronUp,
  TrendingDown,
  TrendingUp,
  AlertCircle,
  Zap,
  Leaf,
  Layers,
  BarChart3,
  Sliders,
  Package,
  Lightbulb,
  Minus,
} from 'lucide-react'
import { api, type ExplainResult, type IngredientFixture, type PredictResult, type PackagingOptimizationResult, type WhatIfResult, type V3ExplainResult } from '../lib/api'
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  GradeBadge,
  GradeSpectrum,
  Input,
  Textarea,
} from './ui/primitives'

const TIER_META: Record<string, { label: string; badge: 'good' | 'mid' | 'bad'; desc: string }> = {
  good: { label: 'Good Tier (A–B)', badge: 'good', desc: 'Low environmental footprint — recommended eco choice' },
  mid: { label: 'Mid Tier (C)', badge: 'mid', desc: 'Moderate impact — standard consumption range' },
  bad: { label: 'Bad Tier (D–E)', badge: 'bad', desc: 'High impact — formulation or packaging improvement advised' },
}

/** Editable showcase recipe — reliably shows both grade improvements and degradations on removal. */
const REMOVAL_IMPACT_DEMO = {
  title: 'Demo — ingredient removal impact',
  blurb:
    'Loads a grade-D style recipe and runs removal analysis automatically. You should see a red row (removing palm oil can drop to E) plus gray unchanged rows. Edit the list — e.g. drop lamb and keep beef, palm oil, butter — then Predict & Analyze again to surface green improvement rows.',
  ingredients: 'beef, palm oil, lamb, butter',
  packaging: 'plastic tray, film',
  category: 'Prepared meats',
  labels: '',
  nutrition: {
    'energy-kcal_100g': 280,
    fat_100g: 22,
    proteins_100g: 18,
    carbohydrates_100g: 1,
  } as Record<string, number>,
}

type RemovalSuggestion = {
  ingredient: string
  predicted_grade: string
  grade_improved: boolean
  grade_worsened: boolean
  improvement_level: number
}

function buildRemovalSuggestions(
  attrs: ExplainResult['ingredient_attributions'],
  currentGrade: string,
): RemovalSuggestion[] {
  const currentGradeIdx = gradeRank(currentGrade)
  return attrs
    .map((attr) => {
      const newGradeIdx = gradeRank(attr.grade_if_removed)
      const improvement = newGradeIdx - currentGradeIdx
      return {
        ingredient: attr.ingredient,
        predicted_grade: attr.grade_if_removed,
        grade_improved: improvement > 0,
        grade_worsened: improvement < 0,
        improvement_level: improvement,
      }
    })
    .sort((a, b) => {
      if (b.improvement_level !== a.improvement_level) return b.improvement_level - a.improvement_level
      return a.ingredient.localeCompare(b.ingredient)
    })
}

function parseIngredientTokens(text: string): string[] {
  const cleaned = text.replace(/\([^)]*\)/g, '').replace(/\d+\.?\d*\s*%/g, '')
  return cleaned
    .split(/[,;]/)
    .map((s) => s.replace(/\s+/g, ' ').trim().toLowerCase())
    .filter((s) => s.length >= 2 && !/^\d+$/.test(s))
}

function sensitivityEmptyReason(ingredientsText: string): { title: string; reasons: string[] } {
  const tokens = parseIngredientTokens(ingredientsText)
  if (!ingredientsText.trim()) {
    return {
      title: 'No ingredients to analyze',
      reasons: [
        'Enter a comma-separated ingredient list in Product Configuration, then click Predict & Explain.',
      ],
    }
  }
  if (tokens.length === 0) {
    return {
      title: 'Ingredients could not be parsed',
      reasons: [
        'Use a comma- or semicolon-separated list, e.g. "sugar, palm oil, wheat flour".',
        'Parentheses and percentages are stripped — make sure each ingredient name is at least 2 characters.',
      ],
    }
  }
  if (tokens.length === 1) {
    return {
      title: 'Need at least 2 ingredients for leave-one-out analysis',
      reasons: [
        `Only one parseable ingredient was found: "${tokens[0]}".`,
        'Sensitivity works by removing one ingredient at a time and re-predicting. With a single ingredient, removal would leave an empty recipe, so no comparison is possible.',
        'Add more ingredients (e.g. flour, water, salt) and run Predict & Explain again.',
      ],
    }
  }
  return {
    title: 'No ingredient-level sensitivity returned',
    reasons: [
      `Parsed ${tokens.length} ingredients, but the model did not produce per-ingredient deltas for this run.`,
      'This can happen if ingredients overlap heavily in text or the API response was incomplete — try re-running Predict & Explain.',
    ],
  }
}

const GRADE_ORDER = ['e', 'd', 'c', 'b', 'a'] as const

function gradeRank(grade: string): number {
  const idx = GRADE_ORDER.indexOf(grade.toLowerCase() as (typeof GRADE_ORDER)[number])
  return idx >= 0 ? idx : 2
}

function removalEmptyReason(
  ingredientsText: string,
  attributions: ExplainResult['ingredient_attributions'] | undefined,
  currentGrade: string,
  analyzed: boolean,
): { title: string; reasons: string[] } {
  if (!analyzed) {
    return {
      title: 'Analysis not started yet',
      reasons: [
        'Click "Analyze Ingredients" above to scan which removals could improve your Eco-Score.',
        'This uses the same leave-one-out data as the sensitivity panel — you need a successful Predict & Explain first.',
      ],
    }
  }
  const sens = sensitivityEmptyReason(ingredientsText)
  if (!attributions || attributions.length === 0) {
    return {
      title: 'Cannot suggest removals — no ingredient data',
      reasons: [...sens.reasons],
    }
  }

  const current = currentGrade.toLowerCase()
  const currentIdx = gradeRank(current)

  if (current === 'a') {
    return {
      title: 'Already at grade A — no removal can improve the letter grade',
      reasons: [
        `Leave-one-out tested ${attributions.length} ingredient${attributions.length === 1 ? '' : 's'}; the model still predicts A without any of them.`,
        'This panel only lists removals that raise the Eco-Score letter (E→D→…→A). At A there is nothing higher to reach.',
        'Use Ingredient Sensitivity above to see confidence deltas, or Packaging Optimization if you want to explore non-recipe changes.',
      ],
    }
  }

  let better = 0
  let worse = 0
  let same = 0
  for (const attr of attributions) {
    const delta = gradeRank(attr.grade_if_removed) - currentIdx
    if (delta > 0) better += 1
    else if (delta < 0) worse += 1
    else same += 1
  }

  return {
    title: 'No single-ingredient removal improves the predicted grade',
    reasons: [
      `Current grade is ${current.toUpperCase()}. We tested removing each of ${attributions.length} parsed ingredients (${better} would improve · ${same} unchanged · ${worse} would worsen).`,
      'Recommendations appear only when removing one ingredient moves the prediction to a better letter grade; small confidence changes alone are not listed.',
      worse > 0
        ? 'Some removals would lower the grade — see Ingredient Sensitivity above for flip details and Δ confidence.'
        : 'Try a high-impact recipe (e.g. beef, palm oil, cured meat) or Packaging Optimization below.',
    ],
  }
}

function InsightEmptyState({ title, reasons }: { title: string; reasons: string[] }) {
  return (
    <div className="rounded-xl border border-amber-500/25 bg-amber-500/5 dark:bg-amber-500/10 p-4 space-y-2">
      <div className="flex items-start gap-2">
        <AlertCircle className="h-4 w-4 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
        <p className="text-xs font-semibold text-slate-800 dark:text-slate-200">{title}</p>
      </div>
      <ul className="space-y-1.5 pl-6 list-disc marker:text-amber-500/70">
        {reasons.map((r) => (
          <li key={r} className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
            {r}
          </li>
        ))}
      </ul>
    </div>
  )
}

export function PredictPanel({
  variant = 'studio',
  hybrid = false,
}: {
  variant?: 'studio' | 'v3'
  hybrid?: boolean
}) {
  const isV3 = variant === 'v3'
  const [ingredients, setIngredients] = useState(
    'sugar, palm oil, hazelnuts 13%, skimmed milk powder 8.7%, fat-reduced cocoa 7.4%, emulsifier (soya lecithin), vanillin',
  )
  const [packaging, setPackaging] = useState('glass jar, plastic lid, aluminium seal')
  const [category, setCategory] = useState('')
  const [labels, setLabels] = useState('')
  const [nutrition, setNutrition] = useState<Record<string, number>>({})
  const [fixtures, setFixtures] = useState<IngredientFixture[]>([])
  const [selectedFixture, setSelectedFixture] = useState<IngredientFixture | null>(null)
  const [showAdvanced, setShowAdvanced] = useState(false)

  useEffect(() => {
    api
      .fixtures()
      .then((f) => setFixtures(f.ingredients_tests))
      .catch(() => setFixtures([]))
  }, [])

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [prediction, setPrediction] = useState<PredictResult | null>(null)
  const [explain, setExplain] = useState<ExplainResult | V3ExplainResult | null>(null)
  
  const [packagingOpt, setPackagingOpt] = useState<PackagingOptimizationResult | null>(null)
  const [loadingPkgOpt, setLoadingPkgOpt] = useState(false)
  const [showPkgOpt, setShowPkgOpt] = useState(false)
  
  const [whatIf, setWhatIf] = useState<WhatIfResult | null>(null)
  const [loadingWhatIf, setLoadingWhatIf] = useState(false)
  const [showWhatIf, setShowWhatIf] = useState(false)
  const [ingredientSuggestions, setIngredientSuggestions] = useState<RemovalSuggestion[] | null>(null)
  const [loadingSuggestions, setLoadingSuggestions] = useState(false)
  const [removalAnalyzed, setRemovalAnalyzed] = useState(false)
  const [removalDemoActive, setRemovalDemoActive] = useState(false)

  async function runExplain(
    customPayload?: {
      ingredients: string
      packaging: string
      category?: string
      labels?: string
      nutrition?: Record<string, number>
    },
    options?: { autoAnalyzeRemoval?: boolean },
  ) {
    const payload = customPayload ?? {
      ingredients,
      packaging,
      category: category.trim() || undefined,
      labels: labels.trim() || undefined,
      nutrition: Object.keys(nutrition).length ? nutrition : undefined,
    }

    setLoading(true)
    setError('')
    try {
      const result = variant === 'v3' ? await api.v3Explain(payload) : await api.explain(payload)
      setExplain(result)
      setPrediction({
        grade: result.prediction.grade,
        confidence: result.prediction.confidence,
        tier: result.prediction.tier,
        probabilities: result.prediction.probabilities,
        coral_rank_probs: [],
        stage1_top_clusters: result.prediction.stage1_top_clusters ?? [],
      })
      // Reset optimization states
      setPackagingOpt(null)
      setWhatIf(null)
      setShowPkgOpt(false)
      setShowWhatIf(false)
      setIngredientSuggestions(null)
      setRemovalAnalyzed(false)

      if (options?.autoAnalyzeRemoval && result.ingredient_attributions?.length) {
        setRemovalAnalyzed(true)
        setIngredientSuggestions(
          buildRemovalSuggestions(result.ingredient_attributions, result.prediction.grade),
        )
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Prediction request failed')
    } finally {
      setLoading(false)
    }
  }
  
  async function runPackagingOptimization() {
    setLoadingPkgOpt(true)
    try {
      const result = variant === 'v3'
        ? await api.v3OptimizePackaging({
            ingredients,
            packaging,
            category: category.trim() || undefined,
            labels: labels.trim() || undefined,
            nutrition: Object.keys(nutrition).length ? nutrition : undefined,
          })
        : await api.optimizePackaging({
            ingredients,
            packaging,
            category: category.trim() || undefined,
            labels: labels.trim() || undefined,
            nutrition: Object.keys(nutrition).length ? nutrition : undefined,
          })
      setPackagingOpt(result)
      setShowPkgOpt(true)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Packaging optimization failed')
    } finally {
      setLoadingPkgOpt(false)
    }
  }
  
  async function generateIngredientSuggestions() {
    if (!explain) {
      setError('Please run Predict & Explain first')
      return
    }

    setLoadingSuggestions(true)
    setRemovalAnalyzed(true)
    try {
      const attrs = explain.ingredient_attributions ?? []
      if (attrs.length === 0) {
        setIngredientSuggestions([])
        return
      }

      setIngredientSuggestions(buildRemovalSuggestions(attrs, prediction?.grade ?? 'c'))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to generate suggestions')
    } finally {
      setLoadingSuggestions(false)
    }
  }
  
  async function applyIngredientRemoval(ingredient: string) {
    setLoadingWhatIf(true)
    try {
      const result = variant === 'v3'
        ? await api.v3WhatIf({
            ingredients,
            packaging,
            category: category.trim() || undefined,
            labels: labels.trim() || undefined,
            nutrition: Object.keys(nutrition).length ? nutrition : undefined,
            modifications: {
              remove_ingredient: ingredient,
            },
          })
        : await api.whatIf({
            ingredients,
            packaging,
            category: category.trim() || undefined,
            labels: labels.trim() || undefined,
            nutrition: Object.keys(nutrition).length ? nutrition : undefined,
            modifications: {
              remove_ingredient: ingredient,
            },
          })
      setWhatIf(result)
      setShowWhatIf(true)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'What-if analysis failed')
    } finally {
      setLoadingWhatIf(false)
    }
  }

  function applyRemovalImpactDemo() {
    setSelectedFixture(null)
    setRemovalDemoActive(true)
    setIngredients(REMOVAL_IMPACT_DEMO.ingredients)
    setPackaging(REMOVAL_IMPACT_DEMO.packaging)
    setCategory(REMOVAL_IMPACT_DEMO.category)
    setLabels(REMOVAL_IMPACT_DEMO.labels)
    setNutrition({ ...REMOVAL_IMPACT_DEMO.nutrition })
    setShowAdvanced(true)
    runExplain(
      {
        ingredients: REMOVAL_IMPACT_DEMO.ingredients,
        packaging: REMOVAL_IMPACT_DEMO.packaging,
        category: REMOVAL_IMPACT_DEMO.category,
        labels: REMOVAL_IMPACT_DEMO.labels,
        nutrition: REMOVAL_IMPACT_DEMO.nutrition,
      },
      { autoAnalyzeRemoval: true },
    )
  }

  function applyFixture(p: IngredientFixture) {
    setRemovalDemoActive(false)
    setSelectedFixture(p)
    setIngredients(p.ingredients)
    setPackaging(p.packaging)
    setCategory(p.category)
    setLabels(p.labels ?? '')
    setNutrition(p.nutrition ?? {})
    setShowAdvanced(true)
    runExplain({
      ingredients: p.ingredients,
      packaging: p.packaging,
      category: p.category,
      labels: p.labels,
      nutrition: p.nutrition,
    })
  }

  return (
    <div className="space-y-8">
      {/* Quick pretest from held-out test set */}
      <div className="space-y-2.5">
        <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
          <Zap className="h-3.5 w-3.5 text-emerald-500" />
          Quick pretest — 10 held-out test products
        </p>
        <p className="text-[11px] text-slate-500">
          Mix of plant foods, sweets, dairy, and meats. Nutrition per 100g is loaded with each product.
        </p>

        <button
          type="button"
          onClick={applyRemovalImpactDemo}
          className={`w-full text-left rounded-2xl border p-4 transition-all cursor-pointer ${
            removalDemoActive
              ? 'border-cyan-500 bg-cyan-500/10 ring-2 ring-cyan-500/25'
              : 'border-cyan-500/40 bg-cyan-500/[0.06] dark:bg-cyan-500/[0.08] hover:border-cyan-500/70'
          }`}
        >
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="space-y-1">
              <span className="text-xs font-bold text-cyan-900 dark:text-cyan-100 flex items-center gap-1.5">
                <Lightbulb className="h-3.5 w-3.5" />
                {REMOVAL_IMPACT_DEMO.title}
              </span>
              <p className="text-[11px] text-slate-600 dark:text-slate-300 leading-relaxed max-w-2xl">
                {REMOVAL_IMPACT_DEMO.blurb}
              </p>
            </div>
            <Badge variant="info">Load &amp; analyze</Badge>
          </div>
          <p className="mt-2 text-[10px] font-mono text-slate-500 dark:text-slate-400 truncate">
            {REMOVAL_IMPACT_DEMO.ingredients}
          </p>
        </button>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
          {fixtures.map((p) => {
            const isSelected = selectedFixture?.id === p.id
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => applyFixture(p)}
                className={`text-left p-3 rounded-xl border transition-all duration-150 cursor-pointer select-none flex flex-col gap-1.5 ${
                  isSelected
                    ? 'border-emerald-500 bg-emerald-500/10 ring-2 ring-emerald-500/20'
                    : 'border-slate-200 dark:border-slate-800 bg-white/60 dark:bg-slate-900/60 hover:border-emerald-500/40'
                }`}
              >
                <span className="font-semibold text-xs text-slate-900 dark:text-slate-100 line-clamp-2">
                  {p.category}
                </span>
                <div className="text-[11px] text-slate-500 dark:text-slate-400 line-clamp-2">
                  {p.packaging || 'packaging not listed'}
                </div>
                <div className="text-[10px] text-slate-400 line-clamp-1">
                  {p.true_cluster_name}
                </div>
              </button>
            )
          })}
        </div>
        {selectedFixture && prediction && (
          <p className="text-xs text-slate-600 dark:text-slate-300">
            Model predicted{' '}
            <span className="font-bold uppercase">{prediction.grade}</span>
            {selectedFixture.true_grade.toLowerCase() === prediction.grade.toLowerCase()
              ? ' on this held-out product'
              : ' on this held-out product (dataset label differs — adjacent misses happen)'}
          </p>
        )}
      </div>

      {/* Main Grid: Input Form & Results */}
      <div className="grid gap-6 lg:grid-cols-12 items-start">
        {/* Left Column: Form Controls (5 Cols) */}
        <div className="lg:col-span-5 space-y-4">
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <h2 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                  <Sliders className="h-4 w-4 text-emerald-500" />
                  Product Configuration
                </h2>
                <Badge variant={isV3 ? 'info' : 'emerald'}>
                  {isV3 ? (hybrid ? 'LaBSE Hybrid v3' : 'LaBSE + CORAL v3') : 'XGBoost Enhanced'}
                </Badge>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {isV3
                  ? hybrid
                    ? 'Hybrid LaBSE: salient-first ingredients + sentence & max-pool embeddings + 228 structured features'
                    : 'LaBSE sentence embeddings + Stage 1 soft_probs + 228 structured packaging & nutrition features'
                  : 'Multi-stage text encoder + 224 structured packaging & category features'}
              </p>
            </CardHeader>

            <CardContent className="space-y-4">
              <div>
                <label className="mb-1.5 flex items-center justify-between text-xs font-semibold text-slate-700 dark:text-slate-300">
                  <span>Ingredients Formulation (Required)</span>
                  <span className="text-[11px] font-normal text-slate-400">Comma separated</span>
                </label>
                <Textarea
                  rows={4}
                  placeholder="e.g. wheat flour, palm oil, sugar, cocoa butter..."
                  value={ingredients}
                  onChange={(e) => setIngredients(e.target.value)}
                />
              </div>

              <div>
                <label className="mb-1.5 flex items-center justify-between text-xs font-semibold text-slate-700 dark:text-slate-300">
                  <span>Packaging Materials</span>
                  <span className="text-[11px] font-normal text-slate-400">Resolves ~16% conflicts</span>
                </label>
                <Input
                  placeholder="e.g. plastic bottle, cardboard box, aluminium lid"
                  value={packaging}
                  onChange={(e) => setPackaging(e.target.value)}
                />
              </div>

              {/* Collapsible Advanced Structured Features */}
              <div>
                <button
                  type="button"
                  onClick={() => setShowAdvanced(!showAdvanced)}
                  className="flex items-center justify-between w-full py-1 text-xs font-semibold text-emerald-600 dark:text-emerald-400 hover:underline cursor-pointer"
                >
                  <span>{showAdvanced ? 'Hide advanced features' : '+ Add category, labels & nutrition per 100g'}</span>
                  {showAdvanced ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                </button>

                {showAdvanced && (
                  <div className="mt-3 space-y-3 pt-3 border-t border-slate-100 dark:border-slate-800">
                    <div>
                      <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Category Hierarchy
                      </label>
                      <Input
                        placeholder="e.g. Plant-based foods, Dairy, Spreads..."
                        value={category}
                        onChange={(e) => setCategory(e.target.value)}
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Nutrition per 100g (required for accurate grades)
                      </label>
                      <div className="grid grid-cols-2 gap-2">
                        {(
                          [
                            ['energy-kcal_100g', 'kcal'],
                            ['fat_100g', 'fat g'],
                            ['proteins_100g', 'protein g'],
                            ['carbohydrates_100g', 'carbs g'],
                          ] as const
                        ).map(([key, label]) => (
                          <Input
                            key={key}
                            type="number"
                            placeholder={label}
                            value={nutrition[key] ?? ''}
                            onChange={(e) => {
                              const v = e.target.value
                              setNutrition((prev) => {
                                const next = { ...prev }
                                if (v === '') delete next[key]
                                else next[key] = Number(v)
                                return next
                              })
                            }}
                          />
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <Button
                variant="glow"
                size="lg"
                className="w-full"
                onClick={() => {
                  setRemovalDemoActive(false)
                  runExplain()
                }}
                isLoading={loading}
                disabled={!ingredients.trim()}
              >
                <Sparkles className="h-4 w-4" />
                {loading ? 'Analyzing Environmental Impact…' : isV3 ? 'Predict with LaBSE v3 & Explain' : 'Predict Eco-Score & Explain'}
              </Button>

              {error && (
                <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-700 dark:text-rose-300 flex items-start gap-2">
                  <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{error}</span>
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Right Column: Prediction & Explainability Results (7 Cols) */}
        <div className="lg:col-span-7 space-y-5">
          {prediction ? (
            <>
              {/* Primary Score Hero Card */}
              <Card glowing className="overflow-hidden">
                <div className="ambient-glow-emerald absolute inset-0 pointer-events-none" />
                <CardHeader className="relative">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                      <Leaf className="h-3.5 w-3.5 text-emerald-500" />
                      Predicted Environmental Impact
                    </span>
                    <Badge variant={TIER_META[prediction.tier]?.badge ?? 'info'}>
                      {TIER_META[prediction.tier]?.label ?? prediction.tier.toUpperCase()}
                    </Badge>
                  </div>
                </CardHeader>

                <CardContent className="relative space-y-6">
                  {/* Grade + Confidence Meter */}
                  <div className="flex flex-col sm:flex-row items-center gap-6 justify-between bg-slate-50/70 dark:bg-slate-900/60 p-4 rounded-2xl border border-slate-200/60 dark:border-slate-800/60">
                    <div className="flex items-center gap-4">
                      <GradeBadge grade={prediction.grade} size="hero" />
                      <div>
                        <div className="flex items-baseline gap-2">
                          <span className="font-mono text-3xl font-black text-slate-900 dark:text-white">
                            {(prediction.confidence * 100).toFixed(1)}%
                          </span>
                          <span className="text-xs font-semibold text-slate-500 dark:text-slate-400">
                            Confidence
                          </span>
                        </div>
                        <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                          {TIER_META[prediction.tier]?.desc}
                        </p>
                      </div>
                    </div>

                    <div className="w-full sm:w-48">
                      <GradeSpectrum activeGrade={prediction.grade} />
                    </div>
                  </div>

                  {/* 5-Class Probability Distribution */}
                  <div className="space-y-2">
                    <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                      <BarChart3 className="h-3.5 w-3.5 text-emerald-500" />
                      5-Class Probability Distribution
                    </p>
                    <div className="grid grid-cols-5 gap-2">
                      {(['a', 'b', 'c', 'd', 'e'] as const).map((g) => {
                        const prob = prediction.probabilities[g] ?? 0
                        const isWinner = g === prediction.grade.toLowerCase()
                        return (
                          <div
                            key={g}
                            className={`flex flex-col items-center p-2 rounded-xl border transition-all ${
                              isWinner
                                ? 'border-emerald-500 bg-emerald-500/10 dark:bg-emerald-500/20 ring-1 ring-emerald-500/30'
                                : 'border-slate-200/70 dark:border-slate-800/70 bg-white/40 dark:bg-slate-900/40'
                            }`}
                          >
                            <span className="text-xs font-bold font-mono uppercase">{g}</span>
                            <span className="font-mono text-xs font-extrabold mt-1 text-slate-900 dark:text-slate-100">
                              {(prob * 100).toFixed(1)}%
                            </span>
                            <div className="w-full bg-slate-200 dark:bg-slate-800 h-1.5 rounded-full mt-1.5 overflow-hidden">
                              <div
                                className="h-full bg-emerald-500 transition-all duration-500"
                                style={{ width: `${Math.max(4, prob * 100)}%` }}
                              />
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  </div>

                  {(prediction.stage1_top_clusters ?? []).length > 0 && (
                    <div className="space-y-2">
                      <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                        <Layers className="h-3.5 w-3.5 text-emerald-500" />
                        Stage 1 food clusters
                      </p>
                      <div className="flex flex-wrap gap-2">
                        {(prediction.stage1_top_clusters ?? []).map((c) => (
                          <Badge key={c.cluster_id} variant="emerald">
                            {c.name ?? `Cluster ${c.cluster_id}`}: {(c.probability * 100).toFixed(1)}%
                          </Badge>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Executive Summary */}
                  {explain?.summary && (
                    <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 dark:bg-emerald-500/10 p-3.5 text-xs leading-relaxed text-slate-800 dark:text-slate-200">
                      <span className="font-bold text-emerald-700 dark:text-emerald-400">AI Summary: </span>
                      {explain.summary}
                    </div>
                  )}
                </CardContent>
              </Card>

              {/* Explainability Section */}
              {explain && (
                <>
                  {/* SHAP Feature Attribution Waterfall */}
                  <Card>
                    <CardHeader>
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                          <Layers className="h-4 w-4 text-emerald-500" />
                          {isV3 ? 'Feature Drivers (LaBSE v3 XAI)' : 'SHAP Feature Drivers (Why this Grade?)'}
                        </h3>
                        <span className="text-[11px] text-slate-500 dark:text-slate-400">
                          Directional Feature Impact
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        {explain.shap_howto ?? 'Features that pushed the model toward (green) or away from (red) this grade.'}
                      </p>
                    </CardHeader>
                    <CardContent className="space-y-3">
                      {(explain.shap_top_features ?? []).length === 0 ? (
                        <p className="text-xs text-slate-500">No SHAP explanations available for this formulation.</p>
                      ) : (
                        <div className="space-y-2.5">
                          {(explain.shap_top_features ?? []).slice(0, 6).map((f) => {
                            const supports =
                              (f.direction ?? (f.shap_value > 0 ? 'supports' : 'opposes')) === 'supports'
                            return (
                              <div
                                key={f.feature}
                                className={`rounded-xl border p-3 transition-all ${
                                  supports
                                    ? 'border-emerald-500/30 bg-emerald-500/[0.04] dark:bg-emerald-500/[0.08]'
                                    : 'border-rose-500/30 bg-rose-500/[0.04] dark:bg-rose-500/[0.08]'
                                }`}
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <div className="flex items-center gap-2">
                                    {supports ? (
                                      <TrendingUp className="h-4 w-4 text-emerald-500 shrink-0" />
                                    ) : (
                                      <TrendingDown className="h-4 w-4 text-rose-500 shrink-0" />
                                    )}
                                    <span className="font-semibold text-xs text-slate-900 dark:text-slate-100">
                                      {f.label ?? f.feature}
                                    </span>
                                  </div>
                                  <Badge variant={supports ? 'emerald' : 'rose'}>
                                    {supports ? '+ Supports' : '- Opposes'} ({f.shap_value > 0 ? '+' : ''}
                                    {f.shap_value.toFixed(3)})
                                  </Badge>
                                </div>
                                <p className="mt-1 text-xs text-slate-600 dark:text-slate-300 leading-normal pl-6">
                                  {f.explanation ?? f.feature}
                                </p>
                              </div>
                            )
                          })}
                        </div>
                      )}
                    </CardContent>
                  </Card>

                  {/* Ingredient Sensitivity Simulator */}
                  <Card>
                    <CardHeader>
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                          <Leaf className="h-4 w-4 text-emerald-500" />
                          Ingredient Sensitivity & Reformulation Simulator
                        </h3>
                        <span className="text-[11px] text-slate-500 dark:text-slate-400">
                          Ablation Delta
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        What happens to the Eco-Score if an ingredient is removed or substituted?
                      </p>
                    </CardHeader>
                    <CardContent>
                      {explain.ingredient_attributions.length === 0 ? (
                        <InsightEmptyState {...sensitivityEmptyReason(ingredients)} />
                      ) : (
                        <div className="divide-y divide-slate-100 dark:divide-slate-800/80">
                          {explain.ingredient_attributions.slice(0, 7).map((row) => (
                            <div key={row.ingredient} className="py-3 first:pt-0 last:pb-0 flex items-center justify-between gap-3">
                              <div className="space-y-0.5">
                                <div className="flex items-center gap-2">
                                  <span className="font-semibold text-xs text-slate-900 dark:text-slate-100 capitalize">
                                    {row.ingredient}
                                  </span>
                                  {row.grade_flipped && (
                                    <span className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-extrabold bg-amber-500/15 text-amber-800 dark:text-amber-300 border border-amber-500/30">
                                      ⚡ Grade Flip to {row.grade_if_removed.toUpperCase()}
                                    </span>
                                  )}
                                </div>
                                <p className="text-xs text-slate-500 dark:text-slate-400">
                                  {row.explanation ?? `Δ confidence: ${(row.delta_confidence * 100).toFixed(2)}%`}
                                </p>
                              </div>
                              <div className="text-right shrink-0">
                                <span className="font-mono text-xs font-semibold text-slate-700 dark:text-slate-300">
                                  Δ {(row.delta_confidence * 100).toFixed(1)}%
                                </span>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </CardContent>
                  </Card>

                  {/* Packaging Optimization Section */}
                  <Card>
                    <CardHeader>
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                          <Package className="h-4 w-4 text-emerald-500" />
                          Packaging Optimization Recommendations
                        </h3>
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={runPackagingOptimization}
                          isLoading={loadingPkgOpt}
                        >
                          <Lightbulb className="h-3.5 w-3.5" />
                          Generate Suggestions
                        </Button>
                      </div>
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        Discover alternative packaging materials that could improve your eco-score
                      </p>
                    </CardHeader>

                    {showPkgOpt && packagingOpt && (
                      <CardContent className="space-y-4">
                        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-900/50 p-3">
                          <div className="flex items-center justify-between">
                            <div>
                              <span className="text-xs font-semibold text-slate-700 dark:text-slate-300">Current</span>
                              <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                                {packagingOpt.current.packaging || 'No packaging specified'}
                              </p>
                            </div>
                            <GradeBadge grade={packagingOpt.current.grade} size="sm" />
                          </div>
                        </div>

                        {packagingOpt.recommendations.length > 0 ? (
                          <div className="space-y-2">
                            {packagingOpt.recommendations.slice(0, 5).map((rec, idx) => {
                              const isImprovement = rec.improves_grade
                              const isSame = rec.maintains_grade
                              return (
                                <div
                                  key={idx}
                                  className={`rounded-xl border p-3 transition-all ${
                                    isImprovement
                                      ? 'border-emerald-500/30 bg-emerald-500/[0.04] dark:bg-emerald-500/[0.08]'
                                      : isSame
                                      ? 'border-slate-200 dark:border-slate-800 bg-white/40 dark:bg-slate-900/40'
                                      : 'border-rose-500/30 bg-rose-500/[0.04] dark:bg-rose-500/[0.08]'
                                  }`}
                                >
                                  <div className="flex items-center justify-between gap-3">
                                    <div className="flex-1">
                                      <div className="flex items-center gap-2">
                                        {isImprovement ? (
                                          <TrendingUp className="h-4 w-4 text-emerald-500 shrink-0" />
                                        ) : isSame ? (
                                          <Minus className="h-4 w-4 text-slate-500 shrink-0" />
                                        ) : (
                                          <TrendingDown className="h-4 w-4 text-rose-500 shrink-0" />
                                        )}
                                        <span className="font-semibold text-xs text-slate-900 dark:text-slate-100">
                                          {rec.description}
                                        </span>
                                      </div>
                                      <p className="text-xs text-slate-600 dark:text-slate-400 mt-1 pl-6">
                                        Predicted grade: {rec.predicted_grade.toUpperCase()} ({(rec.confidence * 100).toFixed(1)}% confidence)
                                      </p>
                                    </div>
                                    <div className="text-right shrink-0">
                                      {isImprovement && (
                                        <Badge variant="emerald">
                                          +{rec.improvement_level} grade{rec.improvement_level > 1 ? 's' : ''}
                                        </Badge>
                                      )}
                                      {isSame && <Badge variant="outline">Same</Badge>}
                                      {rec.worsens_grade && (
                                        <Badge variant="rose">
                                          {rec.improvement_level} grade{Math.abs(rec.improvement_level) > 1 ? 's' : ''}
                                        </Badge>
                                      )}
                                    </div>
                                  </div>
                                </div>
                              )
                            })}
                          </div>
                        ) : (
                          <p className="text-xs text-slate-500 text-center py-4">
                            No alternative packaging recommendations available
                          </p>
                        )}
                      </CardContent>
                    )}
                  </Card>

                  {/* Ingredient Removal Suggestions */}
                  <Card>
                    <CardHeader>
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                          <Sliders className="h-4 w-4 text-emerald-500" />
                          Ingredient Removal Impact Analysis
                        </h3>
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={generateIngredientSuggestions}
                          isLoading={loadingSuggestions}
                        >
                          <Lightbulb className="h-3.5 w-3.5" />
                          Analyze Ingredients
                        </Button>
                      </div>
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        Leave-one-out: see which removals improve, worsen, or leave the predicted letter grade unchanged
                      </p>
                    </CardHeader>

                    {!removalAnalyzed && (
                      <CardContent>
                        <InsightEmptyState
                          {...removalEmptyReason(
                            ingredients,
                            explain?.ingredient_attributions,
                            prediction?.grade ?? 'c',
                            false,
                          )}
                        />
                      </CardContent>
                    )}

                    {removalAnalyzed && ingredientSuggestions && ingredientSuggestions.length > 0 && (
                      <CardContent className="space-y-4">
                        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-900/50 p-3">
                          <div className="flex items-center justify-between">
                            <div>
                              <span className="text-xs font-semibold text-slate-700 dark:text-slate-300">Current Grade</span>
                              <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                                Click any row to run what-if with that ingredient removed
                              </p>
                            </div>
                            <GradeBadge grade={prediction?.grade || 'c'} size="sm" />
                          </div>
                        </div>

                        {(
                          [
                            {
                              key: 'improve',
                              title: 'Would improve grade if removed',
                              items: ingredientSuggestions.filter((s) => s.grade_improved),
                            },
                            {
                              key: 'same',
                              title: 'Letter grade unchanged',
                              items: ingredientSuggestions.filter((s) => !s.grade_improved && !s.grade_worsened),
                            },
                            {
                              key: 'worsen',
                              title: 'Would worsen grade if removed (keep these)',
                              items: ingredientSuggestions.filter((s) => s.grade_worsened),
                            },
                          ] as const
                        ).map(
                          (section) =>
                            section.items.length > 0 && (
                              <div key={section.key} className="space-y-2">
                                <p className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                                  {section.title}
                                </p>
                                {section.items.map((suggestion) => {
                                  const isImprovement = suggestion.grade_improved
                                  const isSame = suggestion.improvement_level === 0
                                  return (
                                    <button
                                      key={suggestion.ingredient}
                                      type="button"
                                      onClick={() => applyIngredientRemoval(suggestion.ingredient)}
                                      disabled={loadingWhatIf}
                                      className={`w-full rounded-xl border p-3 transition-all text-left hover:shadow-md ${
                                        isImprovement
                                          ? 'border-emerald-500/30 bg-emerald-500/[0.04] dark:bg-emerald-500/[0.08] hover:bg-emerald-500/[0.08]'
                                          : isSame
                                            ? 'border-slate-200 dark:border-slate-800 bg-white/40 dark:bg-slate-900/40 hover:bg-slate-50'
                                            : 'border-rose-500/30 bg-rose-500/[0.04] dark:bg-rose-500/[0.08] hover:bg-rose-500/[0.08]'
                                      } ${loadingWhatIf ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}`}
                                    >
                                      <div className="flex items-center justify-between gap-3">
                                        <div className="flex-1">
                                          <div className="flex items-center gap-2">
                                            {isImprovement ? (
                                              <TrendingUp className="h-4 w-4 text-emerald-500 shrink-0" />
                                            ) : isSame ? (
                                              <Minus className="h-4 w-4 text-slate-500 shrink-0" />
                                            ) : (
                                              <TrendingDown className="h-4 w-4 text-rose-500 shrink-0" />
                                            )}
                                            <span className="font-semibold text-xs text-slate-900 dark:text-slate-100 capitalize">
                                              Remove: {suggestion.ingredient}
                                            </span>
                                          </div>
                                          <p className="text-xs text-slate-600 dark:text-slate-400 mt-1 pl-6">
                                            Predicted grade:{' '}
                                            <strong>{suggestion.predicted_grade.toUpperCase()}</strong>
                                            {isImprovement &&
                                              ` (+${suggestion.improvement_level} letter step${suggestion.improvement_level > 1 ? 's' : ''})`}
                                            {suggestion.grade_worsened &&
                                              ` (${suggestion.improvement_level} letter step${Math.abs(suggestion.improvement_level) > 1 ? 's' : ''})`}
                                          </p>
                                        </div>
                                        <div className="text-right shrink-0">
                                          {isImprovement && (
                                            <Badge variant="emerald">
                                              +{suggestion.improvement_level} grade
                                              {suggestion.improvement_level > 1 ? 's' : ''}
                                            </Badge>
                                          )}
                                          {isSame && <Badge variant="outline">No change</Badge>}
                                          {suggestion.grade_worsened && (
                                            <Badge variant="rose">
                                              Worse · {Math.abs(suggestion.improvement_level)} step
                                              {Math.abs(suggestion.improvement_level) > 1 ? 's' : ''}
                                            </Badge>
                                          )}
                                        </div>
                                      </div>
                                    </button>
                                  )
                                })}
                              </div>
                            ),
                        )}
                      </CardContent>
                    )}

                    {removalAnalyzed && ingredientSuggestions && ingredientSuggestions.length === 0 && (
                      <CardContent>
                        <InsightEmptyState
                          {...removalEmptyReason(
                            ingredients,
                            explain?.ingredient_attributions,
                            prediction?.grade ?? 'c',
                            true,
                          )}
                        />
                      </CardContent>
                    )}

                    {showWhatIf && whatIf && (
                      <CardContent className="space-y-4">
                        <div className="space-y-3 pt-3 border-t border-slate-200 dark:border-slate-800">
                          <div className="grid grid-cols-2 gap-3">
                            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-900/50 p-3">
                              <div className="text-xs font-semibold text-slate-700 dark:text-slate-300 mb-2">
                                Baseline
                              </div>
                              <div className="flex items-center justify-between">
                                <GradeBadge grade={whatIf.baseline.grade} size="sm" />
                                <span className="text-xs text-slate-600 dark:text-slate-400">
                                  {(whatIf.baseline.confidence * 100).toFixed(1)}%
                                </span>
                              </div>
                            </div>

                            <div
                              className={`rounded-xl border p-3 ${
                                whatIf.changes.grade_improved
                                  ? 'border-emerald-500/30 bg-emerald-500/[0.04] dark:bg-emerald-500/[0.08]'
                                  : whatIf.changes.grade_changed
                                  ? 'border-rose-500/30 bg-rose-500/[0.04] dark:bg-rose-500/[0.08]'
                                  : 'border-slate-200 dark:border-slate-800 bg-white/40 dark:bg-slate-900/40'
                              }`}
                            >
                              <div className="text-xs font-semibold text-slate-700 dark:text-slate-300 mb-2 flex items-center gap-1.5">
                                Modified
                                {whatIf.changes.grade_changed && (
                                  whatIf.changes.grade_improved ? (
                                    <TrendingUp className="h-3 w-3 text-emerald-500" />
                                  ) : (
                                    <TrendingDown className="h-3 w-3 text-rose-500" />
                                  )
                                )}
                              </div>
                              <div className="flex items-center justify-between">
                                <GradeBadge grade={whatIf.modified.grade} size="sm" />
                                <span className="text-xs text-slate-600 dark:text-slate-400">
                                  {(whatIf.modified.confidence * 100).toFixed(1)}%
                                </span>
                              </div>
                            </div>
                          </div>

                          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white/40 dark:bg-slate-900/40 p-3">
                            <div className="text-xs font-semibold text-slate-700 dark:text-slate-300 mb-2">
                              Impact Summary
                            </div>
                            <ul className="space-y-1 text-xs text-slate-600 dark:text-slate-400">
                              <li>
                                • Grade {whatIf.changes.grade_changed ? 'changed' : 'maintained'}: {whatIf.baseline.grade.toUpperCase()} → {whatIf.modified.grade.toUpperCase()}
                              </li>
                              <li>
                                • Confidence delta: {whatIf.changes.confidence_delta > 0 ? '+' : ''}{(whatIf.changes.confidence_delta * 100).toFixed(1)}%
                              </li>
                              {whatIf.changes.tier_changed && (
                                <li>
                                  • Tier changed: {whatIf.baseline.tier} → {whatIf.modified.tier}
                                </li>
                              )}
                            </ul>
                          </div>
                        </div>
                      </CardContent>
                    )}
                  </Card>
                </>
              )}
            </>
          ) : (
            /* Empty State / Prompt */
            <Card className="border-dashed border-2 py-12 text-center">
              <CardContent className="space-y-3">
                <div className="mx-auto w-12 h-12 rounded-2xl bg-emerald-500/10 dark:bg-emerald-500/20 text-emerald-600 dark:text-emerald-400 flex items-center justify-center">
                  <Leaf className="h-6 w-6" />
                </div>
                <h3 className="font-bold text-slate-900 dark:text-white">Ready for Environmental Analysis</h3>
                <p className="text-xs text-slate-500 dark:text-slate-400 max-w-sm mx-auto">
                  Pick an A or B product from the pretest above, or type ingredients, to generate the live Eco-Score, 5-class probabilities, and {isV3 ? 'perturbation-based feature drivers' : 'SHAP explainability'}.
                </p>
                {fixtures[0] && (
                  <Button variant="outline" size="sm" onClick={() => applyFixture(fixtures[0])}>
                    Load first test product
                  </Button>
                )}
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}
