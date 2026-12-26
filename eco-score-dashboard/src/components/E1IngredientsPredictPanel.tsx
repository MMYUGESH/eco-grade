import { useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts'
import { Sparkles, Leaf, AlertCircle, ShieldCheck, Layers, ArrowRight } from 'lucide-react'
import { api, type Phase2aE1PredictResult } from '../lib/api'
import { Badge, Button, Card, CardContent, CardHeader, Textarea } from './ui/primitives'

const SEVEN_GRADES = ['A+', 'A', 'B', 'C', 'D', 'E', 'F']

const GRADE_STYLE: Record<string, string> = {
  'A+': 'bg-emerald-600 text-white border-emerald-400',
  A: 'bg-emerald-500 text-white border-emerald-400',
  B: 'bg-lime-500 text-slate-950 border-lime-400',
  C: 'bg-amber-400 text-slate-950 border-amber-300',
  D: 'bg-orange-500 text-white border-orange-400',
  E: 'bg-rose-500 text-white border-rose-400',
  F: 'bg-red-700 text-white border-red-500',
}

const GRADE_COLOR: Record<string, string> = {
  'A+': '#059669',
  A: '#10b981',
  B: '#84cc16',
  C: '#f59e0b',
  D: '#f97316',
  E: '#f43f5e',
  F: '#dc2626',
}

const SAMPLE_RECIPES = [
  {
    label: 'Organic Oat & Apple',
    text: "flocons d'avoine issus de l'agriculture biologique, pommes, eau, cannelle",
  },
  {
    label: 'Palm Oil & Cocoa Spread',
    text: 'sucre, huile de palme, noisettes, cacao maigre, lait écrémé en poudre, lécithine de soja, vanilline',
  },
  {
    label: 'Beef & Cheese Prep',
    text: 'viande de bœuf, fromage fondu, beurre, crème fraîche, farine de blé, sel',
  },
  {
    label: 'Tomato & Olive Oil',
    text: "tomates, huile d'olive vierge extra, oignons, ail, basilic, sel de mer",
  },
]

export function E1IngredientsPredictPanel() {
  const [ingredients, setIngredients] = useState(SAMPLE_RECIPES[1].text)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<Phase2aE1PredictResult | null>(null)

  async function handlePredict() {
    const trimmed = ingredients.trim()
    if (!trimmed) {
      setError('Enter an ingredients list to predict its 7-class Eco-Grade.')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const res = await api.phase2aE1Predict({ ingredients: trimmed })
      setResult(res)
    } catch (err) {
      setError(
        err instanceof Error
          ? `${err.message} (Ensure FastAPI backend is running on port 8000 for live LaBSE inference.)`
          : 'Prediction failed. Ensure the FastAPI backend is running on port 8000.',
      )
    } finally {
      setLoading(false)
    }
  }

  const chartData = result
    ? SEVEN_GRADES.map((g) => ({
        grade: g,
        Probability: Number(((result.probabilities[g] ?? 0) * 100).toFixed(2)),
      }))
    : []

  return (
    <div className="space-y-6">
      <Card className="border-emerald-500/30 bg-gradient-to-br from-emerald-500/[0.06] via-cyan-500/[0.03] to-transparent">
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-emerald-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Ingredients-Only 7 Eco-Grade Predictor (LaBSE + TF-IDF SVD Unified)
              </h3>
            </div>
            <Badge variant="emerald">Ingredients Only · No Packaging / Nutrition</Badge>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex items-start gap-2 rounded-xl border border-emerald-500/25 bg-emerald-500/10 p-3 text-xs text-slate-700 dark:text-slate-200">
            <ShieldCheck className="h-4 w-4 text-emerald-500 shrink-0 mt-0.5" />
            <span>
              Matches our Phase 2A E1 protocol strictly: uses <strong>only</strong> normalized ingredient text with{' '}
              <code>1/rank</code> position-weighted LaBSE pooling + Word/Char TF-IDF SVD across the trained 5-seed ensemble.
              Packaging, product name, category, and nutrition fields are excluded.
            </span>
          </div>

          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Ingredients List (multilingual FR / EN / DE / ES supported)
              </label>
              <div className="flex flex-wrap gap-1.5">
                {SAMPLE_RECIPES.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    onClick={() => setIngredients(sample.text)}
                    className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white/70 dark:bg-slate-900/70 px-2.5 py-1 text-[11px] font-medium text-slate-700 dark:text-slate-300 hover:border-emerald-500/50 hover:text-emerald-600 dark:hover:text-emerald-400 transition"
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
            </div>
            <Textarea
              rows={4}
              value={ingredients}
              onChange={(e) => setIngredients(e.target.value)}
              placeholder="e.g., water, organic oats, sunflower oil, sea salt"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <Button onClick={handlePredict} disabled={loading}>
              <Leaf className="h-4 w-4 mr-1.5" />
              {loading ? 'Predicting (LaBSE + SVD 5-Seed)...' : 'Predict 7-Class Eco-Grade'}
            </Button>
            {error && (
              <div className="flex items-center gap-1.5 text-xs text-rose-600 dark:text-rose-400">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}
          </div>
        </CardContent>
      </Card>

      {result && (
        <div className="space-y-6">
          {/* Prediction + Probability Spectrum */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Card className="border-emerald-500/30">
              <CardHeader>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">Predicted 7-Class Eco-Grade</h4>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="flex items-center gap-4">
                  <div
                    className={`h-20 w-20 rounded-2xl border-2 flex items-center justify-center text-3xl font-black shadow-lg ${
                      GRADE_STYLE[result.grade] ?? 'bg-slate-700 text-white'
                    }`}
                  >
                    {result.grade}
                  </div>
                  <div className="space-y-1">
                    <p className="text-xs text-slate-500">Top-Class Probability</p>
                    <p className="text-2xl font-extrabold font-mono text-slate-900 dark:text-white">
                      {(result.confidence * 100).toFixed(1)}%
                    </p>
                    <Badge variant={result.tier === 'good' ? 'good' : result.tier === 'mid' ? 'mid' : 'bad'}>
                      {result.tier_label}
                    </Badge>
                  </div>
                </div>
                <div className="rounded-xl bg-slate-100/80 dark:bg-slate-900/70 p-3 text-[11px] space-y-1 text-slate-600 dark:text-slate-300">
                  <p>
                    <strong>Model:</strong> {result.model_name}
                  </p>
                  <p>
                    <strong>Policy:</strong> {result.input_policy}
                  </p>
                  <p>
                    <strong>Parsed Ingredients:</strong> {result.parsed_ingredients.length}
                  </p>
                </div>
              </CardContent>
            </Card>

            <Card className="lg:col-span-2">
              <CardHeader>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                  7-Class Probability Distribution (A+ through F)
                </h4>
              </CardHeader>
              <CardContent>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="grade" tick={{ fontSize: 12 }} />
                      <YAxis unit="%" tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(v) => `${v ?? 0}%`} />
                      <Bar dataKey="Probability" radius={[6, 6, 0, 0]}>
                        {chartData.map((entry) => (
                          <Cell key={entry.grade} fill={GRADE_COLOR[entry.grade] ?? '#06b6d4'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Parsed Order Weights + Leave-One-Out Sensitivity */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-cyan-500" />
                  <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                    Parsed Ingredient Sequence &amp; 1/i Position Weights
                  </h4>
                </div>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                      <th className="py-2 pr-2">Rank</th>
                      <th className="py-2 px-2">Parsed Ingredient</th>
                      <th className="py-2 pl-2 text-right">Normalized 1/i Weight</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                    {result.parsed_ingredients.map((item) => (
                      <tr key={item.rank}>
                        <td className="py-2 pr-2 font-mono text-slate-500">#{item.rank}</td>
                        <td className="py-2 px-2 font-medium text-slate-800 dark:text-slate-200">{item.ingredient}</td>
                        <td className="py-2 pl-2 text-right font-mono text-cyan-600 dark:text-cyan-400">
                          {(item.position_weight * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div className="flex items-center gap-2">
                  <ArrowRight className="h-4 w-4 text-amber-500" />
                  <h4 className="text-sm font-bold text-slate-900 dark:text-white">
                    Leave-One-Out Ingredient Sensitivity (Ingredients Only)
                  </h4>
                </div>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                {result.leave_one_out.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    Enter at least 2 comma-separated ingredients to compute leave-one-out sensitivity.
                  </p>
                ) : (
                  <table className="w-full text-xs text-left">
                    <thead>
                      <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                        <th className="py-2 pr-2">If Removed</th>
                        <th className="py-2 px-2 text-center">New Grade</th>
                        <th className="py-2 px-2 text-right">Shift</th>
                        <th className="py-2 pl-2 text-right">New Conf</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
                      {result.leave_one_out.map((row) => (
                        <tr key={row.rank}>
                          <td className="py-2 pr-2 font-sans font-medium text-slate-800 dark:text-slate-200">
                            {row.ingredient}
                          </td>
                          <td className="py-2 px-2 text-center font-sans">
                            <span
                              className={`inline-block rounded-md px-2 py-0.5 text-[11px] font-bold ${
                                GRADE_STYLE[row.grade_if_removed] ?? 'bg-slate-600 text-white'
                              }`}
                            >
                              {row.grade_if_removed}
                            </span>
                          </td>
                          <td className="py-2 px-2 text-right">
                            {row.grade_shift > 0 ? (
                              <span className="text-emerald-600 dark:text-emerald-400">+{row.grade_shift} greener</span>
                            ) : row.grade_shift < 0 ? (
                              <span className="text-rose-600 dark:text-rose-400">{row.grade_shift} worse</span>
                            ) : (
                              <span className="text-slate-400">0 (same)</span>
                            )}
                          </td>
                          <td className="py-2 pl-2 text-right">{(row.confidence_if_removed * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </CardContent>
            </Card>
          </div>
        </div>
      )}
    </div>
  )
}
