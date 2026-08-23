import { useEffect, useState } from 'react'
import { Leaf, Package, TrendingUp, TrendingDown, Minus, BarChart3, Lightbulb } from 'lucide-react'
import { api, type PatternInsights as PatternInsightsType } from '../lib/api'
import { Badge, Card, CardContent, CardHeader } from './ui/primitives'

export function PatternInsights() {
  const [data, setData] = useState<PatternInsightsType | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api
      .patternInsights()
      .then((d) => {
        setData(d)
        setLoading(false)
      })
      .catch(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="text-center space-y-3">
          <div className="animate-spin h-8 w-8 border-4 border-emerald-500 border-t-transparent rounded-full mx-auto" />
          <p className="text-sm text-slate-500">Loading pattern insights...</p>
        </div>
      </div>
    )
  }

  if (!data) {
    return (
      <div className="text-center py-12">
        <p className="text-slate-500">Unable to load pattern insights</p>
      </div>
    )
  }

  return (
    <div className="space-y-8">
      {/* Hero Summary */}
      <Card glowing>
        <div className="ambient-glow-emerald absolute inset-0 pointer-events-none" />
        <CardHeader className="relative">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <Lightbulb className="h-5 w-5 text-emerald-500" />
              Learned Environmental Patterns
            </h2>
            <Badge variant="emerald">Training Insights</Badge>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Patterns discovered from {data.summary.total_products_analyzed.toLocaleString()} products
            across the training dataset
          </p>
        </CardHeader>

        <CardContent className="relative space-y-4">
          <div className="grid grid-cols-5 gap-3">
            {(['a', 'b', 'c', 'd', 'e'] as const).map((grade) => {
              const count = data.summary.grade_distribution[grade] || 0
              const pct = (count / data.summary.total_products_analyzed) * 100
              return (
                <div
                  key={grade}
                  className="text-center p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white/60 dark:bg-slate-900/60"
                >
                  <span className="text-lg font-bold uppercase text-slate-900 dark:text-white">{grade}</span>
                  <div className="text-xs text-slate-600 dark:text-slate-300 mt-1">
                    {count.toLocaleString()}
                  </div>
                  <div className="text-[10px] text-slate-500 dark:text-slate-400">{pct.toFixed(1)}%</div>
                </div>
              )
            })}
          </div>
        </CardContent>
      </Card>

      {/* Packaging Materials Insights */}
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <Package className="h-4 w-4 text-emerald-500" />
              Packaging Materials Impact
            </h3>
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              Frequency-weighted by grade
            </span>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Tokens enriched in each grade band vs the other bands (not just most frequent overall)
          </p>
        </CardHeader>

        <CardContent className="space-y-6">
          {/* Top Materials */}
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-emerald-500" />
              <h4 className="text-sm font-semibold text-slate-900 dark:text-white">
                Low Impact Materials (Grades A-B)
              </h4>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2">
              {data.packaging.top_materials.map((item) => (
                <div
                  key={item.material}
                  className="p-3 rounded-xl border border-emerald-500/30 bg-emerald-500/[0.04] dark:bg-emerald-500/[0.08]"
                >
                  <div className="font-semibold text-xs text-slate-900 dark:text-slate-100 capitalize">
                    {item.material}
                  </div>
                  <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-1">
                    {item.grades}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Middle Materials */}
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <Minus className="h-4 w-4 text-amber-500" />
              <h4 className="text-sm font-semibold text-slate-900 dark:text-white">
                Moderate Impact Materials (Grade C)
              </h4>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2">
              {data.packaging.middle_materials.map((item) => (
                <div
                  key={item.material}
                  className="p-3 rounded-xl border border-amber-500/30 bg-amber-500/[0.04] dark:bg-amber-500/[0.08]"
                >
                  <div className="font-semibold text-xs text-slate-900 dark:text-slate-100 capitalize">
                    {item.material}
                  </div>
                  <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-1">
                    {item.grades}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Low Materials */}
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <TrendingDown className="h-4 w-4 text-rose-500" />
              <h4 className="text-sm font-semibold text-slate-900 dark:text-white">
                High Impact Materials (Grades D-E)
              </h4>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2">
              {data.packaging.low_materials.map((item) => (
                <div
                  key={item.material}
                  className="p-3 rounded-xl border border-rose-500/30 bg-rose-500/[0.04] dark:bg-rose-500/[0.08]"
                >
                  <div className="font-semibold text-xs text-slate-900 dark:text-slate-100 capitalize">
                    {item.material}
                  </div>
                  <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-1">
                    {item.grades}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Ingredients Insights */}
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <Leaf className="h-4 w-4 text-emerald-500" />
              Ingredient Impact Patterns
            </h3>
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              Correlation with eco-grades
            </span>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Ingredient phrases disproportionately frequent in each grade band
          </p>
        </CardHeader>

        <CardContent className="space-y-6">
          {/* Top Ingredients */}
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-emerald-500" />
              <h4 className="text-sm font-semibold text-slate-900 dark:text-white">
                Better Eco-Score Ingredients (Grades A-B)
              </h4>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2">
              {data.ingredients.top_ingredients.map((item) => (
                <div
                  key={item.ingredient}
                  className="p-3 rounded-xl border border-emerald-500/30 bg-emerald-500/[0.04] dark:bg-emerald-500/[0.08]"
                >
                  <div className="font-semibold text-xs text-slate-900 dark:text-slate-100 capitalize line-clamp-2">
                    {item.ingredient}
                  </div>
                  <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-1">
                    {item.grades}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Middle Ingredients */}
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <Minus className="h-4 w-4 text-amber-500" />
              <h4 className="text-sm font-semibold text-slate-900 dark:text-white">
                Neutral Impact Ingredients (Grade C)
              </h4>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2">
              {data.ingredients.middle_ingredients.map((item) => (
                <div
                  key={item.ingredient}
                  className="p-3 rounded-xl border border-amber-500/30 bg-amber-500/[0.04] dark:bg-amber-500/[0.08]"
                >
                  <div className="font-semibold text-xs text-slate-900 dark:text-slate-100 capitalize line-clamp-2">
                    {item.ingredient}
                  </div>
                  <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-1">
                    {item.grades}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Low Ingredients */}
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <TrendingDown className="h-4 w-4 text-rose-500" />
              <h4 className="text-sm font-semibold text-slate-900 dark:text-white">
                Lower Eco-Score Ingredients (Grades D-E)
              </h4>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2">
              {data.ingredients.low_ingredients.map((item) => (
                <div
                  key={item.ingredient}
                  className="p-3 rounded-xl border border-rose-500/30 bg-rose-500/[0.04] dark:bg-rose-500/[0.08]"
                >
                  <div className="font-semibold text-xs text-slate-900 dark:text-slate-100 capitalize line-clamp-2">
                    {item.ingredient}
                  </div>
                  <div className="text-[10px] text-slate-600 dark:text-slate-400 mt-1">
                    {item.grades}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Key Takeaways */}
      <Card>
        <CardHeader>
          <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-emerald-500" />
            Key Takeaways
          </h3>
        </CardHeader>
        <CardContent>
          <ul className="space-y-2 text-xs text-slate-700 dark:text-slate-300">
            <li className="flex items-start gap-2">
              <span className="text-emerald-500 mt-0.5">✓</span>
              <span>
                <strong>Paper and cardboard packaging</strong> consistently correlates with better
                eco-scores (A-B grades)
              </span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-emerald-500 mt-0.5">✓</span>
              <span>
                <strong>Plant-based ingredients</strong> (wheat, water, vegetables) are more frequently
                found in high-scoring products
              </span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-rose-500 mt-0.5">⚠</span>
              <span>
                <strong>Plastic packaging and palm oil</strong> are strong indicators of lower
                environmental performance (D-E grades)
              </span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-amber-500 mt-0.5">◉</span>
              <span>
                Use these insights to guide product reformulation and packaging optimization strategies
              </span>
            </li>
          </ul>
        </CardContent>
      </Card>
    </div>
  )
}
