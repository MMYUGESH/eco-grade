import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from 'recharts'
import { Trophy, GitCompare, ShieldCheck, Layers } from 'lucide-react'
import type { Phase2aE2M1Result, Phase2aE2M2Result, Phase2aE2M3Result } from '../lib/api'
import { Badge, Card, CardContent, CardHeader } from './ui/primitives'

type Props = {
  e1BestAcc: number
  e1BestAdj: number
  e1BestTier: number
  e1BestF1: number
  e1BestMae: number
  e1BestQwk: number
  e1BestEce: number
  e1LogRegAcc: number
  e1LogRegAdj: number
  e1LogRegTier: number
  e1LogRegF1: number
  e1LogRegMae: number
  e1LogRegQwk: number
  e1LogRegEce: number
  e2m1: Phase2aE2M1Result
  e2m2: Phase2aE2M2Result
  e2m3: Phase2aE2M3Result
}

export function FinalModalityComparisonPanel({
  e1BestAcc,
  e1BestAdj,
  e1BestTier,
  e1BestF1,
  e1BestMae,
  e1BestQwk,
  e1BestEce,
  e1LogRegAcc,
  e1LogRegAdj,
  e1LogRegTier,
  e1LogRegF1,
  e1LogRegMae,
  e1LogRegQwk,
  e1LogRegEce,
  e2m1,
  e2m2,
  e2m3,
}: Props) {
  const ft = e2m1.full_test_metrics
  const un = e2m1.test_name_unseen_metrics
  const sn = e2m1.test_name_seen_metrics
  const ft2 = e2m2.full_test_metrics
  const un2 = e2m2.test_name_unseen_metrics
  const sn2 = e2m2.test_name_seen_metrics
  const ft3 = e2m3.full_test_metrics
  const un3 = e2m3.test_name_unseen_metrics
  const sn3 = e2m3.test_name_seen_metrics

  const chartData = [
    {
      name: 'Ingredients Winner\n(LaBSE+SVD)',
      'Exact Acc': Number((e1BestAcc * 100).toFixed(2)),
      '3-Tier': Number((e1BestTier * 100).toFixed(2)),
      'Adj ±1': Number((e1BestAdj * 100).toFixed(2)),
      'QWK×100': Number((e1BestQwk * 100).toFixed(2)),
    },
    {
      name: 'Ingredients LogReg',
      'Exact Acc': Number((e1LogRegAcc * 100).toFixed(2)),
      '3-Tier': Number((e1LogRegTier * 100).toFixed(2)),
      'Adj ±1': Number((e1LogRegAdj * 100).toFixed(2)),
      'QWK×100': Number((e1LogRegQwk * 100).toFixed(2)),
    },
    {
      name: 'Product LogReg\n(Full Test)',
      'Exact Acc': Number((ft.exact_accuracy * 100).toFixed(2)),
      '3-Tier': Number((ft.three_tier_accuracy * 100).toFixed(2)),
      'Adj ±1': Number((ft.adjacent_accuracy_pm1 * 100).toFixed(2)),
      'QWK×100': Number((ft.qwk * 100).toFixed(2)),
    },
    {
      name: 'Product XGBoost\n(Full Test)',
      'Exact Acc': Number((ft2.exact_accuracy * 100).toFixed(2)),
      '3-Tier': Number((ft2.three_tier_accuracy * 100).toFixed(2)),
      'Adj ±1': Number((ft2.adjacent_accuracy_pm1 * 100).toFixed(2)),
      'QWK×100': Number((ft2.qwk * 100).toFixed(2)),
    },
    {
      name: 'Product LaBSE+CORAL\n(Full Test)',
      'Exact Acc': Number((ft3.exact_accuracy * 100).toFixed(2)),
      '3-Tier': Number((ft3.three_tier_accuracy * 100).toFixed(2)),
      'Adj ±1': Number((ft3.adjacent_accuracy_pm1 * 100).toFixed(2)),
      'QWK×100': Number((ft3.qwk * 100).toFixed(2)),
    },
    {
      name: 'Product LogReg\n(Unseen)',
      'Exact Acc': Number((un.exact_accuracy * 100).toFixed(2)),
      '3-Tier': Number((un.three_tier_accuracy * 100).toFixed(2)),
      'Adj ±1': Number((un.adjacent_accuracy_pm1 * 100).toFixed(2)),
      'QWK×100': Number((un.qwk * 100).toFixed(2)),
    },
    {
      name: 'Product LaBSE+CORAL\n(Unseen)',
      'Exact Acc': Number((un3.exact_accuracy * 100).toFixed(2)),
      '3-Tier': Number((un3.three_tier_accuracy * 100).toFixed(2)),
      'Adj ±1': Number((un3.adjacent_accuracy_pm1 * 100).toFixed(2)),
      'QWK×100': Number((un3.qwk * 100).toFixed(2)),
    },
  ]

  return (
    <div className="space-y-6">
      {/* Banner */}
      <Card className="border-emerald-500/40 bg-gradient-to-br from-emerald-500/[0.10] via-cyan-500/[0.04] to-transparent">
        <CardContent className="p-6 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="emerald" dot>Cross-Modality Leader</Badge>
              <Badge variant="info">Ingredients (E1 Complete) · Product (E2 M1–M3 Complete) · Both (Pending)</Badge>
            </div>
            <h2 className="text-xl sm:text-2xl font-extrabold text-slate-900 dark:text-white">
              Final Cross-Modality Comparison &amp; Generalization Interpretation
            </h2>
            <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 max-w-3xl">
              Across completed experiments on Strategy A (<code>6,826</code> test rows), <strong>Ingredients-Only LaBSE + TF-IDF SVD (Unified)</strong> leads overall at <strong>{(e1BestAcc * 100).toFixed(2)}%</strong> Exact Accuracy and <strong>{e1BestQwk.toFixed(4)}</strong> QWK. Within TF-IDF + Logistic Regression alone, <strong>Ingredients-Only</strong> outperforms <strong>Product-Only</strong> by <strong>+1.66 pp</strong> on Full Test and <strong>+2.22 pp</strong> on genuinely unseen names (<code>test_name_unseen</code>, p=8.06e-03).
            </p>
          </div>
          <div className="grid grid-cols-2 gap-3 shrink-0 text-center">
            <div className="rounded-xl bg-white/80 dark:bg-slate-900/80 border border-emerald-500/30 px-4 py-2.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-500">E1 Ingredients Best</p>
              <p className="text-lg font-extrabold text-emerald-600 dark:text-emerald-400">{(e1BestAcc * 100).toFixed(2)}%</p>
              <p className="text-[11px] text-slate-500">LaBSE+SVD Unified</p>
            </div>
            <div className="rounded-xl bg-white/80 dark:bg-slate-900/80 border border-cyan-500/30 px-4 py-2.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-500">E2 Product Best (M1)</p>
              <p className="text-lg font-extrabold text-cyan-600 dark:text-cyan-400">{(ft.exact_accuracy * 100).toFixed(2)}%</p>
              <p className="text-[11px] text-slate-500">
                M2 {(ft2.exact_accuracy * 100).toFixed(2)}% · M3 {(ft3.exact_accuracy * 100).toFixed(2)}%
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Modality Matrix */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Trophy className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Modality Benchmark Summary (Ingredients vs. Product Name vs. Both)
            </h3>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <th className="py-2 pr-2">Modality / Model</th>
                <th className="py-2 px-2">Eval Slice</th>
                <th className="py-2 px-2 text-right">Exact Acc</th>
                <th className="py-2 px-2 text-right">Adj ±1</th>
                <th className="py-2 px-2 text-right">3-Tier</th>
                <th className="py-2 px-2 text-right">Macro-F1</th>
                <th className="py-2 px-2 text-right">MAE ↓</th>
                <th className="py-2 px-2 text-right">QWK ↑</th>
                <th className="py-2 pl-2 text-right">ECE ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 font-mono">
              <tr className="bg-emerald-500/10">
                <td className="py-2 pr-2 font-sans font-bold text-slate-900 dark:text-white">E1 Ingredients · LaBSE + TF-IDF SVD (Unified)</td>
                <td className="py-2 px-2 font-sans">Full Test (6,826 · 0% overlap)</td>
                <td className="py-2 px-2 text-right font-bold text-emerald-600 dark:text-emerald-400">{(e1BestAcc * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(e1BestAdj * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(e1BestTier * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{e1BestF1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{e1BestMae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{e1BestQwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{e1BestEce.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E1 Ingredients · TF-IDF + LogReg</td>
                <td className="py-2 px-2 font-sans">Full Test (6,826 · 0% overlap)</td>
                <td className="py-2 px-2 text-right">{(e1LogRegAcc * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(e1LogRegAdj * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(e1LogRegTier * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{e1LogRegF1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{e1LogRegMae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{e1LogRegQwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{e1LogRegEce.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M1 · TF-IDF + LogReg</td>
                <td className="py-2 px-2 font-sans">Full Test (6,826)</td>
                <td className="py-2 px-2 text-right">{(ft.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(ft.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(ft.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{ft.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{ft.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{ft.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right font-bold text-cyan-600 dark:text-cyan-400">{ft.ece.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M1 · TF-IDF + LogReg</td>
                <td className="py-2 px-2 font-sans">test_name_unseen (4,650)</td>
                <td className="py-2 px-2 text-right">{(un.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(un.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(un.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{un.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{un.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{un.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{un.ece.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M1 · TF-IDF + LogReg</td>
                <td className="py-2 px-2 font-sans">test_name_seen (2,154)</td>
                <td className="py-2 px-2 text-right">{(sn.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(sn.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(sn.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{sn.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{sn.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{sn.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{sn.ece.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M2 · TF-IDF + XGBoost (5-Seed)</td>
                <td className="py-2 px-2 font-sans">Full Test (6,826)</td>
                <td className="py-2 px-2 text-right">{(ft2.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(ft2.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(ft2.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{ft2.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{ft2.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{ft2.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{ft2.ece.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M2 · TF-IDF + XGBoost (5-Seed)</td>
                <td className="py-2 px-2 font-sans">test_name_unseen (4,650)</td>
                <td className="py-2 px-2 text-right">{(un2.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(un2.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(un2.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{un2.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{un2.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{un2.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{un2.ece.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M2 · TF-IDF + XGBoost (5-Seed)</td>
                <td className="py-2 px-2 font-sans">test_name_seen (2,154)</td>
                <td className="py-2 px-2 text-right">{(sn2.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(sn2.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(sn2.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{sn2.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{sn2.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{sn2.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{sn2.ece.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M3 · LaBSE + CORAL (5-Seed)</td>
                <td className="py-2 px-2 font-sans">Full Test (6,826)</td>
                <td className="py-2 px-2 text-right">{(ft3.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(ft3.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(ft3.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{ft3.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{ft3.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{ft3.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{ft3.ece.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M3 · LaBSE + CORAL (5-Seed)</td>
                <td className="py-2 px-2 font-sans">test_name_unseen (4,650)</td>
                <td className="py-2 px-2 text-right">{(un3.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(un3.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(un3.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{un3.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{un3.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{un3.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{un3.ece.toFixed(4)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-2 font-sans font-semibold">E2 Product M3 · LaBSE + CORAL (5-Seed)</td>
                <td className="py-2 px-2 font-sans">test_name_seen (2,154)</td>
                <td className="py-2 px-2 text-right">{(sn3.exact_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(sn3.adjacent_accuracy_pm1 * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{(sn3.three_tier_accuracy * 100).toFixed(2)}%</td>
                <td className="py-2 px-2 text-right">{sn3.macro_f1.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{sn3.ordinal_mae.toFixed(4)}</td>
                <td className="py-2 px-2 text-right">{sn3.qwk.toFixed(4)}</td>
                <td className="py-2 pl-2 text-right">{sn3.ece.toFixed(4)}</td>
              </tr>
              <tr className="text-slate-400">
                <td className="py-2 pr-2 font-sans">E2 Product Models 4–5 &amp; E3 Both (5 Models)</td>
                <td className="py-2 px-2 font-sans" colSpan={8}>Pending training &amp; approval (scheduled sequentially after E2 M3)</td>
              </tr>
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* Visual Chart + Interpretation */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Visual Cross-Modality Comparison (%)</h3>
          </CardHeader>
          <CardContent>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis domain={[40, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Exact Acc" fill="#06b6d4" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="3-Tier" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Adj ±1" fill="#10b981" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="QWK×100" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <GitCompare className="h-4 w-4 text-cyan-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Key Findings &amp; Scientific Interpretation</h3>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-xs text-slate-600 dark:text-slate-300">
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
              <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" />
                1. Ingredients Generalize Better on Truly Unseen Products
              </p>
              <p>
                Under Strategy A, <strong>0%</strong> of test ingredient lists appear in training, yet Ingredients TF-IDF + LogReg reaches <strong>50.43%</strong> on <code>test_name_unseen</code> vs. <strong>48.22%</strong> for Product TF-IDF + LogReg (<strong>-2.22 pp</strong>, McNemar <code>p=8.06e-03</code>).
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
              <p className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-amber-500" />
                2. Name Overlap Inflates Full-Test Product Accuracy
              </p>
              <p>
                The <code>2,154</code> test rows with an exact training name hit <strong>53.99%</strong> accuracy, pulling full-test accuracy up to <strong>49.93%</strong> despite <code>48.22%</code> unseen performance. Reporting <code>test_name_unseen</code> prevents overclaiming generalization.
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-1">
              <p className="font-bold text-slate-900 dark:text-white">3. E2 M1–M3 Findings &amp; Next Steps (M4–M5 → E3)</p>
              <p>
                Within E2 (Product Name Only), TF-IDF + LogReg leads exact accuracy (<strong>{(ft.exact_accuracy * 100).toFixed(2)}%</strong>), ahead of TF-IDF + XGBoost (<strong>{(ft2.exact_accuracy * 100).toFixed(2)}%</strong>) and LaBSE + Dual CORAL/Softmax (<strong>{(ft3.exact_accuracy * 100).toFixed(2)}%</strong>, highest E2 Adj ±1 at <strong>{(ft3.adjacent_accuracy_pm1 * 100).toFixed(2)}%</strong>). Next: E2 Model 4 (LaBSE + TF-IDF SVD Unified) and Model 5 (Multilingual MPNet), followed by E3 combined fusion.
              </p>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
