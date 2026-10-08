import { useMemo } from 'react'
import { useTheme } from '../context/useTheme'

export type ConfusionMatrixData = {
  labels: string[]
  matrix: number[][]
}

export function ConfusionMatrixPanel({
  data,
  title,
}: {
  data: ConfusionMatrixData
  title: string
}) {
  const { resolvedTheme } = useTheme()
  const isDark = resolvedTheme === 'dark'
  const maxVal = useMemo(
    () => Math.max(...data.matrix.flat(), 1),
    [data.matrix],
  )

  return (
    <div className="space-y-3">
      <p className="text-xs font-bold text-slate-700 dark:text-slate-300">{title}</p>
      <div className="overflow-x-auto">
        <table className="text-xs border-collapse">
          <thead>
            <tr>
              <th className="p-2 text-slate-500 font-semibold">True ↓ / Pred →</th>
              {data.labels.map((l) => (
                <th key={l} className="p-2 font-bold text-slate-600 dark:text-slate-300 min-w-[52px]">
                  {l}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.matrix.map((row, i) => (
              <tr key={data.labels[i]}>
                <td className="p-2 font-bold text-slate-600 dark:text-slate-300">{data.labels[i]}</td>
                {row.map((val, j) => {
                  const intensity = val / maxVal
                  const isDiag = i === j
                  const bg = isDiag
                    ? isDark
                      ? `rgba(16, 185, 129, ${0.15 + intensity * 0.55})`
                      : `rgba(16, 185, 129, ${0.12 + intensity * 0.45})`
                    : isDark
                      ? `rgba(148, 163, 184, ${0.05 + intensity * 0.25})`
                      : `rgba(100, 116, 139, ${0.04 + intensity * 0.2})`
                  return (
                    <td
                      key={`${i}-${j}`}
                      className="p-2 text-center font-mono font-semibold border border-slate-200/60 dark:border-slate-700/60"
                      style={{ backgroundColor: bg }}
                    >
                      {val}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-[10px] text-slate-500">
        Diagonal = correct exact-grade predictions. Off-diagonal errors show which adjacent grades
        are confused.
      </p>
    </div>
  )
}
