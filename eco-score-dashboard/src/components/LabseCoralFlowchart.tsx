import type { ReactNode } from 'react'
import { ArrowDown, Combine, Cpu, FileText, GitMerge, Layers, ListTree, Scale, Sparkles } from 'lucide-react'

function FlowNode({
  children,
  className = '',
  glow = false,
}: {
  children: ReactNode
  className?: string
  glow?: boolean
}) {
  return (
    <div
      className={`relative rounded-xl border px-4 py-3 text-center shadow-sm transition-shadow ${
        glow
          ? 'border-cyan-500/40 bg-gradient-to-br from-cyan-500/15 to-teal-500/10 dark:from-cyan-500/20 dark:to-teal-500/15 ring-1 ring-cyan-500/25'
          : 'border-slate-200/90 bg-white/90 dark:border-slate-700/90 dark:bg-slate-900/90'
      } ${className}`}
    >
      {children}
    </div>
  )
}

function FlowArrow({ label }: { label?: string }) {
  return (
    <div className="flex flex-col items-center gap-0.5 py-1">
      <div className="h-5 w-px bg-gradient-to-b from-slate-300 to-cyan-500/60 dark:from-slate-600 dark:to-cyan-500/50" />
      <ArrowDown className="h-4 w-4 text-cyan-600 dark:text-cyan-400 shrink-0" />
      {label && (
        <span className="text-[10px] font-medium text-slate-500 dark:text-slate-400 max-w-[140px] text-center leading-tight">
          {label}
        </span>
      )}
    </div>
  )
}

function HorizontalMerge() {
  return (
    <div className="relative w-full max-w-md mx-auto py-2">
      <div className="absolute left-[15%] right-[15%] top-3 h-px bg-gradient-to-r from-transparent via-cyan-500/50 to-transparent" />
      <div className="absolute left-[15%] top-3 h-4 w-px bg-cyan-500/50" />
      <div className="absolute right-[15%] top-3 h-4 w-px bg-cyan-500/50" />
      <div className="flex justify-center pt-5">
        <div className="rounded-full bg-cyan-500/15 dark:bg-cyan-500/25 border border-cyan-500/30 p-1.5">
          <GitMerge className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
        </div>
      </div>
    </div>
  )
}

function TripleMerge() {
  return (
    <div className="grid grid-cols-3 gap-2 w-full max-w-lg mx-auto items-end pb-1">
      {[0, 1, 2].map((i) => (
        <div key={i} className="flex flex-col items-center">
          <div className="h-3 w-px bg-cyan-500/40" />
          <ArrowDown className="h-3 w-3 text-cyan-500/70" />
        </div>
      ))}
    </div>
  )
}

export function LabseCoralFlowchart() {
  return (
    <div className="w-full overflow-x-auto">
      <div className="min-w-[280px] max-w-xl mx-auto flex flex-col items-center py-2">
        {/* PRODUCT */}
        <FlowNode glow className="min-w-[200px]">
          <p className="text-[10px] font-bold uppercase tracking-widest text-slate-500 dark:text-slate-400">Input</p>
          <p className="text-base font-extrabold text-slate-900 dark:text-white mt-0.5">PRODUCT</p>
        </FlowNode>

        <FlowArrow />

        {/* TEXT | INGREDIENTS split */}
        <div className="w-full max-w-lg">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 sm:gap-6">
            <div className="flex flex-col items-center">
              <FlowNode className="w-full">
                <FileText className="h-5 w-5 text-violet-500 mx-auto mb-1" />
                <p className="text-sm font-bold text-slate-900 dark:text-white">TEXT</p>
                <p className="text-[10px] text-slate-500 mt-0.5">Sentence LaBSE path</p>
              </FlowNode>
              <FlowArrow />
              <FlowNode className="w-full border-violet-500/25 bg-violet-500/5 dark:bg-violet-500/10">
                <GlobeBadge />
                <p className="text-xs font-bold text-violet-700 dark:text-violet-300 mt-1">LaBSE</p>
              </FlowNode>
              <FlowArrow />
              <FlowNode className="w-full py-2">
                <p className="text-lg font-mono font-bold text-cyan-700 dark:text-cyan-300">768</p>
                <p className="text-[10px] text-slate-500">values</p>
              </FlowNode>
            </div>

            <div className="flex flex-col items-center">
              <FlowNode className="w-full">
                <ListTree className="h-5 w-5 text-teal-500 mx-auto mb-1" />
                <p className="text-sm font-bold text-slate-900 dark:text-white">INGREDIENTS</p>
                <p className="text-[10px] text-slate-500 mt-0.5">Per-item max-pool path</p>
              </FlowNode>
              <FlowArrow />
              <FlowNode className="w-full border-teal-500/25 bg-teal-500/5 dark:bg-teal-500/10">
                <GlobeBadge />
                <p className="text-xs font-bold text-teal-700 dark:text-teal-300 mt-1">LaBSE</p>
              </FlowNode>
              <FlowArrow />
              <FlowNode className="w-full py-2">
                <p className="text-lg font-mono font-bold text-cyan-700 dark:text-cyan-300">768</p>
                <p className="text-[10px] text-slate-500">values</p>
              </FlowNode>
            </div>
          </div>

          <HorizontalMerge />
        </div>

        <FlowNode glow className="min-w-[220px]">
          <Combine className="h-4 w-4 text-cyan-600 mx-auto mb-1" />
          <p className="text-lg font-mono font-bold text-slate-900 dark:text-white">1536</p>
          <p className="text-[10px] text-slate-500">concatenated embeddings</p>
        </FlowNode>

        <FlowArrow label="fuse with Stage 1 + structured block" />

        {/* Three parallel inputs */}
        <div className="w-full max-w-lg grid grid-cols-1 sm:grid-cols-3 gap-3">
          <FlowNode className="py-2.5">
            <Layers className="h-4 w-4 text-violet-500 mx-auto mb-1" />
            <p className="text-sm font-mono font-bold text-slate-900 dark:text-white">30</p>
            <p className="text-[10px] text-slate-600 dark:text-slate-400 leading-tight">soft probabilities</p>
            <p className="text-[9px] text-violet-600/80 dark:text-violet-400 mt-1">Stage 1 food clusters</p>
          </FlowNode>
          <FlowNode className="py-2.5 sm:row-span-1 border-dashed border-cyan-500/30 bg-cyan-500/5">
            <p className="text-[10px] font-bold text-cyan-700 dark:text-cyan-400">from above</p>
            <p className="text-sm font-mono font-bold">1536</p>
          </FlowNode>
          <FlowNode className="py-2.5">
            <Sparkles className="h-4 w-4 text-amber-500 mx-auto mb-1" />
            <p className="text-sm font-mono font-bold text-slate-900 dark:text-white">228</p>
            <p className="text-[10px] text-slate-600 dark:text-slate-400 leading-tight">structured features</p>
            <p className="text-[9px] text-amber-600/80 dark:text-amber-400 mt-1">packaging · nutrition</p>
          </FlowNode>
        </div>

        <TripleMerge />

        <FlowNode glow className="min-w-[240px]">
          <p className="text-xl font-mono font-extrabold text-emerald-700 dark:text-emerald-400">~1794</p>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 mt-0.5">fused features</p>
        </FlowNode>

        <FlowArrow />

        <FlowNode className="min-w-[200px] border-emerald-500/30 bg-gradient-to-br from-emerald-500/10 to-green-500/5">
          <Cpu className="h-5 w-5 text-emerald-600 mx-auto mb-1" />
          <p className="text-sm font-bold text-slate-900 dark:text-white">MLP</p>
          <p className="text-[10px] text-slate-500">512 → 256 trunk</p>
        </FlowNode>

        <FlowArrow />

        <div className="w-full max-w-sm grid grid-cols-2 gap-4">
          <FlowNode className="border-emerald-500/25">
            <Scale className="h-4 w-4 text-emerald-600 mx-auto mb-1" />
            <p className="text-xs font-bold text-slate-900 dark:text-white">CORAL</p>
            <p className="text-[10px] text-slate-500">ordinal head · 45%</p>
          </FlowNode>
          <FlowNode className="border-emerald-500/25">
            <Sparkles className="h-4 w-4 text-emerald-600 mx-auto mb-1" />
            <p className="text-xs font-bold text-slate-900 dark:text-white">Softmax</p>
            <p className="text-[10px] text-slate-500">multiclass head · 55%</p>
          </FlowNode>
        </div>

        <div className="flex justify-center py-2">
          <div className="rounded-full bg-emerald-500/15 border border-emerald-500/30 p-1.5">
            <GitMerge className="h-4 w-4 text-emerald-600" />
          </div>
        </div>

        <FlowNode glow className="min-w-[220px] ring-2 ring-emerald-500/30">
          <p className="text-[10px] font-bold uppercase tracking-widest text-emerald-600 dark:text-emerald-400">Output</p>
          <p className="text-lg font-extrabold text-slate-900 dark:text-white mt-0.5">Final Grade</p>
          <p className="text-xs text-slate-500 mt-0.5">Eco-Score A – E</p>
        </FlowNode>
      </div>
    </div>
  )
}

function GlobeBadge() {
  return (
    <div className="mx-auto h-8 w-8 rounded-lg bg-gradient-to-br from-cyan-500 to-teal-600 flex items-center justify-center text-white text-[10px] font-bold shadow-sm">
      LaBSE
    </div>
  )
}
