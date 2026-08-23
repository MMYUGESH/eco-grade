import React from 'react'
import { Sun, Moon, Laptop } from 'lucide-react'
import { cn } from '../../lib/utils'
import { useTheme } from '../../context/useTheme'

/* ==========================================================================
   CARDS & PANELS
   ========================================================================== */

export function Card({
  className,
  children,
  interactive = false,
  glowing = false,
  ...props
}: React.HTMLAttributes<HTMLDivElement> & {
  className?: string
  children: React.ReactNode
  interactive?: boolean
  glowing?: boolean
}) {
  return (
    <div
      className={cn(
        'relative rounded-2xl border transition-all duration-200',
        'bg-white/80 dark:bg-slate-900/70 backdrop-blur-xl',
        'border-slate-200/80 dark:border-slate-800/80',
        'shadow-sm dark:shadow-slate-950/40',
        interactive &&
          'hover:border-emerald-500/40 hover:shadow-md hover:shadow-emerald-500/5 dark:hover:border-emerald-500/30 dark:hover:shadow-emerald-500/10 cursor-pointer',
        glowing &&
          'border-emerald-500/30 dark:border-emerald-500/30 shadow-lg shadow-emerald-500/5 ring-1 ring-emerald-500/20',
        className,
      )}
      {...props}
    >
      {children}
    </div>
  )
}

export function CardHeader({
  className,
  children,
}: {
  className?: string
  children: React.ReactNode
}) {
  return (
    <div
      className={cn(
        'border-b border-slate-100 dark:border-slate-800/80 px-6 py-4.5 flex flex-col gap-1',
        className,
      )}
    >
      {children}
    </div>
  )
}

export function CardContent({
  className,
  children,
}: {
  className?: string
  children: React.ReactNode
}) {
  return <div className={cn('px-6 py-5', className)}>{children}</div>
}

export function CardFooter({
  className,
  children,
}: {
  className?: string
  children: React.ReactNode
}) {
  return (
    <div
      className={cn(
        'border-t border-slate-100 dark:border-slate-800/80 px-6 py-3.5 bg-slate-50/50 dark:bg-slate-900/40 rounded-b-2xl flex items-center justify-between text-xs text-slate-500 dark:text-slate-400',
        className,
      )}
    >
      {children}
    </div>
  )
}

/* ==========================================================================
   BUTTONS
   ========================================================================== */

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'outline' | 'ghost' | 'glow'
  size?: 'sm' | 'md' | 'lg'
  isLoading?: boolean
}

export function Button({
  className,
  variant = 'primary',
  size = 'md',
  isLoading = false,
  children,
  disabled,
  ...props
}: ButtonProps) {
  const sizeStyles = {
    sm: 'px-3 py-1.5 text-xs font-medium gap-1.5',
    md: 'px-4 py-2.5 text-sm font-medium gap-2',
    lg: 'px-6 py-3 text-base font-semibold gap-2.5',
  }

  const variantStyles = {
    primary:
      'bg-emerald-600 hover:bg-emerald-500 active:bg-emerald-700 text-white shadow-sm shadow-emerald-700/20 dark:shadow-emerald-950/40 border border-emerald-500/30',
    glow:
      'bg-gradient-to-r from-emerald-600 via-emerald-500 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-white shadow-lg shadow-emerald-500/25 border border-emerald-400/40 active:scale-[0.99] transition-transform',
    secondary:
      'bg-slate-100 hover:bg-slate-200 text-slate-800 dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-100 border border-slate-200/60 dark:border-slate-700/60',
    outline:
      'bg-transparent hover:bg-slate-100/70 text-slate-700 dark:text-slate-200 dark:hover:bg-slate-800/70 border border-slate-300 dark:border-slate-700',
    ghost:
      'bg-transparent hover:bg-slate-100 text-slate-600 dark:text-slate-300 dark:hover:bg-slate-800/60',
  }

  return (
    <button
      className={cn(
        'inline-flex items-center justify-center rounded-xl transition-all duration-150 select-none disabled:opacity-50 disabled:pointer-events-none cursor-pointer',
        sizeStyles[size],
        variantStyles[variant],
        className,
      )}
      disabled={disabled || isLoading}
      {...props}
    >
      {isLoading && (
        <svg
          className="h-4 w-4 animate-spin text-current"
          xmlns="http://www.w3.org/2000/svg"
          fill="none"
          viewBox="0 0 24 24"
        >
          <circle
            className="opacity-25"
            cx="12"
            cy="12"
            r="10"
            stroke="currentColor"
            strokeWidth="4"
          />
          <path
            className="opacity-75"
            fill="currentColor"
            d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
          />
        </svg>
      )}
      {children}
    </button>
  )
}

/* ==========================================================================
   BADGES
   ========================================================================== */

export type BadgeVariant =
  | 'default'
  | 'outline'
  | 'emerald'
  | 'a'
  | 'b'
  | 'c'
  | 'd'
  | 'e'
  | 'good'
  | 'mid'
  | 'bad'
  | 'info'
  | 'amber'
  | 'rose'

export function Badge({
  className,
  variant = 'default',
  children,
  dot = false,
  ...props
}: React.HTMLAttributes<HTMLSpanElement> & {
  variant?: BadgeVariant
  dot?: boolean
}) {
  const variantStyles: Record<BadgeVariant, string> = {
    default:
      'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border-slate-200 dark:border-slate-700',
    outline:
      'bg-transparent text-slate-600 dark:text-slate-400 border-slate-300 dark:border-slate-700',
    emerald:
      'bg-emerald-500/10 text-emerald-700 dark:text-emerald-400 border-emerald-500/20',
    a: 'bg-emerald-500/15 text-emerald-800 dark:text-emerald-300 border-emerald-500/30',
    b: 'bg-lime-500/15 text-lime-800 dark:text-lime-300 border-lime-500/30',
    c: 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/30',
    d: 'bg-orange-500/15 text-orange-800 dark:text-orange-300 border-orange-500/30',
    e: 'bg-rose-500/15 text-rose-800 dark:text-rose-300 border-rose-500/30',
    good: 'bg-emerald-500/15 text-emerald-800 dark:text-emerald-300 border-emerald-500/30',
    mid: 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/30',
    bad: 'bg-rose-500/15 text-rose-800 dark:text-rose-300 border-rose-500/30',
    info: 'bg-sky-500/15 text-sky-800 dark:text-sky-300 border-sky-500/30',
    amber: 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/30',
    rose: 'bg-rose-500/15 text-rose-800 dark:text-rose-300 border-rose-500/30',
  }

  const dotColors: Record<BadgeVariant, string> = {
    default: 'bg-slate-400',
    outline: 'bg-slate-400',
    emerald: 'bg-emerald-500',
    a: 'bg-emerald-500',
    b: 'bg-lime-500',
    c: 'bg-amber-500',
    d: 'bg-orange-500',
    e: 'bg-rose-500',
    good: 'bg-emerald-500',
    mid: 'bg-amber-500',
    bad: 'bg-rose-500',
    info: 'bg-sky-500',
    amber: 'bg-amber-500',
    rose: 'bg-rose-500',
  }

  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-0.5 text-xs font-semibold tracking-wide transition-colors',
        variantStyles[variant],
        className,
      )}
      {...props}
    >
      {dot && <span className={cn('h-1.5 w-1.5 rounded-full', dotColors[variant])} />}
      {children}
    </span>
  )
}

/* ==========================================================================
   INPUTS & FORM CONTROLS
   ========================================================================== */

export function Input({
  className,
  ...props
}: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        'w-full rounded-xl border px-3.5 py-2.5 text-sm transition-all duration-150',
        'bg-slate-50/70 dark:bg-slate-900/80',
        'border-slate-300/80 dark:border-slate-700/80',
        'text-slate-900 dark:text-slate-100',
        'placeholder:text-slate-400 dark:placeholder:text-slate-500',
        'focus:bg-white dark:focus:bg-slate-900',
        'focus:border-emerald-500 focus:outline-none focus:ring-3 focus:ring-emerald-500/20',
        className,
      )}
      {...props}
    />
  )
}

export function Textarea({
  className,
  ...props
}: React.TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return (
    <textarea
      className={cn(
        'w-full rounded-xl border px-3.5 py-2.5 text-sm leading-relaxed transition-all duration-150 resize-y',
        'bg-slate-50/70 dark:bg-slate-900/80',
        'border-slate-300/80 dark:border-slate-700/80',
        'text-slate-900 dark:text-slate-100',
        'placeholder:text-slate-400 dark:placeholder:text-slate-500',
        'focus:bg-white dark:focus:bg-slate-900',
        'focus:border-emerald-500 focus:outline-none focus:ring-3 focus:ring-emerald-500/20',
        className,
      )}
      {...props}
    />
  )
}

/* ==========================================================================
   NAVIGATION TABS
   ========================================================================== */

export interface TabItem {
  id: string
  label: string
  icon?: React.ReactNode
  badge?: string
}

export function Tabs({
  tabs,
  value,
  onChange,
  className,
}: {
  tabs: TabItem[]
  value: string
  onChange: (id: string) => void
  className?: string
}) {
  return (
    <div
      className={cn(
        'flex flex-wrap items-center gap-1.5 p-1.5 rounded-2xl border',
        'bg-slate-200/60 dark:bg-slate-900/90 backdrop-blur-md',
        'border-slate-300/60 dark:border-slate-800/90',
        className,
      )}
    >
      {tabs.map((tab) => {
        const active = value === tab.id
        return (
          <button
            key={tab.id}
            type="button"
            onClick={() => onChange(tab.id)}
            className={cn(
              'relative flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition-all duration-150 cursor-pointer select-none',
              active
                ? 'bg-white dark:bg-slate-800 text-emerald-700 dark:text-emerald-400 shadow-sm border border-slate-200/80 dark:border-slate-700/80'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 hover:bg-white/40 dark:hover:bg-slate-800/40',
            )}
          >
            {tab.icon && <span className="opacity-80">{tab.icon}</span>}
            <span>{tab.label}</span>
            {tab.badge && (
              <span
                className={cn(
                  'ml-1 px-1.5 py-0.2 rounded-full text-[10px] font-bold',
                  active
                    ? 'bg-emerald-500/20 text-emerald-700 dark:text-emerald-300'
                    : 'bg-slate-200 dark:bg-slate-700 text-slate-600 dark:text-slate-400',
                )}
              >
                {tab.badge}
              </span>
            )}
          </button>
        )
      })}
    </div>
  )
}

/* ==========================================================================
   THEME TOGGLE
   ========================================================================== */

export function ThemeToggle({ className }: { className?: string }) {
  const { theme, resolvedTheme, setTheme } = useTheme()

  const cycleTheme = () => {
    if (theme === 'dark') setTheme('light')
    else if (theme === 'light') setTheme('system')
    else setTheme('dark')
  }

  return (
    <button
      type="button"
      onClick={cycleTheme}
      className={cn(
        'group relative inline-flex items-center justify-center rounded-xl p-2.5 border transition-all duration-200',
        'bg-white/80 dark:bg-slate-900/80 backdrop-blur-md',
        'border-slate-200 dark:border-slate-800',
        'hover:border-emerald-500/40 dark:hover:border-emerald-500/40 text-slate-700 dark:text-slate-300 cursor-pointer',
        className,
      )}
      title={`Current theme: ${theme} (resolved: ${resolvedTheme}). Click to cycle.`}
    >
      {theme === 'system' ? (
        <Laptop className="h-4 w-4 transition-transform group-hover:scale-110 text-slate-600 dark:text-slate-300" />
      ) : resolvedTheme === 'dark' ? (
        <Moon className="h-4 w-4 transition-transform group-hover:scale-110 text-emerald-400" />
      ) : (
        <Sun className="h-4 w-4 transition-transform group-hover:scale-110 text-amber-500" />
      )}
      <span className="sr-only">Toggle theme</span>
    </button>
  )
}

/* ==========================================================================
   GRADE BADGE & SPECTRUM
   ========================================================================== */

const GRADE_CONFIG: Record<
  string,
  {
    bg: string
    glow: string
    border: string
    text: string
    colorHex: string
    label: string
  }
> = {
  a: {
    bg: 'bg-emerald-500/20 dark:bg-emerald-500/25',
    glow: 'shadow-emerald-500/30',
    border: 'border-emerald-500/50',
    text: 'text-emerald-700 dark:text-emerald-300',
    colorHex: '#10b981',
    label: 'Grade A · Lowest Environmental Impact',
  },
  b: {
    bg: 'bg-lime-500/20 dark:bg-lime-500/25',
    glow: 'shadow-lime-500/30',
    border: 'border-lime-500/50',
    text: 'text-lime-700 dark:text-lime-300',
    colorHex: '#84cc16',
    label: 'Grade B · Low Impact',
  },
  c: {
    bg: 'bg-amber-500/20 dark:bg-amber-500/25',
    glow: 'shadow-amber-500/30',
    border: 'border-amber-500/50',
    text: 'text-amber-700 dark:text-amber-300',
    colorHex: '#eab308',
    label: 'Grade C · Moderate Impact',
  },
  d: {
    bg: 'bg-orange-500/20 dark:bg-orange-500/25',
    glow: 'shadow-orange-500/30',
    border: 'border-orange-500/50',
    text: 'text-orange-700 dark:text-orange-300',
    colorHex: '#f97316',
    label: 'Grade D · High Impact',
  },
  e: {
    bg: 'bg-rose-500/20 dark:bg-rose-500/25',
    glow: 'shadow-rose-500/30',
    border: 'border-rose-500/50',
    text: 'text-rose-700 dark:text-rose-300',
    colorHex: '#ef4444',
    label: 'Grade E · Very High Impact',
  },
}

export function GradeBadge({
  grade,
  size = 'md',
  showGlow = true,
}: {
  grade: string
  size?: 'sm' | 'md' | 'lg' | 'hero'
  showGlow?: boolean
}) {
  const g = grade.toLowerCase()
  const cfg = GRADE_CONFIG[g] ?? {
    bg: 'bg-slate-200 dark:bg-slate-800',
    glow: 'shadow-slate-500/20',
    border: 'border-slate-300 dark:border-slate-700',
    text: 'text-slate-800 dark:text-slate-200',
    colorHex: '#64748b',
    label: `Grade ${grade.toUpperCase()}`,
  }

  const sizes = {
    sm: 'h-8 w-8 text-base font-bold rounded-lg',
    md: 'h-12 w-12 text-2xl font-bold rounded-xl',
    lg: 'h-16 w-16 text-3xl font-extrabold rounded-2xl',
    hero: 'h-24 w-24 text-5xl font-black rounded-3xl',
  }

  return (
    <div
      className={cn(
        'relative inline-flex items-center justify-center border font-mono uppercase tracking-tight select-none transition-transform',
        sizes[size],
        cfg.bg,
        cfg.border,
        cfg.text,
        showGlow && `shadow-lg ${cfg.glow}`,
      )}
      title={cfg.label}
    >
      <span>{grade.toUpperCase()}</span>
    </div>
  )
}

export function GradeSpectrum({ activeGrade }: { activeGrade?: string }) {
  const grades = ['a', 'b', 'c', 'd', 'e']
  const normalizedActive = activeGrade?.toLowerCase()

  return (
    <div className="w-full space-y-2">
      <div className="flex items-center justify-between text-xs font-semibold text-slate-500 dark:text-slate-400 px-1">
        <span>Low Impact (Eco)</span>
        <span>High Impact</span>
      </div>
      <div className="relative flex h-3.5 w-full overflow-hidden rounded-full p-0.5 bg-slate-200/80 dark:bg-slate-800/80 border border-slate-300/50 dark:border-slate-700/50">
        <div className="flex-1 bg-emerald-500 rounded-l-full" />
        <div className="flex-1 bg-lime-500" />
        <div className="flex-1 bg-amber-400" />
        <div className="flex-1 bg-orange-500" />
        <div className="flex-1 bg-rose-500 rounded-r-full" />
      </div>
      <div className="grid grid-cols-5 text-center text-xs font-bold font-mono">
        {grades.map((g) => {
          const isActive = g === normalizedActive
          const cfg = GRADE_CONFIG[g]
          return (
            <div
              key={g}
              className={cn(
                'flex flex-col items-center gap-0.5 transition-all duration-200',
                isActive ? 'scale-110' : 'opacity-60 hover:opacity-100',
              )}
            >
              <span
                className={cn(
                  'rounded px-2 py-0.5 uppercase transition-all',
                  isActive
                    ? `${cfg.bg} ${cfg.text} ring-2 ${cfg.border} font-black`
                    : 'text-slate-600 dark:text-slate-400',
                )}
              >
                {g.toUpperCase()}
              </span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

/* ==========================================================================
   STAT CARD
   ========================================================================== */

export function StatCard({
  label,
  value,
  hint,
  icon,
  accent = false,
  badgeText,
}: {
  label: string
  value: string
  hint: string
  icon?: React.ReactNode
  accent?: boolean
  badgeText?: string
}) {
  return (
    <Card
      className={cn(
        'group transition-all duration-200',
        accent
          ? 'border-emerald-500/30 dark:border-emerald-500/30 bg-gradient-to-br from-emerald-500/[0.06] via-transparent to-transparent'
          : '',
      )}
    >
      <CardContent className="p-5">
        <div className="flex items-start justify-between gap-3">
          <div className="space-y-1">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              {label}
            </p>
            <p className="font-mono text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
              {value}
            </p>
          </div>
          {icon ? (
            <div className="rounded-xl bg-emerald-500/10 dark:bg-emerald-500/20 p-2.5 text-emerald-600 dark:text-emerald-400">
              {icon}
            </div>
          ) : badgeText ? (
            <Badge variant="emerald">{badgeText}</Badge>
          ) : null}
        </div>
        <p className="mt-2 text-xs text-slate-600 dark:text-slate-400 leading-relaxed">{hint}</p>
      </CardContent>
    </Card>
  )
}
