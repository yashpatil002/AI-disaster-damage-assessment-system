const SEVERITY = {
  Low: 'bg-emerald-100 text-emerald-800 ring-emerald-200',
  Moderate: 'bg-amber-100 text-amber-800 ring-amber-200',
  High: 'bg-orange-100 text-orange-800 ring-orange-200',
  Severe: 'bg-red-100 text-red-800 ring-red-200',
}

const DOT = {
  Low: 'bg-emerald-500',
  Moderate: 'bg-amber-500',
  High: 'bg-orange-500',
  Severe: 'bg-red-600',
}

export default function SeverityBadge({ severity, score, className = '' }) {
  if (!severity) {
    return (
      <span className={`badge bg-slate-100 text-slate-500 ring-1 ring-slate-200 ${className}`}>
        Not analysed
      </span>
    )
  }
  const tone = SEVERITY[severity] || SEVERITY.Low
  const dot = DOT[severity] || DOT.Low
  return (
    <span
      className={`badge ring-1 ${tone} ${className}`}
      title={score !== undefined && score !== null ? `Severity score ${score}/100` : undefined}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {severity}
      {score !== undefined && score !== null && (
        <span className="font-normal opacity-70">({score})</span>
      )}
    </span>
  )
}

export const DAMAGE_LABELS = {
  'no-damage': 'No damage',
  'moderate-damage': 'Moderate damage',
  destroyed: 'Destroyed',
}

export const DAMAGE_TONES = {
  'no-damage': 'bg-emerald-100 text-emerald-700 border-emerald-200',
  'moderate-damage': 'bg-amber-100 text-amber-700 border-amber-200',
  destroyed: 'bg-red-100 text-red-700 border-red-200',
}

export const DAMAGE_COLORS = {
  'no-damage': '#16a34a',
  'moderate-damage': '#f59e0b',
  destroyed: '#dc2626',
}

/** The damage classes in the order they are displayed everywhere. */
export const DAMAGE_ORDER = ['no-damage', 'moderate-damage', 'destroyed']

export function DamageBadge({ category, className = '' }) {
  if (!category) return null
  return (
    <span className={`badge border ${DAMAGE_TONES[category] || 'bg-slate-100 text-slate-600 border-slate-200'} ${className}`}>
      {DAMAGE_LABELS[category] || category}
    </span>
  )
}
