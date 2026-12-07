export default function StatCard({ icon: Icon, label, value, sub, accent = 'navy', loading = false }) {
  const accents = {
    navy: 'bg-navy-900 text-white',
    emerald: 'bg-emerald-500 text-white',
    amber: 'bg-amber-500 text-white',
    red: 'bg-red-600 text-white',
    slate: 'bg-slate-200 text-navy-900',
  }
  return (
    <div className="card p-5 transition duration-200 hover:shadow-lift">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">{label}</p>
          {loading ? (
            <div className="skeleton mt-3 h-8 w-20" />
          ) : (
            <p className="mt-1.5 truncate text-2xl font-bold tracking-tight text-navy-900">{value}</p>
          )}
          {sub && !loading && <p className="mt-1 text-xs text-slate-500">{sub}</p>}
        </div>
        {Icon && (
          <div className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-lg ${accents[accent]}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
    </div>
  )
}
