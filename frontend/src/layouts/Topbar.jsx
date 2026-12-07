import { useEffect, useState } from 'react'
import { Menu, Activity, Wifi, WifiOff } from 'lucide-react'
import { api } from '../services/api'

export default function Topbar({ onOpenMobile, title, subtitle }) {
  const [health, setHealth] = useState(null)
  const [online, setOnline] = useState(true)

  const check = async () => {
    try {
      const h = await api.health()
      setHealth(h)
      setOnline(true)
    } catch {
      setOnline(false)
    }
  }

  useEffect(() => {
    check()
    const t = setInterval(check, 30000)
    return () => clearInterval(t)
  }, [])

  const modelsReady = health?.models
    ? Object.values(health.models).every(Boolean)
    : false

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/90 backdrop-blur">
      <div className="flex h-16 items-center gap-4 px-4 sm:px-6">
        <button
          type="button"
          onClick={onOpenMobile}
          className="rounded-lg p-2 text-slate-600 transition hover:bg-slate-100 lg:hidden"
          aria-label="Open navigation"
        >
          <Menu className="h-5 w-5" />
        </button>

        <div className="min-w-0 flex-1">
          <h1 className="truncate text-base font-semibold text-navy-900 sm:text-lg">{title}</h1>
          {subtitle && <p className="truncate text-xs text-slate-500">{subtitle}</p>}
        </div>

        <div className="flex items-center gap-2">
          <div
            className={`hidden items-center gap-2 rounded-lg border px-3 py-1.5 sm:flex ${
              online ? 'border-emerald-200 bg-emerald-50 text-emerald-700' : 'border-red-200 bg-red-50 text-red-700'
            }`}
            title={
              health
                ? `Models available: ${Object.entries(health.models)
                    .filter(([, v]) => v)
                    .map(([k]) => k)
                    .join(', ') || 'none'}`
                : undefined
            }
          >
            {online ? <Wifi className="h-3.5 w-3.5" /> : <WifiOff className="h-3.5 w-3.5" />}
            <span className="text-xs font-semibold">{online ? 'API online' : 'API offline'}</span>
          </div>

          {health && (
            <div
              className={`hidden items-center gap-2 rounded-lg border px-3 py-1.5 md:flex ${
                modelsReady
                  ? 'border-navy-200 bg-navy-50 text-navy-700'
                  : 'border-amber-200 bg-amber-50 text-amber-700'
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              <span className="text-xs font-semibold">
                {modelsReady ? 'Models ready' : 'Weights missing'}
              </span>
            </div>
          )}
        </div>
      </div>
    </header>
  )
}
