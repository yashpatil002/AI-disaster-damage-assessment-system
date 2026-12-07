import { Loader2 } from 'lucide-react'

export function Spinner({ className = 'h-5 w-5' }) {
  return <Loader2 className={`${className} animate-spin`} />
}

export default function Loading({ label = 'Loading…', fullscreen = false }) {
  if (fullscreen) {
    return (
      <div className="flex min-h-[60vh] flex-col items-center justify-center gap-3 text-slate-500">
        <Spinner className="h-7 w-7 text-navy-700" />
        <p className="text-sm">{label}</p>
      </div>
    )
  }
  return (
    <div className="flex items-center justify-center gap-3 py-12 text-slate-500">
      <Spinner className="h-5 w-5 text-navy-700" />
      <p className="text-sm">{label}</p>
    </div>
  )
}
