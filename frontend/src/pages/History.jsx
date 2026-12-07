import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Search, Trash2, Filter, RefreshCw, History as HistoryIcon, Plus, ArrowRight } from 'lucide-react'
import { api, fileUrl } from '../services/api'
import SeverityBadge from '../components/SeverityBadge.jsx'
import EmptyState from '../components/EmptyState.jsx'
import Loading from '../components/Loading.jsx'
import { useToast } from '../components/Toast.jsx'

const SEVERITIES = ['', 'Low', 'Moderate', 'High', 'Severe']
const STATUSES = ['', 'uploaded', 'processing', 'completed', 'failed']

export default function History() {
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')
  const [severity, setSeverity] = useState('')
  const [status, setStatus] = useState('')
  const toast = useToast()

  const load = async () => {
    setLoading(true)
    try {
      const data = await api.listAssessments({ search: search || undefined, severity: severity || undefined, status: status || undefined })
      setItems(data)
    } catch (err) {
      toast.error(`Could not load assessments: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [severity, status])

  const remove = async (item) => {
    if (!window.confirm(`Delete assessment ${item.reference_code}? This removes the record, its detections and generated files.`)) return
    try {
      await api.deleteAssessment(item.id)
      toast.success('Assessment deleted.')
      load()
    } catch (err) {
      toast.error(`Delete failed: ${err.message}`)
    }
  }

  const grouped = useMemo(() => items, [items])

  return (
    <div className="space-y-5">
      <div className="card p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end">
          <div className="flex-1">
            <label className="label" htmlFor="search">
              <span className="inline-flex items-center gap-1.5">
                <Search className="h-3.5 w-3.5" /> Search
              </span>
            </label>
            <div className="relative">
              <input
                id="search"
                type="search"
                className="input pl-9"
                placeholder="Reference code, filename or location…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && load()}
              />
              <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 sm:w-auto">
            <div>
              <label className="label" htmlFor="sev">
                <span className="inline-flex items-center gap-1.5">
                  <Filter className="h-3.5 w-3.5" /> Severity
                </span>
              </label>
              <select id="sev" className="input" value={severity} onChange={(e) => setSeverity(e.target.value)}>
                {SEVERITIES.map((s) => (
                  <option key={s} value={s}>{s || 'All severities'}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="label" htmlFor="stat">Status</label>
              <select id="stat" className="input" value={status} onChange={(e) => setStatus(e.target.value)}>
                {STATUSES.map((s) => (
                  <option key={s} value={s}>{s || 'All statuses'}</option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex gap-2">
            <button type="button" className="btn-secondary" onClick={load}>
              <RefreshCw className="h-4 w-4" />
              Refresh
            </button>
            <Link to="/new-assessment" className="btn-primary">
              <Plus className="h-4 w-4" />
              New
            </Link>
          </div>
        </div>
      </div>

      {loading ? (
        <Loading label="Loading assessment history…" />
      ) : grouped.length === 0 ? (
        <EmptyState
          icon={HistoryIcon}
          title="No assessments found"
          description={
            search || severity || status
              ? 'No records match the current filters. Try clearing the search or filters.'
              : 'Assessment records will appear here once images are uploaded and analysed.'
          }
          action={
            <Link to="/new-assessment" className="btn-primary">
              <Plus className="h-4 w-4" />
              New assessment
            </Link>
          }
        />
      ) : (
        <div className="card overflow-hidden">
          <div className="card-header">
            <h2 className="card-title">{grouped.length} assessment(s)</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[900px] text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs uppercase tracking-wider text-slate-500">
                  <th className="px-5 py-3 font-semibold">Reference</th>
                  <th className="px-5 py-3 font-semibold">Image</th>
                  <th className="px-5 py-3 font-semibold">Uploaded</th>
                  <th className="px-5 py-3 font-semibold">Severity</th>
                  <th className="px-5 py-3 font-semibold">Flood %</th>
                  <th className="px-5 py-3 font-semibold">Buildings</th>
                  <th className="px-5 py-3 font-semibold">Status</th>
                  <th className="px-5 py-3 text-right font-semibold">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {grouped.map((item) => (
                  <tr key={item.id} className="transition hover:bg-slate-50/70">
                    <td className="px-5 py-3">
                      <p className="font-medium text-navy-900">{item.reference_code}</p>
                      <p className="max-w-[190px] truncate text-xs text-slate-500">{item.original_filename}</p>
                    </td>
                    <td className="px-5 py-3">
                      {item.thumbnail_url ? (
                        <img
                          src={fileUrl(item.thumbnail_url)}
                          alt={item.original_filename}
                          className="h-10 w-14 rounded border border-slate-200 object-cover"
                        />
                      ) : (
                        <span className="text-xs text-slate-400">n/a</span>
                      )}
                    </td>
                    <td className="px-5 py-3 text-xs text-slate-500">
                      {new Date(item.uploaded_at).toLocaleString()}
                    </td>
                    <td className="px-5 py-3">
                      <SeverityBadge severity={item.overall_severity} score={item.severity_score} />
                    </td>
                    <td className="px-5 py-3 text-slate-600">
                      {item.flood_coverage_pct !== null && item.flood_coverage_pct !== undefined
                        ? `${item.flood_coverage_pct}%`
                        : '—'}
                    </td>
                    <td className="px-5 py-3 text-slate-600">
                      {item.buildings_detected}
                      {item.buildings_damaged > 0 && (
                        <span className="ml-1 text-xs text-orange-600">({item.buildings_damaged} dmg)</span>
                      )}
                    </td>
                    <td className="px-5 py-3">
                      <span
                        className={`badge ${
                          item.analysis_status === 'completed'
                            ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200'
                            : item.analysis_status === 'failed'
                              ? 'bg-red-50 text-red-700 ring-1 ring-red-200'
                              : 'bg-sky-50 text-sky-700 ring-1 ring-sky-200'
                        }`}
                      >
                        {item.analysis_status}
                      </span>
                    </td>
                    <td className="px-5 py-3">
                      <div className="flex items-center justify-end gap-2">
                        <Link to={`/results/${item.id}`} className="btn-secondary !px-3 !py-1.5 text-xs">
                          Details
                          <ArrowRight className="h-3 w-3" />
                        </Link>
                        <button
                          type="button"
                          onClick={() => remove(item)}
                          className="btn-ghost !px-2 !py-1.5 text-red-600 hover:bg-red-50"
                          title="Delete assessment"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
