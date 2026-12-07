import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { FileText, Download, FilePlus2, RefreshCw, FolderOpen, AlertTriangle } from 'lucide-react'
import { api, fileUrl } from '../services/api'
import EmptyState from '../components/EmptyState.jsx'
import Loading from '../components/Loading.jsx'
import SeverityBadge from '../components/SeverityBadge.jsx'
import { useToast } from '../components/Toast.jsx'

export default function Reports() {
  const [reports, setReports] = useState([])
  const [assessments, setAssessments] = useState([])
  const [loading, setLoading] = useState(true)
  const [busyId, setBusyId] = useState(null)
  const toast = useToast()

  const load = async () => {
    setLoading(true)
    try {
      const [r, a] = await Promise.all([api.listReports(), api.listAssessments({ limit: 200 })])
      setReports(r)
      setAssessments(a.filter((x) => x.analysis_status === 'completed'))
    } catch (err) {
      toast.error(`Could not load reports: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const generate = async (assessmentId) => {
    setBusyId(assessmentId)
    try {
      const report = await api.generateReport(assessmentId)
      toast.success(`Report ${report.filename} generated.`)
      await load()
      window.open(api.reportDownloadUrl(report.id), '_blank')
    } catch (err) {
      toast.error(`Report generation failed: ${err.message}`)
    } finally {
      setBusyId(null)
    }
  }

  const assessmentById = Object.fromEntries(assessments.map((a) => [a.id, a]))
  const existing = new Set(reports.map((r) => r.id))

  if (loading) return <Loading label="Loading reports…" />

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        {/* generate */}
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Generate a report</h2>
            <FilePlus2 className="h-4 w-4 text-slate-400" />
          </div>
          <div className="p-5">
            {assessments.length === 0 ? (
              <EmptyState
                icon={AlertTriangle}
                title="No completed assessments"
                description="A PDF report can only be produced for an assessment that finished analysing successfully."
                action={
                  <Link to="/new-assessment" className="btn-primary">
                    New assessment
                  </Link>
                }
              />
            ) : (
              <ul className="divide-y divide-slate-100">
                {assessments.map((a) => (
                  <li key={a.id} className="flex items-center gap-4 py-3">
                    {a.thumbnail_url && (
                      <img
                        src={fileUrl(a.thumbnail_url)}
                        alt=""
                        className="h-11 w-14 rounded border border-slate-200 object-cover"
                      />
                    )}
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium text-navy-900">{a.reference_code}</p>
                      <p className="truncate text-xs text-slate-500">{a.original_filename}</p>
                    </div>
                    <SeverityBadge severity={a.overall_severity} />
                    <button
                      type="button"
                      className="btn-primary !px-3 !py-1.5 text-xs"
                      onClick={() => generate(a.id)}
                      disabled={busyId === a.id}
                    >
                      {busyId === a.id ? 'Generating…' : 'Generate PDF'}
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>

        {/* existing */}
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Generated reports ({reports.length})</h2>
            <button type="button" className="btn-ghost !px-2 !py-1 text-xs" onClick={load}>
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
          </div>
          <div className="p-5">
            {reports.length === 0 ? (
              <EmptyState
                icon={FolderOpen}
                title="No reports generated yet"
                description="Generated PDF reports are stored on the server and can be downloaded at any time."
              />
            ) : (
              <ul className="divide-y divide-slate-100">
                {reports.map((r) => {
                  const a = assessmentById[r.assessment_id]
                  return (
                    <li key={r.id} className="flex items-center gap-4 py-3">
                      <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-navy-900 text-white">
                        <FileText className="h-5 w-5" />
                      </span>
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-medium text-navy-900">{r.filename}</p>
                        <p className="text-xs text-slate-500">
                          {new Date(r.generated_at).toLocaleString()} &middot;{' '}
                          {(r.file_size_bytes / 1024).toFixed(0)} KB
                          {a ? ` · ${a.reference_code}` : ''}
                        </p>
                      </div>
                      <a
                        href={api.reportDownloadUrl(r.id)}
                        className="btn-secondary !px-3 !py-1.5 text-xs"
                        download
                      >
                        <Download className="h-3.5 w-3.5" />
                        Download
                      </a>
                    </li>
                  )
                })}
              </ul>
            )}
          </div>
        </div>
      </div>

      <div className="card p-5">
        <h3 className="text-sm font-semibold text-navy-900">What each report contains</h3>
        <ul className="mt-3 grid grid-cols-1 gap-2 text-sm text-slate-600 sm:grid-cols-2 lg:grid-cols-3">
          {[
            'Project title, assessment ID and timestamps',
            'Original uploaded image',
            'AI annotated result and segmentation overlay',
            'Building damage breakdown table',
            'Floodwater coverage percentage',
            'Overall damage severity and score',
            'Detection confidence and uncertainty warnings',
            'Preliminary recommendations',
            'Model & dataset information with measured metrics',
            'Limitations and disclaimer',
          ].map((item) => (
            <li key={item} className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              {item}
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}
