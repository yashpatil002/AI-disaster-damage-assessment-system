import { useEffect, useMemo, useState } from 'react'
import { Link, useParams, useNavigate } from 'react-router-dom'
import {
  Download, Trash2, Droplets, Building2, AlertTriangle, ShieldAlert, Gauge,
  FileText, ArrowLeft, Info, CheckCircle2, TriangleAlert, RefreshCw, MapPin,
} from 'lucide-react'
import {
  ResponsiveContainer, PieChart, Pie, Cell, Tooltip, Legend, BarChart, Bar,
  XAxis, YAxis, CartesianGrid,
} from 'recharts'
import { api, fileUrl } from '../services/api'
import SeverityBadge, {
  DAMAGE_COLORS,
  DAMAGE_LABELS,
  DAMAGE_ORDER,
} from '../components/SeverityBadge.jsx'
import ImageViewer from '../components/ImageViewer.jsx'
import StatCard from '../components/StatCard.jsx'
import Loading from '../components/Loading.jsx'
import EmptyState from '../components/EmptyState.jsx'
import { useToast } from '../components/Toast.jsx'

const tooltipStyle = {
  backgroundColor: '#0B1F3A',
  border: 'none',
  borderRadius: '8px',
  color: '#fff',
  fontSize: '12px',
}

export default function AssessmentResults() {
  const { id } = useParams()
  const navigate = useNavigate()
  const toast = useToast()
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [reportBusy, setReportBusy] = useState(false)

  const load = async () => {
    if (!id) return
    setLoading(true)
    try {
      const res = await api.getAssessment(id)
      setData(res)
      setError(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])

  const damageChart = useMemo(() => {
    if (!data?.statistics) return []
    return DAMAGE_ORDER.map((key) => ({
      name: DAMAGE_LABELS[key],
      value: data.statistics[key.replace('-', '_')] ?? 0,
      color: DAMAGE_COLORS[key],
    }))
  }, [data])

  const generateReport = async () => {
    setReportBusy(true)
    try {
      const report = await api.generateReport(id)
      toast.success('PDF report generated.')
      window.open(api.reportDownloadUrl(report.id), '_blank')
    } catch (err) {
      toast.error(`Could not generate report: ${err.message}`)
    } finally {
      setReportBusy(false)
    }
  }

  const remove = async () => {
    if (!window.confirm('Delete this assessment, its detections and generated files? This cannot be undone.')) return
    try {
      await api.deleteAssessment(id)
      toast.success('Assessment deleted.')
      navigate('/history')
    } catch (err) {
      toast.error(`Delete failed: ${err.message}`)
    }
  }

  const reanalyze = async () => {
    try {
      await api.analyze(Number(id))
      toast.info('Re-analysis started.')
      navigate(`/analysis/${id}`)
    } catch (err) {
      toast.error(err.message)
    }
  }

  if (loading) return <Loading label="Loading assessment…" />

  if (error) {
    return (
      <EmptyState
        icon={TriangleAlert}
        title="Assessment not available"
        description={error}
        action={
          <Link to="/history" className="btn-primary">
            Back to history
          </Link>
        }
      />
    )
  }

  if (!data) return null

  const artifacts = data.artifacts || {}
  const stats = data.statistics || {}
  const completed = data.analysis_status === 'completed'

  return (
    <div className="space-y-6">
      {/* header */}
      <div className="card p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <Link to="/history" className="mb-2 inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-navy-800">
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to history
            </Link>
            <h2 className="flex flex-wrap items-center gap-3 text-lg font-semibold text-navy-900">
              {data.reference_code}
              <SeverityBadge severity={data.overall_severity} score={data.severity_score} />
              <span
                className={`badge ${
                  completed
                    ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200'
                    : data.analysis_status === 'failed'
                      ? 'bg-red-50 text-red-700 ring-1 ring-red-200'
                      : 'bg-sky-50 text-sky-700 ring-1 ring-sky-200'
                }`}
              >
                {data.analysis_status}
              </span>
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              {data.original_filename} &middot; uploaded{' '}
              {new Date(data.uploaded_at).toLocaleString()}
              {data.image_width ? ` · ${data.image_width}×${data.image_height} px` : ''}
            </p>
            {data.latitude !== null && data.latitude !== undefined && (
              <p className="mt-1 inline-flex items-center gap-1.5 text-xs text-slate-500">
                <MapPin className="h-3.5 w-3.5" />
                {Number(data.latitude).toFixed(5)}, {Number(data.longitude).toFixed(5)}
                {data.location_label ? ` — ${data.location_label}` : ''}
              </p>
            )}
          </div>

          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-secondary" onClick={reanalyze}>
              <RefreshCw className="h-4 w-4" />
              Re-analyse
            </button>
            <button
              type="button"
              className="btn-primary"
              onClick={generateReport}
              disabled={!completed || reportBusy}
              title={completed ? 'Generate and open the PDF report' : 'Only completed assessments can be reported'}
            >
              <FileText className="h-4 w-4" />
              {reportBusy ? 'Generating…' : 'PDF report'}
            </button>
            <button type="button" className="btn-danger" onClick={remove}>
              <Trash2 className="h-4 w-4" />
              Delete
            </button>
          </div>
        </div>
      </div>

      {data.analysis_status === 'failed' && (
        <div className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <p className="font-semibold">Analysis failed</p>
            <p className="mt-0.5">{data.error_message}</p>
          </div>
        </div>
      )}

      {completed && (
        <>
          {/* summary */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              icon={Droplets}
              label="Flood coverage"
              value={`${data.flood_coverage_pct ?? 0}%`}
              sub="of valid analysed pixels"
              accent="navy"
            />
            <StatCard
              icon={Building2}
              label="Buildings detected"
              value={data.buildings_detected}
              sub={`${data.buildings_damaged} damaged`}
              accent="slate"
            />
            <StatCard
              icon={ShieldAlert}
              label="Buildings destroyed"
              value={data.buildings_destroyed}
              accent="red"
            />
            <StatCard
              icon={Gauge}
              label="Model confidence"
              value={data.model_confidence !== null ? `${(data.model_confidence * 100).toFixed(1)}%` : 'n/a'}
              sub="mean of detector & classifier"
              accent="emerald"
            />
          </div>

          {/* uncertainty */}
          {data.uncertainty_note && (
            <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
              <Info className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <p className="font-semibold">Uncertainty warning</p>
                <p className="mt-0.5 leading-relaxed">{data.uncertainty_note}</p>
              </div>
            </div>
          )}

          {/* visual results */}
          <div className="card">
            <div className="card-header">
              <h2 className="card-title">Visual results</h2>
              <span className="text-xs text-slate-400">Click any image to zoom</span>
            </div>
            <div className="grid grid-cols-1 gap-6 p-5 md:grid-cols-2 xl:grid-cols-3">
              <div>
                <ImageViewer src={fileUrl(artifacts.original)} alt="Original uploaded image" caption="1 · Original uploaded image" />
              </div>
              <div>
                <ImageViewer src={fileUrl(artifacts.segmentation)} alt="Floodwater segmentation" caption="2 · Floodwater segmentation overlay" />
              </div>
              <div>
                <ImageViewer src={fileUrl(artifacts.detection)} alt="Building detection" caption="3 · Building detection &amp; damage class" />
              </div>
              <div>
                <ImageViewer src={fileUrl(artifacts.annotated)} alt="Final annotated image" caption="4 · Final annotated image" />
              </div>
              <div>
                <ImageViewer src={fileUrl(artifacts.heatmap)} alt="Damage heatmap" caption="5 · Damage severity heatmap" />
              </div>
              <div>
                <ImageViewer src={fileUrl(artifacts.mask)} alt="Binary flood mask" caption="6 · Binary floodwater mask" />
              </div>
            </div>
            <div className="flex flex-wrap gap-3 border-t border-slate-200 px-5 py-4">
              {[
                ['Original', artifacts.original],
                ['Segmentation', artifacts.segmentation],
                ['Detection', artifacts.detection],
                ['Annotated', artifacts.annotated],
                ['Heatmap', artifacts.heatmap],
                ['Mask', artifacts.mask],
              ]
                .filter(([, url]) => url)
                .map(([label, url]) => (
                  <a key={label} href={fileUrl(url)} download className="btn-secondary !px-3 !py-1.5 text-xs">
                    <Download className="h-3.5 w-3.5" />
                    {label}
                  </a>
                ))}
            </div>
          </div>

          {/* model explanations */}
          {(data.explanations || []).length > 0 && (
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">Model explanations (Grad-CAM)</h2>
                <span className="text-xs text-slate-400">
                  Which parts of the building drove the damage prediction
                </span>
              </div>
              <div className="grid grid-cols-1 gap-5 p-5 sm:grid-cols-2 xl:grid-cols-3">
                {data.explanations.map((ex, i) => (
                  <div key={i} className="rounded-lg border border-slate-200 p-3">
                    <ImageViewer
                      src={fileUrl(ex.url || ex.path)}
                      alt={`Grad-CAM for building ${ex.detection_index}`}
                      caption={`Building ${(ex.detection_index ?? i) + 1} - ${DAMAGE_LABELS[ex.damage_category] || ex.damage_category} (${((ex.confidence ?? 0) * 100).toFixed(0)}%)`}
                    />
                    <p className="mt-2 text-center text-[11px] leading-relaxed text-slate-500">
                      Warm colours mark the regions that most influenced the classifier.
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* damage breakdown */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">Building damage breakdown</h2>
                <Building2 className="h-4 w-4 text-slate-400" />
              </div>
              <div className="grid grid-cols-1 gap-5 p-5 md:grid-cols-2">
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie data={damageChart} dataKey="value" nameKey="name" innerRadius={48} outerRadius={82} paddingAngle={3} stroke="none">
                        {damageChart.map((e) => (
                          <Cell key={e.name} fill={e.color} />
                        ))}
                      </Pie>
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend verticalAlign="bottom" iconType="circle" iconSize={9} wrapperStyle={{ fontSize: '11px' }} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="space-y-2.5">
                  {damageChart.map((entry) => {
                    const total = damageChart.reduce((a, b) => a + b.value, 0)
                    const pct = total ? (entry.value / total) * 100 : 0
                    return (
                      <div key={entry.name}>
                        <div className="flex items-center justify-between text-xs">
                          <span className="flex items-center gap-2 font-medium text-slate-700">
                            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: entry.color }} />
                            {entry.name}
                          </span>
                          <span className="font-semibold text-navy-900">
                            {entry.value} <span className="font-normal text-slate-400">({pct.toFixed(0)}%)</span>
                          </span>
                        </div>
                        <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-100">
                          <div className="h-full rounded-full" style={{ width: `${pct}%`, background: entry.color }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h2 className="card-title">Damage confidence per building</h2>
                <Gauge className="h-4 w-4 text-slate-400" />
              </div>
              <div className="p-5">
                {(data.detections || []).length === 0 ? (
                  <p className="py-8 text-center text-sm text-slate-400">
                    No buildings were detected in this scene.
                  </p>
                ) : (
                  <ResponsiveContainer width="100%" height={230}>
                    <BarChart data={data.detections.slice(0, 30)} margin={{ top: 4, right: 8, left: -22, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                      <XAxis dataKey="id" tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                      <Tooltip contentStyle={tooltipStyle} cursor={{ fill: '#F1F5F9' }} />
                      <Bar dataKey="confidence" name="Damage confidence" fill="#2b5196" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          </div>

          {/* detections table */}
          <div className="card overflow-hidden">
            <div className="card-header">
              <h2 className="card-title">Detected buildings ({data.detections.length})</h2>
              <span className="text-xs text-slate-400">xBD damage categories</span>
            </div>
            {data.detections.length === 0 ? (
              <p className="px-5 py-10 text-center text-sm text-slate-400">
                No buildings were detected in this scene.
              </p>
            ) : (
              <div className="max-h-[420px] overflow-auto">
                <table className="w-full min-w-[640px] text-sm">
                  <thead className="sticky top-0 bg-slate-50">
                    <tr className="border-b border-slate-200 text-left text-xs uppercase tracking-wider text-slate-500">
                      <th className="px-5 py-3 font-semibold">#</th>
                      <th className="px-5 py-3 font-semibold">Damage category</th>
                      <th className="px-5 py-3 font-semibold">Confidence</th>
                      <th className="px-5 py-3 font-semibold">Bounding box (px)</th>
                      <th className="px-5 py-3 font-semibold">Flood exposure</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.detections.map((det, i) => (
                      <tr key={det.id ?? i} className="transition hover:bg-slate-50/70">
                        <td className="px-5 py-2.5 text-slate-500">{i + 1}</td>
                        <td className="px-5 py-2.5">
                          <span
                            className="badge border"
                            style={{
                              color: DAMAGE_COLORS[det.damage_category],
                              borderColor: `${DAMAGE_COLORS[det.damage_category]}55`,
                              backgroundColor: `${DAMAGE_COLORS[det.damage_category]}15`,
                            }}
                          >
                            {DAMAGE_LABELS[det.damage_category] || det.damage_category}
                          </span>
                        </td>
                        <td className="px-5 py-2.5 font-medium text-navy-900">
                          {((det.confidence ?? 0) * 100).toFixed(1)}%
                        </td>
                        <td className="px-5 py-2.5 font-mono text-xs text-slate-500">
                          {Math.round(det.x_min)}, {Math.round(det.y_min)} → {Math.round(det.x_max)},{' '}
                          {Math.round(det.y_max)}
                        </td>
                        <td className="px-5 py-2.5">
                          {det.flooded ? (
                            <span className="badge bg-sky-50 text-sky-700 ring-1 ring-sky-200">
                              {((det.flood_exposure ?? 0) * 100).toFixed(0)}% in water
                            </span>
                          ) : (
                            <span className="text-xs text-slate-400">—</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* recommendations */}
          <div className="card">
            <div className="card-header">
              <h2 className="card-title">Preliminary recommendations</h2>
              <AlertTriangle className="h-4 w-4 text-slate-400" />
            </div>
            <div className="space-y-3 p-5">
              {(data.recommendations || []).map((rec, i) => (
                <div key={i} className="flex gap-3 rounded-lg border border-slate-200 bg-slate-50/60 px-4 py-3">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-navy-600" />
                  <p className="text-sm leading-relaxed text-slate-700">{rec}</p>
                </div>
              ))}
              {(!data.recommendations || data.recommendations.length === 0) && (
                <p className="py-6 text-center text-sm text-slate-400">No recommendations available.</p>
              )}
            </div>
          </div>

          {/* model info */}
          {data.model_info && Object.keys(data.model_info).length > 0 && (
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">Models &amp; evaluation metrics</h2>
                <Info className="h-4 w-4 text-slate-400" />
              </div>
              <div className="grid grid-cols-1 gap-4 p-5 md:grid-cols-3">
                {Object.entries(data.model_info)
                  .filter(([, v]) => v && typeof v === 'object' && v.name)
                  .map(([key, info]) => (
                    <div key={key} className="rounded-lg border border-slate-200 p-4">
                      <p className="text-sm font-semibold text-navy-900">{info.name}</p>
                      <p className="mt-0.5 text-xs text-slate-500">{info.task}</p>
                      <p className="mt-2 text-xs text-slate-500">{info.framework}</p>
                      {info.evaluation?.test_metrics && (
                        <dl className="mt-3 space-y-1 border-t border-slate-100 pt-3 text-xs">
                          {Object.entries(info.evaluation.test_metrics)
                            .filter(([, v]) => typeof v === 'number')
                            .map(([k, v]) => (
                              <div key={k} className="flex justify-between gap-2">
                                <dt className="text-slate-500">{k.replace(/_/g, ' ')}</dt>
                                <dd className="font-semibold text-navy-900">{v}</dd>
                              </div>
                            ))}
                        </dl>
                      )}
                    </div>
                  ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
