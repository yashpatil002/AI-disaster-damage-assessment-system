import { useMemo, useState } from 'react'
import {
  GitCompare, ArrowRight, AlertTriangle, Droplets, Building2, Info,
  Gauge, ShieldAlert, CheckCircle2,
} from 'lucide-react'
import {
  ResponsiveContainer, PieChart, Pie, Cell, Tooltip, Legend,
} from 'recharts'
import UploadDropzone from '../components/UploadDropzone.jsx'
import ImageViewer from '../components/ImageViewer.jsx'
import { api, fileUrl } from '../services/api'
import { useToast } from '../components/Toast.jsx'
import { Spinner } from '../components/Loading.jsx'
import SeverityBadge, {
  DAMAGE_COLORS,
  DAMAGE_LABELS,
  DAMAGE_ORDER,
} from '../components/SeverityBadge.jsx'

const tooltipStyle = {
  backgroundColor: '#0B1F3A',
  border: 'none',
  borderRadius: '8px',
  color: '#fff',
  fontSize: '12px',
}

const formatValue = (value, pct = false) => {
  if (value === null || value === undefined || value === '') return '—'
  return pct ? `${value}%` : `${value}`
}

const formatDelta = (row) => {
  const { delta, pct, suffix = '' } = row
  if (delta === null || delta === undefined) return '—'
  const sign = delta > 0 ? '+' : ''
  return `${sign}${delta}${pct ? '%' : suffix}`
}

const deltaTone = (row) => {
  const { delta, badWhenUp } = row
  if (delta === null || delta === undefined || delta === 0) return 'text-slate-500'
  if (!badWhenUp) return 'text-slate-600'
  return delta > 0 ? 'text-red-600' : 'text-emerald-600'
}

const diff = (before, after) => {
  if (before === null || before === undefined || after === null || after === undefined) {
    return null
  }
  return Number((after - before).toFixed(2))
}

export default function Compare() {
  const [preFile, setPreFile] = useState(null)
  const [postFile, setPostFile] = useState(null)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const toast = useToast()

  const run = async () => {
    if (!preFile || !postFile) {
      toast.warning('Both a pre-disaster and a post-disaster image are required.')
      return
    }
    setBusy(true)
    setResult(null)
    try {
      const data = await api.compare(preFile, postFile)
      setResult(data)
      toast.success('Comparison complete.')
    } catch (err) {
      toast.error(`Comparison failed: ${err.message}`)
    } finally {
      setBusy(false)
    }
  }

  const post = result?.post || {}
  const pre = result?.pre || {}
  const postStats = post.statistics || {}
  const postFlood = post.flood?.coverage_pct ?? null
  const postSeverity = post.severity || {}
  const preSeverity = pre.severity || {}
  const confidence = post.confidence || {}
  const confidenceRows = [
    { label: 'Detection confidence', hint: 'building detector', value: confidence.detection_mean, color: '#2b5196' },
    { label: 'Damage confidence', hint: 'damage classifier', value: confidence.damage_mean, color: '#f59e0b' },
    { label: 'Segmentation confidence', hint: 'floodwater model', value: confidence.segmentation_mean_water_probability, color: '#0ea5e9' },
  ]
  const postDetections = post.buildings || []
  const uncertaintyNotes = post.uncertainty_notes || []
  const recommendations = post.recommendations || []

  const damageChart = useMemo(() => {
    const stats = result?.post?.statistics
    if (!stats) return []
    return DAMAGE_ORDER.map((key) => ({
      name: DAMAGE_LABELS[key],
      value: stats[key.replace('-', '_')] ?? 0,
      color: DAMAGE_COLORS[key],
    }))
  }, [result])

  const comparisonRows = useMemo(() => {
    if (!result) return []
    const preData = result.pre || {}
    const postData = result.post || {}
    const preStatsData = preData.statistics || {}
    const postStatsData = postData.statistics || {}
    const preFloodValue = preData.flood?.coverage_pct ?? result.pre_flood_coverage_pct ?? null
    const postFloodValue = postData.flood?.coverage_pct ?? null
    const preScore = preData.severity?.score ?? null
    const postScore = postData.severity?.score ?? null
    return [
      {
        key: 'flood',
        label: 'Floodwater coverage',
        before: preFloodValue,
        after: postFloodValue,
        delta: diff(preFloodValue, postFloodValue),
        pct: true,
        badWhenUp: true,
      },
      {
        key: 'buildings',
        label: 'Buildings detected',
        before: result.pre_buildings ?? 0,
        after: result.post_buildings ?? 0,
        delta: result.building_count_change ?? 0,
        badWhenUp: false,
      },
      {
        key: 'damaged',
        label: 'Buildings damaged',
        before: preStatsData.damaged ?? 0,
        after: postStatsData.damaged ?? 0,
        delta: diff(preStatsData.damaged ?? 0, postStatsData.damaged ?? 0),
        badWhenUp: true,
      },
      {
        key: 'destroyed',
        label: 'Buildings destroyed',
        before: preStatsData.destroyed ?? 0,
        after: postStatsData.destroyed ?? 0,
        delta: diff(preStatsData.destroyed ?? 0, postStatsData.destroyed ?? 0),
        badWhenUp: true,
      },
      {
        key: 'score',
        label: 'Severity score',
        before: preScore,
        after: postScore,
        delta: diff(preScore, postScore),
        suffix: ' pts',
        badWhenUp: true,
      },
    ]
  }, [result])

  return (
    <div className="space-y-6">
      <div className="flex items-start gap-3 rounded-xl border border-sky-200 bg-sky-50 px-4 py-3 text-sm text-sky-900">
        <Info className="mt-0.5 h-4 w-4 shrink-0" />
        <p className="leading-relaxed">
          Upload a <strong>pre-disaster</strong> and a <strong>post-disaster</strong> image of
          the <em>same location</em>. The system aligns them by resizing, computes the pixel
          change map, and runs the full damage assessment on the post-disaster scene. The
          comparison is analysed on this page only &mdash; it is not added to the assessment
          history. The system cannot verify that two images depict the same place &mdash; that
          assumption is yours.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-navy-900">Pre-disaster image</h3>
          <p className="mb-4 mt-1 text-xs text-slate-500">The scene before the flood event.</p>
          <UploadDropzone
            file={preFile}
            onFile={setPreFile}
            onClear={() => setPreFile(null)}
            label="Drop the pre-disaster image here"
            hint="JPEG, PNG, TIFF or WEBP up to 25 MB"
          />
        </div>
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-navy-900">Post-disaster image</h3>
          <p className="mb-4 mt-1 text-xs text-slate-500">The scene after the flood event.</p>
          <UploadDropzone
            file={postFile}
            onFile={setPostFile}
            onClear={() => setPostFile(null)}
            label="Drop the post-disaster image here"
            hint="JPEG, PNG, TIFF or WEBP up to 25 MB"
          />
        </div>
      </div>

      <div className="card p-5">
        <button type="button" className="btn-primary" onClick={run} disabled={busy}>
          {busy ? <Spinner className="h-4 w-4" /> : <GitCompare className="h-4 w-4" />}
          {busy ? 'Running comparison…' : 'Run comparison'}
        </button>
      </div>

      {result && (
        <div className="space-y-6 animate-fade-in">
          {/* overview */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div className="card p-5">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Changed pixels</p>
              <p className="mt-1.5 text-2xl font-bold text-navy-900">{result.changed_pixel_pct}%</p>
              <p className="mt-1 text-xs text-slate-500">difference between the two scenes</p>
            </div>
            <div className="card p-5">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Newly flooded area</p>
              <p className="mt-1.5 text-2xl font-bold text-navy-900">{result.newly_flooded_area_pct}%</p>
              <p className="mt-1 text-xs text-slate-500">water present now but absent before</p>
            </div>
            <div className="card p-5">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Buildings</p>
              <p className="mt-1.5 text-2xl font-bold text-navy-900">
                {result.pre_buildings} → {result.post_buildings}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                change: {formatDelta({ delta: result.building_count_change, badWhenUp: false })}
              </p>
            </div>
            <div className="card p-5">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Post-disaster severity</p>
              <div className="mt-2">
                <SeverityBadge severity={postSeverity.level} score={postSeverity.score} />
              </div>
              <p className="mt-1.5 text-xs text-slate-500">
                score {postSeverity.score ?? '—'}/100 · flood coverage {postFlood ?? 0}%
              </p>
            </div>
          </div>

          {/* post-disaster analysis */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Post-disaster damage breakdown</h3>
                <Building2 className="h-4 w-4 text-slate-400" />
              </div>
              <div className="grid grid-cols-1 gap-5 p-5 md:grid-cols-2">
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={damageChart}
                        dataKey="value"
                        nameKey="name"
                        innerRadius={48}
                        outerRadius={82}
                        paddingAngle={3}
                        stroke="none"
                      >
                        {damageChart.map((entry) => (
                          <Cell key={entry.name} fill={entry.color} />
                        ))}
                      </Pie>
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend
                        verticalAlign="bottom"
                        iconType="circle"
                        iconSize={9}
                        wrapperStyle={{ fontSize: '11px' }}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="space-y-2.5">
                  {damageChart.map((entry) => {
                    const total = damageChart.reduce((sum, item) => sum + item.value, 0)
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
              <div className="border-t border-slate-100 px-5 pb-5 pt-4">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Model confidence breakdown
                </p>
                <div className="mt-3 space-y-3">
                  {confidenceRows.map((row) => {
                    const pct = row.value === null || row.value === undefined
                      ? 0
                      : Math.max(0, Math.min(100, row.value * 100))
                    return (
                      <div key={row.label}>
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-medium text-slate-700">
                            {row.label}{' '}
                            <span className="font-normal text-slate-400">· {row.hint}</span>
                          </span>
                          <span className="font-semibold text-navy-900">
                            {row.value === null || row.value === undefined ? 'n/a' : `${pct.toFixed(1)}%`}
                          </span>
                        </div>
                        <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-100">
                          <div className="h-full rounded-full" style={{ width: `${pct}%`, background: row.color }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Post-disaster assessment</h3>
                <Gauge className="h-4 w-4 text-slate-400" />
              </div>
              <div className="space-y-4 p-5">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Flood coverage</p>
                    <p className="mt-1 text-lg font-bold text-navy-900">{postFlood ?? 0}%</p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Buildings</p>
                    <p className="mt-1 text-lg font-bold text-navy-900">{postStats.total_buildings ?? 0}</p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Damaged</p>
                    <p className="mt-1 text-lg font-bold text-navy-900">{postStats.damaged ?? 0}</p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Destroyed</p>
                    <p className="mt-1 text-lg font-bold text-red-600">{postStats.destroyed ?? 0}</p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
                  <span className="inline-flex items-center gap-1.5">
                    <Gauge className="h-3.5 w-3.5" />
                    Model confidence{' '}
                    <strong className="text-navy-900">
                      {confidence.overall !== undefined && confidence.overall !== null
                        ? `${(confidence.overall * 100).toFixed(1)}%`
                        : 'n/a'}
                    </strong>
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <ShieldAlert className="h-3.5 w-3.5" />
                    Severity score{' '}
                    <strong className="text-navy-900">{postSeverity.score ?? '—'}/100</strong>
                  </span>
                </div>

                {uncertaintyNotes.length > 0 && (
                  <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
                    <p className="flex items-center gap-2 font-semibold">
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                      Uncertainty notes
                    </p>
                    <ul className="mt-1.5 list-disc space-y-1 pl-5 leading-relaxed">
                      {uncertaintyNotes.map((note, i) => (
                        <li key={i}>{note}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div>
                  <p className="text-sm font-semibold text-navy-900">Preliminary recommendations</p>
                  <div className="mt-2 space-y-2">
                    {recommendations.length === 0 && (
                      <p className="text-sm text-slate-400">No recommendations available.</p>
                    )}
                    {recommendations.map((rec, i) => (
                      <div key={i} className="flex gap-2 rounded-lg border border-slate-200 bg-slate-50/60 px-3 py-2">
                        <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-navy-600" />
                        <p className="text-xs leading-relaxed text-slate-700">{rec}</p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* before/after deltas */}
          <div className="card overflow-hidden">
            <div className="card-header">
              <h3 className="card-title">Before / after change</h3>
              <span className="text-xs text-slate-400">Pre-disaster vs post-disaster scene</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[620px] text-sm">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs uppercase tracking-wider text-slate-500">
                    <th className="px-5 py-3 font-semibold">Metric</th>
                    <th className="px-5 py-3 font-semibold">Before</th>
                    <th className="px-5 py-3 font-semibold">After</th>
                    <th className="px-5 py-3 font-semibold">Change</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {comparisonRows.map((row) => (
                    <tr key={row.key} className="transition hover:bg-slate-50/70">
                      <td className="px-5 py-3 font-medium text-navy-900">{row.label}</td>
                      <td className="px-5 py-3 text-slate-600">{formatValue(row.before, row.pct)}</td>
                      <td className="px-5 py-3 text-slate-600">{formatValue(row.after, row.pct)}</td>
                      <td className={`px-5 py-3 font-semibold ${deltaTone(row)}`}>{formatDelta(row)}</td>
                    </tr>
                  ))}
                  <tr className="transition hover:bg-slate-50/70">
                    <td className="px-5 py-3 font-medium text-navy-900">Overall severity</td>
                    <td className="px-5 py-3">
                      <SeverityBadge severity={preSeverity.level} score={preSeverity.score} />
                    </td>
                    <td className="px-5 py-3">
                      <SeverityBadge severity={postSeverity.level} score={postSeverity.score} />
                    </td>
                    <td className="px-5 py-3">
                      <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
                        <ArrowRight className="h-3.5 w-3.5" />
                        {preSeverity.level || '—'} → {postSeverity.level || '—'}
                      </span>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {/* comparison images */}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Comparison outputs</h3>
              <span className="text-xs text-slate-400">Click any image to zoom</span>
            </div>
            <div className="grid grid-cols-1 gap-6 p-5 md:grid-cols-2 xl:grid-cols-3">
              <ImageViewer src={fileUrl(result.artifacts?.pre_image)} alt="Pre-disaster image" caption="Pre-disaster image" />
              <ImageViewer src={fileUrl(result.artifacts?.post_image)} alt="Post-disaster image" caption="Post-disaster image" />
              <ImageViewer src={fileUrl(result.artifacts?.change_map)} alt="Change map" caption="Change map (absolute difference)" />
              <ImageViewer src={fileUrl(result.artifacts?.change_overlay)} alt="Change overlay" caption="Change overlay on post-disaster image" />
              <ImageViewer src={fileUrl(result.artifacts?.newly_flooded)} alt="Newly flooded area" caption="Newly flooded area" />
              <ImageViewer src={fileUrl(result.artifacts?.post_segmentation)} alt="Post-disaster segmentation" caption="Post-disaster floodwater segmentation" />
              <ImageViewer src={fileUrl(result.artifacts?.post_annotated)} alt="Post-disaster annotated" caption="Post-disaster annotated result" />
            </div>
          </div>

          {/* detected buildings */}
          {postDetections.length > 0 && (
            <div className="card overflow-hidden">
              <div className="card-header">
                <h3 className="card-title">Detected buildings (post-disaster) — {postDetections.length}</h3>
                <span className="text-xs text-slate-400">Damage category and flood exposure</span>
              </div>
              <div className="max-h-[420px] overflow-auto">
                <table className="w-full min-w-[640px] text-sm">
                  <thead className="sticky top-0 bg-slate-50">
                    <tr className="border-b border-slate-200 text-left text-xs uppercase tracking-wider text-slate-500">
                      <th className="px-5 py-3 font-semibold">#</th>
                      <th className="px-5 py-3 font-semibold">Damage category</th>
                      <th className="px-5 py-3 font-semibold">Confidence</th>
                      <th className="px-5 py-3 font-semibold">Flood exposure</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {postDetections.map((det, i) => (
                      <tr key={det.index ?? i} className="transition hover:bg-slate-50/70">
                        <td className="px-5 py-2.5 text-slate-500">{i + 1}</td>
                        <td className="px-5 py-2.5">
                          <span
                            className="badge border"
                            style={{
                              color: DAMAGE_COLORS[det.damage_category] || '#64748b',
                              borderColor: `${DAMAGE_COLORS[det.damage_category] || '#64748b'}55`,
                              backgroundColor: `${DAMAGE_COLORS[det.damage_category] || '#64748b'}15`,
                            }}
                          >
                            {DAMAGE_LABELS[det.damage_category] || det.damage_category}
                          </span>
                        </td>
                        <td className="px-5 py-2.5 font-medium text-navy-900">
                          {((det.confidence ?? 0) * 100).toFixed(1)}%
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
            </div>
          )}

          {/* notes */}
          <div className="card p-5">
            <h3 className="text-sm font-semibold text-navy-900">Notes &amp; limitations</h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-600">{result.note}</p>
            <div className="mt-4 flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
                <Droplets className="h-3.5 w-3.5" />
                New flooding estimated from the trained segmentation model on both scenes.
              </span>
              <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
                <Building2 className="h-3.5 w-3.5" />
                Building counts come from the trained YOLOv8 detector.
              </span>
              <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
                <AlertTriangle className="h-3.5 w-3.5" />
                No image registration was performed.
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
