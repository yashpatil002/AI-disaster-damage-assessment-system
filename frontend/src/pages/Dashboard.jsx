import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ResponsiveContainer, PieChart, Pie, Cell, Tooltip, Legend,
  BarChart, Bar, XAxis, YAxis, CartesianGrid, AreaChart, Area, LineChart, Line,
} from 'recharts'
import {
  ClipboardList, Image as ImageIcon, Building2, AlertTriangle, Droplets,
  Plus, ArrowRight, Radar, BarChart3, Inbox,
} from 'lucide-react'
import { api, fileUrl } from '../services/api'
import StatCard from '../components/StatCard.jsx'
import SeverityBadge from '../components/SeverityBadge.jsx'
import EmptyState from '../components/EmptyState.jsx'
import Loading from '../components/Loading.jsx'
import { useToast } from '../components/Toast.jsx'

const SEVERITY_COLORS = { Low: '#16a34a', Moderate: '#f59e0b', High: '#ea580c', Severe: '#dc2626' }
const DAMAGE_COLORS = {
  'no-damage': '#16a34a',
  'moderate-damage': '#f59e0b',
  destroyed: '#dc2626',
}
const DAMAGE_LABELS = {
  'no-damage': 'No damage',
  'moderate-damage': 'Moderate',
  destroyed: 'Destroyed',
}

const tooltipStyle = {
  backgroundColor: '#0B1F3A',
  border: 'none',
  borderRadius: '8px',
  color: '#fff',
  fontSize: '12px',
}

export default function Dashboard() {
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(true)
  const toast = useToast()

  const load = async () => {
    setLoading(true)
    try {
      const data = await api.dashboardStats()
      setStats(data)
    } catch (err) {
      toast.error(`Could not load dashboard: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const severityData = useMemo(() => {
    if (!stats) return []
    const dist = stats.severity_distribution || {}
    // The chart uses three categories. "Severe" is merged into "High" so no
    // assessment is dropped from the distribution.
    const merged = {
      Low: dist.Low || 0,
      Moderate: dist.Moderate || 0,
      High: (dist.High || 0) + (dist.Severe || 0),
    }
    return Object.entries(merged)
      .filter(([, value]) => value > 0)
      .map(([name, value]) => ({ name, value, color: SEVERITY_COLORS[name] }))
  }, [stats])

  const severitySummary = useMemo(() => {
    const dist = stats?.severity_distribution || {}
    return {
      low: dist.Low || 0,
      moderate: dist.Moderate || 0,
      high: (dist.High || 0) + (dist.Severe || 0),
    }
  }, [stats])

  const damageData = useMemo(() => {
    if (!stats) return []
    return Object.entries(stats.damage_breakdown || {}).map(([name, value]) => ({
      name: DAMAGE_LABELS[name] || name,
      value,
      color: DAMAGE_COLORS[name],
    }))
  }, [stats])

  const coverageData = useMemo(() => {
    if (!stats) return []
    return (stats.flood_coverage_samples || []).slice(-25).map((s) => ({
      name: s.reference_code?.replace('FDA-', '') || '',
      coverage: s.coverage_pct ?? 0,
      severity: s.severity,
    }))
  }, [stats])

  const trendData = useMemo(() => {
    if (!stats) return []
    return (stats.trend || []).map((t) => ({
      date: t.date.slice(5),
      assessments: t.assessments,
      average_flood_coverage: t.average_flood_coverage,
    }))
  }, [stats])

  if (loading) return <Loading label="Loading dashboard statistics…" />

  if (!stats || !stats.has_data) {
    return (
      <div className="space-y-6">
        <EmptyState
          icon={Inbox}
          title="No assessments recorded yet"
          description="The dashboard is populated entirely from the assessment database. Upload your first flood-affected image to generate live statistics, charts and maps."
          action={
            <Link to="/new-assessment" className="btn-primary">
              <Plus className="h-4 w-4" />
              Create first assessment
            </Link>
          }
        />
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* summary cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-6">
        <StatCard
          icon={ClipboardList}
          label="Total assessments"
          value={stats.total_assessments}
          sub={`${stats.completed_assessments} completed`}
        />
        <StatCard
          icon={ImageIcon}
          label="Images analysed"
          value={stats.total_images_analysed}
          accent="slate"
        />
        <StatCard
          icon={Building2}
          label="Buildings detected"
          value={stats.total_buildings_detected}
          accent="navy"
        />
        <StatCard
          icon={AlertTriangle}
          label="Damaged buildings"
          value={stats.total_damaged_buildings}
          accent="amber"
          sub={`${stats.total_destroyed_buildings} destroyed`}
        />
        <StatCard
          icon={Droplets}
          label="Avg. flood coverage"
          value={`${stats.average_flood_coverage}%`}
          accent="navy"
        />
        <StatCard
          icon={Radar}
          label="Severity spread"
          value={`${severitySummary.high} high`}
          accent="red"
          sub={`${severitySummary.moderate} moderate · ${severitySummary.low} low`}
        />
      </div>

      {/* charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Damage severity distribution</h2>
            <BarChart3 className="h-4 w-4 text-slate-400" />
          </div>
          <div className="p-4">
            {severityData.length === 0 ? (
              <p className="py-10 text-center text-sm text-slate-400">No completed assessments.</p>
            ) : (
              <>
                <ResponsiveContainer width="100%" height={240}>
                  <PieChart>
                    <Pie
                      data={severityData}
                      dataKey="value"
                      nameKey="name"
                      innerRadius={55}
                      outerRadius={90}
                      paddingAngle={3}
                      stroke="none"
                    >
                      {severityData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend
                      verticalAlign="bottom"
                      iconType="circle"
                      iconSize={9}
                      wrapperStyle={{ fontSize: '12px' }}
                    />
                  </PieChart>
                </ResponsiveContainer>
                <p className="mt-1 text-center text-[11px] text-slate-400">
                  Severe assessments are grouped with High.
                </p>
              </>
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Building damage breakdown</h2>
            <Building2 className="h-4 w-4 text-slate-400" />
          </div>
          <div className="p-4">
            {damageData.every((d) => d.value === 0) ? (
              <p className="py-10 text-center text-sm text-slate-400">No buildings detected yet.</p>
            ) : (
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={damageData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={tooltipStyle} cursor={{ fill: '#F1F5F9' }} />
                  <Bar dataKey="value" name="Buildings" radius={[5, 5, 0, 0]}>
                    {damageData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Flood coverage per assessment</h2>
            <Droplets className="h-4 w-4 text-slate-400" />
          </div>
          <div className="p-4">
            {coverageData.length === 0 ? (
              <p className="py-10 text-center text-sm text-slate-400">No coverage data yet.</p>
            ) : (
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={coverageData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 9, fill: '#64748B' }} axisLine={false} tickLine={false} />
                  <YAxis tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} unit="%" />
                  <Tooltip contentStyle={tooltipStyle} cursor={{ fill: '#F1F5F9' }} />
                  <Bar dataKey="coverage" name="Flood coverage %" fill="#2b5196" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      {/* trend */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Historical assessment trend</h2>
          <span className="text-xs text-slate-400">Assessments and average flood coverage per day</span>
        </div>
        <div className="p-4">
          {trendData.length === 0 ? (
            <p className="py-10 text-center text-sm text-slate-400">Not enough history yet.</p>
          ) : (
            <ResponsiveContainer width="100%" height={260}>
              <AreaChart data={trendData} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
                <defs>
                  <linearGradient id="gradTrend" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#3969b2" stopOpacity={0.45} />
                    <stop offset="100%" stopColor="#3969b2" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} />
                <YAxis yAxisId="left" allowDecimals={false} tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} />
                <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} unit="%" />
                <Tooltip contentStyle={tooltipStyle} />
                <Area yAxisId="left" type="monotone" dataKey="assessments" name="Assessments" stroke="#2b5196" strokeWidth={2} fill="url(#gradTrend)" />
                <Line yAxisId="right" type="monotone" dataKey="average_flood_coverage" name="Avg flood %" stroke="#f59e0b" strokeWidth={2} dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      {/* recent activity */}
      <div className="card overflow-hidden">
        <div className="card-header">
          <h2 className="card-title">Recent activity</h2>
          <Link to="/history" className="btn-ghost text-xs">
            View all
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
        {stats.recent.length === 0 ? (
          <p className="px-5 py-10 text-center text-sm text-slate-400">No assessments yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[720px] text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs uppercase tracking-wider text-slate-500">
                  <th className="px-5 py-3 font-semibold">Assessment</th>
                  <th className="px-5 py-3 font-semibold">Image</th>
                  <th className="px-5 py-3 font-semibold">Date</th>
                  <th className="px-5 py-3 font-semibold">Severity</th>
                  <th className="px-5 py-3 font-semibold">Status</th>
                  <th className="px-5 py-3 text-right font-semibold">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {stats.recent.map((item) => (
                  <tr key={item.id} className="transition hover:bg-slate-50/70">
                    <td className="px-5 py-3">
                      <p className="font-medium text-navy-900">{item.reference_code}</p>
                      <p className="max-w-[220px] truncate text-xs text-slate-500">{item.original_filename}</p>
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
                    <td className="px-5 py-3 text-right">
                      <Link to={`/results/${item.id}`} className="btn-secondary !px-3 !py-1.5 text-xs">
                        View details
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
