import { useEffect, useMemo, useState } from 'react'
import { MapContainer, TileLayer, Marker, Popup, CircleMarker, useMap } from 'react-leaflet'
import { MapPin, Layers, Filter, Info, Crosshair } from 'lucide-react'
import L from 'leaflet'
import { api, fileUrl } from '../services/api'
import SeverityBadge from '../components/SeverityBadge.jsx'
import EmptyState from '../components/EmptyState.jsx'
import Loading from '../components/Loading.jsx'
import { useToast } from '../components/Toast.jsx'

const SEVERITY_COLORS = { Low: '#16a34a', Moderate: '#f59e0b', High: '#ea580c' }
// Keep the map filter aligned with the dashboard: three categories with
// "Severe" grouped under "High".
const SEVERITY_GROUPS = ['Low', 'Moderate', 'High']
const groupSeverity = (severity) => (severity === 'Severe' ? 'High' : severity)

// Leaflet default marker icons are bundled via CDN in the stylesheet; provide a
// small inline icon so markers always render. Each severity group gets its own
// colour so the map is readable at a glance.
const buildMarkerIcon = (color) =>
  L.divIcon({
    className: 'custom-marker',
    html: `<div style="width:26px;height:26px;border-radius:50% 50% 50% 0;transform:rotate(-45deg);
          background:${color};border:2px solid #fff;box-shadow:0 2px 6px rgba(0,0,0,.35)"></div>`,
    iconSize: [26, 26],
    iconAnchor: [13, 26],
    popupAnchor: [0, -24],
  })

const MARKER_ICONS = Object.fromEntries(
  SEVERITY_GROUPS.map((severity) => [severity, buildMarkerIcon(SEVERITY_COLORS[severity])]),
)

const markerIconFor = (severity) => MARKER_ICONS[groupSeverity(severity)] || MARKER_ICONS.High

function Recenter({ events }) {
  const map = useMap()
  useEffect(() => {
    if (events.length === 0) return
    const bounds = L.latLngBounds(events.map((e) => [e.latitude, e.longitude]))
    map.fitBounds(bounds, { padding: [60, 60], maxZoom: 12 })
  }, [events, map])
  return null
}

export default function MapPage() {
  const [events, setEvents] = useState([])
  const [loading, setLoading] = useState(true)
  const [severityFilter, setSeverityFilter] = useState(SEVERITY_GROUPS)
  const [selected, setSelected] = useState(null)
  const toast = useToast()

  const load = async () => {
    setLoading(true)
    try {
      const stats = await api.dashboardStats()
      setEvents(stats.events || [])
    } catch (err) {
      toast.error(`Could not load map data: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const filtered = useMemo(
    () => events.filter((e) => severityFilter.includes(groupSeverity(e.severity))),
    [events, severityFilter],
  )

  const toggle = (s) =>
    setSeverityFilter((prev) => (prev.includes(s) ? prev.filter((x) => x !== s) : [...prev, s]))

  if (loading) return <Loading label="Loading assessment locations…" />

  return (
    <div className="space-y-5">
      <div className="card p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2 text-navy-900">
            <Filter className="h-4 w-4" />
            <span className="text-sm font-semibold">Filter by severity</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {SEVERITY_GROUPS.map((s) => {
              const active = severityFilter.includes(s)
              return (
                <button
                  key={s}
                  type="button"
                  onClick={() => toggle(s)}
                  className={`badge border transition ${
                    active ? 'text-white' : 'bg-white text-slate-600 border-slate-200'
                  }`}
                  style={active ? { background: SEVERITY_COLORS[s], borderColor: SEVERITY_COLORS[s] } : undefined}
                >
                  {s}
                  <span className="opacity-70">
                    ({events.filter((e) => groupSeverity(e.severity) === s).length})
                  </span>
                </button>
              )
            })}
          </div>
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-4 border-t border-slate-100 pt-3 text-xs text-slate-600">
          <span className="font-semibold uppercase tracking-wider text-slate-500">Marker legend</span>
          {SEVERITY_GROUPS.map((s) => (
            <span key={s} className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: SEVERITY_COLORS[s] }} />
              {s}
            </span>
          ))}
        </div>
        <p className="mt-3 flex items-start gap-2 text-xs leading-relaxed text-slate-500">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          Only assessments for which the user supplied coordinates are shown &mdash; the
          system never invents geographic positions. Base map tiles are provided by
          OpenStreetMap. Severe assessments are grouped with High in the severity filter.
        </p>
      </div>

      {events.length === 0 ? (
        <EmptyState
          icon={MapPin}
          title="No georeferenced assessments yet"
          description="Add latitude and longitude when creating a new assessment and the location will appear on this map with its damage severity."
        />
      ) : (
        <div className="card overflow-hidden">
          <div className="card-header">
            <h2 className="card-title">Assessment locations ({filtered.length})</h2>
            <Layers className="h-4 w-4 text-slate-400" />
          </div>
          <div className="h-[560px] w-full">
            <MapContainer
              center={[20, 0]}
              zoom={2}
              scrollWheelZoom
              className="h-full w-full"
              style={{ height: '100%', width: '100%' }}
            >
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <Recenter events={filtered} />
              {filtered.map((e) => (
                <Marker
                  key={e.id}
                  position={[e.latitude, e.longitude]}
                  icon={markerIconFor(e.severity)}
                  eventHandlers={{ click: () => setSelected(e) }}
                >
                  <Popup>
                    <div className="min-w-[190px]">
                      <p className="text-sm font-bold text-navy-900">{e.reference_code}</p>
                      <p className="mb-1.5 text-xs text-slate-500">
                        {e.location_label || `${Number(e.latitude).toFixed(4)}, ${Number(e.longitude).toFixed(4)}`}
                      </p>
                      <div className="mb-2">
                        <span title={e.severity === 'Severe' ? 'Original severity: Severe (grouped under High)' : undefined}>
                          <SeverityBadge severity={groupSeverity(e.severity)} />
                        </span>
                      </div>
                      <ul className="space-y-0.5 text-xs text-slate-600">
                        <li>Flood coverage: {e.flood_coverage_pct ?? 'n/a'} %</li>
                        <li>Buildings detected: {e.buildings_detected ?? 0}</li>
                        <li>{new Date(e.uploaded_at).toLocaleString()}</li>
                      </ul>
                      <a
                        href={`/results/${e.id}`}
                        className="mt-2 inline-block text-xs font-semibold text-navy-700 underline"
                      >
                        View assessment
                      </a>
                    </div>
                  </Popup>
                </Marker>
              ))}
              {selected && (
                <CircleMarker
                  center={[selected.latitude, selected.longitude]}
                  radius={18}
                  pathOptions={{ color: '#0B1F3A', weight: 2, fillOpacity: 0.08 }}
                />
              )}
            </MapContainer>
          </div>
        </div>
      )}

      {events.length > 0 && (
        <div className="card overflow-hidden">
          <div className="card-header">
            <h2 className="card-title">Georeferenced assessments</h2>
            <Crosshair className="h-4 w-4 text-slate-400" />
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[720px] text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs uppercase tracking-wider text-slate-500">
                  <th className="px-5 py-3 font-semibold">Reference</th>
                  <th className="px-5 py-3 font-semibold">Coordinates</th>
                  <th className="px-5 py-3 font-semibold">Location</th>
                  <th className="px-5 py-3 font-semibold">Severity</th>
                  <th className="px-5 py-3 font-semibold">Flood %</th>
                  <th className="px-5 py-3 text-right font-semibold">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filtered.map((e) => (
                  <tr key={e.id} className="transition hover:bg-slate-50/70">
                    <td className="px-5 py-3 font-medium text-navy-900">{e.reference_code}</td>
                    <td className="px-5 py-3 font-mono text-xs text-slate-500">
                      {Number(e.latitude).toFixed(4)}, {Number(e.longitude).toFixed(4)}
                    </td>
                    <td className="px-5 py-3 text-slate-600">{e.location_label || '—'}</td>
                    <td className="px-5 py-3">
                      <span title={e.severity === 'Severe' ? 'Original severity: Severe (grouped under High)' : undefined}>
                        <SeverityBadge severity={groupSeverity(e.severity)} />
                      </span>
                    </td>
                    <td className="px-5 py-3 text-slate-600">{e.flood_coverage_pct ?? '—'}</td>
                    <td className="px-5 py-3 text-right">
                      <a href={`/results/${e.id}`} className="btn-secondary !px-3 !py-1.5 text-xs">
                        View
                      </a>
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
