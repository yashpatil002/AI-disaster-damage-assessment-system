import { NavLink } from 'react-router-dom'
import {
  LayoutDashboard, UploadCloud, BarChart3, Map as MapIcon, History,
  FileText, GitCompare, Info, Waves, PanelLeftClose, PanelLeftOpen,
} from 'lucide-react'

const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/new-assessment', label: 'New Assessment', icon: UploadCloud },
  { to: '/results', label: 'Analysis Results', icon: BarChart3 },
  { to: '/compare', label: 'Before / After', icon: GitCompare },
  { to: '/map', label: 'Geographical Map', icon: MapIcon },
  { to: '/history', label: 'Assessment History', icon: History },
  { to: '/reports', label: 'Reports', icon: FileText },
  { to: '/about', label: 'About the Project', icon: Info },
]

export default function Sidebar({ collapsed, onToggle, mobileOpen, onCloseMobile }) {
  const linkClass = ({ isActive }) =>
    `group flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-all duration-200 ${
      isActive
        ? 'bg-navy-800/90 text-white shadow-sm'
        : 'text-navy-200/80 hover:bg-navy-800/50 hover:text-white'
    }`

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-navy-950/60 backdrop-blur-sm lg:hidden"
          onClick={onCloseMobile}
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex flex-col bg-navy-900 transition-all duration-300 lg:translate-x-0 ${
          collapsed ? 'lg:w-[76px]' : 'lg:w-[264px]'
        } ${mobileOpen ? 'w-[264px] translate-x-0' : 'w-[264px] -translate-x-full'}`}
      >
        {/* brand */}
        <div className="flex h-16 items-center gap-3 border-b border-white/10 px-4">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-sky-400 to-navy-500">
            <Waves className="h-5 w-5 text-white" />
          </div>
          {!collapsed && (
            <div className="min-w-0">
              <p className="truncate text-sm font-bold leading-tight text-white">Flood Damage</p>
              <p className="truncate text-[11px] font-medium text-navy-300">Assessment System</p>
            </div>
          )}
        </div>

        {/* navigation */}
        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={linkClass}
              title={collapsed ? label : undefined}
              onClick={onCloseMobile}
            >
              <Icon className="h-[18px] w-[18px] shrink-0" />
              {!collapsed && <span className="truncate">{label}</span>}
            </NavLink>
          ))}
        </nav>

        {/* footer */}
        <div className="border-t border-white/10 p-3">
          <button
            type="button"
            onClick={onToggle}
            className="hidden w-full items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium text-navy-200/80 transition hover:bg-navy-800/50 hover:text-white lg:flex"
          >
            {collapsed ? (
              <PanelLeftOpen className="h-[18px] w-[18px]" />
            ) : (
              <>
                <PanelLeftClose className="h-[18px] w-[18px]" />
                <span>Collapse</span>
              </>
            )}
          </button>
          {!collapsed && (
            <p className="px-1 pt-3 text-[10px] leading-relaxed text-navy-400">
              Preliminary AI-assisted decision support. Always corroborate with field
              verification.
            </p>
          )}
        </div>
      </aside>
    </>
  )
}
