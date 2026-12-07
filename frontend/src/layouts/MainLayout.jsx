import { useEffect, useState } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import Sidebar from './Sidebar.jsx'
import Topbar from './Topbar.jsx'
import { ToastProvider } from '../components/Toast.jsx'

const PAGE_META = {
  '/': { title: 'Disaster Management Dashboard', subtitle: 'Live overview of flood damage assessments' },
  '/new-assessment': { title: 'New Assessment', subtitle: 'Upload an image of a flood-affected area' },
  '/results': { title: 'Image Analysis', subtitle: 'Segmentation, detection and damage classification results' },
  '/compare': { title: 'Before / After Comparison', subtitle: 'Compare pre-disaster and post-disaster imagery' },
  '/map': { title: 'Geographical Map', subtitle: 'Spatial distribution of recorded assessments' },
  '/history': { title: 'Assessment History', subtitle: 'Every assessment recorded in the database' },
  '/reports': { title: 'PDF Reports', subtitle: 'Generate and download professional assessment reports' },
  '/about': { title: 'About the Project', subtitle: 'Models, datasets, methodology and limitations' },
}

export default function MainLayout() {
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()

  useEffect(() => {
    setMobileOpen(false)
    window.scrollTo({ top: 0, behavior: 'instant' })
  }, [location.pathname])

  const meta = PAGE_META[location.pathname] || {
    title: 'Flood Damage Assessment',
    subtitle: '',
  }

  return (
    <ToastProvider>
      <div className="min-h-screen bg-slate-100">
        <Sidebar
          collapsed={collapsed}
          onToggle={() => setCollapsed((c) => !c)}
          mobileOpen={mobileOpen}
          onCloseMobile={() => setMobileOpen(false)}
        />
        <div
          className={`flex min-h-screen flex-col transition-all duration-300 ${
            collapsed ? 'lg:pl-[76px]' : 'lg:pl-[264px]'
          }`}
        >
          <Topbar
            onOpenMobile={() => setMobileOpen(true)}
            title={meta.title}
            subtitle={meta.subtitle}
          />
          <main className="flex-1 px-4 py-6 sm:px-6 lg:px-8">
            <div className="mx-auto w-full max-w-[1400px] animate-fade-in">
              <Outlet />
            </div>
          </main>
          <footer className="border-t border-slate-200 bg-white px-6 py-4 text-center text-xs text-slate-400">
            AI-Based Flood Disaster Damage Assessment System &mdash; academic project.
            Automated outputs are preliminary decision support, not certified emergency
            instructions.
          </footer>
        </div>
      </div>
    </ToastProvider>
  )
}
