import { useEffect, useState } from 'react'
import { X, ZoomIn, ZoomOut, Maximize2 } from 'lucide-react'

/**
 * Image viewer with zoom / pan support.
 * Clicking the image opens a full-screen lightbox.
 */
export default function ImageViewer({ src, alt = '', caption, className = '', zoomable = true }) {
  const [open, setOpen] = useState(false)
  const [scale, setScale] = useState(1)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const [dragging, setDragging] = useState(false)
  const [origin, setOrigin] = useState({ x: 0, y: 0 })

  useEffect(() => {
    if (!open) {
      setScale(1)
      setOffset({ x: 0, y: 0 })
    }
  }, [open])

  if (!src) {
    return (
      <div className={`flex items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-xs text-slate-400 ${className}`}>
        Not available
      </div>
    )
  }

  const clampScale = (v) => Math.min(6, Math.max(1, v))

  const onPointerDown = (e) => {
    if (scale <= 1) return
    setDragging(true)
    setOrigin({ x: e.clientX - offset.x, y: e.clientY - offset.y })
  }

  const onPointerMove = (e) => {
    if (!dragging) return
    setOffset({ x: e.clientX - origin.x, y: e.clientY - origin.y })
  }

  return (
    <div className={className}>
      <div className="group relative overflow-hidden rounded-lg border border-slate-200 bg-slate-900/5">
        <img
          src={src}
          alt={alt}
          className="mx-auto max-h-[420px] w-auto cursor-zoom-in object-contain"
          onClick={() => zoomable && setOpen(true)}
        />
        {zoomable && (
          <button
            type="button"
            onClick={() => setOpen(true)}
            className="absolute right-2 top-2 rounded-md bg-navy-900/75 p-1.5 text-white opacity-0 transition hover:bg-navy-800 group-hover:opacity-100"
            aria-label="Open full screen"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
      {caption && <p className="mt-2 text-center text-xs text-slate-500">{caption}</p>}

      {open && (
        <div
          className="fixed inset-0 z-[1100] flex flex-col bg-navy-950/95 backdrop-blur-sm"
          onClick={() => setOpen(false)}
        >
          <div className="flex items-center justify-between px-5 py-4">
            <p className="text-sm font-medium text-white">{caption || alt}</p>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation()
                  setScale((s) => clampScale(s - 0.25))
                }}
                className="rounded-md bg-white/10 p-2 text-white transition hover:bg-white/20"
                aria-label="Zoom out"
              >
                <ZoomOut className="h-4 w-4" />
              </button>
              <span className="w-14 text-center text-xs text-white/80">{Math.round(scale * 100)}%</span>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation()
                  setScale((s) => clampScale(s + 0.25))
                }}
                className="rounded-md bg-white/10 p-2 text-white transition hover:bg-white/20"
                aria-label="Zoom in"
              >
                <ZoomIn className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="rounded-md bg-white/10 p-2 text-white transition hover:bg-white/20"
                aria-label="Close"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>
          <div
            className="flex flex-1 items-center justify-center overflow-hidden p-4"
            onClick={(e) => e.stopPropagation()}
          >
            <img
              src={src}
              alt={alt}
              draggable={false}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={() => setDragging(false)}
              onPointerLeave={() => setDragging(false)}
              style={{
                transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
                cursor: scale > 1 ? 'grab' : 'default',
              }}
              className="max-h-full max-w-full object-contain transition-transform"
            />
          </div>
        </div>
      )}
    </div>
  )
}
