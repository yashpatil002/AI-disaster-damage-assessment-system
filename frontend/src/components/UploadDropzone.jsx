import { useCallback, useRef, useState } from 'react'
import { UploadCloud, Image as ImageIcon, X, AlertCircle } from 'lucide-react'

const ACCEPTED = ['image/jpeg', 'image/jpg', 'image/png', 'image/tiff', 'image/webp', 'image/bmp']
const EXTENSIONS = ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.bmp']
const MAX_MB = 25

export function validateImageFile(file) {
  if (!file) return 'No file selected.'
  const nameOk = EXTENSIONS.some((ext) => file.name.toLowerCase().endsWith(ext))
  if (!nameOk && !ACCEPTED.includes(file.type)) {
    return `Unsupported file type. Allowed formats: ${EXTENSIONS.join(', ')}`
  }
  if (file.size > MAX_MB * 1024 * 1024) {
    return `File is ${(file.size / 1048576).toFixed(1)} MB - the limit is ${MAX_MB} MB.`
  }
  if (file.size === 0) return 'The selected file is empty.'
  return null
}

export default function UploadDropzone({
  onFile,
  file,
  onClear,
  label = 'Drop a flood-affected image here',
  hint = 'JPEG, PNG, TIFF or WEBP up to 25 MB',
  preview = true,
}) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState(null)
  const [localPreview, setLocalPreview] = useState(null)

  const handleFiles = useCallback(
    (files) => {
      const selected = files && files[0]
      if (!selected) return
      const problem = validateImageFile(selected)
      if (problem) {
        setError(problem)
        onClear?.()
        return
      }
      setError(null)
      if (localPreview) URL.revokeObjectURL(localPreview)
      setLocalPreview(URL.createObjectURL(selected))
      onFile(selected)
    },
    [onFile, onClear, localPreview],
  )

  const src = file ? (localPreview ?? null) : null

  return (
    <div>
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          handleFiles(e.dataTransfer.files)
        }}
        className={`relative flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
          dragging
            ? 'border-navy-500 bg-navy-50'
            : 'border-slate-300 bg-slate-50 hover:border-navy-400 hover:bg-slate-100'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept={EXTENSIONS.join(',')}
          className="hidden"
          onChange={(e) => handleFiles(e.target.files)}
        />

        {file && preview && src ? (
          <div className="w-full">
            <div className="relative mx-auto max-h-64 overflow-hidden rounded-lg border border-slate-200 bg-white">
              <img src={src} alt="Selected preview" className="mx-auto max-h-64 w-auto object-contain" />
              <button
                type="button"
                onClick={() => {
                  setLocalPreview(null)
                  onClear?.()
                }}
                className="absolute right-2 top-2 rounded-full bg-navy-900/80 p-1.5 text-white transition hover:bg-red-600"
                aria-label="Remove selected image"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
            <p className="mt-3 truncate text-sm font-medium text-navy-900">{file.name}</p>
            <p className="text-xs text-slate-500">{(file.size / 1048576).toFixed(2)} MB</p>
            <button
              type="button"
              className="btn-secondary mt-3"
              onClick={() => inputRef.current?.click()}
            >
              Choose a different image
            </button>
          </div>
        ) : (
          <>
            <div className="flex h-14 w-14 items-center justify-center rounded-full bg-navy-900 text-white">
              <UploadCloud className="h-7 w-7" />
            </div>
            <p className="mt-4 text-sm font-semibold text-navy-900">{label}</p>
            <p className="mt-1 text-xs text-slate-500">{hint}</p>
            <button
              type="button"
              className="btn-primary mt-5"
              onClick={() => inputRef.current?.click()}
            >
              <ImageIcon className="h-4 w-4" />
              Browse files
            </button>
          </>
        )}
      </div>

      {error && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2.5 text-sm text-red-700">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}
    </div>
  )
}
