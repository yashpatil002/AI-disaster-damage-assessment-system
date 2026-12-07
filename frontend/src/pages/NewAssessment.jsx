import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { MapPin, PlayCircle, Info, UploadCloud } from 'lucide-react'
import UploadDropzone from '../components/UploadDropzone.jsx'
import { api } from '../services/api'
import { useToast } from '../components/Toast.jsx'
import { Spinner } from '../components/Loading.jsx'

export default function NewAssessment() {
  const [file, setFile] = useState(null)
  const [latitude, setLatitude] = useState('')
  const [longitude, setLongitude] = useState('')
  const [locationLabel, setLocationLabel] = useState('')
  const [uploadPct, setUploadPct] = useState(0)
  const [busy, setBusy] = useState(false)
  const [stage, setStage] = useState('')
  const navigate = useNavigate()
  const toast = useToast()

  const submit = async () => {
    if (!file) {
      toast.warning('Select an image first.')
      return
    }
    const lat = latitude === '' ? null : Number(latitude)
    const lon = longitude === '' ? null : Number(longitude)
    if ((lat === null) !== (lon === null)) {
      toast.warning('Provide both latitude and longitude, or neither.')
      return
    }
    if (lat !== null && (Number.isNaN(lat) || lat < -90 || lat > 90)) {
      toast.warning('Latitude must be between -90 and 90.')
      return
    }
    if (lon !== null && (Number.isNaN(lon) || lon < -180 || lon > 180)) {
      toast.warning('Longitude must be between -180 and 180.')
      return
    }

    setBusy(true)
    try {
      setStage('Uploading image')
      const uploaded = await api.uploadImage(file, setUploadPct)
      setStage('Starting AI analysis')
      await api.analyze(uploaded.assessment_id, {
        latitude: lat,
        longitude: lon,
        location_label: locationLabel || null,
      })
      toast.success('Analysis started. Redirecting to progress view…')
      navigate(`/analysis/${uploaded.assessment_id}`)
    } catch (err) {
      toast.error(`Upload/analysis failed: ${err.message}`)
      setBusy(false)
      setStage('')
    }
  }

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
      <div className="card p-6 xl:col-span-2">
        <div className="mb-5">
          <h2 className="text-base font-semibold text-navy-900">1. Upload a flood-affected image</h2>
          <p className="mt-1 text-sm text-slate-500">
            Upload a drone photograph, satellite image or ground photo of a flood-affected
            area. The image is analysed by the trained segmentation, detection and damage
            classification models.
          </p>
        </div>

        <UploadDropzone
          file={file}
          onFile={setFile}
          onClear={() => setFile(null)}
          label="Drop a flood-affected image here"
        />

        <div className="mt-7">
          <h2 className="text-base font-semibold text-navy-900">
            2. <span className="font-normal text-slate-500">(optional)</span> Geolocation
          </h2>
          <p className="mt-1 text-sm text-slate-500">
            Coordinates are only used to place a marker on the geographical map. The system
            never invents coordinates &mdash; leave blank if unknown.
          </p>

          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="label" htmlFor="lat">
                Latitude
              </label>
              <input
                id="lat"
                type="number"
                step="any"
                min="-90"
                max="90"
                className="input"
                placeholder="e.g. 29.7604"
                value={latitude}
                onChange={(e) => setLatitude(e.target.value)}
              />
            </div>
            <div>
              <label className="label" htmlFor="lon">
                Longitude
              </label>
              <input
                id="lon"
                type="number"
                step="any"
                min="-180"
                max="180"
                className="input"
                placeholder="e.g. -95.3698"
                value={longitude}
                onChange={(e) => setLongitude(e.target.value)}
              />
            </div>
            <div className="sm:col-span-2">
              <label className="label" htmlFor="loc">
                Location label
              </label>
              <input
                id="loc"
                type="text"
                className="input"
                placeholder="e.g. Harris County, Texas - Hurricane Harvey"
                maxLength={255}
                value={locationLabel}
                onChange={(e) => setLocationLabel(e.target.value)}
              />
            </div>
          </div>
        </div>

        <div className="mt-7 flex flex-wrap items-center gap-3 border-t border-slate-200 pt-6">
          <button type="button" className="btn-primary" onClick={submit} disabled={busy}>
            {busy ? <Spinner className="h-4 w-4" /> : <PlayCircle className="h-4 w-4" />}
            {busy ? stage || 'Working…' : 'Run AI damage assessment'}
          </button>
          {uploadPct > 0 && busy && (
            <div className="h-1.5 w-48 overflow-hidden rounded-full bg-slate-200">
              <div
                className="h-full rounded-full bg-navy-700 transition-all"
                style={{ width: `${uploadPct}%` }}
              />
            </div>
          )}
          <p className="text-xs text-slate-400">
            Analysis runs on the server; the page will show live progress.
          </p>
        </div>
      </div>

      <div className="space-y-6">
        <div className="card p-5">
          <div className="flex items-center gap-2 text-navy-900">
            <Info className="h-4 w-4" />
            <h3 className="text-sm font-semibold">What the system measures</h3>
          </div>
          <ul className="mt-3 space-y-2.5 text-sm text-slate-600">
            <li className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              Floodwater segmentation and pixel coverage of the analysed scene.
            </li>
            <li className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              Building detection with bounding boxes and confidence scores.
            </li>
            <li className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              Building damage classes: no damage, minor, major, destroyed.
            </li>
            <li className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              Overall severity score with documented, transparent rules.
            </li>
            <li className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              Segmented overlays, detection plots and a damage heatmap.
            </li>
          </ul>
        </div>

        <div className="card p-5">
          <div className="flex items-center gap-2 text-navy-900">
            <MapPin className="h-4 w-4" />
            <h3 className="text-sm font-semibold">Recommendations</h3>
          </div>
          <p className="mt-2.5 text-sm leading-relaxed text-slate-600">
            For the best results use images that resemble the training distribution:
            overhead imagery of built-up areas affected by flooding. The models were
            trained on Sen1Floods11 Sentinel-2 satellite chips and xBD very-high-resolution
            satellite imagery (with FloodNet UAV imagery as a supplementary source), so very
            different image types will trigger a low-confidence warning.
          </p>
        </div>

        <div className="card p-5">
          <div className="flex items-center gap-2 text-navy-900">
            <UploadCloud className="h-4 w-4" />
            <h3 className="text-sm font-semibold">Accepted formats</h3>
          </div>
          <p className="mt-2.5 text-sm text-slate-600">
            JPEG, PNG, TIFF or WEBP, maximum 25&nbsp;MB, minimum 32x32 pixels.
          </p>
        </div>
      </div>
    </div>
  )
}
