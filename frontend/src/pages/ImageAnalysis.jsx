import { useEffect, useRef, useState } from 'react'
import { Link, useParams, useNavigate } from 'react-router-dom'
import { CheckCircle2, Loader2, AlertTriangle, ArrowRight, RefreshCw } from 'lucide-react'
import { api } from '../services/api'
import Loading from '../components/Loading.jsx'
import EmptyState from '../components/EmptyState.jsx'
import { useToast } from '../components/Toast.jsx'
import usePolling from '../hooks/usePolling.js'

const STAGES = [
  { key: 'upload', label: 'Image validated and stored' },
  { key: 'segment', label: 'Floodwater segmentation (U-Net)' },
  { key: 'detect', label: 'Building detection (YOLOv8n)' },
  { key: 'classify', label: 'Damage classification (ResNet-18)' },
  { key: 'stats', label: 'Damage statistics & severity scoring' },
  { key: 'render', label: 'Annotated imagery & heatmap' },
  { key: 'save', label: 'Saving results to the database' },
]

const STATUS_STAGE = {
  uploaded: 0,
  processing: 3,
  completed: 7,
  failed: 7,
}

export default function ImageAnalysis() {
  const { id } = useParams()
  const navigate = useNavigate()
  const toast = useToast()
  const [assessment, setAssessment] = useState(null)
  const [error, setError] = useState(null)
  const redirected = useRef(false)

  const poll = async () => {
    if (!id) return
    try {
      const data = await api.getAssessment(id)
      setAssessment(data)
      setError(null)
      if (data.analysis_status === 'completed' && !redirected.current) {
        redirected.current = true
        toast.success('Analysis completed.')
        navigate(`/results/${id}`, { replace: true })
      }
      if (data.analysis_status === 'failed') {
        setError(data.error_message || 'The analysis failed.')
      }
    } catch (err) {
      setError(err.message)
    }
  }

  const status = assessment?.analysis_status
  usePolling(poll, 1200, Boolean(id) && status !== 'completed' && status !== 'failed')

  useEffect(() => {
    if (id) {
      redirected.current = false
      poll()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])

  if (!id) {
    return (
      <EmptyState
        title="Select an assessment to analyse"
        description="Open an existing assessment from the history page, or create a new one."
        action={
          <Link to="/history" className="btn-primary">
            Browse assessments
          </Link>
        }
      />
    )
  }

  if (error) {
    return (
      <div className="mx-auto max-w-2xl">
        <EmptyState
          icon={AlertTriangle}
          title="Analysis failed"
          description={error}
          action={
            <div className="flex gap-3">
              <button type="button" className="btn-secondary" onClick={() => navigate('/history')}>
                Back to history
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={async () => {
                  setError(null)
                  try {
                    await api.analyze(Number(id))
                    toast.info('Analysis restarted.')
                    window.location.reload()
                  } catch (e) {
                    toast.error(e.message)
                  }
                }}
              >
                <RefreshCw className="h-4 w-4" />
                Retry analysis
              </button>
            </div>
          }
        />
      </div>
    )
  }

  if (!assessment) return <Loading label="Loading analysis status…" />

  const currentStatus = assessment.analysis_status
  const stageIndex = STATUS_STAGE[currentStatus] ?? 0
  const progress = assessment.progress ?? 0

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="card p-6">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-navy-900">
              Analysing {assessment.original_filename}
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Reference <span className="font-mono font-medium text-navy-700">{assessment.reference_code}</span>
            </p>
          </div>
          <span className="badge bg-sky-50 text-sky-700 ring-1 ring-sky-200">
            {currentStatus}
          </span>
        </div>

        <div className="mt-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>{currentStatus === 'completed' ? 'Completed' : 'Running AI models…'}</span>
            <span>{progress}%</span>
          </div>
          <div className="mt-2 h-2.5 overflow-hidden rounded-full bg-slate-200">
            <div
              className="h-full rounded-full bg-gradient-to-r from-navy-700 to-sky-500 transition-all duration-500"
              style={{ width: `${Math.max(4, progress)}%` }}
            />
          </div>
        </div>

        <ol className="mt-6 space-y-2.5">
          {STAGES.map((stage, index) => {
            const done = currentStatus === 'completed' || index < stageIndex
            const active = currentStatus === 'processing' && index === stageIndex
            return (
              <li key={stage.key} className="flex items-center gap-3 text-sm">
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border">
                  {done ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  ) : active ? (
                    <Loader2 className="h-4 w-4 animate-spin text-navy-600" />
                  ) : (
                    <span className="h-1.5 w-1.5 rounded-full bg-slate-300" />
                  )}
                </span>
                <span className={done ? 'text-navy-900' : active ? 'font-medium text-navy-800' : 'text-slate-400'}>
                  {stage.label}
                </span>
              </li>
            )
          })}
        </ol>
      </div>

      <div className="flex justify-center">
        <Link to={`/results/${id}`} className="btn-secondary">
          Open assessment record
          <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
    </div>
  )
}

