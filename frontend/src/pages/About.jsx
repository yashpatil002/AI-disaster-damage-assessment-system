import { useEffect, useState } from 'react'
import { Brain, Database, Layers, ShieldCheck, AlertTriangle, Cpu, MapPinned, FileText } from 'lucide-react'
import { api } from '../services/api'

const MODELS = [
  {
    key: 'flood_segmentation',
    icon: Layers,
    name: 'FloodUNet — residual U-Net',
    task: 'Binary floodwater segmentation',
    framework: 'PyTorch',
    training: 'Sen1Floods11 hand-labelled flood subset (Sentinel-2 optical chips)',
    metrics: [
      ['IoU', 'test_metrics.iou'],
      ['Dice', 'test_metrics.dice'],
      ['Precision', 'test_metrics.precision'],
      ['Recall', 'test_metrics.recall'],
      ['F1', 'test_metrics.f1'],
    ],
  },
  {
    key: 'building_detection',
    icon: Cpu,
    name: 'YOLOv8n — building detector',
    task: 'Building detection (single class)',
    framework: 'Ultralytics',
    training: 'xBD / xView2 building polygons',
    metrics: [
      ['mAP@50', 'test_metrics.mAP50'],
      ['mAP@50:95', 'test_metrics.mAP50_95'],
      ['Precision', 'test_metrics.precision'],
      ['Recall', 'test_metrics.recall'],
    ],
  },
  {
    key: 'damage_classification',
    icon: Brain,
    name: 'ResNet-18 — damage classifier',
    task: 'Building damage classification (4 classes)',
    framework: 'PyTorch / torchvision',
    training: 'xBD / xView2 building crops with the original xBD damage subtypes',
    metrics: [
      ['Accuracy', 'test_metrics.accuracy'],
      ['Macro precision', 'test_metrics.macro_precision'],
      ['Macro recall', 'test_metrics.macro_recall'],
      ['Macro F1', 'test_metrics.macro_f1'],
    ],
  },
]

function pick(obj, path) {
  return path.split('.').reduce((acc, key) => (acc == null ? undefined : acc[key]), obj)
}

export default function About() {
  const [health, setHealth] = useState(null)
  const [stats, setStats] = useState(null)

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null))
    api.dashboardStats().then(setStats).catch(() => setStats(null))
  }, [])

  const models = health?.models || {}

  return (
    <div className="space-y-6">
      <div className="card overflow-hidden">
        <div className="bg-gradient-to-br from-navy-900 via-navy-800 to-navy-700 px-6 py-10 text-white sm:px-10">
          <h2 className="text-2xl font-bold tracking-tight">AI-Based Flood Disaster Damage Assessment System</h2>
          <p className="mt-3 max-w-3xl text-sm leading-relaxed text-navy-100/90">
            A full-stack research platform that analyses imagery of flood-affected areas and
            estimates the extent of flooding and the damage sustained by buildings. The system
            combines a floodwater segmentation network, a building detector and a building
            damage classifier &mdash; all three trained from scratch on genuine, publicly
            released disaster datasets (Sen1Floods11 and xBD / xView2).
          </p>
          <div className="mt-6 flex flex-wrap gap-2">
            {['Image segmentation', 'Object detection', 'Damage classification', 'PDF reporting', 'Geospatial mapping'].map((t) => (
              <span key={t} className="rounded-full bg-white/10 px-3 py-1 text-xs font-medium text-white/90 ring-1 ring-white/20">
                {t}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* models */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {MODELS.map((m) => {
          const Icon = m.icon
          const available = models[m.key]
          const ev = health?.[m.key]?.evaluation?.test_metrics
          return (
            <div key={m.key} className="card p-5">
              <div className="flex items-start justify-between gap-3">
                <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-navy-900 text-white">
                  <Icon className="h-5 w-5" />
                </div>
                <span
                  className={`badge ${
                    available
                      ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200'
                      : 'bg-amber-50 text-amber-700 ring-1 ring-amber-200'
                  }`}
                >
                  {available ? 'weights loaded' : 'weights missing'}
                </span>
              </div>
              <h3 className="mt-3.5 text-sm font-semibold text-navy-900">{m.name}</h3>
              <p className="mt-0.5 text-xs text-slate-500">{m.task}</p>
              <dl className="mt-3 space-y-1 text-xs">
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-500">Framework</dt>
                  <dd className="font-medium text-navy-900">{m.framework}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-500">Trained on</dt>
                  <dd className="max-w-[60%] text-right font-medium text-navy-900">{m.training}</dd>
                </div>
              </dl>
              {ev && (
                <dl className="mt-3 space-y-1 border-t border-slate-100 pt-3 text-xs">
                  {m.metrics.map(([label, path]) => {
                    const value = pick(ev, path)
                    return (
                      <div key={label} className="flex justify-between gap-2">
                        <dt className="text-slate-500">{label}</dt>
                        <dd className="font-semibold text-navy-900">
                          {typeof value === 'number' ? value : '—'}
                        </dd>
                      </div>
                    )
                  })}
                  <p className="pt-1 text-[10px] text-slate-400">Measured on the held-out test split.</p>
                </dl>
              )}
            </div>
          )
        })}
      </div>

      {/* datasets */}
      <div className="card p-6">
        <div className="flex items-center gap-2 text-navy-900">
          <Database className="h-5 w-5" />
          <h3 className="text-base font-semibold">Real-world training data</h3>
        </div>
        <div className="mt-4 grid grid-cols-1 gap-5 md:grid-cols-2">
          <div className="rounded-lg border border-slate-200 p-4">
            <p className="text-sm font-semibold text-navy-900">Sen1Floods11</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Sentinel-1 SAR / Sentinel-2 optical flood-mapping dataset with hand-drawn flood
              polygons. The hand-labelled subset pairs every 13-band Sentinel-2 chip with a
              LabelHand raster (<code>1</code> = flood, <code>0</code> = no flood,
              <code> -1</code> = unknown). Used to train the floodwater segmentation network
              with the official train / validation / test chip split.
            </p>
            <p className="mt-2 text-xs text-slate-500">Origin: github.com/cloudtostreet/Sen1Floods11</p>
          </div>
          <div className="rounded-lg border border-slate-200 p-4">
            <p className="text-sm font-semibold text-navy-900">xBD / xView2</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              The xView2 Building Damage Assessment dataset: pre- and post-disaster satellite
              imagery with building polygons and human-assigned damage subtypes
              (<code>no-damage</code>, <code>minor-damage</code>, <code>major-damage</code>,
              <code>destroyed</code>). Used to train both the building detector and the
              damage classifier, with a flood-relevant event mix
              (midwest-flooding, hurricane-harvey, hurricane-michael, mexico-earthquake).
            </p>
            <p className="mt-2 text-xs leading-relaxed text-slate-600">
              The classifier reports <strong>three</strong> classes &mdash; No damage,
              Moderate damage and Destroyed. The xBD subtypes <code>minor-damage</code> and
              <code> major-damage</code> are merged into <code>moderate-damage</code>,
              because they are confused with one another far more often than with any
              other class and because the merge roughly doubles the training data for the
              combined class. The original subtypes are preserved verbatim in the dataset.
            </p>
            <p className="mt-2 text-xs text-slate-500">Origin: xview2.org</p>
          </div>
        </div>
        {stats?.has_data && (
          <p className="mt-4 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-500">
            Current database: {stats.total_assessments} assessment(s),{' '}
            {stats.total_images_analysed} image(s) analysed, {stats.total_buildings_detected}{' '}
            building(s) detected.
          </p>
        )}
      </div>

      {/* methodology */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="card p-6">
          <div className="flex items-center gap-2 text-navy-900">
            <ShieldCheck className="h-5 w-5" />
            <h3 className="text-base font-semibold">Severity methodology</h3>
          </div>
          <p className="mt-3 text-sm leading-relaxed text-slate-600">
            The overall severity is a transparent, reproducible rule &mdash; not a black box:
          </p>
          <pre className="mt-3 overflow-x-auto rounded-lg bg-navy-950 p-4 text-[11px] leading-relaxed text-sky-200">{`building_score = (1.00*destroyed + 0.60*major + 0.25*minor) / buildings
flood_score    = min(1, flood_coverage_pct / 50)
severity_score = 100 * (0.65*building_score + 0.35*flood_score)

score < 12  -> Low
score < 32  -> Moderate
score < 60  -> High
otherwise   -> Severe`}</pre>
          <p className="mt-3 text-xs leading-relaxed text-slate-500">
            A building is only labelled <em>destroyed</em> when the trained damage classifier
            predicts it. Surrounding floodwater never overrides the damage classifier.
          </p>
        </div>

        <div className="card p-6">
          <div className="flex items-center gap-2 text-navy-900">
            <MapPinned className="h-5 w-5" />
            <h3 className="text-base font-semibold">Geospatial handling</h3>
          </div>
          <ul className="mt-3 space-y-2.5 text-sm leading-relaxed text-slate-600">
            <li className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              Coordinates are only used when a user supplies them; the system never invents
              geographic positions.
            </li>
            <li className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              Flood coverage is reported as a <em>pixel percentage of the analysed scene</em>.
              It is never converted to square kilometres because the analysed imagery is not
              georeferenced.
            </li>
            <li className="flex gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-navy-600" />
              The map uses OpenStreetMap tiles; severity markers are coloured by the
              assessment severity.
            </li>
          </ul>
        </div>
      </div>

      {/* limitations */}
      <div className="card border-amber-200 bg-amber-50/60 p-6">
        <div className="flex items-center gap-2 text-amber-900">
          <AlertTriangle className="h-5 w-5" />
          <h3 className="text-base font-semibold">Limitations and disclaimer</h3>
        </div>
        <ul className="mt-3 space-y-2 text-sm leading-relaxed text-amber-900/90">
          <li className="flex gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600" />
            The outputs are preliminary decision support for disaster-management planning, not
            certified emergency instructions or an official damage assessment.
          </li>
          <li className="flex gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600" />
            The segmentation model was trained on Sentinel-2 optical satellite chips while the
            detector and damage classifier were trained on xBD satellite imagery. Performance
            on consumer photographs, drone video frames or radar imagery will be lower, and
            the system raises an uncertainty warning when confidence is low.
          </li>
          <li className="flex gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600" />
            Damage classes are predictions of the original xBD label taxonomy; they have not
            been verified by structural engineers or field assessment.
          </li>
          <li className="flex gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600" />
            The before/after comparison aligns the two images by resizing only &mdash; no
            geometric registration is performed, so the user must supply genuinely
            corresponding imagery.
          </li>
          <li className="flex gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600" />
            <strong>Road and linear-infrastructure damage is not classified.</strong> The
            xBD damage taxonomy that the classifier was trained on applies to
            <em> buildings</em> only, and Sen1Floods11 / FloodNet label water but not
            infrastructure condition. Flooded roads are therefore reflected in the
            floodwater mask, but they carry no separate damage class.
          </li>
          <li className="flex gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600" />
            Flood extent is reported as a pixel percentage of the analysed scene.
            Converting it to square kilometres would require georeferenced imagery
            and a known ground sampling distance, so the system does not attempt it.
          </li>
        </ul>
      </div>

      <div className="card flex items-start gap-3 p-5">
        <FileText className="mt-0.5 h-4 w-4 shrink-0 text-navy-700" />
        <p className="text-sm leading-relaxed text-slate-600">
          Full documentation for the datasets, models, installation and testing is included
          in the project root: <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">README.md</code>,{' '}
          <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">DATASET_DOCUMENTATION.md</code>,{' '}
          <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">MODEL_DOCUMENTATION.md</code> and{' '}
          <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">TESTING_REPORT.md</code>.
          The API is documented interactively at <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">/docs</code>.
        </p>
      </div>
    </div>
  )
}
