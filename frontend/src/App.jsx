import { useEffect, useRef, useState } from 'react'
import * as UTIF from 'utif'
import heroImg from './assets/hero.png'
import './App.css'

import {
  uploadImage,
  analyzeAll,
  getAnalysisHistory,
  getEvaluationSummary,
  getOutputUrl,
} from './api'

function Icon({ name, size = 22 }) {
  const common = {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.8,
    strokeLinecap: 'round',
    strokeLinejoin: 'round',
    'aria-hidden': true,
  }

  const paths = {
    search: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 4.5 4.5" /></>,
    home: <><path d="m3 10 9-7 9 7" /><path d="M5 9.5V21h14V9.5M9 21v-7h6v7" /></>,
    upload: <><path d="M12 16V3m-5 5 5-5 5 5" /><path d="M4 15v5h16v-5" /></>,
    analyze: <><path d="M4 4h16v16H4z" /><path d="m7 15 3-4 3 3 4-6" /><path d="M7 18h10" /></>,
    results: <><path d="M5 4h14v16H5z" /><path d="M8 8h8M8 12h8M8 16h8" /></>,
    chart: <><path d="M4 20V10M10 20V4M16 20v-7M22 20V7" /></>,
    history: <><path d="M3 12a9 9 0 1 0 2.6-6.4L3 8" /><path d="M3 3v5h5M12 7v5l3 2" /></>,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 7h.01" /></>,
    arrow: <><path d="M5 12h14M13 6l6 6-6 6" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    image: <><rect x="3" y="3" width="18" height="18" rx="2" /><circle cx="8.5" cy="8.5" r="1.5" /><path d="m21 15-5-5L5 21" /></>,
    file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><path d="M14 2v6h6M8 13h8M8 17h8" /></>,
    refresh: <><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5.6 9A7 7 0 0 1 18 6l2 6M4 12l2 6a7 7 0 0 0 12.4-3" /></>,
    shield: <><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z" /><path d="m9 12 2 2 4-4" /></>,
    noise: <>{[6, 12, 18].map(x => [6, 12, 18].map(y => <circle key={`${x}-${y}`} cx={x} cy={y} r="1.25" fill="currentColor" stroke="none" />))}</>,
    frequency: <><path d="M4 18V9M8 18V5M12 18V8M16 18V3M20 18v-6" /></>,
    layers: <><path d="m12 3 9 5-9 5-9-5 9-5Z" /><path d="m3 12 9 5 9-5M3 16l9 5 9-5" /></>,
    infoCircle: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 7h.01" /></>,
  }

  return <svg {...common}>{paths[name] || paths.info}</svg>
}

const navItems = [
  { label: 'Home', icon: 'home' },
  { label: 'Analyze Image', icon: 'upload' },
  { label: 'Analysis Results', icon: 'results' },
  { label: 'Method Comparison', icon: 'chart' },
  { label: 'Analysis History', icon: 'history' },
  { label: 'About Project', icon: 'info' },
]

const methods = [
  { name: 'ELA', icon: 'analyze', detail: 'Error Level Analysis' },
  { name: 'Noise', icon: 'noise', detail: 'Noise pattern analysis' },
  { name: 'Frequency', icon: 'frequency', detail: 'Frequency-domain analysis' },
  { name: 'Combined', icon: 'layers', detail: 'Combined forensic analysis' },
]

function PageHeader({ title, description, children }) {
  return (
    <div className="page-header">
      <div>
        <p className="eyebrow">IMAGE FORENSICS</p>
        <h1>{title}</h1>
        {description && <p className="page-description">{description}</p>}
      </div>
      {children && <div className="page-header-actions">{children}</div>}
    </div>
  )
}

function SectionHeading({ eyebrow, title, description }) {
  return (
    <div className="section-heading">
      {eyebrow && <p className="eyebrow">{eyebrow}</p>}
      <h2>{title}</h2>
      {description && <p>{description}</p>}
    </div>
  )
}

function EmptyState({ icon = 'image', title, description, action, onAction }) {
  return (
    <div className="empty-state">
      <div className="empty-state-icon"><Icon name={icon} size={30} /></div>
      <h3>{title}</h3>
      <p>{description}</p>
      {action && (
        <button className="primary-button compact-button" onClick={onAction} type="button">
          {action}<Icon name="arrow" size={17} />
        </button>
      )}
    </div>
  )
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatMetric(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  return Number(value).toFixed(4)
}

function getImagePath(value) {
  if (!value) return ''
  if (typeof value === 'string') return value
  if (typeof value === 'object') {
    return value.output_image || value.path || value.url || ''
  }
  return ''
}

function getMapUrl(value) {
  const path = getImagePath(value)
  if (!path) return ''
  if (/^https?:\/\//i.test(path) || path.startsWith('data:')) return path
  return getOutputUrl(path)
}

function App() {
  const [activePage, setActivePage] = useState('Home')
  const [search, setSearch] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [imageDimensions, setImageDimensions] = useState('')
  const [uploadError, setUploadError] = useState('')
  const [notice, setNotice] = useState('')
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [analysisResult, setAnalysisResult] = useState(null)
  const [uploadedInfo, setUploadedInfo] = useState(null)

  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState('')

  const [evaluation, setEvaluation] = useState(null)
  const [evaluationLoading, setEvaluationLoading] = useState(false)
  const [evaluationError, setEvaluationError] = useState('')

  const fileInputRef = useRef(null)

  const unetDetails = analysisResult?.unet_segmentation?.details || {}
  const unetTamperedArea =
    unetDetails.tampered_area_ratio ?? analysisResult?.details?.unet_tampered_area_ratio

  const downloadAnalysisReport = () => {
    if (!analysisResult) return

    const report = {
      generated_at: new Date().toISOString(),
      file_name: selectedFile?.name || uploadedInfo?.original_filename || 'uploaded_image',
      file_id: analysisResult.file_id || uploadedInfo?.file_id || null,
      job_id: analysisResult.job_id || null,
      dimensions: imageDimensions || null,
      metrics: {
        suspicious_area_ratio: analysisResult.details?.suspicious_area_ratio ?? null,
        fused_modules_count: analysisResult.details?.fused_modules_count ?? null,
        unet_tampered_area_ratio: unetTamperedArea ?? null,
      },
      outputs: {
        ela_map: getMapUrl(analysisResult?.ela?.output_image) || null,
        noise_map: getMapUrl(analysisResult?.noise?.output_image) || null,
        dct_map: getMapUrl(analysisResult?.frequency?.details?.dct_map) || null,
        fft_map: getMapUrl(analysisResult?.frequency?.details?.fft_map || analysisResult?.frequency?.output_image) || null,
        spatial_frequency_map: getMapUrl(analysisResult?.spatial_frequency) || null,
        combined_heatmap: getMapUrl(analysisResult?.combined_heatmap) || null,
        combined_binary_mask: getMapUrl(analysisResult?.details?.binary_mask) || null,
        unet_binary_mask: getMapUrl(unetDetails.binary_mask || analysisResult?.details?.unet_binary_mask) || null,
        unet_heatmap: getMapUrl(unetDetails.prob_heatmap || analysisResult?.details?.unet_prob_heatmap) || null,
      },
    }

    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `forensics-report-${analysisResult.job_id || 'result'}.json`
    link.click()
    URL.revokeObjectURL(url)
  }

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl('')
      setImageDimensions('')
      return undefined
    }

    let cancelled = false
    let objectUrl = ''

    setPreviewUrl('')
    setImageDimensions('')
    setUploadError('')

    const loadPreview = async () => {
      try {
        const isTiff = /\.(tif|tiff)$/i.test(selectedFile.name)

        if (isTiff) {
          const buffer = await selectedFile.arrayBuffer()
          const ifds = UTIF.decode(buffer)

          if (!ifds || ifds.length === 0) {
            throw new Error('No readable image was found in this TIFF file.')
          }

          UTIF.decodeImage(buffer, ifds[0])
          const firstPage = ifds[0]
          const width = firstPage.width
          const height = firstPage.height
          const rgba = UTIF.toRGBA8(firstPage)

          if (!width || !height || !rgba?.length) {
            throw new Error('The TIFF image could not be decoded.')
          }

          const canvas = document.createElement('canvas')
          canvas.width = width
          canvas.height = height

          const context = canvas.getContext('2d')
          if (!context) throw new Error('Could not create image preview.')

          const imageData = context.createImageData(width, height)
          imageData.data.set(rgba)
          context.putImageData(imageData, 0, 0)

          if (!cancelled) {
            setPreviewUrl(canvas.toDataURL('image/png'))
            setImageDimensions(`${width} × ${height} px`)
          }
          return
        }

        objectUrl = URL.createObjectURL(selectedFile)
        const image = new Image()

        image.onload = () => {
          if (!cancelled) {
            setPreviewUrl(objectUrl)
            setImageDimensions(`${image.naturalWidth} × ${image.naturalHeight} px`)
          }
        }

        image.onerror = () => {
          if (!cancelled) setUploadError('The selected image could not be previewed.')
        }

        image.src = objectUrl
      } catch (error) {
        if (!cancelled) setUploadError(error.message || 'Could not read this image.')
      }
    }

    loadPreview()

    return () => {
      cancelled = true
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [selectedFile])

  const navigate = (page) => {
    setActivePage(page)
    setNotice('')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const filteredNav = navItems.filter(item =>
    item.label.toLowerCase().includes(search.toLowerCase())
  )

  const acceptFile = (file) => {
    setUploadError('')
    setNotice('')

    if (!file) return

    const allowed = /\.(jpg|jpeg|png|webp|tif|tiff)$/i.test(file.name)
    if (!allowed) {
      setUploadError('Please choose JPG, JPEG, PNG, WEBP, TIF, or TIFF.')
      return
    }

    if (file.size > 15 * 1024 * 1024) {
      setUploadError('The maximum supported file size is 15 MB.')
      return
    }

    setAnalysisResult(null)
    setUploadedInfo(null)
    setSelectedFile(file)
  }

  const handleFileInput = (event) => {
    acceptFile(event.target.files?.[0])
    event.target.value = ''
  }

  const handleDrop = (event) => {
    event.preventDefault()
    acceptFile(event.dataTransfer.files?.[0])
  }

  const startAnalysis = async () => {
    if (!selectedFile) {
      setUploadError('Please upload an image before continuing.')
      return
    }

    setIsAnalyzing(true)
    setUploadError('')
    setNotice('Uploading image...')

    try {
      const uploadResponse = await uploadImage(selectedFile)
      const fileId = uploadResponse.file_id || uploadResponse.id

      if (!fileId) {
        throw new Error('The upload response did not contain a file ID.')
      }

      setUploadedInfo(uploadResponse)
      setNotice('Image uploaded. Running forensic analysis...')

      const result = await analyzeAll(fileId)

      setAnalysisResult(result)
      setNotice('Analysis completed successfully.')
      navigate('Analysis Results')
    } catch (error) {
      console.error('Analysis error:', error)
      setUploadError(error.message || 'Could not complete image analysis.')
      setNotice('')
    } finally {
      setIsAnalyzing(false)
    }
  }

  useEffect(() => {
    if (activePage !== 'Method Comparison' || evaluation) return

    let cancelled = false
    setEvaluationLoading(true)
    setEvaluationError('')

    getEvaluationSummary()
      .then(data => {
        if (!cancelled) setEvaluation(data)
      })
      .catch(error => {
        if (!cancelled) setEvaluationError(error.message || 'Could not load evaluation data.')
      })
      .finally(() => {
        if (!cancelled) setEvaluationLoading(false)
      })

    return () => { cancelled = true }
  }, [activePage, evaluation])

  useEffect(() => {
    if (activePage !== 'Analysis History') return

    let cancelled = false
    setHistoryLoading(true)
    setHistoryError('')

    getAnalysisHistory()
      .then(data => {
        if (!cancelled) setHistory(Array.isArray(data.items) ? data.items : [])
      })
      .catch(error => {
        if (!cancelled) setHistoryError(error.message || 'Could not load history.')
      })
      .finally(() => {
        if (!cancelled) setHistoryLoading(false)
      })

    return () => { cancelled = true }
  }, [activePage, analysisResult])

  const renderHome = () => (
    <>
      <section className="hero-card">
        <div className="hero-copy">
          <p className="eyebrow">IMAGE AUTHENTICITY ANALYSIS</p>
          <h1>Digital<br />Image Forensics</h1>
          <p className="hero-description">
            Detect and analyze possible image manipulation using advanced digital forensic techniques.
          </p>
          <button className="primary-button" onClick={() => navigate('Analyze Image')} type="button">
            Analyze an Image <Icon name="arrow" size={18} />
          </button>
        </div>
        <div className="hero-visual">
          <img src={heroImg} alt="Image forensic analysis" />
        </div>
      </section>

      <section className="content-section">
        <SectionHeading eyebrow="SIMPLE WORKFLOW" title="How It Works" description="Three simple steps to inspect an image." />
        <div className="steps-card">
          <div className="step-item">
            <div className="step-icon"><Icon name="upload" size={28} /></div>
            <div><h3>Upload Image</h3><p>Add the image you want to inspect.</p></div>
          </div>
          <Icon name="arrow" size={22} />
          <div className="step-item">
            <div className="step-icon"><Icon name="analyze" size={28} /></div>
            <div><h3>Analyze</h3><p>Run forensic techniques.</p></div>
          </div>
          <Icon name="arrow" size={22} />
          <div className="step-item">
            <div className="step-icon"><Icon name="results" size={28} /></div>
            <div><h3>View Results</h3><p>Explore maps and evaluation metrics.</p></div>
          </div>
        </div>
      </section>

      <section className="content-section methods-section">
        <SectionHeading eyebrow="FORENSIC TECHNIQUES" title="Our Analysis Methods" description="Different techniques help reveal signs of image manipulation." />
        <div className="methods-grid">
          {methods.map(method => (
            <article className="method-card" key={method.name}>
              <div className="method-icon"><Icon name={method.icon} size={34} /></div>
              <h3>{method.name}</h3>
              <p>{method.detail}</p>
            </article>
          ))}
        </div>
      </section>
    </>
  )

  const renderAnalyze = () => (
    <>
      <PageHeader title="Analyze an Image" description="Upload an image to run the forensic analysis pipeline." />

      <section className="panel upload-panel">
        <div className="panel-heading">
          <div><h2>Upload Image</h2><p>Select an image from your device to get started.</p></div>
          <span className="soft-tag">IMAGE INPUT</span>
        </div>

        {!selectedFile ? (
          <div className="drop-zone" onDragOver={event => event.preventDefault()} onDrop={handleDrop}>
            <div className="drop-icon"><Icon name="upload" size={32} /></div>
            <h3>Drag & drop your image here</h3>
            <p>or browse files from your device</p>
            <button className="secondary-button" type="button" onClick={() => fileInputRef.current?.click()}>
              Browse Files
            </button>
            <span className="file-hint">JPG, JPEG, PNG, WEBP, TIF, TIFF · Max 15 MB</span>
          </div>
        ) : (
          <div className="selected-file-layout">
            <div className="selected-preview">
              {previewUrl && <img src={previewUrl} alt="Selected image preview" />}
            </div>
            <div className="selected-details">
              <span className="soft-tag success-tag"><Icon name="check" size={13} /> IMAGE READY</span>
              <h3>{selectedFile.name}</h3>
              <p><Icon name="file" size={16} /> {formatBytes(selectedFile.size)}</p>
              <p><Icon name="image" size={16} /> {imageDimensions || 'Reading dimensions…'}</p>
              <div className="file-actions">
                <button className="secondary-button" type="button" onClick={() => fileInputRef.current?.click()}>
                  Replace Image
                </button>
                <button className="text-button danger-text" type="button" onClick={() => {
                  setSelectedFile(null)
                  setAnalysisResult(null)
                  setUploadedInfo(null)
                }}>
                  Remove
                </button>
              </div>
            </div>
          </div>
        )}

        <input
          ref={fileInputRef}
          className="visually-hidden"
          type="file"
          accept="image/*,.tif,.tiff"
          onChange={handleFileInput}
        />

        {uploadError && <p className="inline-alert error-alert">{uploadError}</p>}
        {notice && <p className="inline-alert"><Icon name="infoCircle" size={17} />{notice}</p>}

        <div className="upload-footer">
          <div className="privacy-note">
            <Icon name="shield" size={18} />
            <span>Image processing is performed by your local project backend.</span>
          </div>
          <button className="primary-button" type="button" onClick={startAnalysis} disabled={!selectedFile || isAnalyzing}>
            {isAnalyzing ? 'Analyzing...' : 'Start Analysis'}
            {!isAnalyzing && <Icon name="arrow" size={18} />}
          </button>
        </div>
      </section>
    </>
  )

  const resultMapItems = [
    { title: 'ELA Map', detail: 'Error Level Analysis', icon: 'analyze', path: analysisResult?.ela?.output_image },
    { title: 'Noise Map', detail: 'Noise distribution', icon: 'noise', path: analysisResult?.noise?.output_image },
    { title: 'DCT Map', detail: 'Discrete Cosine Transform', icon: 'frequency', path: analysisResult?.frequency?.details?.dct_map },
    { title: 'FFT Map', detail: 'Fast Fourier Transform', icon: 'chart', path: analysisResult?.frequency?.details?.fft_map || analysisResult?.frequency?.output_image },
    { title: 'Spatial Frequency Map', detail: 'Laplacian-based map', icon: 'layers', path: analysisResult?.spatial_frequency },
    { title: 'Combined Heatmap', detail: 'Combined forensic features', icon: 'shield', path: analysisResult?.combined_heatmap },
    {
      title: 'Combined Binary Mask',
      detail: 'Thresholded fusion mask (not ground truth)',
      icon: 'image',
      path: analysisResult?.details?.binary_mask,
    },
    {
      title: 'U-Net Binary Mask',
      detail: 'ResNet34 U-Net segmentation mask',
      icon: 'image',
      path: unetDetails.binary_mask || analysisResult?.details?.unet_binary_mask,
    },
    {
      title: 'U-Net Heatmap',
      detail: 'U-Net tampering probability map',
      icon: 'layers',
      path: unetDetails.prob_heatmap || analysisResult?.details?.unet_prob_heatmap,
    },
  ]

  const renderResults = () => (
    <>
      <PageHeader
        title="Analysis Results"
        description="Explore the original image and forensic maps generated by the backend."
      >
        {analysisResult && (
          <button className="primary-button compact-button" type="button" onClick={downloadAnalysisReport}>
            <Icon name="file" size={16} /> Download Report
          </button>
        )}
        <button className="secondary-button" type="button" onClick={() => navigate('Analyze Image')}>
          <Icon name="refresh" size={16} /> New Analysis
        </button>
      </PageHeader>

      {!analysisResult ? (
        <section className="panel">
          <EmptyState
            icon="image"
            title="No analysis results yet"
            description="Upload an image and run the forensic analysis to see the generated maps here."
            action="Go to Analyze Image"
            onAction={() => navigate('Analyze Image')}
          />
        </section>
      ) : (
        <>
          <section className="panel original-panel">
            <div className="panel-heading">
              <div><h2>Original Image</h2><p>{selectedFile?.name || 'Uploaded image'}</p></div>
              <span className="soft-tag success-tag">ANALYSIS COMPLETED</span>
            </div>

            <div className="original-image-layout">
              {previewUrl && <img src={previewUrl} alt="Original uploaded image" />}
              <div className="image-meta">
                <h3>Image Information</h3>
                <dl>
                  <div><dt>File Name</dt><dd>{selectedFile?.name || uploadedInfo?.filename || 'Uploaded image'}</dd></div>
                  <div><dt>File Size</dt><dd>{selectedFile ? formatBytes(selectedFile.size) : '—'}</dd></div>
                  <div><dt>Dimensions</dt><dd>{imageDimensions || '—'}</dd></div>
                  <div><dt>File ID</dt><dd>{analysisResult.file_id || uploadedInfo?.file_id || '—'}</dd></div>
                  <div><dt>Job ID</dt><dd>{analysisResult.job_id || '—'}</dd></div>
                </dl>
              </div>
            </div>
          </section>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>Original vs. ELA Comparison</h2>
                <p>Side-by-side view to spot JPEG recompression anomalies.</p>
              </div>
              <span className="soft-tag">SIDE-BY-SIDE</span>
            </div>
            <div className="original-image-layout">
              <div>
                <p className="eyebrow">ORIGINAL IMAGE</p>
                {previewUrl && <img src={previewUrl} alt="Original comparison" />}
              </div>
              <div>
                <p className="eyebrow">ELA MAP</p>
                {getMapUrl(analysisResult?.ela?.output_image) ? (
                  <img src={getMapUrl(analysisResult?.ela?.output_image)} alt="ELA comparison" />
                ) : (
                  <p>ELA map unavailable</p>
                )}
              </div>
            </div>
          </section>

          <section className="content-section">
            <SectionHeading
              eyebrow="FORENSIC OUTPUT"
              title="Forensic Analysis Maps"
              description="Actual output images returned by the analysis backend."
            />

            <div className="result-map-grid">
              {resultMapItems.map(item => {
                const imageUrl = getMapUrl(item.path)
                return (
                  <article className="result-map-card" key={item.title}>
                    <div className="result-map-top">
                      <div className="method-icon small-method-icon"><Icon name={item.icon} size={23} /></div>
                      <span className={`status-pill ${imageUrl ? 'success' : 'pending'}`}>
                        {imageUrl ? 'Generated' : 'Unavailable'}
                      </span>
                    </div>
                    <h3>{item.title}</h3>
                    <p>{item.detail}</p>
                    {imageUrl ? (
                      <div className="map-placeholder">
                        <img
                          src={imageUrl}
                          alt={item.title}
                          style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                          onError={event => {
                            event.currentTarget.style.display = 'none'
                          }}
                        />
                      </div>
                    ) : (
                      <div className="map-placeholder">
                        <div className="placeholder-cross"><Icon name="image" size={25} /></div>
                        <span>Map preview unavailable</span>
                      </div>
                    )}
                  </article>
                )
              })}
            </div>
          </section>

          {analysisResult.details && (
            <section className="panel">
              <div className="panel-heading">
                <div><h2>Combined Analysis Details</h2><p>Information returned by the combined forensic pipeline.</p></div>
              </div>
              <div className="comparison-summary-grid">
                <div className="metric-card">
                  <span>Suspicious Area Ratio</span>
                  <strong>
                    {analysisResult.details.suspicious_area_ratio !== undefined
                      ? `${(Number(analysisResult.details.suspicious_area_ratio) * 100).toFixed(2)}%`
                      : '—'}
                  </strong>
                </div>
                <div className="metric-card">
                  <span>Fused Modules</span>
                  <strong>{analysisResult.details.fused_modules_count ?? '—'}</strong>
                </div>
                <div className="metric-card">
                  <span>U-Net Tampered Area</span>
                  <strong>
                    {unetTamperedArea !== undefined
                      ? `${(Number(unetTamperedArea) * 100).toFixed(2)}%`
                      : '—'}
                  </strong>
                </div>
              </div>
            </section>
          )}
        </>
      )}
    </>
  )

  const renderComparison = () => {
    const rows = evaluation?.methods || evaluation?.results || []
    const metrics = ['precision', 'recall', 'f1_score', 'iou']
    const metricLabels = ['Precision', 'Recall', 'F1-Score', 'IoU']

    return (
      <>
        <PageHeader
          title="Method Comparison"
          description="Compare forensic methods using the Phase 5 evaluation results."
        >
          <button className="secondary-button" type="button" onClick={() => {
            setEvaluation(null)
            setEvaluationError('')
          }}>
            <Icon name="refresh" size={16} /> Refresh
          </button>
        </PageHeader>

        {evaluationLoading && <p className="inline-alert">Loading evaluation data...</p>}
        {evaluationError && <p className="inline-alert error-alert">{evaluationError}</p>}

        {rows.length > 0 && (
          <>
            <div className="comparison-summary-grid">
              {metricLabels.map((label, index) => {
                const average = rows.reduce((sum, row) => sum + Number(row[metrics[index]] || 0), 0) / rows.length
                return (
                  <div className="metric-card" key={label}>
                    <span>Average {label}</span>
                    <strong>{average.toFixed(4)}</strong>
                    <small>Across {rows.length} methods</small>
                  </div>
                )
              })}
            </div>

            <section className="panel chart-panel">
              <div className="panel-heading">
                <div><h2>F1-Score Comparison</h2><p>Average F1-Score for each experiment.</p></div>
                <span className="soft-tag">PHASE 5</span>
              </div>

              <div className="f1-placeholder">
                {rows.map(row => {
                  const score = Number(row.f1_score || 0)
                  return (
                    <div className="f1-row" key={row.experiment || row.method}>
                      <span>{row.experiment || row.method}</span>
                      <div className="f1-track">
                        <div style={{ width: `${Math.max(0, Math.min(100, score * 100))}%` }} />
                      </div>
                      <strong>{score.toFixed(4)}</strong>
                    </div>
                  )
                })}
              </div>
            </section>

            <section className="panel table-panel">
              <div className="panel-heading">
                <div><h2>Evaluation Results</h2><p>Mean pixel-level metrics for each experiment.</p></div>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>IoU</th><th>Images</th></tr>
                  </thead>
                  <tbody>
                    {rows.map(row => (
                      <tr key={row.experiment || row.method}>
                        <td>{row.experiment || row.method}</td>
                        <td>{formatMetric(row.precision)}</td>
                        <td>{formatMetric(row.recall)}</td>
                        <td>{formatMetric(row.f1_score)}</td>
                        <td>{formatMetric(row.iou)}</td>
                        <td>{row.image_count ?? row.count ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="table-footnote">
                Source: {evaluation.source || 'Phase 5 experiment comparison CSV'}.
                {evaluation.evaluation_type ? ` Evaluation type: ${evaluation.evaluation_type}.` : ''}
              </p>
            </section>
          </>
        )}

        {!evaluationLoading && !evaluationError && rows.length === 0 && (
          <section className="panel">
            <EmptyState
              icon="chart"
              title="No evaluation data available"
              description="The evaluation API did not return any method summaries. Check the backend evaluation summary endpoint."
            />
          </section>
        )}
      </>
    )
  }

  const renderHistory = () => (
    <>
      <PageHeader
        title="Analysis History"
        description="View your previous image analyses."
      >
        <button className="secondary-button" type="button" onClick={() => {
          setHistoryError('')
          setActivePage('Home')
          setTimeout(() => setActivePage('Analysis History'), 0)
        }}>
          <Icon name="refresh" size={16} /> Refresh
        </button>
      </PageHeader>

      {historyLoading && <p className="inline-alert">Loading analysis history...</p>}
      {historyError && <p className="inline-alert error-alert">{historyError}</p>}

      <section className="panel history-panel">
        <div className="panel-heading">
          <div><h2>Previous Analyses</h2><p>Saved analysis records from the backend.</p></div>
          <span className="soft-tag">{history.length} RECORDS</span>
        </div>

        {!historyLoading && history.length === 0 ? (
          <EmptyState
            icon="history"
            title="No analyses yet"
            description="Completed analyses will appear here."
            action="Start New Analysis"
            onAction={() => navigate('Analyze Image')}
          />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Job ID</th><th>File ID</th><th>Date</th><th>Spatial Frequency</th><th>Combined Heatmap</th></tr>
              </thead>
              <tbody>
                {history.map((item, index) => (
                  <tr key={item.job_id || index}>
                    <td>{item.job_id || '—'}</td>
                    <td>{item.file_id || '—'}</td>
                    <td>{item.created_at ? new Date(item.created_at).toLocaleString() : '—'}</td>
                    <td>{item.spatial_frequency ? 'Available' : '—'}</td>
                    <td>{item.combined_heatmap ? 'Available' : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  )

  const renderAbout = () => (
    <>
      <PageHeader title="About the Project" description="Learn more about ImageForensics and the techniques used." />
      <section className="panel overview-panel">
        <div className="about-icon"><Icon name="shield" size={31} /></div>
        <div>
          <p className="eyebrow">PROJECT OVERVIEW</p>
          <h2>Understanding Image Authenticity</h2>
          <p>
            ImageForensics is a digital image forensics project designed to inspect images
            and identify possible signs of manipulation. It combines multiple image
            analysis techniques and presents their outputs in one clear interface.
          </p>
        </div>
      </section>

      <section className="content-section">
        <SectionHeading eyebrow="CORE CAPABILITIES" title="Forensic Analysis Components" description="The main techniques represented in the project." />
        <div className="component-grid">
          {[
            { name: 'ELA Analysis', desc: 'Examines differences in JPEG recompression levels.', icon: 'analyze' },
            { name: 'Noise Analysis', desc: 'Studies image noise patterns and inconsistencies.', icon: 'noise' },
            { name: 'DCT & FFT', desc: 'Inspects image information in the frequency domain.', icon: 'frequency' },
            { name: 'Spatial Frequency', desc: 'Uses Laplacian-based spatial analysis.', icon: 'layers' },
          ].map(item => (
            <article className="component-card" key={item.name}>
              <div className="method-icon"><Icon name={item.icon} size={26} /></div>
              <div><h3>{item.name}</h3><p>{item.desc}</p></div>
            </article>
          ))}
        </div>
      </section>
    </>
  )

  const pageContent = {
    Home: renderHome,
    'Analyze Image': renderAnalyze,
    'Analysis Results': renderResults,
    'Method Comparison': renderComparison,
    'Analysis History': renderHistory,
    'About Project': renderAbout,
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button className="brand brand-button" onClick={() => navigate('Home')} type="button">
          Image<span>Forensics</span>
        </button>

        <label className="search-box">
          <Icon name="search" size={17} />
          <input
            value={search}
            onChange={event => setSearch(event.target.value)}
            placeholder="Search pages..."
            aria-label="Search navigation"
          />
        </label>

        <nav className="navigation" aria-label="Main navigation">
          {filteredNav.map(item => (
            <button
              className={`nav-item ${activePage === item.label ? 'active' : ''}`}
              key={item.label}
              onClick={() => navigate(item.label)}
              type="button"
            >
              <Icon name={item.icon} size={18} />
              <span>{item.label}</span>
            </button>
          ))}
          {filteredNav.length === 0 && <p className="no-results">No pages found</p>}
        </nav>

        <div className="sidebar-footer">
          <span className="sidebar-status-dot" /> Digital Image Forensics
        </div>
      </aside>

      <main className="main-content">
        <div className="content-inner">
          {pageContent[activePage]()}
          <footer className="footer">ImageForensics <span>·</span> Digital Image Forensics Project</footer>
        </div>
      </main>
    </div>
  )
}

export default App