import { useEffect, useRef, useState } from 'react'
import { ArrowDownToLine, Box, Check, CircleHelp, Clock3, FileImage, Film, ImagePlus, Layers3, LoaderCircle, ScanLine, Sparkles, UploadCloud, X } from 'lucide-react'

const formats = ['image/jpeg', 'image/png', 'image/webp', 'video/mp4', 'video/x-msvideo', 'video/quicktime']

export default function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [confidence, setConfidence] = useState(0.35)
  const inputRef = useRef(null)

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  function choose(next) {
    if (!next) return
    setError(''); setResult(null)
    if (!formats.includes(next.type)) { setError('Choose a JPG, PNG, WebP, MP4, or AVI file.'); return }
    if (next.size > 500 * 1024 * 1024) { setError('This file is over the 500 MB upload limit.'); return }
    setFile(next); setPreview(URL.createObjectURL(next))
  }

  async function detect() {
    if (!file) return
    setBusy(true); setError(''); setResult(null)
    const body = new FormData(); body.append('file', file); body.append('confidence', String(confidence)); body.append('nms_iou', '0.45')
    try {
      const response = await fetch('/api/detect', { method: 'POST', body })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Detection could not be completed.')
      setResult(data)
    } catch (e) { setError(e.message || 'Could not connect to the detection service.') }
    finally { setBusy(false) }
  }

  const isVideo = file?.type.startsWith('video/')
  const download = () => {
    if (!result) return
    const a = document.createElement('a')
    if (result.annotated_video_url) {
      a.href = result.annotated_video_url
      a.download = `godown-count-${file.name.replace(/\.[^.]+$/, '')}.webm`
    } else if (result.annotated_image) {
      a.href = `data:image/jpeg;base64,${result.annotated_image}`
      a.download = `godown-count-${file.name.replace(/\.[^.]+$/, '')}.jpg`
    } else return
    a.click()
  }

  return <div className="shell">
    <header className="topbar"><a className="brand" href="#top"><span className="brand-mark"><Layers3 size={21}/></span><span className="brand-name">Godown Management System</span></a><div className="top-right"><span className="status"><i/> AI workspace</span><button className="icon-btn" aria-label="Help"><CircleHelp size={18}/></button><div className="avatar">GM</div></div></header>
    <main id="top">
      <section className="intro"><div><div className="eyebrow"><Sparkles size={14}/> INTELLIGENT INVENTORY</div><h1>Count every bag.<br/><span>Know your stock.</span></h1><p className="intro-copy">Upload a godown photo or video and let computer vision do the counting.</p></div><div className="intro-note"><span className="note-icon"><ScanLine size={19}/></span><div><b>Clear detection results</b><small>Review the count and visible bag locations.</small></div></div></section>
      <div className="workspace">
        <section className="panel upload-panel"><div className="panel-head"><div><div className="section-kicker">01 <span>·</span> INPUT</div><h2>Upload your media</h2></div><span className="optional">IMAGE OR VIDEO</span></div>
          <div className={`dropzone ${dragging ? 'is-dragging' : ''} ${file ? 'has-file' : ''}`} onDragOver={e=>{e.preventDefault();setDragging(true)}} onDragLeave={()=>setDragging(false)} onDrop={e=>{e.preventDefault();setDragging(false);choose(e.dataTransfer.files?.[0])}} onClick={()=>inputRef.current?.click()} role="button" tabIndex="0" onKeyDown={e=>e.key==='Enter'&&inputRef.current?.click()}>
            <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp,video/mp4,video/x-msvideo,video/quicktime,.jpg,.jpeg,.png,.webp,.mp4,.avi" hidden onChange={e=>choose(e.target.files?.[0])}/>
            {file ? <><div className="file-icon">{isVideo?<Film size={22}/>:<FileImage size={22}/>}</div><div className="file-info"><b>{file.name}</b><span>{(file.size/1024/1024).toFixed(1)} MB · {isVideo?'Video':'Image'}</span></div><button className="remove-file" aria-label="Remove file" onClick={e=>{e.stopPropagation();setFile(null);setPreview('');setResult(null)}}><X size={17}/></button></> : <><div className="upload-icon"><UploadCloud size={22}/></div><b className="drop-title">Drop your file here, or <span>browse</span></b><p>JPG, PNG, MP4 or AVI <i/> Up to 500 MB</p></>}
          </div>
          {file && !isVideo && <label className="confidence-control"><span className="confidence-heading">Detection confidence <b>{Math.round(confidence * 100)}%</b></span><input type="range" min="15" max="65" step="5" value={Math.round(confidence * 100)} onChange={e=>{setConfidence(Number(e.target.value)/100);setResult(null)}}/><small>Raise it to remove weak boxes; very high values can miss bags.</small></label>}
          {error && <div className="error-msg" role="alert">{error}</div>}
          <button className="detect-btn" disabled={!file||busy} onClick={detect}>{busy?<><LoaderCircle className="spin" size={17}/> Analyzing media…</>:<><Sparkles size={16}/> Detect bags <span>→</span></>}</button>
          <div className="fine-print">Images use detection; videos track bag IDs across frames. Long occlusions can split a track.</div>
        </section>
        <section className="panel results-panel"><div className="panel-head"><div><div className="section-kicker">02 <span>·</span> ANALYSIS</div><h2>Detection results</h2></div>{result&&<span className="complete"><Check size={12}/> COMPLETE</span>}</div>
          <div className="metrics"><div className="metric"><div className="metric-label"><Box size={15}/> {isVideo ? 'UNIQUE BAGS' : 'DETECTED BAGS'}</div><strong>{result?result.count:'—'}</strong><span>{result?(isVideo?`${result.frames_processed} frames processed`:'visible in this image'):'Waiting for an image'}</span></div><div className="metric"><div className="metric-label"><Clock3 size={15}/> PROCESSING TIME</div><strong>{result?<>{result.processing_ms} <small>ms</small></>:'—'}</strong><span>{result?'inference complete':'Ready when you are'}</span></div></div>
          <div className="preview-head"><div><b>Media preview</b><span>Bounding boxes appear after detection</span></div>{result&&(result.annotated_image||result.annotated_video_url)&&<button className="download-btn" onClick={download}><ArrowDownToLine size={15}/> Save result</button>}</div>
          <div className={`preview ${preview?'preview-loaded':''}`}>{preview ? (isVideo?<video src={result?.annotated_video_url || preview} controls/>:<img src={result?.annotated_image?`data:image/jpeg;base64,${result.annotated_image}`:preview} alt={result?'Annotated bag detection result':'Uploaded godown media'}/>) : <div className="preview-empty"><div className="preview-art"><div className="art-box"><Box size={27}/></div><span className="art-corner tl"/><span className="art-corner tr"/><span className="art-corner bl"/><span className="art-corner br"/></div><b>Your preview will appear here</b><span>Upload an image or video to get started</span></div>}{result&&<div className="preview-badge"><Check size={12}/> {result.count} {isVideo?'unique bags':'bags detected'}</div>}</div>
          <div className="preview-foot"><div><span className="legend-dot"/> Bag detection</div><span>{file?file.name:'No media selected'}</span></div>
        </section>
      </div>
      <section className="workflow"><div className="workflow-title"><span className="section-kicker">HOW IT WORKS</span><span>From upload to inventory in seconds</span></div><div className="steps"><div className="step"><div className="step-icon"><ImagePlus size={17}/></div><div><b>Upload media</b><span>Add a photo or video</span></div></div><div className="step-line"/><div className="step"><div className="step-icon"><ScanLine size={17}/></div><div><b>AI scans bags</b><span>Each visible bag is located</span></div></div><div className="step-line"/><div className="step"><div className="step-icon"><Box size={17}/></div><div><b>Get your count</b><span>Review boxes and results</span></div></div></div></section>
      <footer><span>© 2026 Godown Management System</span><span>Built for smarter warehouse operations <span className="footer-dot">·</span> Bag counting workspace</span></footer>
    </main>
  </div>
}
