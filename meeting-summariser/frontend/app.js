/**
 * AI Meeting Summariser — Frontend JavaScript
 */

const API_BASE = "http://localhost:8080";

let selectedAudioFile = null;
let selectedDocFile   = null;
let selectedUrl       = null;
let inputMode         = "audio"; // "audio" | "doc" | "url"

// ── Tab switching (also defined inline in HTML) ───────────────────────────────
window.switchInputTab = function(mode) {
  inputMode = mode;
  selectedAudioFile = null;
  selectedDocFile   = null;
  selectedUrl       = null;
  document.getElementById("process-btn").disabled = true;
  document.getElementById("error-box").classList.add("hidden");
};

// ── Audio drop zone ───────────────────────────────────────────────────────────
const audioDropZone = document.getElementById("drop-zone-audio");
const audioInput    = document.getElementById("audio-input");

audioDropZone.addEventListener("click", () => audioInput.click());
audioDropZone.addEventListener("dragover",  e => { e.preventDefault(); audioDropZone.classList.add("drag-over"); });
audioDropZone.addEventListener("dragleave", () => audioDropZone.classList.remove("drag-over"));
audioDropZone.addEventListener("drop", e => {
  e.preventDefault(); audioDropZone.classList.remove("drag-over");
  if (e.dataTransfer.files[0]) handleAudioFile(e.dataTransfer.files[0]);
});
audioInput.addEventListener("change", () => { if (audioInput.files[0]) handleAudioFile(audioInput.files[0]); });

function handleAudioFile(file) {
  selectedAudioFile = file;
  inputMode = "audio";
  const info = document.getElementById("audio-file-info");
  info.textContent = "🎵 " + file.name + "  (" + (file.size/1024/1024).toFixed(2) + " MB)";
  info.style.display = "block";
  document.getElementById("process-btn").disabled = false;
}

// ── Document drop zone ────────────────────────────────────────────────────────
const docDropZone = document.getElementById("drop-zone-doc");
const docInput    = document.getElementById("doc-input");

docDropZone.addEventListener("click", () => docInput.click());
docDropZone.addEventListener("dragover",  e => { e.preventDefault(); docDropZone.classList.add("drag-over"); });
docDropZone.addEventListener("dragleave", () => docDropZone.classList.remove("drag-over"));
docDropZone.addEventListener("drop", e => {
  e.preventDefault(); docDropZone.classList.remove("drag-over");
  if (e.dataTransfer.files[0]) handleDocFile(e.dataTransfer.files[0]);
});
docInput.addEventListener("change", () => { if (docInput.files[0]) handleDocFile(docInput.files[0]); });

function handleDocFile(file) {
  selectedDocFile = file;
  inputMode = "doc";
  const info = document.getElementById("doc-file-info");
  info.textContent = "📄 " + file.name + "  (" + (file.size/1024/1024).toFixed(2) + " MB)";
  info.style.display = "block";
  document.getElementById("process-btn").disabled = false;
}

// ── URL load ──────────────────────────────────────────────────────────────────
document.getElementById("url-load-btn").addEventListener("click", function() {
  const val = document.getElementById("url-input").value.trim();
  if (!val) { showError("Please paste a URL first."); return; }
  try { new URL(val); } catch(e) { showError("Please enter a valid URL starting with https://"); return; }
  selectedUrl = val;
  inputMode   = "url";
  hideError();
  let label = val;
  try { const u = new URL(val); label = u.hostname + u.pathname; if (label.length > 65) label = label.slice(0,62)+"..."; } catch(e){}
  const info = document.getElementById("url-info");
  info.textContent = "🔗 " + label;
  info.style.display = "block";
  document.getElementById("process-btn").disabled = false;
});
document.getElementById("url-input").addEventListener("keydown", e => { if (e.key === "Enter") document.getElementById("url-load-btn").click(); });

// ── Process button ────────────────────────────────────────────────────────────
document.getElementById("process-btn").addEventListener("click", async () => {
  if (inputMode === "audio" && !selectedAudioFile) { showError("Please select an audio or video file."); return; }
  if (inputMode === "doc"   && !selectedDocFile)   { showError("Please select a document file."); return; }
  if (inputMode === "url"   && !selectedUrl)        { showError("Please load a URL first."); return; }

  hideError();
  setProcessing(true);
  showProgress();

  [0,1500,3000,4500].forEach((delay,i) => setTimeout(() => activateStep(i+1), delay));

  try {
    let response;

    if (inputMode === "audio") {
      const fd = new FormData();
      fd.append("audio", selectedAudioFile);
      fd.append("model_size",  document.getElementById("model-size").value);
      fd.append("summary_ratio", (document.getElementById("summary-ratio").value / 100).toString());
      fd.append("manual_notes", document.getElementById("manual-notes").value);
      fd.append("reference_transcript", document.getElementById("reference-transcript").value);
      response = await fetch(API_BASE + "/api/process", { method: "POST", body: fd });

    } else if (inputMode === "doc") {
      const fd = new FormData();
      fd.append("document", selectedDocFile);
      fd.append("summary_ratio", (document.getElementById("summary-ratio").value / 100).toString());
      fd.append("manual_notes", document.getElementById("manual-notes").value);
      fd.append("reference_transcript", document.getElementById("reference-transcript").value);
      response = await fetch(API_BASE + "/api/process-doc", { method: "POST", body: fd });

    } else {
      response = await fetch(API_BASE + "/api/process-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: selectedUrl,
          model_size: document.getElementById("model-size").value,
          summary_ratio: parseFloat(document.getElementById("summary-ratio").value) / 100,
          manual_notes: document.getElementById("manual-notes").value,
          reference_transcript: document.getElementById("reference-transcript").value,
        }),
      });
    }

    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Server error. Please try again.");
    completeAllSteps();
    renderResults(data);

  } catch(err) {
    showError(err.message);
    hideProgress();
  } finally {
    setProcessing(false);
  }
});

// ── Progress ──────────────────────────────────────────────────────────────────
function showProgress() {
  document.getElementById("progress-section").classList.remove("hidden");
  document.getElementById("results-section").classList.add("hidden");
  for (let i=1;i<=4;i++) {
    document.getElementById("step-"+i).classList.remove("done","active");
    document.getElementById("step-"+i+"-status").textContent = "⏳";
  }
}
function hideProgress() { document.getElementById("progress-section").classList.add("hidden"); }
function activateStep(n) {
  for (let i=1;i<n;i++) {
    document.getElementById("step-"+i).classList.add("done"); document.getElementById("step-"+i).classList.remove("active");
    document.getElementById("step-"+i+"-status").textContent = "✅";
  }
  const s = document.getElementById("step-"+n);
  if (s) { s.classList.add("active"); document.getElementById("step-"+n+"-status").textContent = "🔄"; }
}
function completeAllSteps() {
  for (let i=1;i<=4;i++) {
    document.getElementById("step-"+i).classList.add("done"); document.getElementById("step-"+i).classList.remove("active");
    document.getElementById("step-"+i+"-status").textContent = "✅";
  }
}

// ── Render Results ────────────────────────────────────────────────────────────
function renderResults(data) {
  renderMetricsBar(data.evaluation||{}, data.action_item_count, (data.key_points||[]).length);
  document.getElementById("summary-text").textContent = data.summary || "No summary generated.";

  const kpList = document.getElementById("keypoints-list");
  kpList.innerHTML = "";
  (data.key_points||[]).forEach(p => { const li=document.createElement("li"); li.textContent=p; kpList.appendChild(li); });

  renderActionItems(data.action_items||[]);
  document.getElementById("transcript-text").textContent = data.transcript || "";
  renderEvaluation(data.evaluation||{});

  const dlBtn = document.getElementById("download-btn");
  if (data.pdf_download_url) { dlBtn.href = API_BASE + data.pdf_download_url; dlBtn.style.display = "inline-flex"; }
  else { dlBtn.style.display = "none"; }

  const rs = document.getElementById("results-section");
  rs.classList.remove("hidden");
  rs.scrollIntoView({ behavior: "smooth" });
}

function renderMetricsBar(m, actionCount, kpCount) {
  const bar = document.getElementById("metrics-bar");
  bar.innerHTML = "";
  [
    { label:"Duration",     value: m.audio_duration_minutes!=null ? m.audio_duration_minutes+" min" : "—" },
    { label:"Processing",   value: m.processing_time_seconds!=null ? m.processing_time_seconds+"s" : "—" },
    { label:"Compression",  value: m.compression_ratio_percent!=null ? m.compression_ratio_percent+"%" : "—", good: m.compression_within_target },
    { label:"Key Points",   value: kpCount!=null ? kpCount : "—" },
    { label:"Action Items", value: actionCount!=null ? actionCount : "—" },
    { label:"WER",          value: m.word_error_rate_percent!=null ? m.word_error_rate_percent+"%" : "N/A", good: m.wer_within_target },
  ].forEach(({label,value,good}) => {
    const c = document.createElement("div");
    c.className = "metric-chip"+(good===true?" good":good===false?" warn":"");
    c.innerHTML = '<span class="chip-label">'+label+'</span><span class="chip-value">'+value+'</span>';
    bar.appendChild(c);
  });
}

function renderActionItems(items) {
  const el = document.getElementById("actions-list");
  el.innerHTML = "";
  if (!items.length) { el.innerHTML='<p class="no-items">No action items detected.</p>'; return; }
  items.forEach((item,i) => {
    const d = document.createElement("div"); d.className="action-item";
    const badges = [];
    if (item.assignee)       badges.push('<span class="badge badge-assignee">👤 '+item.assignee+'</span>');
    if (item.has_deadline)   badges.push('<span class="badge badge-deadline">📅 Has Deadline</span>');
    if (item.confidence_score) badges.push('<span class="badge badge-score">Score: '+item.confidence_score+'</span>');
    d.innerHTML = '<div class="action-text"><strong>'+(i+1)+'.</strong> '+escapeHtml(item.text)+'</div>'
      +(badges.length?'<div class="action-badges">'+badges.join("")+'</div>':"");
    el.appendChild(d);
  });
}

function renderEvaluation(ev) {
  const el = document.getElementById("evaluation-content");
  el.innerHTML = "";
  const grid = document.createElement("div"); grid.className="eval-grid";
  [
    {label:"Audio Duration",       value:ev.audio_duration_minutes!=null?ev.audio_duration_minutes+" min":"—",       note:"Supported range: 1–60 min"},
    {label:"Processing Time",      value:ev.processing_time_seconds!=null?ev.processing_time_seconds+"s":"—",         note:"Total pipeline time"},
    {label:"Compression Ratio",    value:ev.compression_ratio_percent!=null?ev.compression_ratio_percent+"%":"—",     note:"Target: 15–25%", pass:ev.compression_within_target},
    {label:"Summary Length Ratio", value:ev.summary_length_ratio_percent!=null?ev.summary_length_ratio_percent+"%":"—",note:"Summary / total sentences"},
    {label:"Key Points",           value:ev.key_points_extracted!=null?ev.key_points_extracted:"—",                   note:"Top-ranked sentences"},
    {label:"Action Items",         value:ev.action_items_detected!=null?ev.action_items_detected:"—",                 note:"NLP keyword detection"},
    {label:"Word Error Rate",      value:ev.word_error_rate_percent!=null?ev.word_error_rate_percent+"%":"N/A",        note:"Target: < 20%", pass:ev.wer_within_target},
    {label:"Transcript Words",     value:ev.transcript_word_count!=null?ev.transcript_word_count:"—",                 note:"Full transcript"},
  ].forEach(({label,value,note,pass}) => {
    const c=document.createElement("div");
    c.className="eval-card"+(pass===true?" pass":pass===false?" fail":"");
    c.innerHTML='<div class="eval-label">'+label+'</div><div class="eval-value">'+value+'</div><div class="eval-note">'+note+'</div>';
    grid.appendChild(c);
  });
  el.appendChild(grid);
  const cmp = ev.manual_vs_ai_comparison;
  if (cmp) {
    const t=document.createElement("div"); t.className="eval-section-title"; t.textContent="Manual Notes vs AI Comparison"; el.appendChild(t);
    const g2=document.createElement("div"); g2.className="eval-grid";
    [{label:"F1 Score",value:cmp.f1_score,note:"Harmonic mean"},{label:"Overlap",value:cmp.overlap_score,note:"Jaccard similarity"},
     {label:"Precision",value:cmp.precision,note:"AI words in manual"},{label:"Recall",value:cmp.recall,note:"Manual words in AI"}]
    .forEach(({label,value,note}) => {
      const c=document.createElement("div"); c.className="eval-card";
      c.innerHTML='<div class="eval-label">'+label+'</div><div class="eval-value">'+value+'</div><div class="eval-note">'+note+'</div>';
      g2.appendChild(c);
    });
    el.appendChild(g2);
  }
}

// ── Result tabs ───────────────────────────────────────────────────────────────
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b=>b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(c=>c.classList.add("hidden"));
    btn.classList.add("active");
    document.getElementById("tab-"+btn.dataset.tab).classList.remove("hidden");
  });
});

// ── Helpers ───────────────────────────────────────────────────────────────────
function setProcessing(active) {
  document.getElementById("process-btn").disabled = active;
  document.getElementById("btn-text").textContent = active ? "Processing..." : "⚡ Process Meeting";
  document.getElementById("btn-spinner").classList.toggle("hidden", !active);
}
function showError(msg) { document.getElementById("error-message").textContent=msg; document.getElementById("error-box").classList.remove("hidden"); }
function hideError()    { document.getElementById("error-box").classList.add("hidden"); }
function escapeHtml(t)  { const d=document.createElement("div"); d.appendChild(document.createTextNode(t)); return d.innerHTML; }
