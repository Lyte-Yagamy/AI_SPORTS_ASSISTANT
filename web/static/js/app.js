/**
 * AI Sports Assistant — SPA Router & Logic
 * ==========================================
 * Manages page navigation, video upload, SSE streaming,
 * score bar animations, and result rendering.
 */

// ─────────────────────────────────────────────
//  State
// ─────────────────────────────────────────────
const State = {
  currentSport:     null,
  currentActivity:  null,
  currentShot:      null,
  inputMode:        null,    // 'webcam' | 'video'
  uploadedPath:     null,
  sessionId:        null,
  analysisType:     null,    // 'batting' | 'bowling'
  isBowling:        false,
  user:             null,    // Logged-in user info: { id, username }
};

const navStack = [];

// ─────────────────────────────────────────────
//  Page Navigation
// ─────────────────────────────────────────────
function showPage(pageId, pushHistory = true) {
  const current = document.querySelector('.page.active');
  if (current && pushHistory) navStack.push(current.id);

  document.querySelectorAll('.page').forEach(p => {
    p.classList.remove('active');
  });

  const next = document.getElementById(pageId);
  if (!next) { console.error('Page not found:', pageId); return; }
  next.classList.add('active');
  next.style.animation = 'none';
  next.offsetHeight;    // reflow
  next.style.animation = 'pageIn 0.45s cubic-bezier(0.4, 0, 0.2, 1) forwards';

  // Specific triggers when loading pages
  if (pageId === 'page-reports') {
    loadReportsDashboard();
  }

  updateBreadcrumb(pageId);
  window.scrollTo(0, 0);
}

function goBack() {
  if (navStack.length > 0) {
    const prev = navStack.pop();
    showPage(prev, false);
  }
}

// ─────────────────────────────────────────────
//  Breadcrumb
// ─────────────────────────────────────────────
const breadcrumbMap = {
  'page-welcome':       [],
  'page-sports':        ['Home'],
  'page-mode':          ['Home', 'Cricket'],
  'page-activity':      ['Home', 'Cricket', 'Training'],
  'page-batting-shots': ['Home', 'Cricket', 'Training', 'Batting'],
  'page-bowling':       ['Home', 'Cricket', 'Training', 'Bowling'],
  'page-running':       ['Home', 'Cricket', 'Training', 'Analysis'],
  'page-results':       ['Home', 'Cricket', 'Training', 'Results'],
  'page-auth':          ['Home', 'Authentication'],
  'page-reports':       ['Home', 'Athlete Reports'],
};

function updateBreadcrumb(pageId) {
  const crumbs = breadcrumbMap[pageId] || [];
  const nav    = document.getElementById('breadcrumb-nav');
  const back   = document.getElementById('back-btn');

  if (!crumbs.length) {
    nav.style.display = 'none';
    return;
  }
  nav.style.display = 'flex';

  const crumbEl = document.getElementById('breadcrumb-trail');
  crumbEl.innerHTML = crumbs
    .map((c, i) => `<span class="crumb${i === crumbs.length - 1 ? ' crumb-active' : ''}">${c}</span>`)
    .join('<span class="crumb-sep">›</span>');

  back.style.display = navStack.length > 0 ? 'flex' : 'none';
}

// ─────────────────────────────────────────────
//  Sport Selection
// ─────────────────────────────────────────────
function selectSport(sport) {
  if (sport !== 'cricket') {
    showToast('🔜 Coming Soon! This sport is not yet available.', 'info');
    return;
  }
  State.currentSport = sport;
  showPage('page-mode');
}

// ─────────────────────────────────────────────
//  Mode Selection
// ─────────────────────────────────────────────
function selectMode(mode) {
  if (mode === 'referee') {
    showToast('🔜 Referee Mode is coming soon! Stay tuned.', 'info');
    return;
  }
  showPage('page-activity');
}

// ─────────────────────────────────────────────
//  Activity Selection
// ─────────────────────────────────────────────
function selectActivity(activity) {
  State.currentActivity = activity;
  if (activity === 'batting') {
    showPage('page-batting-shots');
  } else {
    State.isBowling = true;
    showPage('page-bowling');
  }
}

// ─────────────────────────────────────────────
//  Shot / Bowling Selection → Input Modal
// ─────────────────────────────────────────────
function selectShot(shotKey, shotName) {
  State.currentShot   = shotKey;
  State.isBowling     = false;
  State.analysisType  = 'batting';

  document.getElementById('modal-shot-name').textContent = shotName;
  document.getElementById('modal-bowling-note').style.display = 'none';
  document.getElementById('modal-webcam-btn').style.display   = 'flex';
  openInputModal();
}

function selectBowling() {
  State.isBowling    = true;
  State.analysisType = 'bowling';

  document.getElementById('modal-shot-name').textContent      = 'Fast Bowling Analysis';
  document.getElementById('modal-bowling-note').style.display = 'block';
  document.getElementById('modal-webcam-btn').style.display   = 'none';
  openInputModal();
}

function openInputModal() {
  const overlay = document.getElementById('modal-overlay');
  overlay.classList.add('visible');
  resetUploadZone();
}

function closeInputModal() {
  document.getElementById('modal-overlay').classList.remove('visible');
  resetUploadZone();
}

function resetUploadZone() {
  State.uploadedPath = null;
  document.getElementById('upload-preview').style.display   = 'none';
  document.getElementById('upload-zone').style.display      = 'flex';
  document.getElementById('video-preview').src              = '';
  document.getElementById('start-video-btn').style.display  = 'none';
  document.getElementById('file-input').value               = '';

  // Reset progress bar elements
  const progressWrap = document.getElementById('upload-progress-wrap');
  const progressBar  = document.getElementById('upload-progress-bar');
  const progressText = document.getElementById('upload-progress-text');
  if (progressWrap) progressWrap.style.display = 'none';
  if (progressBar) progressBar.style.width = '0%';
  if (progressText) progressText.textContent = 'Uploading: 0%';

  const btn = document.getElementById('start-video-btn');
  if (btn) {
    btn.style.display = 'none';
    btn.textContent   = '▶ Start Analysis';
    btn.disabled      = false;
  }
}

// ─────────────────────────────────────────────
//  Webcam Mode
// ─────────────────────────────────────────────
function chooseWebcam() {
  State.inputMode = 'webcam';
  closeInputModal();
  startAnalysis();
}

// ─────────────────────────────────────────────
//  Video Upload
// ─────────────────────────────────────────────
function triggerFileInput() {
  document.getElementById('file-input').click();
}

function onFileSelected(input) {
  const file = input.files[0];
  if (!file) return;
  previewVideo(file);
}

function previewVideo(file) {
  const url = URL.createObjectURL(file);
  document.getElementById('video-preview').src     = url;
  document.getElementById('upload-preview').style.display = 'block';
  document.getElementById('upload-zone').style.display    = 'none';
  document.getElementById('upload-filename').textContent  = file.name;
  document.getElementById('start-video-btn').style.display = 'flex';
}

// Drag-and-drop
const uploadZone = document.getElementById('upload-zone');
if (uploadZone) {
  uploadZone.addEventListener('dragover', e => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
  });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
  uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) {
      document.getElementById('file-input').files = e.dataTransfer.files;
      previewVideo(file);
    }
  });
}

async function uploadAndStart() {
  const fileInput = document.getElementById('file-input');
  const file      = fileInput.files[0];
  if (!file) { showToast('Please select a video file first.', 'error'); return; }

  const btn = document.getElementById('start-video-btn');
  const progressWrap = document.getElementById('upload-progress-wrap');
  const progressBar  = document.getElementById('upload-progress-bar');
  const progressText = document.getElementById('upload-progress-text');

  // Hide start button and show progress indicator
  if (btn) btn.style.display = 'none';
  if (progressWrap) progressWrap.style.display = 'block';
  if (progressBar) progressBar.style.width = '0%';
  if (progressText) progressText.textContent = 'Uploading: 0%';

  const formData = new FormData();
  formData.append('video', file);

  try {
    const data = await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/upload');

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          const percent = Math.round((event.loaded / event.total) * 100);
          if (progressBar) progressBar.style.width = percent + '%';
          if (progressText) progressText.textContent = `Uploading: ${percent}%`;
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText));
          } catch (e) {
            reject(new Error('Invalid response from server'));
          }
        } else {
          try {
            const errData = JSON.parse(xhr.responseText);
            reject(new Error(errData.error || 'Server error ' + xhr.status));
          } catch (e) {
            reject(new Error('Server error ' + xhr.status));
          }
        }
      };

      xhr.onerror = () => reject(new Error('Network error during upload'));
      xhr.send(formData);
    });

    if (data.error) throw new Error(data.error);

    State.uploadedPath = data.path;
    State.inputMode    = 'video';
    const savedPath    = data.path;   // Save before closeInputModal resets it
    closeInputModal();
    State.uploadedPath = savedPath;   // Restore — resetUploadZone() wiped it
    startAnalysis();
  } catch (err) {
    if (btn) {
      btn.style.display = 'flex';
      btn.textContent   = '▶ Start Analysis';
      btn.disabled      = false;
    }
    if (progressWrap) progressWrap.style.display = 'none';
    showToast('Upload failed: ' + err.message, 'error');
  }
}

// ─────────────────────────────────────────────
//  Start Analysis
// ─────────────────────────────────────────────
async function startAnalysis() {
  showPage('page-running');
  clearTerminal();

  const isWebcam = State.inputMode === 'webcam';
  const isBowl   = State.isBowling;

  // Update running page labels
  document.getElementById('running-title').textContent =
    isBowl ? 'BOWLING ANALYSIS RUNNING' : 'BATTING ANALYSIS RUNNING';

  if (isWebcam) {
    addTerminalLine('system', '🖥️  OpenCV window opening on your desktop...');
    addTerminalLine('system', '👍  Show thumbs-up to start, then play your shot.');
    addTerminalLine('system', '📊  Results will appear here automatically when done.');
    addTerminalLine('system', '─'.repeat(55));
  } else if (isBowl) {
    addTerminalLine('system', '🎬  Video loaded. OpenCV window opening...');
    addTerminalLine('system', '⎵   Press SPACE in the OpenCV window to record a delivery.');
    addTerminalLine('system', '📊  Results will appear here automatically when done.');
    addTerminalLine('system', '─'.repeat(55));
  } else {
    addTerminalLine('system', '🎬  Processing video...');
    addTerminalLine('system', '─'.repeat(55));
  }

  try {
    let sessionRes, sessionData;

    if (isBowl) {
      sessionRes  = await fetch('/api/analyze/bowling', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ video_path: State.uploadedPath }),
      });
    } else {
      sessionRes  = await fetch('/api/analyze/batting', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({
          shot:       State.currentShot,
          mode:       State.inputMode,
          video_path: State.uploadedPath || '',
        }),
      });
    }

    sessionData = await sessionRes.json();
    if (sessionData.error) throw new Error(sessionData.error);

    State.sessionId = sessionData.session_id;
    startStreaming(State.sessionId);

  } catch (err) {
    addTerminalLine('error', '❌ Failed to start analysis: ' + err.message);
  }
}

// ─────────────────────────────────────────────
//  SSE Streaming
// ─────────────────────────────────────────────
let activeEventSource = null;

function startStreaming(sessionId) {
  if (activeEventSource) activeEventSource.close();

  const es = new EventSource(`/api/stream/${sessionId}`);
  activeEventSource = es;

  es.onmessage = (e) => {
    const data = JSON.parse(e.data);

    if (data.error) {
      addTerminalLine('error', '❌ ' + data.error);
      es.close();
      return;
    }

    if (data.line) {
      const cls = classifyLine(data.line);
      addTerminalLine(cls, data.line);
    }

    if (data.done) {
      es.close();
      activeEventSource = null;
      addTerminalLine('success', '✅ Analysis complete! Loading results...');
      setTimeout(() => showResults(data.results, data.type), 1200);
    }
  };

  es.onerror = () => {
    es.close();
    activeEventSource = null;
    addTerminalLine('error', '⚠️  Connection lost. Check if the server is still running.');
  };
}

function classifyLine(line) {
  if (!line) return 'info';
  const l = line.toLowerCase();
  if (l.includes('error') || l.includes('not played'))   return 'error';
  if (l.includes('complete') || l.includes('score') || l.includes('total')) return 'success';
  if (l.includes('starting') || l.includes('locked') || l.includes('detected')) return 'accent';
  if (l.includes('[runner]') || l.includes('==='))        return 'dim';
  return 'info';
}

// ─────────────────────────────────────────────
//  Terminal
// ─────────────────────────────────────────────
function clearTerminal() {
  document.getElementById('terminal-output').innerHTML = '';
}

function addTerminalLine(cls, text) {
  const el  = document.createElement('div');
  el.className = `t-line t-${cls}`;
  el.textContent = text;
  const term = document.getElementById('terminal-output');
  term.appendChild(el);
  term.scrollTop = term.scrollHeight;
}

// ─────────────────────────────────────────────
//  Results Rendering
// ─────────────────────────────────────────────
function showResults(results, type) {
  if (!results) {
    showPage('page-results');
    document.getElementById('results-container').innerHTML =
      '<p class="no-results">No results were returned. Please try again.</p>';
    return;
  }

  showPage('page-results');

  if (type === 'bowling') {
    renderBowlingResults(results);
  } else {
    renderBattingResults(results);
  }
}

function renderBattingResults(r) {
  const container = document.getElementById('results-container');

  if (!r.shot_played) {
    container.innerHTML = `
      <div class="results-error-box">
        <div class="error-icon">⚠️</div>
        <h3>Shot Not Detected</h3>
        <p>The analysis couldn't detect a cricket shot. Make sure you are visible in the frame and play the shot clearly.</p>
      </div>`;
    return;
  }

  const scores    = r.scores || {};
  const total     = r.total  || { value: 0, max: 40 };
  const pct       = (total.value / total.max) * 100;
  const grade     = letterGrade(pct);
  const shotLabel = shotDisplayName(State.currentShot);

  // Build score cards HTML
  const scoreCards = Object.entries(scores).map(([key, s]) => {
    const barPct = Math.min((s.value / s.max) * 100, 100);
    return `
      <div class="score-card" style="animation-delay:${Object.keys(scores).indexOf(key) * 0.12}s">
        <div class="score-card-label">${s.label}</div>
        <div class="score-values">
          <span class="score-num" data-target="${s.value}">0</span>
          <span class="score-denom">/ ${s.max}</span>
        </div>
        <div class="score-bar-track">
          <div class="score-bar-fill" data-pct="${barPct}" style="width:0%"></div>
        </div>
      </div>`;
  }).join('');

  container.innerHTML = `
    <div class="results-header">
      <div class="results-sport-tag">🏏 BATTING ANALYSIS</div>
      <h2 class="results-title">${shotLabel}</h2>
    </div>

    <div class="total-score-row">
      <div class="total-score-circle">
        <svg viewBox="0 0 120 120">
          <circle cx="60" cy="60" r="52" class="circle-bg"/>
          <circle cx="60" cy="60" r="52" class="circle-fill"
            stroke-dasharray="${(pct / 100) * 327} 327"
            stroke-dashoffset="0"/>
        </svg>
        <div class="circle-content">
          <span class="circle-score" data-target="${total.value}">0</span>
          <span class="circle-max">/ ${total.max}</span>
        </div>
      </div>
      <div class="total-details">
        <div class="grade-badge grade-${grade.replace('+','p')}">${grade}</div>
        <div class="total-label">Overall Score</div>
        <div class="total-pct">${pct.toFixed(1)}% accuracy</div>
      </div>
    </div>

    <div class="score-grid">${scoreCards}</div>

    ${r.feedback && r.feedback.length > 0 ? `
    <div class="feedback-section glass-card" style="margin-top: 32px; padding: 28px; text-align: left; background: var(--glass); border: 1px solid var(--glass-border); border-radius: var(--radius);">
      <h3 style="font-family: var(--font-head); font-size: 15px; letter-spacing: 2px; color: var(--cyan); margin-bottom: 18px; display: flex; align-items: center; gap: 10px; font-weight: 600;">
        💡 AI BIOMECHANICAL FEEDBACK
      </h3>
      <ul style="list-style: none; display: flex; flex-direction: column; gap: 14px;">
        ${r.feedback.map(tip => `
          <li style="font-size: 13.5px; line-height: 1.6; color: var(--text-sec); display: flex; align-items: flex-start; gap: 10px;">
            <span style="color: var(--cyan); font-size: 14px; margin-top: 2px;">✦</span>
            <span>${tip}</span>
          </li>
        `).join('')}
      </ul>
    </div>
    ` : ''}

    <div class="results-actions">
      ${r.report_id ? `
      <a href="/api/reports/${r.report_id}/pdf" class="btn-cta" style="padding: 14px 28px; text-decoration: none; display: inline-flex; align-items: center; justify-content: center; gap: 8px; font-weight: 700; font-family: var(--font-head); font-size: 11px; letter-spacing: 2.5px; color: #000; box-shadow: 0 0 25px rgba(0,212,255,0.3); border-radius:50px; background: linear-gradient(135deg, var(--cyan) 0%, #a78bfa 100%);" target="_blank">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3">
          <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3"/>
        </svg>
        DOWNLOAD PDF REPORT
      </a>` : ''}

      ${State.user ? `
      <button class="btn-primary" onclick="showPage('page-reports')" style="border-radius: 50px; padding: 14px 28px; font-family: var(--font-head); font-size: 11px; letter-spacing: 2px;">📋 MY DASHBOARD</button>` : ''}

      <button class="btn-secondary" onclick="analyzeAgain()" style="border-radius: 50px; padding: 14px 28px; font-family: var(--font-head); font-size: 11px; letter-spacing: 2px;">🔄 ANALYZE AGAIN</button>
      <button class="btn-secondary" onclick="showPage('page-welcome')" style="border-radius: 50px; padding: 14px 28px; font-family: var(--font-head); font-size: 11px; letter-spacing: 2px;">🏠 GO HOME</button>
    </div>`;

  // Animate with short timeout to prevent race conditions during CSS transitions
  setTimeout(() => {
    animateScoreBars();
    animateCounters();
    animateCircle(pct, total.value);
  }, 150);
}

function renderBowlingResults(r) {
  const container = document.getElementById('results-container');
  const delivery  = r.delivery || {};
  const overall   = r.overall  || { value: 0, max: 10 };
  const grade     = r.grade    || letterGrade((overall.value / overall.max) * 100);
  const pct       = (overall.value / overall.max) * 100;

  const deliveryCards = Object.entries(delivery).map(([key, d], i) => {
    const barPct = Math.min((d.value / d.max) * 100, 100);
    return `
      <div class="score-card" style="animation-delay:${i * 0.1}s">
        <div class="score-card-label">${d.label}</div>
        ${d.desc ? `<div class="score-desc">${d.desc}</div>` : ''}
        <div class="score-values">
          <span class="score-num" data-target="${d.value}">0</span>
          <span class="score-denom">/ ${d.max}</span>
        </div>
        <div class="score-bar-track">
          <div class="score-bar-fill" data-pct="${barPct}" style="width:0%"></div>
        </div>
      </div>`;
  }).join('');

  const hasTraj = Object.keys(delivery).length > 0;

  container.innerHTML = `
    <div class="results-header">
      <div class="results-sport-tag">🏏 BOWLING ANALYSIS</div>
      <h2 class="results-title">Fast Bowling Scorecard</h2>
    </div>

    <div class="total-score-row">
      <div class="total-score-circle">
        <svg viewBox="0 0 120 120">
          <circle cx="60" cy="60" r="52" class="circle-bg"/>
          <circle cx="60" cy="60" r="52" class="circle-fill"
            stroke-dasharray="${(pct / 100) * 327} 327"
            stroke-dashoffset="0"/>
        </svg>
        <div class="circle-content">
          <span class="circle-score" data-target="${overall.value}">0</span>
          <span class="circle-max">/ ${overall.max}</span>
        </div>
      </div>
      <div class="total-details">
        <div class="grade-badge grade-${(grade || 'B').replace('+','p')}">${grade || 'B'}</div>
        <div class="total-label">Delivery Score</div>
        <div class="total-pct">${pct.toFixed(1)}% accuracy</div>
      </div>
    </div>

    ${hasTraj ? `
    <h3 class="section-title">📊 Delivery Scorecard</h3>
    <div class="score-grid">${deliveryCards}</div>
    ` : '<p class="no-results">Not enough trajectory data for a delivery scorecard.</p>'}

    ${r.feedback && r.feedback.length > 0 ? `
    <div class="feedback-section glass-card" style="margin-top: 32px; margin-bottom: 32px; padding: 28px; text-align: left; background: var(--glass); border: 1px solid var(--glass-border); border-radius: var(--radius);">
      <h3 style="font-family: var(--font-head); font-size: 15px; letter-spacing: 2px; color: var(--cyan); margin-bottom: 18px; display: flex; align-items: center; gap: 10px; font-weight: 600;">
        💡 AI PERFORMANCE & POSTURE FEEDBACK
      </h3>
      <ul style="list-style: none; display: flex; flex-direction: column; gap: 14px;">
        ${r.feedback.map(tip => `
          <li style="font-size: 13.5px; line-height: 1.6; color: var(--text-sec); display: flex; align-items: flex-start; gap: 10px;">
            <span style="color: var(--cyan); font-size: 14px; margin-top: 2px;">✦</span>
            <span>${tip}</span>
          </li>
        `).join('')}
      </ul>
    </div>
    ` : ''}

    <div class="traj-section">
      <h3 class="section-title">🎯 Ball Trajectory</h3>
      <div class="traj-image-box">
        <img id="traj-img" src="${r.trajectory_image ? `/uploads/${r.trajectory_image}` : `/api/bowling-image?t=${Date.now()}`}" 
             alt="Ball trajectory" 
             onerror="this.parentElement.innerHTML='<p class=traj-no-img>Trajectory image not available.</p>'" />
      </div>
    </div>

    <div class="results-actions">
      ${r.report_id ? `
      <a href="/api/reports/${r.report_id}/pdf" class="btn-cta" style="padding: 14px 28px; text-decoration: none; display: inline-flex; align-items: center; justify-content: center; gap: 8px; font-weight: 700; font-family: var(--font-head); font-size: 11px; letter-spacing: 2.5px; color: #000; box-shadow: 0 0 25px rgba(0,212,255,0.3); border-radius:50px; background: linear-gradient(135deg, var(--cyan) 0%, #a78bfa 100%);" target="_blank">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3">
          <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3"/>
        </svg>
        DOWNLOAD PDF REPORT
      </a>` : ''}

      ${State.user ? `
      <button class="btn-primary" onclick="showPage('page-reports')" style="border-radius: 50px; padding: 14px 28px; font-family: var(--font-head); font-size: 11px; letter-spacing: 2px;">📋 MY DASHBOARD</button>` : ''}

      <button class="btn-secondary" onclick="analyzeBowlingAgain()" style="border-radius: 50px; padding: 14px 28px; font-family: var(--font-head); font-size: 11px; letter-spacing: 2px;">🔄 ANALYZE AGAIN</button>
      <button class="btn-secondary" onclick="showPage('page-welcome')" style="border-radius: 50px; padding: 14px 28px; font-family: var(--font-head); font-size: 11px; letter-spacing: 2px;">🏠 GO HOME</button>
    </div>`;

  // Animate with short timeout to prevent race conditions during CSS transitions
  setTimeout(() => {
    animateScoreBars();
    animateCounters();
    animateCircle(pct, overall.value);
  }, 150);
}

// ─────────────────────────────────────────────
//  Animations
// ─────────────────────────────────────────────
function animateScoreBars() {
  document.querySelectorAll('.score-bar-fill').forEach((bar, i) => {
    const pct = parseFloat(bar.dataset.pct) || 0;
    setTimeout(() => {
      bar.style.transition = 'width 1.4s cubic-bezier(0.4, 0, 0.2, 1)';
      bar.style.width      = pct + '%';
    }, 300 + i * 100);
  });
}

function animateCounters() {
  document.querySelectorAll('.score-num[data-target]').forEach((el, i) => {
    const target = parseFloat(el.dataset.target) || 0;
    let current  = 0;
    const step   = target / 40;
    setTimeout(() => {
      const timer = setInterval(() => {
        current += step;
        if (current >= target) { current = target; clearInterval(timer); }
        el.textContent = current.toFixed(2);
      }, 25);
    }, 400 + i * 80);
  });
}

function animateCircle(pct, score) {
  const fill = document.querySelector('.circle-fill');
  const num  = document.querySelector('.circle-score');
  if (!fill || !num) return;

  const circumference = 327;
  const target        = (pct / 100) * circumference;

  fill.style.strokeDasharray  = `0 ${circumference}`;
  fill.style.transition       = 'stroke-dasharray 1.6s cubic-bezier(0.4, 0, 0.2, 1) 0.2s';
  setTimeout(() => {
    fill.style.strokeDasharray = `${target} ${circumference}`;
  }, 100);

  let cur = 0;
  const step = score / 50;
  const timer = setInterval(() => {
    cur += step;
    if (cur >= score) { cur = score; clearInterval(timer); }
    num.textContent = cur.toFixed(2);
  }, 30);
}

// ─────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────
function letterGrade(pct) {
  if (pct >= 88) return 'A+';
  if (pct >= 75) return 'A';
  if (pct >= 63) return 'B+';
  if (pct >= 50) return 'B';
  if (pct >= 38) return 'C';
  return 'D';
}

const SHOT_NAMES = {
  backfoot_defense: 'Backfoot Defense',
  forward_defense:  'Forward Defense',
  backfoot_drive:   'Backfoot Drive',
  cover_drive:      'Cover Drive',
  on_drive:         'On Drive',
  straight_drive:   'Straight Drive',
  hook_shot:        'Hook Shot',
  pull_shot:        'Pull Shot',
  square_cut:       'Square Cut',
  sweep_shot:       'Sweep Shot',
  upper_cut:        'Upper Cut',
};

function shotDisplayName(key) {
  return SHOT_NAMES[key] || key;
}

function analyzeAgain() {
  navStack.length = 0;
  State.currentShot   = null;
  State.inputMode     = null;
  State.uploadedPath  = null;
  State.sessionId     = null;
  showPage('page-batting-shots', false);
}

function analyzeBowlingAgain() {
  navStack.length = 0;
  State.uploadedPath = null;
  State.sessionId    = null;
  showPage('page-bowling', false);
}

// ─────────────────────────────────────────────
//  Toast Notification
// ─────────────────────────────────────────────
function showToast(message, type = 'info') {
  const toast = document.getElementById('toast');
  toast.textContent = message;
  toast.className   = `toast toast-${type} toast-show`;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => {
    toast.classList.remove('toast-show');
  }, 3500);
}

// ─────────────────────────────────────────────
//  Particle Canvas
// ─────────────────────────────────────────────
function initParticles() {
  const canvas = document.getElementById('particles-canvas');
  if (!canvas) return;
  const ctx    = canvas.getContext('2d');
  let W, H, particles;

  function resize() {
    W = canvas.width  = window.innerWidth;
    H = canvas.height = window.innerHeight;
  }

  function createParticles() {
    particles = Array.from({ length: 80 }, () => ({
      x:    Math.random() * W,
      y:    Math.random() * H,
      r:    Math.random() * 2.5 + 0.5,
      vx:   (Math.random() - 0.5) * 0.4,
      vy:   (Math.random() - 0.5) * 0.4,
      a:    Math.random() * 0.6 + 0.1,
      hue:  Math.random() > 0.6 ? 195 : (Math.random() > 0.5 ? 150 : 48),
    }));
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    particles.forEach(p => {
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < -10) p.x = W + 10;
      if (p.x > W + 10) p.x = -10;
      if (p.y < -10) p.y = H + 10;
      if (p.y > H + 10) p.y = -10;

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `hsla(${p.hue}, 100%, 70%, ${p.a})`;
      ctx.fill();
    });

    // Draw faint connection lines
    particles.forEach((p, i) => {
      for (let j = i + 1; j < particles.length; j++) {
        const q    = particles[j];
        const dist = Math.hypot(p.x - q.x, p.y - q.y);
        if (dist < 120) {
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(q.x, q.y);
          ctx.strokeStyle = `rgba(0, 212, 255, ${0.08 * (1 - dist / 120)})`;
          ctx.lineWidth   = 0.5;
          ctx.stroke();
        }
      }
    });

    requestAnimationFrame(draw);
  }

  resize();
  createParticles();
  draw();
  window.addEventListener('resize', () => { resize(); createParticles(); });
}

// ─────────────────────────────────────────────
//  Init
// ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initParticles();
  checkSession(); // Check user session on app start

  // Keyboard: Escape closes modal
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeInputModal();
  });

  // Click outside modal closes it
  document.getElementById('modal-overlay')?.addEventListener('click', e => {
    if (e.target.id === 'modal-overlay') closeInputModal();
  });

  // Re-init upload zone drag/drop after DOM is ready
  const uz = document.getElementById('upload-zone');
  if (uz) {
    uz.addEventListener('dragover', e => { e.preventDefault(); uz.classList.add('drag-over'); });
    uz.addEventListener('dragleave', () => uz.classList.remove('drag-over'));
    uz.addEventListener('drop', e => {
      e.preventDefault();
      uz.classList.remove('drag-over');
      const file = e.dataTransfer.files[0];
      if (file) {
        document.getElementById('file-input').files = e.dataTransfer.files;
        previewVideo(file);
      }
    });
  }
});

// ─────────────────────────────────────────────
//  Authentication Logic
// ─────────────────────────────────────────────
async function checkSession() {
  try {
    const res = await fetch('/api/auth/session');
    const data = await res.json();
    if (data.logged_in) {
      State.user = data.user;
    } else {
      State.user = null;
    }
  } catch (err) {
    console.error('Session check failed:', err);
    State.user = null;
  }
  renderAuthNav();
}

function renderAuthNav() {
  const container = document.getElementById('auth-nav-section');
  if (!container) return;
  
  if (State.user) {
    container.innerHTML = `
      <span class="auth-user-name" style="margin-right: 4px;">👤 ${State.user.username}</span>
      <button class="btn-auth-nav" onclick="showPage('page-reports')">📋 My Reports</button>
      <button class="btn-auth-nav" onclick="handleLogout()">Logout</button>
    `;
  } else {
    container.innerHTML = `
      <button class="btn-auth-nav" onclick="showAuthPage()">Login / Sign Up</button>
    `;
  }
}

function showAuthPage() {
  switchAuthTab('login');
  showPage('page-auth');
}

function switchAuthTab(mode) {
  const loginTab = document.getElementById('tab-login');
  const regTab = document.getElementById('tab-register');
  const loginForm = document.getElementById('form-login');
  const regForm = document.getElementById('form-register');
  
  if (mode === 'login') {
    loginTab.classList.add('active');
    regTab.classList.remove('active');
    loginForm.style.display = 'block';
    regForm.style.display = 'none';
  } else {
    loginTab.classList.remove('active');
    regTab.classList.add('active');
    loginForm.style.display = 'none';
    regForm.style.display = 'block';
  }
}

async function handleLoginSubmit(event) {
  event.preventDefault();
  const usernameInput = document.getElementById('login-username');
  const passwordInput = document.getElementById('login-password');
  
  const username = usernameInput.value;
  const password = passwordInput.value;
  
  try {
    const res = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password })
    });
    
    const data = await res.json();
    if (res.ok) {
      State.user = data.user;
      renderAuthNav();
      showToast('Logged in successfully!', 'success');
      showPage('page-sports');
      
      usernameInput.value = '';
      passwordInput.value = '';
    } else {
      showToast(data.error || 'Login failed', 'error');
    }
  } catch (err) {
    showToast('Network error during login', 'error');
  }
}

async function handleRegisterSubmit(event) {
  event.preventDefault();
  const usernameInput = document.getElementById('reg-username');
  const passwordInput = document.getElementById('reg-password');
  const confirmInput = document.getElementById('reg-password-confirm');
  
  const username = usernameInput.value.trim();
  const password = passwordInput.value;
  const confirm = confirmInput.value;
  
  if (password !== confirm) {
    showToast('Passwords do not match', 'error');
    return;
  }
  
  try {
    const res = await fetch('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password })
    });
    
    const data = await res.json();
    if (res.ok) {
      State.user = data.user;
      renderAuthNav();
      showToast('Registration successful! Logged in.', 'success');
      showPage('page-sports');
      
      usernameInput.value = '';
      passwordInput.value = '';
      confirmInput.value = '';
    } else {
      showToast(data.error || 'Registration failed', 'error');
    }
  } catch (err) {
    showToast('Network error during registration', 'error');
  }
}

async function handleLogout() {
  try {
    const res = await fetch('/api/auth/logout', { method: 'POST' });
    if (res.ok) {
      State.user = null;
      renderAuthNav();
      showToast('Logged out successfully', 'info');
      showPage('page-welcome');
    } else {
      showToast('Logout failed', 'error');
    }
  } catch (err) {
    showToast('Network error during logout', 'error');
  }
}

// ─────────────────────────────────────────────
//  Reports Dashboard Logic
// ─────────────────────────────────────────────
async function loadReportsDashboard() {
  if (!State.user) {
    showToast('Please log in to view reports', 'error');
    showAuthPage();
    return;
  }
  
  const grid = document.getElementById('reports-grid');
  const empty = document.getElementById('reports-empty-state');
  grid.innerHTML = '<p class="no-results">Loading reports...</p>';
  empty.style.display = 'none';
  
  try {
    const res = await fetch('/api/reports');
    if (!res.ok) {
      if (res.status === 401) {
        State.user = null;
        renderAuthNav();
        showAuthPage();
        return;
      }
      throw new Error('Failed to load reports');
    }
    
    const data = await res.json();
    if (!data.reports || data.reports.length === 0) {
      grid.innerHTML = '';
      empty.style.display = 'block';
      return;
    }
    
    empty.style.display = 'none';
    const cards = data.reports.map(r => {
      // Parse sqlite timestamp (e.g. 2026-06-02 04:02:31)
      // Standardize to UTC for consistent display
      const t = r.created_at.replace(' ', 'T') + 'Z';
      const date = new Date(t);
      const dateStr = date.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' }) + ' ' + 
                      date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
                      
      const isBatting = r.analysis_type === 'batting';
      const typeLabel = isBatting ? '🏏 BATTING' : '🎯 BOWLING';
      const subTypeLabel = r.sub_type.replace('_', ' ').toUpperCase();
      
      const scoreVal = r.total_score || 0;
      const maxVal = r.max_score || (isBatting ? 40 : 50);
      const pct = ((scoreVal / maxVal) * 100).toFixed(1);
      const grade = letterGrade(parseFloat(pct));
      
      return `
        <div class="report-item-card">
          <div class="report-item-header">
            <span class="report-item-tag ${isBatting ? 'tag-batting' : 'tag-bowling'}">${typeLabel}</span>
            <span class="report-item-date">${dateStr}</span>
          </div>
          <h4 class="report-item-title">${subTypeLabel}</h4>
          <div class="report-item-score-row">
            <div class="report-item-score">
              ${scoreVal.toFixed(1)} <span>/ ${maxVal.toFixed(1)}</span>
              <div style="font-size: 11px; color: var(--text-dim); font-family: var(--font-body); margin-top: 4px; font-weight: 500; letter-spacing: 0.5px;">${pct}% ACCURACY</div>
            </div>
            <div class="grade-badge grade-${grade.replace('+', 'p')}" style="font-size: 15px; padding: 4px 10px; margin: 0; min-width: 44px; height: fit-content;">${grade}</div>
          </div>
          <div class="report-item-actions">
            <button class="btn-primary" onclick="viewReportDetails(${r.id})" style="border-radius: var(--radius-sm); padding: 8px 12px; font-size: 11px; font-weight: 600; letter-spacing: 1px;">VIEW DETAILS</button>
            <a href="/api/reports/${r.id}/pdf" class="btn-cta" style="border-radius: var(--radius-sm); padding: 8px 12px; font-size: 11px; font-weight: 600; letter-spacing: 1.5px; text-decoration: none; display: inline-flex; align-items: center; justify-content: center; color: #000; background: linear-gradient(135deg, var(--cyan) 0%, #a78bfa 100%);" target="_blank">PDF</a>
          </div>
        </div>
      `;
    }).join('');
    
    grid.innerHTML = cards;
  } catch (err) {
    grid.innerHTML = `<p class="no-results" style="color:var(--red);">⚠️ Error loading dashboard: ${err.message}</p>`;
  }
}

async function viewReportDetails(reportId) {
  try {
    showToast('Loading report details...', 'info');
    const res = await fetch(`/api/reports/${reportId}`);
    if (!res.ok) throw new Error('Could not fetch report details');
    
    const report = await res.json();
    
    // Set active states
    State.currentSport = 'cricket';
    State.analysisType = report.analysis_type;
    State.isBowling = report.analysis_type === 'bowling';
    
    if (report.analysis_type === 'batting') {
      State.currentShot = report.sub_type;
      const mockResults = {
        shot_played: true,
        scores: report.scores,
        total: { value: report.total_score, max: report.max_score },
        feedback: report.feedback,
        report_id: report.id
      };
      showResults(mockResults, 'batting');
    } else {
      const mockResults = {
        ...report.scores,
        feedback: report.feedback,
        report_id: report.id,
        trajectory_image: report.trajectory_image
      };
      showResults(mockResults, 'bowling');
    }
  } catch (err) {
    showToast(`Error: ${err.message}`, 'error');
  }
}

