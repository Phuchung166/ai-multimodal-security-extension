/**
 * DeepGuard AI — popup.js
 * Controller chính của Extension Popup
 * 
 * Kiến trúc:
 *  - ApiService     : Giao tiếp với Backend FastAPI
 *  - StateManager   : Quản lý state toàn cục
 *  - UIController   : Cập nhật DOM
 *  - DeepfakeModule : Logic hiển thị Deepfake results
 *  - PhishingModule : Logic hiển thị Phishing results
 *  - XAIModule      : Hiển thị giải thích AI
 */

// ============================================================
// CONFIG — Thay đổi API_BASE_URL khi deploy backend
// ============================================================
const CONFIG = {
  API_BASE_URL: 'http://localhost:8000',
  ENDPOINTS: {
    health: '/health',
    deepfake: '/api/v1/deepfake/analyze',
    videoDeepfake: '/api/v1/deepfake/video/analyze',
    phishing: '/api/v1/phishing/analyze',
    fusion: '/api/v1/fusion/analyze',
  },
  RISK_THRESHOLD: 70,
};

// ============================================================
// STATE
// ============================================================
const State = {
  currentUrl: '',
  scanMode: 'full',
  isScanning: false,
  mediaItems: [],
  currentTabId: null,
  mediaMode: 'image',
  mediaFilter: '',
  selectedImages: new Set(),
  selectedVideo: null,
  mediaResults: new Map(),
  mediaAbortController: null,
  mediaSessionId: null,
  mediaActiveId: null,
  mediaProgress: '',
  mediaNotice: '',
  mediaStageDetail: '',
  mediaQueueIds: [],
  mediaStatuses: new Map(),
  mediaStartedAt: 0,
  mediaSegment: null,
  mediaTimer: null,
  results: null,
  settings: {
    apiEndpoint: CONFIG.API_BASE_URL,
    enableDeepfake: true,
    enablePhishing: true,
    autoScan: false,
    showXai: true,
    riskThreshold: CONFIG.RISK_THRESHOLD,
  },
};

function buildSafePagePayload(pageUrl, domFeatures = {}) {
  const parsed = new URL(pageUrl);
  if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname) {
    throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
  }
  const original = String(pageUrl || '');
  const path = parsed.pathname || '/';
  const queryParameterCount = parsed.search ? parsed.search.slice(1).split('&').filter(Boolean).length : 0;
  const metrics = {
    url_length: Math.min(4096, original.length),
    path_length: Math.min(4096, path.length),
    path_depth: Math.min(128, path.split('/').filter(Boolean).length),
    query_parameter_count: Math.min(256, queryParameterCount),
    special_character_count: Math.min(4096, [...original].filter(ch => !/[\p{L}\p{N}./:?&=#%-]/u.test(ch)).length),
  };
  parsed.username = '';
  parsed.password = '';
  parsed.pathname = '/';
  parsed.search = '';
  parsed.hash = '';
  const safeDom = { ...(domFeatures || {}), page_url_metrics: metrics };
  delete safeDom.page_text;
  return { url: parsed.origin + '/', dom: safeDom };
}

function redactPhishingResultForStorage(result) {
  if (!result || typeof result !== 'object') return result;
  const copy = JSON.parse(JSON.stringify(result));
  if (copy.content_analysis) delete copy.content_analysis.title;
  return copy;
}

// ============================================================
// API SERVICE — Swap ra model thật ở đây
// ============================================================
const ApiService = {
  async checkHealth(baseUrl) {
    const res = await fetch(`${baseUrl}${CONFIG.ENDPOINTS.health}`, {
      signal: AbortSignal.timeout(3000),
    });
    return res.json();
  },

  /**
   * Phân tích Deepfake
   * @param {string} pageUrl - URL của trang
   * @param {Array}  mediaItems - [{src, type}] danh sách hình ảnh/video
   * @returns {DeepfakeResult}
   */
  async startMediaSession(mode, signal) {
    const res = await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
      signal: combineRequestTimeout(signal),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body.session_id;
  },

  async finishMediaSession(sessionId) {
    if (!sessionId) return;
    try {
      await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
        signal: AbortSignal.timeout(3000),
      });
    } catch { /* Session expires server-side if the connection was lost. */ }
  },

  async analyzeDeepfake(pageUrl, mediaItems, signal, sessionId) {

    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.deepfake}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Scan-Session-ID': sessionId },
      body: JSON.stringify({ url: pageUrl, media: mediaItems }),
      signal: combineRequestTimeout(signal),
    });
    const payload = await res.json();
    if (!res.ok) {
      const error = new Error(payload.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return payload;
  },

  async analyzeVideo(pageUrl, payload, signal) {
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.videoDeepfake}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: pageUrl, ...payload }),
      signal: combineRequestTimeout(signal),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },

  /**
   * Phân tích Phishing/Scam
   * @param {string} pageUrl - URL đầy đủ
   * @param {string} pageContent - Nội dung text của trang (từ content script)
   * @param {object} domFeatures - Đặc trưng DOM (forms, links, etc.)
   * @returns {PhishingResult}
   */
  async analyzePhishing(pageUrl, pageContent, domFeatures) {
    const safePage = buildSafePagePayload(pageUrl, domFeatures);

    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.phishing}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: safePage.url, content: pageContent, dom: safePage.dom }),
      signal: AbortSignal.timeout(65000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },

  async analyzeFusion(pageUrl, mediaItems, pageData) {
    const safePage = buildSafePagePayload(pageUrl, pageData.dom || {});
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.fusion}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: safePage.url, media: mediaItems, content: pageData.content || '', dom: safePage.dom }),
      signal: AbortSignal.timeout(65000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },
};

function combineRequestTimeout(signal) {
  const timeout = AbortSignal.timeout(65000);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

function isRetryableScanError(error) {
  if (!error || error.name === 'AbortError') return false;
  return error.name === 'TimeoutError' || error instanceof TypeError ||
    error.status === 408 || error.status === 429 || (error.status >= 500 && error.status <= 599);
}

// ============================================================
// RISK HELPERS
// ============================================================
function getRiskLevel(score) {
  if (score >= 70) return 'danger';
  if (score >= 40) return 'warning';
  return 'safe';
}

function getPipelineStatusLabel(status) {
  return ({ COMPLETED: 'Hoàn tất', PARTIAL: 'Phân tích một phần', NO_DATA: 'Thiếu dữ liệu đầu vào', MODEL_NOT_CONFIGURED: 'Chưa cấu hình model',
    MODEL_ERROR: 'Model gặp lỗi', PROCESSING: 'Đang xử lý', MOCK: 'MOCK · kiểm thử tích hợp', CANCELLED: 'Đã hủy', API_UNAVAILABLE: 'API không khả dụng',
    UNAVAILABLE: 'Không khả dụng', UNVALIDATED: 'Chưa được kiểm định', VALIDATED: 'Đã được kiểm định', NOT_AVAILABLE: 'Chưa có dữ liệu', UNKNOWN: 'Chưa xác định',
    COMPLETED_WITH_WARNINGS: 'Hoàn tất kèm cảnh báo' })[status] || String(status || 'Chưa rõ trạng thái');
}

function getRiskLabel(score) {
  if (score >= 70) return 'Rủi ro cao';
  if (score >= 40) return 'Cần chú ý';
  return 'Rủi ro thấp';
}

function getScoreColor(score) {
  if (score >= 70) return 'score-danger';
  if (score >= 40) return 'score-warning';
  return 'score-safe';
}

function getBarClass(score) {
  if (score >= 70) return 'bar-danger';
  if (score >= 40) return 'bar-warning';
  return 'bar-safe';
}

function getXaiColor(weight, direction) {
  if (direction === 'negative') return `rgba(16,185,129,${0.3 + weight * 0.7})`;
  if (weight > 0.3) return `rgba(244,63,94,${0.3 + weight * 0.7})`;
  return `rgba(245,158,11,${0.3 + weight * 0.7})`;
}

// ============================================================
// RING ANIMATION (SVG circle)
// ============================================================
function animateRing(score, level) {
  const ring = document.getElementById('ringFill');
  const val = document.getElementById('gaugeValue');
  const circle = document.getElementById('riskCircle');
  const total = 238.76; // 2 * π * r (r=38)

  // Gradient color per level
  const gradMap = { safe: 'url(#ringGradSafe)', warning: 'url(#ringGradWarn)', danger: 'url(#ringGradDanger)' };
  ring.setAttribute('stroke', gradMap[level] || 'url(#ringGrad)');

  const offset = total - (score / 100) * total;
  setTimeout(() => {
    ring.style.strokeDashoffset = offset;
    circle.className = `risk-score-circle ${level}`;

    let current = 0;
    const step = score / 40;
    const timer = setInterval(() => {
      current = Math.min(current + step, score);
      val.textContent = Math.round(current);
      if (current >= score) clearInterval(timer);
    }, 25);
  }, 80);
}

// ============================================================
// UI CONTROLLER
// ============================================================
const UI = {
  showMainView() {
    document.getElementById('mainView').style.display = 'flex';
    document.getElementById('deepfakeDetailView').style.display = 'none';
    document.getElementById('phishingDetailView').style.display = 'none';
    document.getElementById('settingsView').style.display = 'none';
  },

  showView(viewId) {
    document.getElementById('mainView').style.display = 'none';
    document.getElementById('deepfakeDetailView').style.display = 'none';
    document.getElementById('phishingDetailView').style.display = 'none';
    document.getElementById('settingsView').style.display = 'none';
    document.getElementById(viewId).style.display = 'flex';
  },

  setUrl(url) {
    const el = document.getElementById('currentUrl');
    try {
      const parsed = new URL(url);
      el.textContent = parsed.hostname;
      el.title = parsed.hostname;
      const https = document.getElementById('httpsLabel');
      if (https) {
        https.textContent = parsed.protocol === 'https:' ? 'HTTPS' : 'HTTP';
        https.className = `https-label ${parsed.protocol === 'https:' ? 'secure' : 'insecure'}`;
      }
    } catch {
      el.textContent = 'Trang này không hỗ trợ quét';
      el.title = '';
      const https = document.getElementById('httpsLabel');
      if (https) { https.textContent = 'N/A'; https.className = 'https-label'; }
    }
  },

  setPageInfo(tab) {
    this.setUrl(tab?.url || '');
    const title = document.getElementById('siteTitle');
    if (title) {
      title.textContent = String(tab?.title || '').trim() || 'Chưa có tiêu đề trang';
      title.title = title.textContent;
    }
  },

  setAnalyzing() {
    const badge = document.getElementById('riskBadge');
    const urlDot = document.getElementById('urlStatusDot');

    badge.textContent = 'Đang quét...';
    badge.className = 'risk-badge';
    document.getElementById('gaugeValue').textContent = '--';
    document.getElementById('riskStatusDot').className = 'status-dot analyzing';
    document.getElementById('riskStatusText').textContent = 'Đang phân tích trang...';
    document.getElementById('riskCard').className = 'risk-card';
    document.getElementById('riskCircle').className = 'risk-score-circle';
    urlDot.className = 'url-status';

    // Reset sub-scores
    document.getElementById('deepfakeSubVal').textContent = '--';
    document.getElementById('phishingSubVal').textContent = '--';
    document.getElementById('deepfakeSubBar').style.width = '0%';
    document.getElementById('phishingSubBar').style.width = '0%';

    // Reset ring
    const ring = document.getElementById('ringFill');
    if (ring) ring.style.strokeDashoffset = '238.76';

    ['deepfake', 'phishing'].forEach(m => {
      document.getElementById(`${m}Status`).innerHTML = '<div class="status-dot analyzing"></div>';
      document.getElementById(`${m}Body`).innerHTML = '<div class="module-idle-state">Đang phân tích...</div>';
    });

    document.getElementById('xaiPanel').style.display = 'none';
  },

  renderOverallResult(deepfakeResult = {}, phishingResult = {}, fusionResult = {}) {
    const branchScore = result => result?.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const df = branchScore(deepfakeResult);
    const ph = branchScore(phishingResult);
    const combined = fusionResult.fusion_score_available === true
      && fusionResult.assessment_status === 'VALIDATED'
      && fusionResult.fusion_validation_status === 'VALIDATED'
      && fusionResult.status === 'COMPLETED'
      && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(fusionResult.score_type)
      && Number.isFinite(fusionResult.combined_score)
      ? fusionResult.combined_score : null;
    const assessmentStatus = fusionResult.assessment_status || fusionResult.status || 'MODEL_NOT_CONFIGURED';
    const statusLabel = ({
      UNVALIDATED: 'Đánh giá tổng hợp chưa được kiểm định', UNAVAILABLE: 'Đánh giá tổng hợp không khả dụng',
      VALIDATED: 'Đánh giá tổng hợp đã kiểm định', ERROR: 'Lỗi đánh giá tổng hợp',
    })[assessmentStatus] || getPipelineStatusLabel(assessmentStatus);
    const riskCard = document.getElementById('riskCard');
    const badge = document.getElementById('riskBadge');
    const dot = document.getElementById('riskStatusDot');
    const text = document.getElementById('riskStatusText');
    document.getElementById('urlStatusDot').className = 'url-status';
    if (combined === null) {
      riskCard.className = 'risk-card';
      badge.className = 'risk-badge';
      badge.textContent = statusLabel;
      dot.className = `status-dot ${fusionResult.status === 'PROCESSING' ? 'analyzing' : 'idle'}`;
      text.textContent = fusionResult.overall_assessment?.summary || fusionResult.recommendation || statusLabel;
      document.getElementById('gaugeValue').textContent = '--';
      document.getElementById('ringFill').style.strokeDashoffset = '238.76';
    } else {
      const suppliedLevel = String(fusionResult.risk_level || '').toLowerCase();
      const level = ['safe', 'warning', 'danger'].includes(suppliedLevel) ? suppliedLevel : getRiskLevel(combined);
      const riskLabel = ({ safe: 'Rủi ro thấp', low: 'Rủi ro thấp', warning: 'Cần chú ý', medium: 'Cần chú ý', danger: 'Rủi ro cao', high: 'Rủi ro cao', critical: 'Rủi ro nghiêm trọng' })[suppliedLevel]
        || fusionResult.risk_level || getRiskLabel(combined);
      riskCard.className = `risk-card ${level}`;
      badge.className = `risk-badge ${level}`;
      badge.textContent = riskLabel;
      document.getElementById('urlStatusDot').className = `url-status ${level}`;
      dot.className = `status-dot ${level}`;
      text.textContent = `${riskLabel} · ${combined.toFixed(1)}/100`;
      animateRing(combined, level);
    }
    for (const [name, score] of [['deepfake', df], ['phishing', ph]]) {
      const value = document.getElementById(`${name}SubVal`);
      const bar = document.getElementById(`${name}SubBar`);
      if (score === null) {
        value.textContent = getPipelineStatusLabel((name === 'deepfake' ? deepfakeResult : phishingResult).status || 'NO_DATA');
        value.className = 'sub-score-val';
        bar.style.width = '0%';
      } else {
        value.textContent = score.toFixed(1);
        value.className = 'sub-score-val';
        bar.style.width = `${score}%`;
        bar.className = 'progress-fill';
        bar.style.background = 'var(--indigo)';
      }
    }
  },

  renderSingleBranchResult(name, result) {
    const score = result?.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result?.score_type)
      && Number.isFinite(result?.overall_score) ? result.overall_score : null;
    const label = score === null
      ? `${getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED')}${name === 'phishing' && result?.heuristic_analysis ? ' · chỉ có luật heuristic' : ''}`
      : `${score.toFixed(1)}/100 · điểm model`;
    document.getElementById('riskCard').className = 'risk-card';
    document.getElementById('riskBadge').className = 'risk-badge';
    document.getElementById('riskBadge').textContent = label;
    document.getElementById('riskStatusDot').className = 'status-dot idle';
    document.getElementById('riskStatusText').textContent = 'Điểm từ một mô-đun; chưa có đánh giá tổng hợp.';
    document.getElementById('gaugeValue').textContent = '--';
    document.getElementById('ringFill').style.strokeDashoffset = '238.76';
    for (const branch of ['deepfake', 'phishing']) {
      const selected = branch === name;
      const value = document.getElementById(`${branch}SubVal`);
      const bar = document.getElementById(`${branch}SubBar`);
      value.textContent = selected && score !== null ? score.toFixed(0) : selected ? getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED') : '--';
      if (selected && score !== null) {
        value.className = 'sub-score-val';
        bar.style.width = `${score}%`;
        bar.className = 'progress-fill';
        bar.style.background = 'var(--indigo)';
      } else bar.style.width = '0%';
    }
  },

  renderDeepfakeModule(result = {}) {
    const score = result.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const level = 'idle';
    const card = document.getElementById('deepfakeCard');
    card.className = `module-card ${level}`;
    document.getElementById('deepfakeStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;
    document.getElementById('deepfakeCount').textContent = score === null
      ? getPipelineStatusLabel(result.status || 'NO_DATA')
      : `${result.media_count ?? 0} mục · ${result.flagged_count ?? 0} bị gắn cờ${result.status === 'MOCK' ? ' · MOCK' : ''}`;
    document.getElementById('deepfakeBody').innerHTML = score === null
      ? `<div class="module-idle-state">${escapeHtml(result.error || getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>`
      : `<div class="module-score-display"><span class="module-score-val">${score.toFixed(1)}</span><span class="module-score-label">Điểm model / 100 · ${escapeHtml(result.classification || 'chưa phân loại')}</span></div><div class="mini-bar"><div class="mini-bar-fill" style="width:${score}%;background:var(--indigo)"></div></div>`;
  },

  renderPhishingModule(result = {}) {
    const score = result.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const heuristic = result.heuristic_analysis;
    const level = 'idle';
    document.getElementById('phishingCard').className = `module-card ${level}`;
    document.getElementById('phishingStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;
    document.getElementById('phishingSignals').textContent = score === null
      ? `${getPipelineStatusLabel(result.status || 'NO_DATA')}${heuristic ? ` · ${result.rule_indicators?.length || 0} dấu hiệu theo luật` : ''}`
      : `${result.signals_count ?? 0} tín hiệu${result.status === 'MOCK' ? ' · MOCK' : ''}`;
    document.getElementById('phishingBody').innerHTML = score === null
      ? `<div class="module-idle-state">${escapeHtml(result.error || getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>${heuristic && Number.isFinite(Number(heuristic.score)) ? `<div class="module-score-display"><span class="module-score-val">${Number(heuristic.score).toFixed(0)}</span><span class="module-score-label">Điểm heuristic / 100 · ${escapeHtml(heuristic.risk_level || 'tạm thời')} · không phải xác suất hay điểm model</span></div><div class="empty-detail-desc">${escapeHtml(heuristic.disclaimer || 'Điểm thấp không đủ để kết luận trang an toàn.')}</div>` : ''}`
      : `<div class="module-score-display"><span class="module-score-val">${score.toFixed(1)}</span><span class="module-score-label">Điểm model / 100 · ${escapeHtml(result.classification || 'chưa phân loại')}</span></div><div class="mini-bar"><div class="mini-bar-fill" style="width:${score}%;background:var(--indigo)"></div></div>`;
  },

  renderXAI(deepfakeResult, phishingResult, fusionResult = {}) {
    if (!State.settings.showXai) return;

    const panel = document.getElementById('xaiPanel');
    panel.style.display = 'block';
    const container = document.getElementById('xaiFactors');
    const bundleMarkup = (title, bundle, source) => {
      if (!bundle) return '';
      const items = Array.isArray(bundle.items) ? bundle.items : [];
      const status = escapeHtml(getPipelineStatusLabel(bundle.status || 'NOT_AVAILABLE'));
      const rows = items.map(item => {
        const evidence = (item.evidence || []).map(value => `<div class="signal-desc">${escapeHtml(value)}</div>`).join('');
        const contribution = Number.isFinite(item.contribution)
          ? `<div class="signal-desc">Mức đóng góp do model cung cấp: ${item.contribution} ${escapeHtml(item.contribution_scale || '')}</div>` : '';
        return `<div class="xai-factor"><div class="xai-factor-name">${escapeHtml(item.name)} <span style="color:var(--text-muted);font-size:9px">[${escapeHtml(source)}]</span></div>${evidence}${contribution}</div>`;
      }).join('');
      return `<div class="detail-section"><div class="detail-section-title">${escapeHtml(title)} · ${status}${bundle.method ? ` · ${escapeHtml(bundle.method)}` : ''}</div>${rows || `<div class="empty-detail-desc">${escapeHtml(bundle.message || 'Model chưa trả về bằng chứng giải thích khả dụng.')}</div>`}${(bundle.limitations || []).map(value => `<div class="empty-detail-desc">${escapeHtml(value)}</div>`).join('')}</div>`;
    };
    const fusionSummary = fusionResult.overall_assessment?.summary || fusionResult.recommendation;
    const fusionItems = fusionResult.combined_indicators || [];
    const fusionPanel = fusionResult.status ? `<div class="detail-section"><div class="detail-section-title">Đánh giá tổng hợp · ${escapeHtml(getPipelineStatusLabel(fusionResult.assessment_status || fusionResult.status))}</div><div class="empty-detail-desc">${escapeHtml(fusionSummary || 'Chưa có đánh giá tổng hợp.')}</div>${fusionResult.fusion_strategy ? `<div class="signal-desc">Chiến lược: ${escapeHtml(fusionResult.fusion_strategy)} · kiểm định: ${escapeHtml(getPipelineStatusLabel(fusionResult.fusion_validation_status || 'UNKNOWN'))}</div>` : ''}${fusionResult.fusion_validation_dataset ? `<div class="signal-desc">Tập dữ liệu kiểm định: ${escapeHtml(fusionResult.fusion_validation_dataset)}</div>` : ''}${fusionResult.fusion_calibration_method ? `<div class="signal-desc">Phương pháp hiệu chuẩn: ${escapeHtml(fusionResult.fusion_calibration_method)}</div>` : ''}${(fusionResult.missing_branches || []).map(name => `<div class="signal-desc">Mô-đun không khả dụng: ${escapeHtml(name)}</div>`).join('')}${(fusionResult.explanation?.missing_information || []).map(value => `<div class="empty-detail-desc">${escapeHtml(value)}</div>`).join('')}${fusionItems.length ? `<div class="signal-desc">Có ${fusionItems.length} dấu hiệu tổng hợp trong chi tiết kết quả.</div>` : ''}</div>` : '';
    container.innerHTML = [
      bundleMarkup('Giải thích model Deepfake', deepfakeResult?.explanation, 'Model Deepfake'),
      bundleMarkup('Giải thích model Phishing', phishingResult?.model_explanation, 'Model Phishing'),
      bundleMarkup('Giải thích theo luật Phishing', phishingResult?.rule_explanation, 'Luật heuristic'),
      fusionPanel,
    ].filter(Boolean).join('') || '<div class="empty-detail-desc">Chưa có giải thích XAI hoặc kết quả tổng hợp.</div>';
  },
};

// ============================================================
// CHROME API SAFE HELPERS (Tương thích cả Extension & Preview)
// ============================================================
async function safeGetActiveTab() {
  try {
    if (typeof chrome !== 'undefined' && chrome.tabs && chrome.tabs.query) {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab && tab.url) return tab;
    }
  } catch (e) {
    console.warn('[DeepGuard] chrome.tabs not available, using fallback:', e);
  }
  return { id: null, url: '' };
}

async function safeStorageGet(key) {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
      return await chrome.storage.local.get(key);
    }
  } catch (e) { }
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : {};
  } catch (e) { return {}; }
}

async function safeStorageSet(data) {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
      return await chrome.storage.local.set(data);
    }
  } catch (e) { }
  try {
    for (const [k, v] of Object.entries(data)) {
      localStorage.setItem(k, JSON.stringify(v));
    }
  } catch (e) { }
}

// ============================================================
// DEEPFAKE DETAIL VIEW
// ============================================================
const MAX_SCAN_IMAGES = 10;
const MAX_VIDEO_SECONDS = 120;

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return 'Không rõ thời lượng';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

async function sendPageMessage(tabId, message, pageUrl = State.currentUrl) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) {
    throw new Error('Không thể kết nối tới tab hiện tại để lấy dữ liệu trang.');
  }
  try {
    return await chrome.tabs.sendMessage(tabId, message);
  } catch (firstError) {
    const url = String(pageUrl || '');
    if (/^(chrome|edge|about|devtools|chrome-extension|view-source):/i.test(url)) {
      throw new Error('Chrome chặn extension đọc trang hệ thống. Hãy mở một trang web HTTP/HTTPS rồi thử lại.');
    }
    if (url.startsWith('file://')) {
      throw new Error('Hãy bật “Allow access to file URLs” trong chrome://extensions cho extension này rồi thử lại.');
    }
    if (!chrome.scripting?.executeScript) {
      throw new Error('Content script chưa sẵn sàng. Hãy tải lại trang và extension rồi thử lại.');
    }
    try {
      await chrome.scripting.executeScript({ target: { tabId }, files: ['content/content_script.js'] });
      return await chrome.tabs.sendMessage(tabId, message);
    } catch (injectError) {
      throw new Error(`Không thể đọc nội dung tab. Hãy tải lại trang hoặc kiểm tra quyền truy cập của extension. ${injectError.message || firstError.message || ''}`.trim());
    }
  }
}

async function discoverMedia() {
  const tab = await safeGetActiveTab();
  State.currentUrl = tab.url || State.currentUrl;
  State.currentTabId = tab.id || null;
  const response = await sendPageMessage(tab.id, { action: 'getMediaItems' }, tab.url);
  const items = Array.isArray(response?.media) ? response.media : [];
  await Promise.all(items.filter(item => item.type === 'video').map(async item => {
    try {
      const metadata = await sendPageMessage(tab.id, { action: 'getVideoMetadata', id: item.id }, tab.url);
      if (metadata?.ok) Object.assign(item, metadata);
    } catch { /* Keep the video listed with unknown duration. */ }
  }));
  return items;
}

async function collectPageScanInput(tab = null) {
  const activeTab = tab || await safeGetActiveTab();
  const payload = await sendPageMessage(activeTab.id, { action: 'getPageScanInput' }, activeTab.url);
  return payload || { url: activeTab.url || State.currentUrl, content: '', dom: {} };
}

async function persistMediaResults() {
  if (!State.currentTabId) return;
  await safeStorageSet({
    [`media_scan_v2_${State.currentTabId}`]: {
      url: State.currentUrl,
      results: Object.fromEntries(State.mediaResults),
      ts: Date.now(),
    },
  });
}

function setMediaMode(mode) {
  if (State.isScanning) return;
  if (mode === 'video' && State.selectedImages.size) State.selectedImages.clear();
  if (mode === 'image') State.selectedVideo = null;
  State.mediaMode = mode;
  State.mediaFilter = '';
  State.mediaNotice = '';
  renderMediaScanner();
}

function toggleImageSelection(id, checked) {
  if (State.isScanning) return;
  if (checked && State.selectedImages.size >= MAX_SCAN_IMAGES) {
    renderMediaScanner('Bạn chỉ có thể quét tối đa 10 ảnh trong một lần quét. Vui lòng bỏ chọn một ảnh trước khi chọn ảnh khác.');
    return;
  }
  if (checked) {
    State.selectedImages.add(id);
    State.selectedVideo = null;
    State.mediaMode = 'image';
  } else State.selectedImages.delete(id);
  renderMediaScanner();
}

function mediaResultStatus(result) {
  if (!result) return 'queued';
  if (result.status === 'MODEL_NOT_CONFIGURED') return 'model_not_configured';
  if (result.status === 'MOCK') return 'mock';
  if (result.status === 'MODEL_ERROR') return 'failed';
  if (result.status === 'NO_DATA') return 'inconclusive';
  if (result.status === 'CANCELLED') return 'cancelled';
  if (result.status === 'PROCESSING') return 'analyzing';
  if (result.status === 'PARTIAL') return 'inconclusive';
  if (result.error && result.deepfake_score == null) return /hủy|cancel/i.test(result.error) ? 'cancelled' : 'failed';
  if (result.error && Number(result.deepfake_score) === 0) return 'failed';
  if (result.face_detected === false) return 'inconclusive';
  if (result.status === 'COMPLETED' && (typeof result.deepfake_score !== 'number' || !Number.isFinite(result.deepfake_score)
      || !['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type))) return 'inconclusive';
  if (result.error) return 'inconclusive';
  return 'completed';
}

const MEDIA_STATUS_LABELS = {
  queued: 'Đang chờ', preparing: 'Đang chuẩn bị', extracting: 'Đang trích xuất frame',
  uploading: 'Đang gửi dữ liệu', analyzing: 'Đang phân tích', completed: 'Hoàn thành',
  failed: 'Thất bại', cancelled: 'Đã hủy', skipped: 'Đã bỏ qua', inconclusive: 'Chưa đủ điều kiện kết luận',
  model_not_configured: 'Chưa cấu hình model', mock: 'MOCK · chỉ kiểm thử',
};

function startMediaElapsedTimer() {
  clearInterval(State.mediaTimer);
  State.mediaStartedAt = Date.now();
  State.mediaTimer = setInterval(() => {
    const el = document.getElementById('mediaElapsed');
    if (el && State.mediaStartedAt) el.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;
  }, 250);
}

function stopMediaElapsedTimer() {
  clearInterval(State.mediaTimer);
  State.mediaTimer = null;
}

function updateImageQueueProgress() {
  const ids = State.mediaQueueIds;
  const completed = ids.filter(id => State.mediaStatuses.get(id) === 'completed').length;
  const inconclusive = ids.filter(id => State.mediaStatuses.get(id) === 'inconclusive').length;
  const failed = ids.filter(id => State.mediaStatuses.get(id) === 'failed').length;
  const cancelled = ids.filter(id => State.mediaStatuses.get(id) === 'cancelled').length;
  const notConfigured = ids.filter(id => State.mediaStatuses.get(id) === 'model_not_configured').length;
  const mocked = ids.filter(id => State.mediaStatuses.get(id) === 'mock').length;
  const active = State.mediaActiveId ? 1 : 0;
  const settled = completed + inconclusive + failed + cancelled + notConfigured + mocked;
  const remaining = Math.max(0, ids.length - settled - active);
  const percent = ids.length ? Math.round((settled / ids.length) * 100) : 0;
  const current = State.mediaActiveId ? State.mediaItems.find(item => item.id === State.mediaActiveId) : null;
  State.mediaProgress = `Đang quét ảnh: ${settled}/${ids.length} đã xử lý · ${completed} hoàn thành · ${inconclusive} chưa kết luận · ${notConfigured} chưa cấu hình model · ${mocked} mock · ${current ? `đang xử lý ${current.alt || current.id}` : 'không có ảnh đang xử lý'} · còn ${remaining} · lỗi ${failed} · ${percent}%${State.mediaStageDetail ? ` · ${State.mediaStageDetail}` : ''}`;
}

function renderMediaScanner(message = '') {
  const container = document.getElementById('deepfakeDetailContent');
  const images = State.mediaItems.filter(item => item.type === 'image');
  const videos = State.mediaItems.filter(item => item.type === 'video' || item.type === 'video_embed');
  const activeItems = State.mediaMode === 'image' ? images : videos;
  const video = videos.find(item => item.id === State.selectedVideo);
  const chosenVideoDuration = video && Number.isFinite(video.duration) ? video.duration : 0;
  const failedSelectedCount = images.filter(item => State.selectedImages.has(item.id) &&
    (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed').length;
  const supportedScoreTypes = ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'];
  const itemsMarkup = activeItems.map(item => {
    const selected = State.mediaMode === 'image' ? State.selectedImages.has(item.id) : State.selectedVideo === item.id;
    const result = State.mediaResults.get(item.id);
    const itemStatus = State.mediaStatuses.get(item.id) || mediaResultStatus(result) || 'queued';
    const thumb = item.thumbnail ? `<img src="${escapeHtml(item.thumbnail)}" alt="" />` : `<span>${item.type === 'image' ? '\u25a7' : '\u25b6'}</span>`;
    const hasModelScore = result?.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)
      && typeof result.deepfake_score === 'number' && Number.isFinite(result.deepfake_score);
    const resultSummary = !result ? '' : hasModelScore
      ? `Kết quả model: ${result.classification || 'đã hoàn tất'} · ${result.deepfake_score.toFixed(1)}/100${result.confidence == null ? '' : ` · độ tin cậy ${Number(result.confidence).toFixed(1)}%`}`
      : `${MEDIA_STATUS_LABELS[itemStatus] || itemStatus}: ${result.error || 'Chưa có điểm model.'}`;
    const resultMeta = result ? [
      result.model_version,
      result.processing_time_ms != null && Number.isFinite(Number(result.processing_time_ms)) ? `${Number(result.processing_time_ms).toFixed(0)} ms` : '',
      result.explanation?.status ? `Giải thích ${getPipelineStatusLabel(result.explanation.status)}` : '',
    ].filter(Boolean).join(' · ') : '';
    const explanations = (result?.explanation?.items || []).map(entry =>
      `<small class="scanner-xai">${escapeHtml(entry.name)}${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(escapeHtml).join(' | ')}` : ''}</small>`
    ).join('');
    const frames = (result?.frame_findings || []).map(frame => {
      const validFrameScore = frame.status === 'COMPLETED' && typeof frame.score === 'number' && Number.isFinite(frame.score);
      const frameEvidence = (frame.explanation?.items || []).map(entry => `<small class="scanner-xai">${escapeHtml(entry.name)}${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(escapeHtml).join(' | ')}` : ''}</small>`).join('');
      const frameLabel = getPipelineStatusLabel(frame.status);
      return `<small>Khung hình ${Number(frame.timestamp_seconds).toFixed(2)} giây · ${escapeHtml(frameLabel)}${validFrameScore ? ` · ${frame.score.toFixed(1)}/100` : ''}</small>${frameEvidence}`;
    }).join('');
    const status = result ? escapeHtml(resultSummary) :
      (item.type === 'video_embed' ? 'Video nhúng chưa được hỗ trợ' : item.type === 'image' && item.loaded === false ? 'Ảnh chưa tải xong' : State.mediaActiveId === item.id ? 'Đang phân tích' : State.isScanning && State.selectedImages.has(item.id) ? 'Đang chờ lượt quét' : 'Sẵn sàng');
    const dimensions = item.type === 'image' ? `${item.width || '?'} x ${item.height || '?'}` : formatDuration(item.duration);
    const searchText = `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase();
    return `<label class="scanner-media-card ${selected ? 'selected' : ''}" data-search="${escapeHtml(searchText)}">
      <input type="checkbox" data-media-id="${escapeHtml(item.id)}" ${selected ? 'checked' : ''} ${(State.isScanning || item.type === 'video_embed') ? 'disabled' : ''} />
      <span class="scanner-thumb">${thumb}</span><span class="scanner-media-copy"><strong>${escapeHtml(item.alt || item.src || item.id)}</strong><small>${escapeHtml(MEDIA_STATUS_LABELS[itemStatus] || 'Sẵn sàng')} · ${escapeHtml(dimensions)} · ${status}</small>${resultMeta ? `<small>${escapeHtml(resultMeta)}</small>` : ''}${explanations}${frames}</span>
    </label>`;
  }).join('');
  const videoRange = State.mediaMode === 'video' && video && video.type === 'video' ? `
    <div class="scanner-range">
      <label>Thời điểm bắt đầu (giây)<input id="videoStart" type="number" min="0" max="${chosenVideoDuration}" step="1" value="0" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <label>Thời điểm kết thúc (giây)<input id="videoEnd" type="number" min="0" max="${chosenVideoDuration}" step="1" value="${Math.min(chosenVideoDuration, MAX_VIDEO_SECONDS)}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <small id="videoRangeSummary"></small>
    </div>` : '';
  container.innerHTML = `<section class="scanner-panel">
    <p class="scanner-intro">Chọn nội dung cần kiểm tra. Ảnh và video chỉ được gửi phân tích sau khi bạn bắt đầu quét.</p>
    <div class="scanner-tabs"><button data-mode="image" class="${State.mediaMode === 'image' ? 'active' : ''}">Ảnh (${images.length})</button><button data-mode="video" class="${State.mediaMode === 'video' ? 'active' : ''}">Video (${videos.length})</button></div>
    <input class="scanner-filter" id="mediaFilter" type="search" placeholder="Lọc theo tên hoặc URL" value="${escapeHtml(State.mediaFilter)}" ${State.isScanning ? 'disabled' : ''} />
    ${State.mediaMode === 'image' ? `<div class="scanner-toolbar"><strong>Đã chọn ${State.selectedImages.size}/10 ảnh</strong><button id="selectAllImages" ${State.isScanning ? 'disabled' : ''}>Chọn ảnh đủ điều kiện</button><button id="clearImages" ${State.isScanning ? 'disabled' : ''}>Bỏ chọn</button></div>` : `<div class="scanner-toolbar"><strong>Đã chọn ${video ? '1 video' : '0/1 video'} · tối đa 120 giây</strong></div>`}
    <div class="scanner-list">${itemsMarkup || '<p class="scanner-empty">Không tìm thấy ảnh đủ điều kiện trên trang. Ảnh nền CSS, nội dung canvas và ảnh trong iframe có thể không xuất hiện.</p>'}</div>
    ${videoRange}
    <div class="scanner-notice" id="mediaLimitMessage">${escapeHtml(message || State.mediaNotice || (State.mediaMode === 'video' ? (video && !chosenVideoDuration ? 'Chưa đọc được thời lượng hoặc video chưa sẵn sàng. Hãy tải video trên trang rồi thử lại.' : 'Video nhúng, video DRM và nguồn không cho chụp hình sẽ không thể phân tích.') : ''))}</div>
    <div class="scanner-progress" id="mediaProgress">${State.isScanning ? escapeHtml(State.mediaProgress || 'Đang xử lý') : ''}</div>
    ${State.isScanning ? '<div class="scanner-elapsed" id="mediaElapsed"></div>' : ''}
    <div class="scanner-actions">${State.isScanning ? '<button class="scanner-cancel" id="cancelMediaScan">Hủy quét</button>' : `<button class="scanner-start" id="startMediaScan" ${State.mediaMode === 'image' ? (!State.selectedImages.size ? 'disabled' : '') : (!video || !chosenVideoDuration ? 'disabled' : '')}>${State.mediaMode === 'image' ? 'Quét ảnh đã chọn' : 'Quét video đã chọn'}</button>${State.mediaMode === 'image' && failedSelectedCount ? `<button class="scanner-retry" id="retryFailedImages">Quét lại ${failedSelectedCount} ảnh lỗi</button>` : ''}${State.mediaMode === 'video' && video && (State.mediaStatuses.get(video.id) || mediaResultStatus(State.mediaResults.get(video.id))) === 'failed' ? '<button class="scanner-retry" id="retryVideoScan">Quét lại video</button>' : ''}`}</div>
  </section>`;
  container.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => setMediaMode(button.dataset.mode)));
  document.getElementById('mediaFilter')?.addEventListener('input', event => {
    State.mediaFilter = event.target.value.toLowerCase().trim();
    container.querySelectorAll('.scanner-media-card').forEach(card => {
      card.hidden = !card.dataset.search.includes(State.mediaFilter);
    });
  });
  container.querySelectorAll('[data-media-id]').forEach(input => input.addEventListener('change', () => {
    const item = activeItems.find(entry => entry.id === input.dataset.mediaId);
    if (State.mediaMode === 'image') toggleImageSelection(input.dataset.mediaId, input.checked);
    else if (item?.type === 'video') {
      State.selectedImages.clear();
      State.selectedVideo = input.checked ? input.dataset.mediaId : null;
      renderMediaScanner();
    }
  }));
  document.getElementById('selectAllImages')?.addEventListener('click', () => {
    State.selectedVideo = null;
    const query = State.mediaFilter.toLowerCase().trim();
    const matchingImages = images.filter(item => `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase().includes(query));
    const remainingSlots = MAX_SCAN_IMAGES - State.selectedImages.size;
    const unselectedMatches = matchingImages.filter(item => !State.selectedImages.has(item.id));
    unselectedMatches.slice(0, remainingSlots).forEach(item => State.selectedImages.add(item.id));
    const overflow = unselectedMatches.length > remainingSlots || matchingImages.filter(item => State.selectedImages.has(item.id)).length < matchingImages.length;
    renderMediaScanner(overflow ? `Đã chọn ${State.selectedImages.size}/10 ảnh. Một số ảnh đang lọc chưa được chọn vì giới hạn; ảnh đã chọn trước đó được giữ nguyên.` : '');
  });
  document.getElementById('clearImages')?.addEventListener('click', () => { State.selectedImages.clear(); renderMediaScanner(); });
  document.getElementById('startMediaScan')?.addEventListener('click', scanSelectedImages);
  document.getElementById('startMediaScan')?.addEventListener('click', () => {
    if (State.mediaMode === 'video') scanSelectedVideo();
  });
  document.getElementById('retryFailedImages')?.addEventListener('click', () => scanSelectedImages({ retryFailedOnly: true }));
  document.getElementById('retryVideoScan')?.addEventListener('click', scanSelectedVideo);
  document.getElementById('cancelMediaScan')?.addEventListener('click', () => State.mediaAbortController?.abort());
  if (State.isScanning) {
    const elapsed = document.getElementById('mediaElapsed');
    if (elapsed && State.mediaStartedAt) elapsed.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;
  }
  if (video) {
    const updateRange = () => {
      const start = Number(document.getElementById('videoStart').value);
      const end = Number(document.getElementById('videoEnd').value);
      const valid = Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end <= chosenVideoDuration && end > start && end - start <= MAX_VIDEO_SECONDS;
      document.getElementById('videoRangeSummary').textContent = `Đoạn chọn: ${formatDuration(start)} – ${formatDuration(end)} (${Math.max(0, end - start)} giây)${valid ? '' : ' · Đoạn phải dài tối đa 120 giây và nằm trong video.'}`;
      const scanButton = document.getElementById('startMediaScan');
      if (scanButton && State.mediaMode === 'video') scanButton.disabled = !valid;
    };
    document.getElementById('videoStart')?.addEventListener('input', updateRange);
    document.getElementById('videoEnd')?.addEventListener('input', updateRange);
    updateRange();
  }
}

async function scanSelectedImages({ retryFailedOnly = false } = {}) {
  if (State.isScanning || State.mediaMode !== 'image' || State.selectedImages.size > MAX_SCAN_IMAGES || !State.selectedImages.size) return;
  const queue = State.mediaItems.filter(item => State.selectedImages.has(item.id) &&
    (!retryFailedOnly || (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed'));
  if (!queue.length) {
    renderMediaScanner('Không có ảnh lỗi trong lựa chọn để quét lại.');
    return;
  }
  State.isScanning = true;
  State.mediaAbortController = new AbortController();
  State.mediaSessionId = null;
  State.mediaNotice = '';
  State.mediaQueueIds = queue.map(item => item.id);
  State.mediaStageDetail = '';
  State.mediaActiveId = null;
  State.mediaProgress = 'Đang mở phiên quét trên backend';
  renderMediaScanner();
  try {
    State.mediaSessionId = await ApiService.startMediaSession('image', State.mediaAbortController.signal);
    queue.forEach(item => {
      State.mediaStatuses.set(item.id, 'queued');
      State.mediaResults.delete(item.id);
    });
    startMediaElapsedTimer();
    updateImageQueueProgress();
    await persistMediaResults();
    renderMediaScanner();
    for (const item of queue) {
      if (State.mediaAbortController.signal.aborted) break;
      State.mediaActiveId = item.id;
      State.mediaStatuses.set(item.id, 'preparing');
      updateImageQueueProgress();
      renderMediaScanner();
      let completedItem = false;
      for (let attempt = 0; attempt < 2 && !completedItem; attempt += 1) {
        try {
          State.mediaStatuses.set(item.id, 'analyzing');
          State.mediaStageDetail = `đang gửi ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length}${attempt ? ' · thử lại lần cuối' : ''}`;
          updateImageQueueProgress();
          renderMediaScanner();
          const response = await ApiService.analyzeDeepfake(State.currentUrl, [item], State.mediaAbortController.signal, State.mediaSessionId);
          const result = response.items?.find(entry => entry.id === item.id) || { id: item.id, src: item.src, type: item.type, error: 'Backend không trả kết quả cho media này.' };
          result.processing_time_ms = response.processing_time_ms ?? result.processing_time_ms;
          State.mediaResults.set(item.id, result);
          State.mediaStatuses.set(item.id, mediaResultStatus(result));
          completedItem = true;
          await persistMediaResults();
        } catch (error) {
          if (error.name === 'AbortError') {
            State.mediaStatuses.set(item.id, 'cancelled');
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });
            await persistMediaResults();
            completedItem = true;
          } else if (attempt === 0 && isRetryableScanError(error)) {
            State.mediaStageDetail = `lỗi tạm thời ở ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length} · sẽ thử lại 1 lần`;
            updateImageQueueProgress();
            renderMediaScanner();
            continue;
          } else {
            State.mediaStatuses.set(item.id, 'failed');
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.message });
            await persistMediaResults();
            completedItem = true;
          }
        }
      }
      State.mediaActiveId = null;
      State.mediaStageDetail = '';
      updateImageQueueProgress();
      renderMediaScanner();
      if (State.mediaAbortController.signal.aborted) break;
    }
    if (State.mediaAbortController.signal.aborted) {
      for (const item of queue) {
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {
          State.mediaStatuses.set(item.id, 'cancelled');
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });
        }
      }
      updateImageQueueProgress();
      await persistMediaResults();
    }
  } catch (error) {
    if (!State.mediaSessionId) {
      State.mediaNotice = `Không thể bắt đầu phiên quét: ${error.message}`;
    } else {
      for (const item of queue) {
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {
          State.mediaStatuses.set(item.id, error.name === 'AbortError' ? 'cancelled' : 'failed');
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.name === 'AbortError' ? 'Đã hủy' : error.message });
        }
      }
      await persistMediaResults();
    }
  } finally {
    await ApiService.finishMediaSession(State.mediaSessionId);
    State.mediaSessionId = null;
    State.isScanning = false;
    State.mediaActiveId = null;
    State.mediaAbortController = null;
    State.mediaStageDetail = '';
    stopMediaElapsedTimer();
    renderMediaScanner();
  }
}

function dataUrlFromBlob(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Không thể đọc frame video.'));
    reader.readAsDataURL(blob);
  });
}

async function captureVisibleVideoFrame(tab, video, timestamp, segmentStart, segmentEnd) {
  const position = await sendPageMessage(tab.id, {
    action: 'seekVideoForCapture', id: video.id, timestamp, segmentStart, segmentEnd,
  }, tab.url);
  if (!position?.ok) throw new Error(position?.error || 'Không thể tua video đến frame đã chọn.');
  const screenshot = await chrome.tabs.captureVisibleTab(tab.windowId, { format: 'jpeg', quality: 90 });
  const bitmap = await createImageBitmap(await (await fetch(screenshot)).blob());
  try {
    const { x, y, width, height } = position.rect;
    const sx = bitmap.width / position.viewportWidth;
    const sy = bitmap.height / position.viewportHeight;
    const left = Math.max(0, x);
    const top = Math.max(0, y);
    const right = Math.min(position.viewportWidth, x + width);
    const bottom = Math.min(position.viewportHeight, y + height);
    if (right <= left || bottom <= top) throw new Error('Video nằm ngoài vùng hiển thị.');
    const sourceX = left * sx;
    const sourceY = top * sy;
    const sourceWidth = (right - left) * sx;
    const sourceHeight = (bottom - top) * sy;
    const scale = Math.min(1, 1280 / sourceWidth, 720 / sourceHeight);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(sourceWidth * scale));
    canvas.height = Math.max(1, Math.round(sourceHeight * scale));
    const context = canvas.getContext('2d');
    context.drawImage(bitmap, sourceX, sourceY, sourceWidth, sourceHeight, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.82));
    if (!blob) throw new Error('Không mã hóa được frame video.');
    return { data_url: await dataUrlFromBlob(blob), timestamp_seconds: position.timestampSeconds };
  } finally {
    bitmap.close();
  }
}

async function scanSelectedVideo() {
  const video = State.mediaItems.find(item => item.id === State.selectedVideo && item.type === 'video');
  if (State.isScanning || !video || !Number.isFinite(video.duration) || video.duration <= 0) return;
  const start = Number(document.getElementById('videoStart')?.value);
  const end = Number(document.getElementById('videoEnd')?.value);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > video.duration || end - start > MAX_VIDEO_SECONDS) {
    renderMediaScanner('Đoạn video phải nằm trong thời lượng video và không vượt quá 120 giây.');
    return;
  }
  const tab = await safeGetActiveTab();
  if (!tab.id || typeof chrome === 'undefined' || !chrome.tabs?.captureVisibleTab) {
    renderMediaScanner('Trình duyệt không cho phép chụp frame từ tab hiện tại.');
    return;
  }
  const frameCount = 8;
  State.isScanning = true;
  State.mediaAbortController = new AbortController();
  State.mediaSessionId = null;
  State.mediaNotice = '';
  State.mediaQueueIds = [video.id];
  State.mediaSegment = { start, end };
  startMediaElapsedTimer();
  State.mediaProgress = 'Đang mở phiên quét trên backend';
  renderMediaScanner();
  try {
    State.mediaSessionId = await ApiService.startMediaSession('video', State.mediaAbortController.signal);
    State.mediaStatuses.set(video.id, 'preparing');
    State.mediaResults.delete(video.id);
    await persistMediaResults();
    State.mediaProgress = `Đang chuẩn bị video · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
    renderMediaScanner();
    const frames = [];
    for (let index = 0; index < frameCount; index += 1) {
      if (State.mediaAbortController.signal.aborted) break;
      const timestamp = start + (end - start) * ((index + 0.5) / frameCount);
      State.mediaStatuses.set(video.id, 'extracting');
      State.mediaProgress = `Đang lấy frame ${index + 1}/${frameCount} · đã lấy ${frames.length}/${frameCount} (${Math.round((frames.length / frameCount) * 100)}%) · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
      renderMediaScanner();
      const frame = await captureVisibleVideoFrame(tab, video, timestamp, start, end);
      frames.push(frame);
      await new Promise(resolve => setTimeout(resolve, 550));
    }
    if (State.mediaAbortController.signal.aborted) {
      State.mediaStatuses.set(video.id, 'cancelled');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: 'Đã hủy quét.' });
      await persistMediaResults();
      return;
    }
    State.mediaStatuses.set(video.id, 'uploading');
    State.mediaProgress = `Đã lấy ${frames.length}/${frameCount} frame · đang gửi và chờ backend phân tích đoạn ${formatDuration(start)}–${formatDuration(end)}`;
    renderMediaScanner();
    const payload = {
      id: video.id,
      src: video.src,
      session_id: State.mediaSessionId,
      duration_seconds: video.duration,
      segment_start_seconds: start,
      segment_end_seconds: end,
      frames,
    };
    let response;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        response = await ApiService.analyzeVideo(State.currentUrl, payload, State.mediaAbortController.signal);
        break;
      } catch (error) {
        if (attempt === 0 && isRetryableScanError(error)) {
          State.mediaProgress = 'Lỗi mạng tạm thời · đang thử gửi lại 1 lần';
          renderMediaScanner();
          continue;
        }
        throw error;
      }
    }
    State.mediaResults.set(video.id, response.items?.[0] || { id: video.id, src: video.src, type: 'video', error: 'Backend không trả kết quả video.' });
    State.mediaStatuses.set(video.id, mediaResultStatus(State.mediaResults.get(video.id)));
    await persistMediaResults();
  } catch (error) {
    if (!State.mediaSessionId) {
      State.mediaNotice = `Không thể bắt đầu phiên video: ${error.message}`;
    } else {
      State.mediaStatuses.set(video.id, error.name === 'AbortError' ? 'cancelled' : 'failed');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: error.name === 'AbortError' ? 'Đã hủy quét.' : error.message });
      await persistMediaResults();
    }
  } finally {
    try { await sendPageMessage(tab.id, { action: 'restoreVideoAfterCapture', id: video.id }, tab.url); } catch { }
    await ApiService.finishMediaSession(State.mediaSessionId);
    State.mediaSessionId = null;
    State.isScanning = false;
    State.mediaActiveId = null;
    State.mediaProgress = '';
    State.mediaAbortController = null;
    State.mediaSegment = null;
    stopMediaElapsedTimer();
    renderMediaScanner();
  }
}

function renderDeepfakeDetail(result) {
  const container = document.getElementById('deepfakeDetailContent');
  if (!result || !Array.isArray(result.items) || result.items.length === 0) {
    const message = result?.error || 'Chọn ảnh hoặc video trên trang để bắt đầu phân tích.';
    container.innerHTML = `<div class="empty-detail"><div class="empty-detail-title">${escapeHtml(getPipelineStatusLabel(result?.status || 'NO_DATA'))}</div><div class="empty-detail-desc">${escapeHtml(message)}</div><button class="empty-detail-btn" id="emptyScanDfBtn">Mở Media Scanner</button></div>`;
    const btn = document.getElementById('emptyScanDfBtn');
    if (btn) btn.addEventListener('click', () => document.getElementById('deepfakeDetailBtn')?.click());
    return;
  }

  const scoreFor = (status, scoreType, value) => status === 'COMPLETED'
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(scoreType)
    && Number.isFinite(value) ? value : null;
  const overallScore = scoreFor(result.status, result.score_type, result.overall_score);
  const explanation = result.explanation || {};
  const explanationRows = (explanation.items || []).map(entry => `
    <div class="signal-item"><div class="signal-info">
      <div class="signal-name">${escapeHtml(entry.name)}</div>
      ${(entry.evidence || []).map(value => `<div class="signal-desc">${escapeHtml(value)}</div>`).join('')}
      ${Number.isFinite(entry.contribution) ? `<div class="signal-desc">Model contribution: ${entry.contribution} ${escapeHtml(entry.contribution_scale || '')}</div>` : ''}
    </div></div>`).join('');
  const mediaItems = result.items.map(item => {
    const score = scoreFor(item.status, item.score_type, item.deepfake_score);
    const icon = item.type === 'video'
      ? `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>`
      : `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`;
    const frames = (item.frame_findings || []).map(frame => {
      const frameScore = scoreFor(frame.status, 'MODEL_SCORE_UNCALIBRATED', frame.score);
      const evidence = (frame.explanation?.items || []).map(entry => `<div class="signal-desc">${escapeHtml(entry.name)}: ${(entry.evidence || []).map(escapeHtml).join(' · ')}</div>`).join('');
      return `<div class="signal-desc">Khung hình ${Number(frame.timestamp_seconds).toFixed(2)} giây · ${escapeHtml(getPipelineStatusLabel(frame.status))}${frameScore === null ? '' : ` · ${frameScore.toFixed(1)}/100 · ${escapeHtml(frame.classification || '')}`}</div>${evidence}`;
    }).join('');
    const itemExplanations = (item.explanation?.items || []).map(entry => `<div class="signal-desc"><strong>${escapeHtml(entry.name)}</strong>${(entry.evidence || []).map(value => ` · ${escapeHtml(value)}`).join('')}</div>`).join('');
    const scoreLabel = score === null ? getPipelineStatusLabel(item.status) : `${score.toFixed(1)}/100 · ${escapeHtml(item.classification || 'Kết quả model')}`;
    return `<div class="media-item"><div class="media-thumb">${icon}</div><div class="media-info"><div class="media-name">${escapeHtml(item.id || item.type || 'media')}</div><div class="media-type">${escapeHtml(item.type === 'video' ? 'VIDEO' : 'ẢNH')} · ${scoreLabel}${score === null || item.confidence == null ? '' : ` · độ tin cậy ${Number(item.confidence).toFixed(0)}%`}</div>${score === null ? '' : `<div class="confidence-meter"><div class="confidence-meter-fill" style="width:${score}%;background:var(--indigo)"></div></div>`}${item.error ? `<div class="signal-desc">${escapeHtml(item.error)}</div>` : ''}${frames}${itemExplanations}</div><div class="media-score">${score === null ? escapeHtml(getPipelineStatusLabel(item.status)) : score.toFixed(1)}</div></div>`;
  }).join('');
  const summary = overallScore === null
    ? `<div class="empty-detail-desc">${escapeHtml(result.error || 'Lượt quét này chưa có điểm model tổng hợp.')}</div>`
    : `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val ">${overallScore.toFixed(1)}</div><div class="score-dist-label">Điểm model cao nhất / 100 · không phải xác suất</div></div><div class="score-dist-item"><div class="score-dist-val">${result.flagged_count ?? '—'}/${result.media_count}</div><div class="score-dist-label">Mục bị model gắn cờ / đã gửi</div></div></div>`;

  container.innerHTML = `
    <div class="detail-section">
      <div class="detail-section-title">Tổng quan Deepfake · ${escapeHtml(getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>
      ${summary}
      <div class="signal-desc">Model: ${escapeHtml(result.items[0]?.model_version || result.model_version || 'chưa có thông tin')} · Giải thích: ${escapeHtml(getPipelineStatusLabel(explanation.status || 'NOT_AVAILABLE'))}${explanation.method ? ` · ${escapeHtml(explanation.method)}` : ''}</div>
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Media đã phân tích (${result.media_count ?? result.items.length})</div>
      ${mediaItems}
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Giải thích model Deepfake · ${escapeHtml(getPipelineStatusLabel(explanation.status || 'NOT_AVAILABLE'))}</div>
      ${explanationRows || `<div class="empty-detail-desc">${escapeHtml(explanation.message || 'Model chưa cung cấp bằng chứng giải thích.')}</div>`}
      ${(explanation.limitations || []).map(value => `<div class="empty-detail-desc">${escapeHtml(value)}</div>`).join('')}
    </div>`;
}

// PHISHING DETAIL VIEW
// ============================================================
function renderPhishingDetail(result) {
  const container = document.getElementById('phishingDetailContent');
  if (!result) {
    container.innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Chưa phân tích Phishing / Scam</div><div class="empty-detail-desc">Chạy Phishing Scan để xem URL, nội dung, metadata hành vi và trạng thái model.</div></div>`;
    return;
  }

  const status = result.status || 'MODEL_NOT_CONFIGURED';
  const modelScore = status === 'COMPLETED'
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
    && Number.isFinite(result.overall_score) ? result.overall_score : null;
  const heuristic = result.heuristic_analysis;
  const url = result.url_analysis || {};
  const content = result.content_analysis || {};
  const behavior = result.behavior_analysis || {};
  const esc = value => escapeHtml(String(value ?? ''));
  const levelLabels = { LOW: 'Ít dấu hiệu theo luật', MEDIUM: 'Một số dấu hiệu theo luật', HIGH: 'Nhiều dấu hiệu theo luật', CRITICAL: 'Dấu hiệu theo luật nghiêm trọng' };
  const modelState = status === 'COMPLETED' && modelScore !== null
    ? `<div class="detail-section"><div class="detail-section-title">Kết quả model</div><div class="score-dist"><div class="score-dist-item"><div class="score-dist-val">${modelScore.toFixed(1)}</div><div class="score-dist-label">Điểm model / 100 · không phải xác suất nếu chưa hiệu chuẩn</div></div><div class="score-dist-item"><div class="score-dist-val">${esc(result.classification || 'Kết quả model')}</div><div class="score-dist-label">Phân loại</div></div></div><div class="empty-detail-desc">Model: ${esc(result.model_version || 'chưa có thông tin phiên bản')}</div></div>`
    : status === 'MOCK'
      ? `<div class="detail-section"><div class="detail-section-title">Trạng thái model · MOCK</div><div class="empty-detail-desc">Chế độ giả lập chỉ phục vụ kiểm thử tích hợp. Kết quả này không phải dự đoán AI thật và không được đưa vào đánh giá tổng hợp.</div></div>`
      : status === 'MODEL_ERROR'
        ? `<div class="detail-section"><div class="detail-section-title">Model gặp lỗi</div><div class="empty-detail-desc">${esc(result.error || 'Bộ kết nối model trả về lỗi.')}. Chưa có điểm model.</div></div>`
      : status === 'PARTIAL'
        ? `<div class="detail-section"><div class="detail-section-title">Phân tích một phần</div><div class="empty-detail-desc">Một số dữ liệu đầu vào hoặc kết quả còn thiếu. Các dấu hiệu chỉ phản ánh dữ liệu thu thập được; chưa có kết luận cuối cùng.</div></div>`
        : `<div class="detail-section"><div class="detail-section-title">Trạng thái model · ${esc(getPipelineStatusLabel(status))}</div><div class="empty-detail-desc">Chưa có kết luận từ model. Trang không được gắn nhãn an toàn hay lừa đảo.</div></div>`;

  const heuristicSection = heuristic
    ? `<div class="detail-section"><div class="detail-section-title">Đánh giá theo luật (heuristic)</div>${Number.isFinite(Number(heuristic.score)) ? `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val">${Number(heuristic.score).toFixed(0)} / 100</div><div class="score-dist-label">Điểm theo luật · không phải xác suất</div></div><div class="score-dist-item"><div class="score-dist-val">${esc(levelLabels[heuristic.risk_level] || heuristic.risk_level || 'Chưa xác định')}</div><div class="score-dist-label">Mức tạm thời</div></div></div>` : ''}<div class="empty-detail-desc" style="margin-top:8px">${esc(heuristic.disclaimer || 'Đây là đánh giá sơ bộ từ các luật, không phải kết quả model.')}</div><div class="empty-detail-desc">Ngưỡng tạm thời: vừa ${Number(heuristic.thresholds?.medium ?? 20)}, cao ${Number(heuristic.thresholds?.high ?? 40)}, nghiêm trọng ${Number(heuristic.thresholds?.critical ?? 70)} điểm.</div><div class="empty-detail-desc">Phương pháp: ${esc(heuristic.method || 'nhóm luật có thể giải thích')}.</div><div class="empty-detail-desc">Cách tính: ${esc(heuristic.calculation || 'điểm trọng số của luật, không phải xác suất')}.</div></div>`
    : `<div class="detail-section"><div class="detail-section-title">Đánh giá theo luật</div><div class="empty-detail-desc">Backend chưa trả về đánh giá heuristic.</div></div>`;

  const indicatorRows = (result.rule_indicators || []).map(item => `
    <div class="signal-item">
      <div class="signal-icon ${item.severity === 'high' || item.severity === 'critical' ? 'signal-high' : 'signal-low'}">!</div>
      <div class="signal-info">
        <div class="signal-name">${esc(item.title)} <span style="color:var(--text-muted)">+${Number(item.points || 0)} điểm · ${esc(item.source)}</span></div>
        <div class="signal-desc">${esc(item.description)}</div>
        ${(item.evidence || []).map(e => `<div class="signal-desc">Bằng chứng: ${esc(e)}</div>`).join('')}
        ${item.recommendation ? `<div class="signal-desc">Khuyến nghị: ${esc(item.recommendation)}</div>` : ''}
      </div>
    </div>`).join('');
  const recommendations = (heuristic?.recommendations || []).map(item => `<li>${esc(item)}</li>`).join('');
  const keywordLabels = { login: 'Ngôn từ đăng nhập', account_verification: 'Xác minh tài khoản', otp: 'Mã OTP / xác thực', banking_payment: 'Ngân hàng / thanh toán', urgency_threat: 'Khẩn cấp / đe dọa', prize_reward: 'Giải thưởng / quà tặng' };
  const keywordRows = Object.entries(content.keyword_categories || {}).map(([key, item]) => {
    const matches = Array.isArray(item?.matches) ? item.matches : [];
    return `<div class="signal-desc"><strong>${esc(keywordLabels[key] || key)}:</strong> ${matches.length ? matches.map(esc).join(', ') : 'Không tìm thấy cụm từ khớp'}</div>`;
  }).join('');
  const urlRows = [
    ['Độ dài URL', `${Number(url.url_length || 0)} ký tự`], ['Độ dài tên miền', `${Number(url.domain_length || 0)} ký tự`],
    ['Tên miền phụ', `${Number(url.subdomain_count || 0)}${url.subdomains ? ` · ${esc(url.subdomains)}` : ''}`],
    ['Đường dẫn', `${Number(url.path_length || 0)} ký tự · ${Number(url.path_depth || 0)} cấp`],
    ['Tham số truy vấn', Number(url.query_parameter_count || 0)], ['Dấu chấm / gạch nối', `${Number(url.dot_count || 0)} / ${Number(url.hyphen_count || 0)}`],
    ['Tỷ lệ chữ số', `${(Number(url.digit_ratio || 0) * 100).toFixed(1)}%`], ['Tên miền dùng IP', url.is_ip_address ? 'Có' : 'Không'],
    ['HTTPS', url.has_https ? 'Có' : 'Không'], ['Dịch vụ rút gọn URL', url.is_shortener ? 'Có' : 'Không'],
    ['Unicode / punycode', url.has_unicode_or_punycode ? 'Có dấu hiệu' : 'Không phát hiện'],
  ].map(([label, value]) => `<div class="signal-desc"><strong>${esc(label)}:</strong> ${value}</div>`).join('');
  const modelExplanation = result.model_explanation || {};
  const modelEvidence = (modelExplanation.items || []).map(item => `<div class="signal-item"><div class="signal-info"><div class="signal-name">${esc(item.name)}</div>${(item.evidence || []).map(evidence => `<div class="signal-desc">${esc(evidence)}</div>`).join('')}${Number.isFinite(item.contribution) ? `<div class="signal-desc">Mức đóng góp do model cung cấp: ${item.contribution} ${esc(item.contribution_scale || '')}</div>` : ''}</div></div>`).join('');
  const modelXaiSection = `<div class="detail-section"><div class="detail-section-title">Giải thích model Phishing (XAI) · ${esc(getPipelineStatusLabel(modelExplanation.status || 'NOT_AVAILABLE'))}</div>${modelEvidence || `<div class="empty-detail-desc">${esc(modelExplanation.message || 'Model chưa cung cấp bằng chứng giải thích.')}</div>`}${(modelExplanation.limitations || []).map(value => `<div class="empty-detail-desc">${esc(value)}</div>`).join('')}</div>`;
  const ruleExplanation = result.rule_explanation || {};
  const redirectState = behavior.redirect_count == null ? 'Trình duyệt chưa ghi nhận' : `${Number(behavior.redirect_count)} lần ghi nhận`;
  const urlDisplay = url.scanned_url || (url.domain ? `${url.has_https ? 'https' : 'http'}://${url.domain}/` : 'Không có URL');

  container.innerHTML = `
    <div class="detail-section">
      <div class="detail-section-title">Phishing · ${esc(getPipelineStatusLabel(status))}</div>
      <div class="signal-desc">URL đã phân tích: ${esc(urlDisplay)}</div>
      <div class="signal-desc">Tên miền: ${esc(url.domain || 'Không có dữ liệu')} · tên miền đăng ký: ${esc(url.registered_domain || 'Không có dữ liệu')}</div>
      ${result.error ? `<div class="signal-desc">Thông tin lỗi: ${esc(result.error)}</div>` : ''}
    </div>
    ${modelState}
    ${heuristicSection}
    <div class="detail-section"><div class="detail-section-title">Giải thích luật · heuristic · ${esc(getPipelineStatusLabel(ruleExplanation.status || 'NOT_AVAILABLE'))}</div><div class="empty-detail-desc">Các dấu hiệu này đến từ bộ luật, được tách riêng khỏi XAI và điểm model.</div></div>
    <div class="detail-section">
      <div class="detail-section-title">Dấu hiệu theo luật (${(result.rule_indicators || []).length})</div>
      ${indicatorRows || '<div class="empty-detail-desc">Không có luật nào khớp với metadata đã thu thập. Điều này không đồng nghĩa trang đã được xác nhận an toàn.</div>'}
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Phân tích URL</div>
      <div class="signal-desc">Tên miền đăng ký: ${esc(url.registered_domain || 'Chưa rõ')} · TLD: ${esc(url.tld || 'Chưa rõ')}</div>
      ${urlRows}
      <div class="signal-desc">Đối chiếu thương hiệu: ${esc(url.brand_match?.match_type || 'Không phát hiện')} ${url.brand_match?.brand ? `(${esc(url.brand_match.brand)})` : ''}</div>
      <div class="signal-desc">Chuyển hướng: ${esc(redirectState)} · khai báo meta refresh: ${Number(url.meta_refresh_count || 0)}</div>
      <div class="signal-desc">Backend không mở hoặc truy cập các địa chỉ chuyển hướng.</div>
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Phân tích nội dung</div>
      <div class="signal-desc">Tiêu đề: ${esc(content.title || 'Không có dữ liệu')} · độ dài văn bản nhìn thấy: ${Number(content.text_length || 0)} ký tự</div>
      <div class="signal-desc">Biểu mẫu: ${Number(content.form_count || 0)} · biểu mẫu mật khẩu: ${Number(content.password_form_count || 0)} · liên kết ngoài: ${Number(content.external_link_count || 0)}</div>
      ${keywordRows}
      <div class="signal-desc">Tên miền ngoài được tham chiếu: ${esc((content.external_link_domains || []).join(', ') || 'Không ghi nhận')}</div>
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Metadata hành vi</div>
      <div class="signal-desc">Form gửi dữ liệu ra ngoài: ${Number(behavior.external_form_count || 0)} · form mật khẩu: ${Number(behavior.password_form_count || 0)} · form có trường email/thanh toán: ${Number(behavior.sensitive_field_form_count || 0)}</div>
      <div class="signal-desc">Liên kết mở cửa sổ mới: ${Number(behavior.new_window_link_count || 0)} · script: ${Number(content.script_count || 0)} · iframe: ${Number(content.iframe_count || 0)}</div>
      <div class="signal-desc">Chuyển hướng: ${esc(redirectState)} · cửa sổ bật lên: ${behavior.popup_count == null ? 'Chưa ghi nhận' : Number(behavior.popup_count)}</div>
    </div>
    ${recommendations ? `<div class="detail-section"><div class="detail-section-title">Khuyến nghị</div><ul>${recommendations}</ul></div>` : ''}
    ${modelXaiSection}
  `;
}

// ============================================================
// SCAN FLOW
// ============================================================
function branchResponse(fusion, branchName) {
  const normalized = fusion?.[branchName]?.result;
  const response = normalized?.metadata?.response;
  if (response) return response;
  return {
    success: false, status: fusion?.[branchName]?.status || 'MODEL_ERROR',
    overall_score: null, classification: null, error: fusion?.[branchName]?.error || 'Branch response unavailable.',
    media_count: 0, flagged_count: null, items: [], signals_count: 0, signals: [],
    url_analysis: {}, xai: { factors: [] }, model_version: '',
  };
}

async function runScan() {
  if (State.isScanning) return;
  State.isScanning = true;
  const btn = document.getElementById('scanBtn');
  btn.disabled = true;
  btn.classList.add('scanning');
  btn.querySelector('span').textContent = 'Đang quét toàn diện…';
  UI.setAnalyzing();
  try {
    const tab = await safeGetActiveTab();
    State.currentUrl = tab.url || '';
    State.currentTabId = tab.id || null;
    UI.setPageInfo(tab);
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
    const [media, pageData] = await Promise.all([discoverMedia(), collectPageScanInput(tab)]);
    const images = media.filter(item => item.type === 'image').slice(0, MAX_SCAN_IMAGES).map(({ id, src, type, width, height }) => ({ id, src, type, width, height }));
    const fusion = await ApiService.analyzeFusion(State.currentUrl, images, pageData);
    const deepfakeResult = branchResponse(fusion, 'deepfake');
    const phishingResult = branchResponse(fusion, 'phishing');
    State.results = { deepfake: deepfakeResult, phishing: phishingResult, fusion };
    UI.renderOverallResult(deepfakeResult, phishingResult, fusion);
    UI.renderDeepfakeModule(deepfakeResult);
    UI.renderPhishingModule(phishingResult);
    UI.renderXAI(deepfakeResult, phishingResult, fusion);
    renderDeepfakeDetail(deepfakeResult);
    renderPhishingDetail(phishingResult);
    const storedState = JSON.parse(JSON.stringify(State.results));
    storedState.phishing = redactPhishingResultForStorage(storedState.phishing);
    const storedBranchResponse = storedState.fusion?.phishing?.result?.metadata?.response;
    if (storedBranchResponse) {
      storedState.fusion.phishing.result.metadata.response = redactPhishingResultForStorage(storedBranchResponse);
    }
    const storedPage = buildSafePagePayload(State.currentUrl);
    await safeStorageSet({
      [`result_v2_${tab.id}`]: { ...storedState, url: storedPage.url,
        url_metrics: storedPage.dom.page_url_metrics, ts: Date.now() },
    });
  } catch (error) {
    console.error('[DeepGuard] Full scan failed:', error);
    const failureStatus = error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR';
    const failedBranch = { status: failureStatus, overall_score: null, error: error.message, items: [], signals: [], xai: { factors: [] } };
    State.results = { deepfake: failedBranch, phishing: failedBranch, fusion: { status: failureStatus, recommendation: error.message } };
    UI.renderOverallResult(failedBranch, failedBranch, State.results.fusion);
    UI.renderDeepfakeModule(failedBranch);
    UI.renderPhishingModule(failedBranch);
  } finally {
    State.isScanning = false;
    btn.disabled = false;
    btn.classList.remove('scanning');
    btn.querySelector('span').textContent = 'Quét toàn diện';
  }
}

async function runPhishingOnly() {
  if (State.isScanning) return;
  State.isScanning = true;
  const button = document.getElementById('scanBtn');
  if (button) button.disabled = true;
  if (button) { button.classList.add('scanning'); button.querySelector('span').textContent = 'Đang phân tích website…'; }
  document.getElementById('riskBadge').textContent = 'Đang quét website';
  document.getElementById('riskStatusDot').className = 'status-dot analyzing';
  document.getElementById('riskStatusText').textContent = 'Đang phân tích URL và nội dung trang…';
  document.getElementById('phishingStatus').innerHTML = '<div class="status-dot analyzing"></div>';
  document.getElementById('phishingBody').innerHTML = '<div class="module-idle-state">Đang phân tích…</div>';
  try {
    const tab = await safeGetActiveTab();
    State.currentUrl = tab.url || '';
    State.currentTabId = tab.id || null;
    UI.setPageInfo(tab);
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
    const pageData = await collectPageScanInput(tab);
    const result = await ApiService.analyzePhishing(State.currentUrl, pageData.content || '', (() => { const dom = { ...(pageData.dom || {}) }; delete dom.page_text; return dom; })());
    State.results = { ...(State.results || {}), phishing: result };
    UI.renderPhishingModule(result);
    UI.renderSingleBranchResult('phishing', result);
    renderPhishingDetail(result);
  } catch (error) {
    const failed = { status: error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR', error: error.message, signals: [], items: [] };
    UI.renderPhishingModule(failed);
    UI.renderSingleBranchResult('phishing', failed);
    document.getElementById('phishingDetailContent').innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Quét không thành công</div><div class="empty-detail-desc">${escapeHtml(error.message)}</div></div>`;
  } finally {
    State.isScanning = false;
    if (button) { button.disabled = false; button.classList.remove('scanning'); button.querySelector('span').textContent = 'Quét website'; }
  }
}

// ============================================================
// BACKEND HEALTH CHECK
// ============================================================
async function checkBackend() {
  const dot = document.getElementById('backendDot');
  const status = document.getElementById('backendStatus');

  try {
    const health = await ApiService.checkHealth(State.settings.apiEndpoint);
    dot.className = 'model-dot connected';
    const modules = health.modules || {};
    const describe = item => item?.loaded ? item.version : 'MODEL_NOT_CONFIGURED';
    status.textContent = `Backend · DF ${describe(modules.deepfake)} · PH ${describe(modules.phishing)}`;
  } catch {
    dot.className = 'model-dot';
    status.textContent = 'Backend: Chưa kết nối';
  }
}

// ============================================================
// SETTINGS
// ============================================================
async function loadSettings() {
  const stored = await safeStorageGet('deepguard_settings');
  if (stored.deepguard_settings) {
    Object.assign(State.settings, stored.deepguard_settings);
  }

  document.getElementById('apiEndpoint').value = State.settings.apiEndpoint;
  document.getElementById('toggleDeepfake').checked = State.settings.enableDeepfake;
  document.getElementById('togglePhishing').checked = State.settings.enablePhishing;
  document.getElementById('toggleAutoScan').checked = false;
  document.getElementById('toggleAutoScan').disabled = true;
  document.getElementById('toggleAutoScan').title = 'Media chỉ được quét sau khi bạn chủ động chọn.';
  document.getElementById('toggleXai').checked = State.settings.showXai;
  document.getElementById('riskThreshold').value = State.settings.riskThreshold;
  document.getElementById('thresholdVal').textContent = State.settings.riskThreshold;
}

async function saveSettings() {
  State.settings = {
    apiEndpoint: document.getElementById('apiEndpoint').value.trim() || CONFIG.API_BASE_URL,
    enableDeepfake: document.getElementById('toggleDeepfake').checked,
    enablePhishing: document.getElementById('togglePhishing').checked,
    autoScan: false,
    showXai: document.getElementById('toggleXai').checked,
    riskThreshold: parseInt(document.getElementById('riskThreshold').value),
  };
  await safeStorageSet({ deepguard_settings: State.settings });

  const btn = document.getElementById('saveSettingsBtn');
  btn.textContent = '✓ Đã lưu!';
  setTimeout(() => { btn.textContent = 'Lưu cài đặt'; }, 1500);
}

// ============================================================
// EVENT LISTENERS
// ============================================================
document.addEventListener('DOMContentLoaded', async () => {
  await loadSettings();
  await checkBackend();

  // Khởi tạo tab hiện tại
  try {
    const tab = await safeGetActiveTab();
    if (tab?.url) {
      State.currentUrl = tab.url;
      UI.setPageInfo(tab);

      // Load cache nếu có
      const cached = await safeStorageGet(`result_v2_${tab.id}`);
      const result = cached[`result_v2_${tab.id}`];
      const currentPage = /^https?:\/\//i.test(tab.url) ? buildSafePagePayload(tab.url) : null;
      const cacheUrl = currentPage?.url || tab.url;
      const sameUrlShape = currentPage && JSON.stringify(result?.url_metrics) === JSON.stringify(currentPage.dom.page_url_metrics);
      if (result && result.url === cacheUrl && sameUrlShape && (Date.now() - result.ts) < 300000) {
        State.results = result;
        UI.renderOverallResult(result.deepfake, result.phishing, result.fusion);
        UI.renderDeepfakeModule(result.deepfake);
        UI.renderPhishingModule(result.phishing);
        UI.renderXAI(result.deepfake, result.phishing, result.fusion);
        renderDeepfakeDetail(result.deepfake);
        renderPhishingDetail(result.phishing);
        document.getElementById('scanBtn').querySelector('span').textContent = 'Phân tích lại';
      }
    }
  } catch (err) {
    console.warn('[DeepGuard] Tab query error:', err);
  }

  // Media analysis always requires explicit selection in the scanner.
  document.getElementById('scanBtn').querySelector('span').textContent = 'Quét toàn diện';

  // Mở Settings
  document.getElementById('settingsBtn').addEventListener('click', () => UI.showView('settingsView'));

  // Mở Deepfake Detail (kể cả khi chưa scan, hiển thị empty state có nút scan)
  const openDeepfakeDetail = () => {
    State.mediaNotice = '';
    discoverMedia().then(async items => {
      State.mediaItems = items;
      const cacheKey = State.currentTabId ? `media_scan_v2_${State.currentTabId}` : null;
      const cached = cacheKey ? await safeStorageGet(cacheKey) : {};
      const scan = cacheKey ? cached[cacheKey] : null;
      const cachedResults = scan?.url === State.currentUrl ? Object.entries(scan.results || {}) : [];
      State.mediaResults = new Map(cachedResults.filter(([id, result]) => items.some(item => item.id === id && item.src === result.src)));
      State.selectedImages.clear();
      State.selectedVideo = null;
      State.mediaMode = 'image';
      State.mediaFilter = '';
      renderMediaScanner();
    }).catch(error => {
      State.mediaItems = [];
      renderMediaScanner(`Không thể lấy danh sách media: ${error.message}`);
    });
    UI.showView('deepfakeDetailView');
  };

  const modeButtons = [...document.querySelectorAll('.scan-mode')];
  const updateScanMode = mode => {
    if (State.isScanning) return;
    State.scanMode = mode;
    for (const button of modeButtons) {
      const selected = button.dataset.mode === mode;
      button.classList.toggle('selected', selected);
      button.setAttribute('aria-pressed', String(selected));
    }
    const labels = { full: 'Quét toàn diện', phishing: 'Quét website', deepfake: 'Chọn media để quét' };
    document.getElementById('scanBtn').querySelector('span').textContent = labels[mode];
  };
  modeButtons.forEach(button => button.addEventListener('click', () => updateScanMode(button.dataset.mode)));
  document.getElementById('scanBtn').addEventListener('click', () => {
    if (State.scanMode === 'deepfake') openDeepfakeDetail();
    else if (State.scanMode === 'phishing') runPhishingOnly();
    else runScan();
  });

  document.getElementById('deepfakeDetailBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    openDeepfakeDetail();
  });

  document.getElementById('deepfakeCard').addEventListener('click', (e) => {
    if (e.target.closest('.module-btn')) return;
    openDeepfakeDetail();
  });

  // Mở Phishing Detail (kể cả khi chưa scan, hiển thị empty state có nút scan)
  const openPhishingDetail = () => {
    if (!State.results) {
      renderPhishingDetail(null);
    } else {
      renderPhishingDetail(State.results.phishing);
    }
    UI.showView('phishingDetailView');
  };

  document.getElementById('phishingDetailBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    openPhishingDetail();
  });

  document.getElementById('phishingCard').addEventListener('click', (e) => {
    if (e.target.closest('.module-btn')) return;
    openPhishingDetail();
  });

  // Các nút Quay lại
  document.getElementById('backFromDeepfake').addEventListener('click', () => UI.showMainView());
  document.getElementById('backFromPhishing').addEventListener('click', () => UI.showMainView());
  document.getElementById('backFromSettings').addEventListener('click', () => UI.showMainView());

  // Lưu cài đặt & Slider
  document.getElementById('saveSettingsBtn').addEventListener('click', saveSettings);
  document.getElementById('riskThreshold').addEventListener('input', (e) => {
    document.getElementById('thresholdVal').textContent = e.target.value;
  });

  // Kiểm tra kết nối backend
  document.getElementById('testConnBtn').addEventListener('click', async () => {
    const endpoint = document.getElementById('apiEndpoint').value;
    const resultEl = document.getElementById('connResult');
    resultEl.textContent = 'Đang kiểm tra...';
    resultEl.className = 'conn-result';
    try {
      await ApiService.checkHealth(endpoint);
      resultEl.textContent = '✓ Kết nối thành công';
      resultEl.className = 'conn-result success';
    } catch {
      resultEl.textContent = '✗ Không thể kết nối. Kiểm tra backend đang chạy.';
      resultEl.className = 'conn-result error';
    }
  });
});

window.addEventListener('pagehide', () => {
  if (!State.isScanning) return;
  State.mediaAbortController?.abort();
  if (State.mediaSessionId) ApiService.finishMediaSession(State.mediaSessionId);
  if (State.selectedVideo && State.currentTabId && typeof chrome !== 'undefined') {
    chrome.tabs?.sendMessage?.(State.currentTabId, { action: 'restoreVideoAfterCapture', id: State.selectedVideo }).catch(() => {});
  }
});

