/**
 * AI Web — Content Script
 * Thu thập thông tin từ trang web để gửi lên Backend
 * Chạy trong context của trang web (isolated world)
 */

const GENERIC_ALT_LABELS = new Set([
  'img', 'image', 'photo', 'picture', 'pic', 'avatar', 'icon',
  'logo', 'banner', 'thumb', 'thumbnail', 'untitled', 'none',
  'ảnh', 'hình', 'hình ảnh', 'biểu tượng',
]);

function isMeaningfulAltText(text) {
  const cleaned = String(text || '').replace(/\s+/g, ' ').trim();
  const compact = cleaned.replace(/[\W_]+/g, '');
  if (compact.length < 3) return false;
  return !GENERIC_ALT_LABELS.has(cleaned.toLowerCase());
}

// ── Thu thập Media Items ────────────────────────────────
function collectMediaItems() {
  const media = [];
  const seenImages = new Set();

  // Thu thập Images
  document.querySelectorAll('img').forEach((img, i) => {
    const width = img.naturalWidth || img.width;
    const height = img.naturalHeight || img.height;
    if (width > 48 && height > 48 && (img.currentSrc || img.src)) {
      let imageUrl = img.currentSrc || img.src;
      try {
        const normalized = new URL(imageUrl, document.baseURI);
        normalized.hash = '';
        imageUrl = normalized.href;
      } catch { /* Keep unusual page URL formats as reported by the DOM. */ }
      if (seenImages.has(imageUrl)) return;
      seenImages.add(imageUrl);
      const figure = img.closest('figure');
      const rawSemantic = img.closest('figure, li, [role="listitem"], form, [role="dialog"]');
      const semanticContainer = rawSemantic && !rawSemantic.closest('nav') ? rawSemantic : null;
      const container = semanticContainer || img.parentElement;
      const caption = figure?.querySelector('figcaption')?.textContent?.trim() || '';
      const rawAlt = (img.alt || '').trim();
      const altText = isMeaningfulAltText(rawAlt) ? rawAlt : '';
      const nearby = container?.querySelector('h1, h2, h3, p')?.textContent?.trim() || '';
      const contextSource = caption ? 'FIGCAPTION' : altText ? 'ALT' : nearby ? 'NEARBY_TEXT' : 'NONE';
      const directAction = img.closest('a, button, input[type="submit"], [role="button"]');
      const actionSelector = 'a[href], button, input[type="submit"], [role="button"]';
      const actionCandidates = [
        ...(directAction ? [directAction] : []),
        ...(container ? Array.from(container.querySelectorAll(actionSelector)).slice(0, 6) : []),
      ];
      const actionText = [...new Set(actionCandidates.map(action =>
        (action.textContent || action.getAttribute('aria-label') || action.value || action.title || '').trim()
      ).filter(Boolean))].join(' | ').slice(0, 400);
      const action = directAction || actionCandidates[0] || null;
      const domRelation = directAction
        ? 'DIRECT_IMAGE_ACTION'
        : semanticContainer && action && semanticContainer.contains(action)
          ? 'SAME_SEMANTIC_CONTAINER'
          : container && action && container !== document.body && container.contains(action)
            ? 'SAME_PARENT'
            : 'NONE';
      const containerTag = semanticContainer
        ? (semanticContainer.getAttribute('role') || semanticContainer.tagName.toLowerCase())
        : (img.parentElement?.tagName.toLowerCase() || 'none');
      media.push({
        id: `img_${i}`,
        src: imageUrl,
        thumbnail: imageUrl,
        type: 'image',
        width: img.naturalWidth || width,
        height: img.naturalHeight || height,
        alt: img.alt || '',
        context_text: (caption || altText || nearby).slice(0, 240),
        context_source: contextSource,
        action_text: actionText,
        dom_relation: domRelation,
        dom_container_type: containerTag,
        direct_action_link: Boolean(directAction),
        same_action_container: domRelation !== 'NONE',
        loaded: img.complete && img.naturalWidth > 0,
      });
    }
  });

  // Thu thập Videos
  document.querySelectorAll('video').forEach((vid, i) => {
    const vidId = `vid_${i}`;
    vid.dataset.aiwebVidId = vidId;
    const sources = Array.from(vid.querySelectorAll('source')).map(source => source.src).filter(Boolean);
    media.push({
      id: vidId,
      src: vid.currentSrc || vid.src,
      thumbnail: vid.poster || '',
      type: 'video',
      duration: Number.isFinite(vid.duration) ? vid.duration : null,
      sources,
    });
  });

  // Thu thập iframe videos (YouTube, etc.)
  document.querySelectorAll('iframe').forEach((frame, i) => {
    const src = frame.src || '';
    if (src.includes('youtube.com') || src.includes('youtu.be') || src.includes('vimeo.com')) {
      media.push({
        id: `iframe_${i}`,
        src,
        type: 'video_embed',
      });
    }
  });

  // Keep discovery complete; scan limits are enforced separately at selection
  // and again by the backend.
  return media;
}

const videoScanSessions = new Map();

function getVideoById(id) {
  if (!id) return null;
  const videos = Array.from(document.querySelectorAll('video'));
  const tagged = videos.find(video => video.dataset?.aiwebVidId === id);
  if (tagged) return tagged;
  const match = /^vid_(\d+)$/.exec(id || '');
  return match ? videos[Number(match[1])] || null : null;
}

function waitForSeek(video) {
  if (!video.seeking) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => finish(new Error('Video seek timed out')), 5000);
    const finish = error => {
      clearTimeout(timeout);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
      error ? reject(error) : resolve();
    };
    const onSeeked = () => finish();
    const onError = () => finish(new Error('Video không thể giải mã tại thời điểm này'));
    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
  });
}

async function seekVideoForCapture(id, timestamp, segmentStart, segmentEnd) {
  const video = getVideoById(id);
  if (!video || !Number.isFinite(video.duration)) {
    throw new Error('Video chưa sẵn sàng hoặc không xác định được thời lượng.');
  }
  if (!videoScanSessions.has(id)) {
    const session = { currentTime: video.currentTime, wasPlaying: !video.paused, restoreTimer: null };
    session.restoreTimer = setTimeout(() => restoreVideoAfterCapture(id), 5 * 60 * 1000);
    videoScanSessions.set(id, session);
    video.pause();
  }
  video.currentTime = Math.min(Math.max(0, timestamp), Math.max(0, video.duration - 0.05));
  await waitForSeek(video);
  if (video.readyState < 2) {
    await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => finish(new Error('Video chưa tải frame để chụp.')), 5000);
      const finish = error => {
        clearTimeout(timeout);
        video.removeEventListener('loadeddata', onLoaded);
        video.removeEventListener('error', onError);
        error ? reject(error) : resolve();
      };
      const onLoaded = () => finish();
      const onError = () => finish(new Error('Video không thể giải mã tại thời điểm này'));
      video.addEventListener('loadeddata', onLoaded, { once: true });
      video.addEventListener('error', onError, { once: true });
    });
  }
  // Seeking can be sampled from the decoded video frame; waiting for animation
  // frames here would stall when the source tab is in the background.
  if (video.currentTime < segmentStart || video.currentTime > segmentEnd) {
    throw new Error('Không thể tua chính xác tới frame nằm trong đoạn đã chọn.');
  }
  const rect = video.getBoundingClientRect();
  if (!rect.width || !rect.height) throw new Error('Video không hiển thị trong vùng nhìn thấy.');
  return {
    rect: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
    viewportWidth: window.innerWidth,
    viewportHeight: window.innerHeight,
    timestampSeconds: video.currentTime,
  };
}

async function captureVideoFrameForAnalysis(id, timestamp, segmentStart, segmentEnd) {
  const position = await seekVideoForCapture(id, timestamp, segmentStart, segmentEnd);
  const video = getVideoById(id);
  if (!video || video.videoWidth < 2 || video.videoHeight < 2) {
    throw new Error('Video chưa có frame giải mã được.');
  }
  const style = getComputedStyle(video);
  const rect = video.getBoundingClientRect();
  const visible = style.display !== 'none' && style.visibility !== 'hidden'
    && Number(style.opacity || 1) > 0 && rect.width > 1 && rect.height > 1
    && rect.right > 0 && rect.bottom > 0
    && rect.left < window.innerWidth && rect.top < window.innerHeight;
  if (!visible) throw new Error('Video đang ẩn hoặc nằm ngoài vùng nhìn thấy.');

  const scale = Math.min(1, 1280 / video.videoWidth, 720 / video.videoHeight);
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('Không tạo được bộ đệm để đọc frame video.');

  let blob;
  try {
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.82));
  } catch (error) {
    throw new Error(`Trình duyệt chặn đọc frame trực tiếp từ video (có thể do CORS/DRM): ${error.message}`);
  }
  if (!blob) throw new Error('Không mã hóa được frame video.');
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Không thể đọc frame video đã chụp.'));
    reader.readAsDataURL(blob);
  });
  return { ok: true, data_url: dataUrl, timestampSeconds: position.timestampSeconds,
    width: canvas.width, height: canvas.height };
}

async function restoreVideoAfterCapture(id) {
  const session = videoScanSessions.get(id);
  const video = getVideoById(id);
  videoScanSessions.delete(id);
  if (session?.restoreTimer) clearTimeout(session.restoreTimer);
  if (!session || !video) return;
  try {
    video.currentTime = Math.min(session.currentTime, Math.max(0, video.duration - 0.05));
    await waitForSeek(video);
    if (session.wasPlaying) await video.play();
  } catch { /* Preserve the page even if the source stops responding. */ }
}

function readVideoMetadata(id) {
  const video = getVideoById(id);
  if (!video) return null;
  return {
    duration: Number.isFinite(video.duration) ? video.duration : null,
    thumbnail: video.poster || '',
    src: video.currentSrc || video.src || Array.from(video.querySelectorAll('source')).map(source => source.src).find(Boolean) || '',
    width: video.videoWidth,
    height: video.videoHeight,
    ready: video.readyState >= 2,
  };
}

// ── Thu thập DOM Features (Phishing signals) ────────────
function collectDomFeatures() {
  const visibleText = (() => {
    if (!document.body) return '';
    const safeBody = document.body.cloneNode(true);
    safeBody.querySelectorAll('input, textarea, select, option').forEach(control => control.remove());
    return safeBody.innerText || '';
  })();
  return {
    // Form analysis
    forms: Array.from(document.querySelectorAll('form')).slice(0, 20).map(f => ({
      action: (() => { try { const url = new URL(f.action || location.href); url.username = ''; url.password = ''; url.pathname = '/'; url.search = ''; url.hash = ''; return url.href.slice(0, 512); } catch { return ''; } })(),
      has_password: !!f.querySelector('input[type="password"]'),
      has_email: !!f.querySelector('input[type="email"], input[autocomplete="email"]'),
      has_payment_field: !!f.querySelector('input[autocomplete^="cc-"], input[type="month"]'),
      has_sensitive_field: !!f.querySelector('input[type="password"], input[type="email"], input[type="tel"], input[autocomplete^="cc-"]'),
      has_hidden: !!f.querySelector('input[type="hidden"]'),
      inputs: f.querySelectorAll('input').length,
    })),

    // External links
    external_links: Array.from(document.querySelectorAll('a[href]')).filter(a => {
      try { return new URL(a.href).hostname !== window.location.hostname; } catch { return false; }
    }).length,

    // Page text features
    page_text: visibleText.slice(0, 20000),
    links: Array.from(document.querySelectorAll('a[href]')).slice(0, 30).map(a => {
      try {
        const url = new URL(a.href);
        const queryParameterCount = url.search ? url.search.slice(1).split('&').filter(Boolean).length : 0;
        const pathLength = url.pathname.length;
        const pathDepth = url.pathname.split('/').filter(Boolean).length;
        url.username = '';
        url.password = '';
        url.pathname = '/';
        url.search = '';
        url.hash = '';
        return { href: url.href.slice(0, 512), query_parameter_count: queryParameterCount,
          path_length: pathLength, path_depth: pathDepth,
          text: (a.innerText || a.getAttribute('aria-label') || '').trim().slice(0, 120),
          rel: (a.rel || '').slice(0, 80), target: (a.target || '').slice(0, 40) };
      } catch { return null; }
    }).filter(Boolean),
    external_form_count: Array.from(document.querySelectorAll('form[action]')).filter(form => {
      try { return new URL(form.action, location.href).hostname !== location.hostname; } catch { return false; }
    }).length,

    // Meta refresh is passive DOM metadata. No destination is followed by the collector.
    meta_refresh_count: Math.min(50, document.querySelectorAll('meta[http-equiv="refresh" i]').length),
    meta_refresh_targets: Array.from(document.querySelectorAll('meta[http-equiv="refresh" i]')).slice(0, 10).map(meta => {
      const content = (meta.getAttribute('content') || '').slice(0, 1000);
      const match = /(?:^|;)\s*url\s*=\s*['"]?([^'";]+)['"]?/i.exec(content);
      try {
        const url = new URL(match ? match[1].trim() : location.href, location.href);
        url.username = '';
        url.password = '';
        url.pathname = '/';
        url.search = '';
        url.hash = '';
        return url.href.slice(0, 512);
      } catch { return ''; }
    }).filter(Boolean),

    // Meta info
    title: document.title,
    has_favicon: !!document.querySelector('link[rel*="icon"]'),
    scripts_count: document.querySelectorAll('script').length,
    iframes_count: document.querySelectorAll('iframe').length,
    redirect_count: null,
    popup_count: null,

    // Suspicious keywords in visible text
    suspicious_keywords: ['login', 'verify', 'confirm', 'account', 'password', 'bank', 'urgent', 'suspended']
      .filter(kw => visibleText.toLowerCase().includes(kw)),
  };
}

function collectSanitizedHtmlSnapshot() {
  if (!document.documentElement) return '';
  const copy = document.documentElement.cloneNode(true);
  copy.querySelectorAll('script, style, noscript, template').forEach(node => {
    if (node.matches('script[src]')) node.textContent = '';
    else node.remove();
  });
  copy.querySelectorAll('input, textarea, select, option').forEach(node => {
    node.removeAttribute('value');
    node.removeAttribute('checked');
    node.removeAttribute('selected');
    node.removeAttribute('name');
    if (node.matches('textarea, option')) node.textContent = '';
  });
  copy.querySelectorAll('*').forEach(node => {
    for (const attribute of [...node.attributes]) {
      if (/^on/i.test(attribute.name) || /^data-/i.test(attribute.name)) node.removeAttribute(attribute.name);
    }
    for (const attribute of ['href', 'src', 'action', 'poster']) {
      const raw = node.getAttribute(attribute);
      if (!raw) continue;
      try {
        const url = new URL(raw, document.baseURI);
        if (!['http:', 'https:'].includes(url.protocol)) { node.removeAttribute(attribute); continue; }
        url.username = '';
        url.password = '';
        url.hash = '';
        for (const key of [...url.searchParams.keys()]) {
          if (/(token|session|auth|pass|email|phone|otp|secret|api.?key|access.?key|user.?id|verification|code)/i.test(key)) {
            url.searchParams.set(key, '[redacted]');
          }
        }
        node.setAttribute(attribute, url.href.slice(0, 2048));
      } catch { node.removeAttribute(attribute); }
    }
  });
  return copy.outerHTML.slice(0, 1_000_000);
}

let lastPublishedMediaSignature = '';
let mediaObserverTimer = null;
function publishChangedMedia() {
  clearTimeout(mediaObserverTimer);
  mediaObserverTimer = setTimeout(() => {
    const media = collectMediaItems();
    const signature = JSON.stringify(media.map(({ id, src, type, width, height, duration, context_text, context_source, action_text, dom_relation, dom_container_type, direct_action_link, same_action_container }) => ({ id, src, type, width, height, duration, context_text, context_source, action_text, dom_relation, dom_container_type, direct_action_link, same_action_container })));
    if (signature === lastPublishedMediaSignature) return;
    lastPublishedMediaSignature = signature;
    chrome.runtime.sendMessage({ action: 'mediaItemsChanged', media }).catch(() => {});
  }, 700);
}

if (document.documentElement && typeof MutationObserver !== 'undefined') {
  const observer = new MutationObserver(publishChangedMedia);
  observer.observe(document.documentElement, {
    childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'poster', 'alt', 'aria-label'],
  });
}

// ── Message Listener ────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.action === 'getPageScanInput') {
    const dom = collectDomFeatures();
    sendResponse({
      url: location.href,
      domain: location.hostname,
      title: document.title.slice(0, 500),
      content: dom.page_text,
      dom,
      html_snapshot: collectSanitizedHtmlSnapshot(),
    });
  }
  if (msg.action === 'getMediaItems') {
    const media = collectMediaItems();
    lastPublishedMediaSignature = JSON.stringify(media.map(({ id, src, type, width, height, duration, context_text, context_source, action_text, dom_relation, dom_container_type, direct_action_link, same_action_container }) => ({ id, src, type, width, height, duration, context_text, context_source, action_text, dom_relation, dom_container_type, direct_action_link, same_action_container })));
    sendResponse({ media });
  }
  if (msg.action === 'getVideoMetadata') {
    const video = getVideoById(msg.id);
    if (!video) { sendResponse({ ok: false, error: 'Không tìm thấy video.' }); return; }
    if (Number.isFinite(video.duration)) { sendResponse({ ok: true, ...readVideoMetadata(msg.id) }); return; }
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      video.removeEventListener('loadedmetadata', finish);
      sendResponse({ ok: true, ...readVideoMetadata(msg.id) });
    };
    const timer = setTimeout(finish, 2000);
    video.addEventListener('loadedmetadata', finish, { once: true });
    return true;
  }
  if (msg.action === 'seekVideoForCapture') {
    seekVideoForCapture(msg.id, msg.timestamp, msg.segmentStart, msg.segmentEnd).then(data => sendResponse({ ok: true, ...data }))
      .catch(error => sendResponse({ ok: false, error: error.message }));
    return true;
  }
  if (msg.action === 'captureVideoFrameForAnalysis') {
    captureVideoFrameForAnalysis(msg.id, msg.timestamp, msg.segmentStart, msg.segmentEnd)
      .then(data => sendResponse(data))
      .catch(error => sendResponse({ ok: false, error: error.message }));
    return true;
  }
  if (msg.action === 'restoreVideoAfterCapture') {
    restoreVideoAfterCapture(msg.id).then(() => sendResponse({ ok: true }));
    return true;
  }
  if (msg.action === 'getDomFeatures') {
    sendResponse({ dom: collectDomFeatures() });
  }
  if (msg.action === 'showWarningBanner') {
    showPageWarningBanner(msg.payload || {});
    sendResponse({ ok: true });
  }
  if (msg.action === 'hideWarningBanner') {
    hidePageWarningBanner();
    sendResponse({ ok: true });
  }
  return true;
});

const WARNING_BANNER_ID = 'aiweb-warning-banner';

function hidePageWarningBanner() {
  const existing = document.getElementById(WARNING_BANNER_ID);
  if (existing) existing.remove();
}

function showPageWarningBanner(payload = {}) {
  if (!document.body && !document.documentElement) return;
  hidePageWarningBanner();

  const level = payload.level === 'danger' ? 'danger' : 'warning';
  const banner = document.createElement('aside');
  banner.id = WARNING_BANNER_ID;
  banner.setAttribute('role', 'alert');
  banner.style.cssText = [
    'position:fixed',
    'top:14px',
    'right:14px',
    'max-width:410px',
    'z-index:2147483647',
    'padding:12px 14px',
    'border-radius:10px',
    'font-family:system-ui,-apple-system,Segoe UI,sans-serif',
    'font-size:13px',
    'line-height:1.45',
    'color:#f8fafc',
    `background:${level === 'danger' ? '#1f1018' : '#1f1810'}`,
    `border:1.5px solid ${level === 'danger' ? '#f43f5e' : '#f59e0b'}`,
    'box-shadow:0 12px 30px rgba(0,0,0,0.42)',
  ].join(';');

  const header = document.createElement('div');
  header.style.cssText = 'display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;';

  const title = document.createElement('strong');
  title.style.cssText = `font-size:13px;color:${level === 'danger' ? '#fda4af' : '#fcd34d'};`;
  title.textContent = String(payload.title || 'Cảnh báo theo đồ thị bằng chứng DOM');

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.textContent = 'Đóng';
  closeBtn.style.cssText = 'background:transparent;border:1px solid rgba(255,255,255,0.28);color:#e2e8f0;border-radius:6px;padding:2px 8px;font-size:11px;cursor:pointer;';
  closeBtn.addEventListener('click', hidePageWarningBanner);

  header.append(title, closeBtn);

  const meta = document.createElement('div');
  meta.style.cssText = 'font-size:11.5px;color:#cbd5e1;margin-bottom:4px;font-weight:600;';
  meta.textContent = [payload.domain, payload.scoreText].filter(Boolean).join(' · ');

  const summary = document.createElement('div');
  summary.style.cssText = 'font-size:12px;color:#e2e8f0;';
  summary.textContent = String(payload.summary || 'Phát hiện tín hiệu rủi ro cần kiểm tra trước khi đăng nhập hoặc giao dịch.');

  banner.append(header, meta, summary);
  (document.body || document.documentElement).appendChild(banner);
}
