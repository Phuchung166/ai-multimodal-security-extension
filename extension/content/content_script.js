/**
 * AI Web — Content Script
 * Thu thập thông tin từ trang web để gửi lên Backend
 * Chạy trong context của trang web (isolated world)
 */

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
      media.push({
        id: `img_${i}`,
        src: imageUrl,
        thumbnail: imageUrl,
        type: 'image',
        width: img.naturalWidth || width,
        height: img.naturalHeight || height,
        alt: img.alt || '',
        loaded: img.complete && img.naturalWidth > 0,
      });
    }
  });

  // Thu thập Videos
  document.querySelectorAll('video').forEach((vid, i) => {
    const sources = Array.from(vid.querySelectorAll('source')).map(source => source.src).filter(Boolean);
    media.push({
      id: `vid_${i}`,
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
  const match = /^vid_(\d+)$/.exec(id || '');
  return match ? document.querySelectorAll('video')[Number(match[1])] : null;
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
  await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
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
    const signature = JSON.stringify(media.map(({ id, src, type, width, height, duration }) => ({ id, src, type, width, height, duration })));
    if (signature === lastPublishedMediaSignature) return;
    lastPublishedMediaSignature = signature;
    chrome.runtime.sendMessage({ action: 'mediaItemsChanged', media }).catch(() => {});
  }, 700);
}

if (document.documentElement && typeof MutationObserver !== 'undefined') {
  const observer = new MutationObserver(publishChangedMedia);
  observer.observe(document.documentElement, {
    childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'poster'],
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
    lastPublishedMediaSignature = JSON.stringify(media.map(({ id, src, type, width, height, duration }) => ({ id, src, type, width, height, duration })));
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
  if (msg.action === 'restoreVideoAfterCapture') {
    restoreVideoAfterCapture(msg.id).then(() => sendResponse({ ok: true }));
    return true;
  }
  if (msg.action === 'getDomFeatures') {
    sendResponse({ dom: collectDomFeatures() });
  }
  return true;
});

// ── Inject floating badge (optional) ───────────────────
// Hiển thị badge nhỏ trên góc trang khi có kết quả
chrome.storage.local.get(`result_${document.title}`, () => {
  // Placeholder: sau này inject floating badge nếu cần
});
