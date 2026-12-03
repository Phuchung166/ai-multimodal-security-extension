/**
 * AI Web — Service Worker (MV3)
 * Background process: quản lý tab events, badge, messaging
 */

// ── Badge Helper ────────────────────────────────────────
function normalizeRiskLevel(suppliedRiskLevel, score, dangerThreshold = 70) {
  const candidate = String(suppliedRiskLevel || '').toLowerCase();
  if (['danger', 'high', 'critical'].includes(candidate)) return 'danger';
  if (['warning', 'medium'].includes(candidate)) return 'warning';
  if (['safe', 'low'].includes(candidate)) return 'safe';
  const threshold = Number.isFinite(Number(dangerThreshold)) ? Number(dangerThreshold) : 70;
  const warningThreshold = Math.min(40, Math.max(20, threshold - 20));
  if (score >= threshold) return 'danger';
  if (score >= warningThreshold) return 'warning';
  return 'safe';
}

function setBadge(tabId, score, suppliedRiskLevel = null, dangerThreshold = 70) {
  if (score === null) {
    chrome.action.setBadgeText({ tabId, text: '' });
    return;
  }
  const level = normalizeRiskLevel(suppliedRiskLevel, score, dangerThreshold);
  const colors = { danger: '#f43f5e', warning: '#f59e0b', safe: '#10b981' };
  const text = level === 'danger' ? '!' : level === 'warning' ? '?' : '✓';

  chrome.action.setBadgeBackgroundColor({ tabId, color: colors[level] });
  chrome.action.setBadgeText({ tabId, text });
}

// ── Tab Events ──────────────────────────────────────────
chrome.tabs.onActivated.addListener(({ tabId }) => {
  chrome.storage.local.get([`result_v2_${tabId}`, 'deepguard_settings'], (data) => {
    const result = data[`result_v2_${tabId}`];
    const threshold = data.deepguard_settings?.riskThreshold ?? 70;
    if (result?.fusion?.status === 'COMPLETED' && result.fusion.fusion_score_available === true
        && result.fusion.fusion_validation_status === 'VALIDATED'
        && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.fusion.score_type)
        && Number.isFinite(result.fusion.combined_score)) {
      setBadge(tabId, result.fusion.combined_score, result.fusion.risk_level, threshold);
    } else {
      setBadge(tabId, null);
    }
  });
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  if (changeInfo.status === 'loading') {
    setBadge(tabId, null);
    // Xoá cache khi navigate sang trang mới
    chrome.storage.local.remove([`result_${tabId}`, `result_v2_${tabId}`, `media_scan_v2_${tabId}`]);
  }
});

// ── Message Handler ─────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.action === 'scanComplete') {
    const { tabId, fusionStatus, combinedScore, riskThreshold } = msg;
    if (fusionStatus === 'COMPLETED' && msg.fusionScoreAvailable === true
        && msg.fusionValidationStatus === 'VALIDATED'
        && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(msg.scoreType)
        && Number.isFinite(combinedScore)) {
      setBadge(tabId, combinedScore, msg.riskLevel, riskThreshold);
    } else {
      setBadge(tabId, null);
    }
    sendResponse({ ok: true });
  }
  return true;
});
