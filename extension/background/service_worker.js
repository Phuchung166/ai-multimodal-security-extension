/**
 * DeepGuard AI — Service Worker (MV3)
 * Background process: quản lý tab events, badge, messaging
 */

// ── Badge Helper ────────────────────────────────────────
function setBadge(tabId, score, suppliedRiskLevel = null) {
  if (score === null) {
    chrome.action.setBadgeText({ tabId, text: '' });
    return;
  }
  const candidate = String(suppliedRiskLevel || '').toLowerCase();
  const level = ['danger', 'warning', 'safe'].includes(candidate)
    ? candidate : score >= 70 ? 'danger' : score >= 40 ? 'warning' : 'safe';
  const colors = { danger: '#f43f5e', warning: '#f59e0b', safe: '#10b981' };
  const text = score >= 70 ? '!' : score >= 40 ? '?' : '✓';

  chrome.action.setBadgeBackgroundColor({ tabId, color: colors[level] });
  chrome.action.setBadgeText({ tabId, text });
}

// ── Tab Events ──────────────────────────────────────────
chrome.tabs.onActivated.addListener(({ tabId }) => {
  chrome.storage.local.get(`result_v2_${tabId}`, (data) => {
    const result = data[`result_v2_${tabId}`];
    if (result?.fusion?.status === 'COMPLETED' && result.fusion.fusion_score_available === true
        && result.fusion.fusion_validation_status === 'VALIDATED'
        && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.fusion.score_type)
        && Number.isFinite(result.fusion.combined_score)) {
      setBadge(tabId, result.fusion.combined_score, result.fusion.risk_level);
    } else {
      setBadge(tabId, null);
    }
  });
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  if (changeInfo.status === 'loading') {
    setBadge(tabId, null);
    // Xoá cache khi navigate sang trang mới
    chrome.storage.local.remove([`result_${tabId}`, `result_v2_${tabId}`]);
  }
});

// ── Message Handler ─────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.action === 'scanComplete') {
    const { tabId, fusionStatus, combinedScore } = msg;
    if (fusionStatus === 'COMPLETED' && msg.fusionScoreAvailable === true
        && msg.fusionValidationStatus === 'VALIDATED'
        && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(msg.scoreType)
        && Number.isFinite(combinedScore)) setBadge(tabId, combinedScore, msg.riskLevel);
    else setBadge(tabId, null);
    sendResponse({ ok: true });
  }
  return true;
});
