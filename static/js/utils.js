/* ============================================
   AuditMind — Shared Utilities
   utils.js
   ============================================ */

/**
 * Lightweight markdown renderer for bold, lists, and newlines.
 * @param {string} text - HTML escaped text
 * @returns {string} HTML with markdown tags
 */
function renderMarkdown(text) {
    let html = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/^[ \t]*-\s+(.*)$/gm, '<ul><li>$1</li></ul>');
    html = html.replace(/<\/ul>\s*<ul>/g, '');
    html = html.replace(/\n/g, '<br>');
    return html;
}

/**
 * Parse [1], [2] patterns into interactive citation badge HTML.
 * @param {string} text - Raw response text
 * @param {object} citationsMap - Map of citation ID to metadata
 * @returns {string} HTML with citation pills
 */
function parseCitations(text, citationsMap = {}) {
    if (!text) return '';
  
    // Escape HTML first
    let html = text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
      
    // Apply markdown formatting
    html = renderMarkdown(html);
  
    // Match [1], [2], etc.
    html = html.replace(
      /\[(\d+)\]/g,
      (match, p1) => {
        const cid = p1;
        // Optional: Ensure it's actually in the map before rendering a badge
        if (!citationsMap[cid]) return match;
        
        // Encode metadata to data attributes
        const meta = citationsMap[cid];
        const docName = escapeHtml(meta.source_file || 'Unknown');
        const pageNum = escapeHtml(meta.page?.toString() || '');
        const excerpt = escapeHtml(meta.text || '');
        const bboxStr = escapeHtml(JSON.stringify(meta.bbox || []));
        
        return `<span class="citation badge" data-id="${cid}" data-doc="${docName}" data-page="${pageNum}" data-excerpt="${excerpt}" data-bbox="${bboxStr}">[${cid}]</span>`;
      }
    );
    return html;
}

/**
 * Animate a number from 0 to target value.
 * @param {HTMLElement} element - Target element
 * @param {number} target - Final value
 * @param {number} duration - Animation duration in ms
 * @param {number} decimals - Decimal places
 */
function animateNumber(element, target, duration = 600, decimals = 0) {
  const start = performance.now();
  const initial = 0;

  function update(now) {
    const elapsed = now - start;
    const progress = Math.min(elapsed / duration, 1);
    // Ease out cubic
    const eased = 1 - Math.pow(1 - progress, 3);
    const current = initial + (target - initial) * eased;

    element.textContent = current.toFixed(decimals);

    if (progress < 1) {
      requestAnimationFrame(update);
    }
  }

  requestAnimationFrame(update);
}

/**
 * Show a toast notification.
 * @param {string} message - Toast message
 * @param {'success'|'error'|'warning'} type - Toast type
 * @param {number} duration - Auto-dismiss in ms
 */
function showToast(message, type = 'success', duration = 4000) {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = message;
  container.appendChild(toast);

  setTimeout(() => {
    toast.classList.add('removing');
    setTimeout(() => toast.remove(), 300);
  }, duration);
}

/**
 * Auto-resize a textarea to fit its content.
 * @param {HTMLTextAreaElement} textarea
 */
function autoResizeTextarea(textarea) {
  textarea.style.height = 'auto';
  textarea.style.height = Math.min(textarea.scrollHeight, 150) + 'px';
}

/**
 * Create the agent log dropdown HTML for a response.
 * @param {string[]} logs - Array of log strings
 * @returns {string} HTML string
 */
function createAgentLogHTML(logs) {
  if (!logs || logs.length === 0) return '';

  const stepsHTML = logs.map((log, i) => {
    return `<div class="log-step" style="animation-delay: ${i * 60}ms">
      <span class="log-dot"></span>
      <span class="log-step-text">${escapeHtml(log)}</span>
    </div>`;
  }).join('');

  return `<details class="agent-log-wrapper">
    <summary>
      <svg class="chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="9 18 15 12 9 6"/>
      </svg>
      Agent Execution Log (${logs.length} steps)
    </summary>
    <div class="agent-log-steps">
      ${stepsHTML}
    </div>
  </details>`;
}

/**
 * Simple HTML escape.
 * @param {string} str
 * @returns {string}
 */
function escapeHtml(str) {
  if (!str) return '';
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
