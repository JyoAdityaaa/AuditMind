/* ============================================
   AuditMind — Shared Utilities
   utils.js
   ============================================ */

/**
 * Full markdown-to-HTML renderer.
 * Handles: tables, headings, ordered & unordered lists,
 * bold, italic, inline code, blockquotes, horizontal rules, newlines.
 * @param {string} text - HTML-escaped text from the server
 * @returns {string} Rendered HTML string
 */
function renderMarkdown(text) {
  if (!text) return '';

  // Pre-process standalone numbered section headings (e.g., "1. Title" or "1. **Title**")
  // Re-indexes repeated "1." headings into sequential bold section titles "**1. Title**", "**2. Title**"
  let sectionCounter = 1;
  text = text.replace(/^([ \t]*)\d+[\.\)]\s+(.+)$/gm, (match, indent, content) => {
    let cleanContent = content.replace(/^\*\*/, '').replace(/\*\*$/, '').replace(/^\d+[\.\)]\s*/, '').trim();
    if (!cleanContent) return match;
    return `${indent}**${sectionCounter++}. ${cleanContent}**`;
  });

  const lines = text.split('\n');
  const output = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // --- Horizontal rule: ---
    if (/^(---|\*\*\*|___)\s*$/.test(line.trim())) {
      output.push('<hr>');
      i++;
      continue;
    }

    // --- Headings: ###, ##, #
    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = inlineMarkdown(headingMatch[2]);
      output.push(`<h${level} class="md-heading">${content}</h${level}>`);
      i++;
      continue;
    }

    // --- Blockquote: > text
    if (/^&gt;\s*/.test(line)) {
      const content = inlineMarkdown(line.replace(/^&gt;\s*/, ''));
      output.push(`<blockquote class="md-blockquote">${content}</blockquote>`);
      i++;
      continue;
    }

    // --- Table: detect a sequence of pipe-delimited rows
    if (/^\|/.test(line)) {
      const tableLines = [];
      while (i < lines.length && /^\|/.test(lines[i])) {
        tableLines.push(lines[i]);
        i++;
      }
      output.push(renderTable(tableLines));
      continue;
    }

    // --- Unordered list: -, *, +
    if (/^[ \t]*[-\*\+]\s+/.test(line)) {
      const listItems = [];
      while (i < lines.length && /^[ \t]*[-\*\+]\s+/.test(lines[i])) {
        listItems.push(`<li>${inlineMarkdown(lines[i].replace(/^[ \t]*[-\*\+]\s+/, ''))}</li>`);
        i++;
      }
      output.push(`<ul class="md-list">${listItems.join('')}</ul>`);
      continue;
    }

    // --- Ordered list: 1. 2. etc.
    if (/^[ \t]*\d+\.\s+/.test(line)) {
      const listItems = [];
      while (i < lines.length && /^[ \t]*\d+\.\s+/.test(lines[i])) {
        listItems.push(`<li>${inlineMarkdown(lines[i].replace(/^[ \t]*\d+\.\s+/, ''))}</li>`);
        i++;
      }
      output.push(`<ol class="md-list">${listItems.join('')}</ol>`);
      continue;
    }

    // --- Empty line → paragraph break
    if (line.trim() === '') {
      output.push('<br>');
      i++;
      continue;
    }

    // --- Normal text line
    output.push(`<span class="md-line">${inlineMarkdown(line)}</span><br>`);
    i++;
  }

  return output.join('');
}

/**
 * Renders inline markdown: bold, italic, inline code.
 * @param {string} text
 * @returns {string}
 */
function inlineMarkdown(text) {
  if (!text) return '';
  // Inline code: `code`
  text = text.replace(/`([^`]+)`/g, '<code class="md-code">$1</code>');
  // Bold + italic: ***text***
  text = text.replace(/\*\*\*(.*?)\*\*\*/g, '<strong><em>$1</em></strong>');
  // Bold: **text**
  text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  // Italic: *text*
  text = text.replace(/\*(.*?)\*/g, '<em>$1</em>');
  return text;
}

/**
 * Converts an array of pipe-delimited markdown table lines to an HTML table.
 * @param {string[]} lines
 * @returns {string} HTML table wrapped in a scroll container
 */
function renderTable(lines) {
  if (!lines || lines.length < 2) {
    return lines.map(l => `<span class="md-line">${inlineMarkdown(l)}</span><br>`).join('');
  }

  const parseRow = (row) =>
    row
      .replace(/^\|/, '')
      .replace(/\|$/, '')
      .split('|')
      .map(cell => cell.trim());

  const isAlignRow = (row) => /^\|[\s\-\|:]+\|$/.test(row);

  // Find the separator row index
  let sepIdx = -1;
  for (let j = 0; j < lines.length; j++) {
    if (isAlignRow(lines[j])) { sepIdx = j; break; }
  }

  let headerLines = [];
  let bodyLines = [];

  if (sepIdx > 0) {
    headerLines = lines.slice(0, sepIdx);
    bodyLines = lines.slice(sepIdx + 1);
  } else if (sepIdx === 0) {
    bodyLines = lines.slice(1);
  } else {
    // No separator — treat all as body
    bodyLines = lines;
  }

  let thead = '';
  if (headerLines.length > 0) {
    const headerCells = parseRow(headerLines[0])
      .map(cell => `<th>${inlineMarkdown(cell)}</th>`)
      .join('');
    thead = `<thead><tr>${headerCells}</tr></thead>`;
  }

  const tbody = bodyLines
    .filter(row => row.trim() && !/^\|[\s\-\|:]+\|$/.test(row))
    .map(row => {
      const cells = parseRow(row)
        .map(cell => `<td>${inlineMarkdown(cell)}</td>`)
        .join('');
      return `<tr>${cells}</tr>`;
    })
    .join('');

  return `<div class="md-table-wrapper"><table class="md-table">${thead}<tbody>${tbody}</tbody></table></div>`;
}

/**
 * Parse [1], [2] patterns into interactive citation badge HTML.
 * Also normalises Unicode bracket variants (e.g. 【uuid】) and strips
 * any raw UUID patterns that were not resolved by the backend.
 * @param {string} text - Raw response text
 * @param {object} citationsMap - Map of citation number to chunk metadata
 * @returns {string} Rendered HTML string
 */
function parseCitations(text, citationsMap = {}) {
    if (!text) return '';

    // ── STEP 1: Normalise Unicode/CJK bracket variants → ASCII square brackets ──
    // Some LLM models emit 【uuid】 instead of [uuid]. Convert every known
    // Unicode open/close bracket pair to standard [ ] before any further processing.
    const UNICODE_OPEN  = '\u3010\u3014\uff3b\u27e6\u2045\u2768\u276a\u276c\u276e\u2770\u2772\u2774';
    const UNICODE_CLOSE = '\u3011\u3015\uff3d\u27e7\u2046\u2769\u276b\u276d\u276f\u2771\u2773\u2775';
    for (let i = 0; i < UNICODE_OPEN.length; i++) {
      text = text.split(UNICODE_OPEN[i]).join('[').split(UNICODE_CLOSE[i]).join(']');
    }

    // ── STEP 2: Strip unresolved raw UUID bracket patterns ──
    // If the backend resolved a UUID it converts [uuid] → [1]. Any remaining
    // [xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx] patterns were NOT resolved
    // (UUID not in chunk_lookup) and should be silently removed so they
    // never appear as raw text in the UI.
    text = text.replace(
      /\[[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\]/gi,
      ''
    );

    // ── STEP 3: Escape HTML ──
    let html = text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');

    // ── STEP 4: Apply markdown formatting ──
    html = renderMarkdown(html);

    // ── STEP 5: Replace resolved [1], [2], … with clickable citation badges ──
    html = html.replace(
      /\[(\d+)\]/g,
      (match, p1) => {
        const cid = p1;
        if (!citationsMap[cid]) return match;

        const meta = citationsMap[cid];
        const docName  = escapeHtml(meta.source_file || meta.doc_name || 'Unknown');
        const pageNum  = escapeHtml(meta.page?.toString() || '');
        const excerpt  = escapeHtml(meta.text || '');
        const bboxStr  = escapeHtml(JSON.stringify(meta.bbox || []));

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
