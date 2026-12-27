/* ============================================
   AuditMind — Chat Workspace Logic
   app.js
   ============================================ */

(function () {
  'use strict';

  // === DOM References ===
  const welcomeState = document.getElementById('welcome-state');
  const conversationState = document.getElementById('conversation-state');
  const messagesInner = document.getElementById('messages-inner');
  const messagesContainer = document.getElementById('messages-container');
  const historyList = document.getElementById('history-list');
  const historyEmpty = document.getElementById('history-empty');

  // Sidebar elements
  const sidebar = document.getElementById('sidebar');
  const sidebarToggleBtn = document.getElementById('sidebar-toggle');

  // Welcome input
  const welcomeTextarea = document.getElementById('welcome-textarea');
  const welcomeSendBtn = document.getElementById('welcome-send-btn');
  const welcomeAttachBtn = document.getElementById('welcome-attach-btn');
  const quickStarts = document.getElementById('quick-starts');

  // Conversation input
  const convoTextarea = document.getElementById('conversation-textarea');
  const convoSendBtn = document.getElementById('conversation-send-btn');
  const convoStopBtn = document.getElementById('conversation-stop-btn');
  const convoAttachBtn = document.getElementById('convo-attach-btn');

  let currentAbortController = null;

  // ── Relative-time helpers (IST) ──────────────────────────────────────────
  function _relativeTime(date) {
    const diffMs  = Date.now() - date.getTime();
    const diffSec = Math.floor(diffMs / 1000);
    const diffMin = Math.floor(diffSec / 60);
    const diffHr  = Math.floor(diffMin / 60);
    const diffDay = Math.floor(diffHr  / 24);
    if (diffSec < 10)  return 'just now';
    if (diffSec < 60)  return `${diffSec} sec ago`;
    if (diffMin < 60)  return diffMin === 1 ? '1 min ago' : `${diffMin} min ago`;
    if (diffHr  < 24)  return diffHr  === 1 ? '1 hr ago'  : `${diffHr} hr ago`;
    return diffDay === 1 ? 'yesterday' : `${diffDay} days ago`;
  }

  function _updateTimestamps() {
    document.querySelectorAll('.message-timestamp[data-iso]').forEach(el => {
      const label = el.querySelector('.timestamp-label');
      if (label) label.textContent = _relativeTime(new Date(el.dataset.iso));
    });
  }

  // Refresh all visible timestamps every 30 seconds
  setInterval(_updateTimestamps, 30_000);
  // ─────────────────────────────────────────────────────────────────────────

  // Upload
  const uploadZone = document.getElementById('upload-zone');
  const fileInput = document.getElementById('file-input');
  const uploadProgress = document.getElementById('upload-progress');
  const progressRing = document.getElementById('progress-ring');
  const uploadFilename = document.getElementById('upload-filename');

  // Document Viewer Pane
  const documentPane = document.getElementById('document-pane');
  const documentTitle = document.getElementById('document-title');
  const documentContent = document.getElementById('document-content');
  const closeDocumentBtn = document.getElementById('close-document-btn');

  let isInConversation = false;
  let isProcessing = false;
  let chatHistory = [];
  let currentDocumentId = null;
  const historyThreadStore = new Map();

  let workspaceDocs = [];
  let checkedDocMap = new Map(); // doc_id -> boolean

  // === INITIALIZATION ===
  function init() {
    if (!welcomeState) return;
    setupSidebarToggle();
    setupTextareaHandlers();
    setupSendHandlers();
    setupQuickStarts();
    setupUpload();
    setupCitationClickHandlers();
    initPDFLightbox();
    setupSidebarHistoryHandlers();
    setupDocumentPane();
    loadHistory();
    checkDocumentStatus();
    loadSourcesList();
  }

  async function loadSourcesList() {
    const sourcesContainer = document.getElementById('sources-list-container');
    const sourcesList = document.getElementById('sources-list');
    if (!sourcesList) return;

    try {
      const response = await fetch('/workspace/documents');
      if (!response.ok) return;
      workspaceDocs = await response.json();

      const loadingEl = document.getElementById('sources-loading');
      if (loadingEl) loadingEl.remove();

      sourcesList.innerHTML = '';

      if (workspaceDocs.length === 0) {
        sourcesList.innerHTML = `<li style="font-size:12px; color:#888; padding:6px 12px;">No documents uploaded yet</li>`;
        return;
      }

      // 1. "All Documents" master checkbox
      const allLi = document.createElement('li');
      allLi.style.cssText = 'padding: 6px 10px; font-size: 12px; display: flex; align-items: center; gap: 8px; border-bottom: 1px solid rgba(255,255,255,0.06); font-weight:600; color:var(--text-primary); cursor:pointer;';
      const allChecked = checkedDocMap.size === 0;
      allLi.innerHTML = `
        <input type="checkbox" id="chk-all-docs" ${allChecked ? 'checked' : ''} style="cursor:pointer;" />
        <label for="chk-all-docs" style="cursor:pointer; flex:1;">All Documents (${workspaceDocs.length})</label>
      `;
      sourcesList.appendChild(allLi);

      const chkAll = allLi.querySelector('#chk-all-docs');
      chkAll.addEventListener('change', (e) => {
        if (e.target.checked) {
          checkedDocMap.clear();
          document.querySelectorAll('.chk-doc-item').forEach(cb => cb.checked = false);
        }
      });

      // 2. Individual Document Items
      workspaceDocs.forEach(doc => {
        const li = document.createElement('li');
        li.style.cssText = 'padding: 6px 10px; font-size: 12px; display: flex; align-items: center; justify-content: space-between; gap: 8px; border-bottom: 1px solid rgba(255,255,255,0.03);';
        const isChecked = checkedDocMap.has(doc.doc_id);

        li.innerHTML = `
          <div style="display:flex; align-items:center; gap:8px; overflow:hidden; flex:1;">
            <input type="checkbox" class="chk-doc-item" data-id="${escapeHtml(doc.doc_id)}" ${isChecked ? 'checked' : ''} style="cursor:pointer;" />
            <div style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${escapeHtml(doc.doc_name)}">
              <div style="font-weight:500; color:var(--text-primary); text-overflow:ellipsis; overflow:hidden;">${escapeHtml(doc.doc_name)}</div>
              <div style="font-size:10px; color:#888;">${escapeHtml(doc.entity_name)} • ${escapeHtml(doc.fiscal_year)}</div>
            </div>
          </div>
          ${(window.AuditAuth && window.AuditAuth.isAdmin && window.AuditAuth.isAdmin()) ? `
          <button class="btn-del-doc" data-id="${escapeHtml(doc.doc_id)}" title="Remove document" style="background:none; border:none; color:#ef4444; font-size:12px; cursor:pointer; padding:2px 4px; border-radius:4px;">✕</button>
          ` : ''}
        `;
        sourcesList.appendChild(li);

        const cb = li.querySelector('.chk-doc-item');
        cb.addEventListener('change', (e) => {
          if (e.target.checked) {
            checkedDocMap.set(doc.doc_id, true);
            chkAll.checked = false;
          } else {
            checkedDocMap.delete(doc.doc_id);
            if (checkedDocMap.size === 0) chkAll.checked = true;
          }
        });

        const delBtn = li.querySelector('.btn-del-doc');
        if (delBtn) {
          delBtn.addEventListener('click', async (e) => {
            e.stopPropagation();
            if (!confirm(`Delete '${doc.doc_name}' from vector store?`)) return;
            try {
              const res = await fetch(`/documents/${encodeURIComponent(doc.doc_id)}`, { method: 'DELETE' });
              if (res.ok) {
                checkedDocMap.delete(doc.doc_id);
                loadSourcesList();
                checkDocumentStatus();
              } else {
                alert('Failed to delete document');
              }
            } catch (err) {
              alert('Error deleting document: ' + err.message);
            }
          });
        }
      });

    } catch (err) {
      console.log('Error loading sources list:', err.message);
    }
  }

  function getSelectedDocIds() {
    if (checkedDocMap.size === 0) return null; // All documents
    return Array.from(checkedDocMap.keys());
  }

  async function checkDocumentStatus() {
    const textEl = document.getElementById('doc-status-text');
    const actionsEl = document.getElementById('doc-status-actions');
    if (!textEl || !actionsEl) return;

    if (window.AuditAuth && window.AuditAuth.me) {
      await window.AuditAuth.me();
    }
    const isAdmin = !!(window.AuditAuth && window.AuditAuth.isAdmin && window.AuditAuth.isAdmin());

    try {
      const response = await fetch('/document-status');
      if (!response.ok) return;

      const data = await response.json();
      if (data.has_document && data.documents && data.documents.length > 0) {
        textEl.innerHTML = `
          <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#10b981; box-shadow:0 0 6px #10b981;"></span>
          <span><strong>Workspace:</strong> <code style="color:var(--landing-accent, #6366f1); font-weight:600;">${data.documents.length} Document(s) Loaded</code> (${data.total_chunks} chunks indexed)</span>
        `;
        actionsEl.innerHTML = isAdmin ? `
          <a href="/upload" class="add-doc-link" style="background:var(--landing-accent, #6366f1); text-decoration:none; color:#fff; padding:4px 10px; border-radius:6px; font-size:12px; font-weight:600;">+ Upload More</a>
        ` : '';

        if (documentTitle && data.documents[0]) {
          documentTitle.textContent = `📄 ${data.documents[0].doc_name}`;
        }
      } else {
        textEl.innerHTML = `
          <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#f59e0b; box-shadow:0 0 6px #f59e0b;"></span>
          <span style="color:var(--text-secondary,#ccc);"><strong>No Active Document Loaded.</strong> ${isAdmin ? 'Upload a PDF to start auditing.' : 'Contact an administrator to upload documents.'}</span>
        `;
        actionsEl.innerHTML = isAdmin ? `
          <a href="/upload" class="add-doc-link" style="background:var(--landing-accent, #6366f1); text-decoration:none; color:#fff; padding:5px 12px; border-radius:6px; font-size:12px; font-weight:600;">📁 Upload PDF</a>
        ` : '';
      }
    } catch (err) {
      console.log('Status check note:', err.message);
    }
  }

  function setupSidebarHistoryHandlers() {
    if (!historyList) return;

    historyList.addEventListener('click', (e) => {
      const item = e.target.closest('.history-item');
      if (!item) return;

      const query = item.title || item.querySelector('span')?.textContent;
      if (!query || query === 'No queries yet') return;

      document.querySelectorAll('.history-item').forEach(el => el.classList.remove('active'));
      item.classList.add('active');

      const threadData = historyThreadStore.get(query);
      if (threadData) {
        // INSTANT THREAD RESTORATION — Zero API calls, just like ChatGPT / Claude!
        messagesInner.innerHTML = '';
        transitionToConversation();
        appendUserMessage(threadData.question);
        appendAIMessage(
          threadData.response,
          threadData.logs,
          threadData.cached,
          threadData.citationsMap,
          threadData.question,
          threadData.responseId || null,
          threadData.confidence || null
        );
        scrollToBottom();
      } else {
        transitionToConversation();
        sendQuery(query);
      }
    });
  }

  function setupSidebarToggle() {
    if (!sidebarToggleBtn || !sidebar) return;
    
    const isCollapsed = localStorage.getItem('auditmind_sidebar_collapsed') === 'true';
    if (isCollapsed) {
      sidebar.classList.add('collapsed');
    }

    sidebarToggleBtn.addEventListener('click', () => {
      sidebar.classList.toggle('collapsed');
      localStorage.setItem('auditmind_sidebar_collapsed', sidebar.classList.contains('collapsed'));
    });
  }

  function setupDocumentPane() {
    if (closeDocumentBtn && documentPane) {
      closeDocumentBtn.addEventListener('click', () => {
        documentPane.classList.add('hidden');
      });
    }
  }

  // ============================================
  // GMAIL-STYLE FULLSCREEN PDF LIGHTBOX CONTROLLER
  // ============================================
  let currentLightboxState = {
    docName: null,
    pdfDoc: null,
    currentPage: 1,
    totalPages: 1,
    scale: 1.25,
    unscaledWidth: null,
    bbox: null,
    citationId: null
  };

  const pdfDocCache = new Map();

  function initPDFLightbox() {
    const modal = document.getElementById('pdf-lightbox-modal');
    const closeBtn = document.getElementById('lightbox-close-btn');
    const backdrop = document.getElementById('lightbox-backdrop');
    const prevBtn = document.getElementById('lightbox-prev-btn');
    const nextBtn = document.getElementById('lightbox-next-btn');
    const pageInput = document.getElementById('lightbox-page-input');
    const zoomInBtn = document.getElementById('lightbox-zoom-in');
    const zoomOutBtn = document.getElementById('lightbox-zoom-out');
    const fitWidthBtn = document.getElementById('lightbox-fit-width');

    if (!modal) return;

    function closeModal() {
      modal.classList.add('hidden');
      document.body.style.overflow = '';
    }

    if (closeBtn) closeBtn.addEventListener('click', closeModal);
    if (backdrop) backdrop.addEventListener('click', closeModal);

    // Prev / Next Page buttons
    if (prevBtn) {
      prevBtn.addEventListener('click', () => {
        if (currentLightboxState.currentPage > 1) {
          renderLightboxPage(currentLightboxState.currentPage - 1);
        }
      });
    }

    if (nextBtn) {
      nextBtn.addEventListener('click', () => {
        if (currentLightboxState.currentPage < currentLightboxState.totalPages) {
          renderLightboxPage(currentLightboxState.currentPage + 1);
        }
      });
    }

    // Page number direct input
    if (pageInput) {
      pageInput.addEventListener('change', () => {
        const val = parseInt(pageInput.value, 10);
        if (val >= 1 && val <= currentLightboxState.totalPages) {
          renderLightboxPage(val);
        } else {
          pageInput.value = currentLightboxState.currentPage;
        }
      });
      pageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          pageInput.blur();
        }
      });
    }

    // Zoom Controls
    if (zoomInBtn) {
      zoomInBtn.addEventListener('click', () => {
        currentLightboxState.scale = Math.min(currentLightboxState.scale + 0.25, 3.0);
        updateZoomDisplay();
        renderLightboxPage(currentLightboxState.currentPage, true);
      });
    }

    if (zoomOutBtn) {
      zoomOutBtn.addEventListener('click', () => {
        currentLightboxState.scale = Math.max(currentLightboxState.scale - 0.25, 0.5);
        updateZoomDisplay();
        renderLightboxPage(currentLightboxState.currentPage, true);
      });
    }

    if (fitWidthBtn) {
      fitWidthBtn.addEventListener('click', () => {
        const stage = document.getElementById('lightbox-stage');
        if (stage && currentLightboxState.unscaledWidth) {
          const availWidth = Math.max(stage.clientWidth - 80, 400);
          currentLightboxState.scale = availWidth / currentLightboxState.unscaledWidth;
          updateZoomDisplay();
          renderLightboxPage(currentLightboxState.currentPage, true);
        }
      });
    }

    // Global Keyboard Shortcuts (Gmail/Drive style)
    document.addEventListener('keydown', (e) => {
      if (modal.classList.contains('hidden')) return;

      if (e.key === 'Escape') {
        closeModal();
      } else if (e.key === 'ArrowLeft') {
        if (currentLightboxState.currentPage > 1) {
          renderLightboxPage(currentLightboxState.currentPage - 1);
        }
      } else if (e.key === 'ArrowRight') {
        if (currentLightboxState.currentPage < currentLightboxState.totalPages) {
          renderLightboxPage(currentLightboxState.currentPage + 1);
        }
      } else if (e.key === '+' || e.key === '=') {
        currentLightboxState.scale = Math.min(currentLightboxState.scale + 0.25, 3.0);
        updateZoomDisplay();
        renderLightboxPage(currentLightboxState.currentPage, true);
      } else if (e.key === '-' || e.key === '_') {
        currentLightboxState.scale = Math.max(currentLightboxState.scale - 0.25, 0.5);
        updateZoomDisplay();
        renderLightboxPage(currentLightboxState.currentPage, true);
      }
    });
  }

  function updateZoomDisplay() {
    const zoomVal = document.getElementById('lightbox-zoom-val');
    if (zoomVal) {
      zoomVal.textContent = `${Math.round(currentLightboxState.scale * 100)}%`;
    }
  }

  async function openPDFLightbox(docName, targetPage = 1, bbox = null, citationId = null) {
    const modal = document.getElementById('pdf-lightbox-modal');
    const docTitle = document.getElementById('lightbox-doc-title');
    const citationPill = document.getElementById('lightbox-citation-pill');
    const downloadBtn = document.getElementById('lightbox-download-btn');

    if (!modal) return;

    currentLightboxState.docName = docName;
    currentLightboxState.currentPage = targetPage;
    currentLightboxState.bbox = bbox;
    currentLightboxState.citationId = citationId;

    if (docTitle) docTitle.textContent = docName;
    if (citationPill) {
      if (citationId) {
        citationPill.textContent = `Citation [${citationId}]`;
        citationPill.style.display = 'inline-block';
      } else {
        citationPill.style.display = 'none';
      }
    }
    if (downloadBtn) {
      downloadBtn.href = `/pdf/${encodeURIComponent(docName)}`;
    }

    modal.classList.remove('hidden');
    document.body.style.overflow = 'hidden';

    // Fetch PDF document or reuse from cache
    try {
      if (typeof window.pdfjsLib === 'undefined') {
        showToast('PDF.js viewer is loading...', 'info');
        return;
      }
      window.pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';

      if (pdfDocCache.has(docName)) {
        currentLightboxState.pdfDoc = pdfDocCache.get(docName);
      } else {
        const loadingTask = window.pdfjsLib.getDocument(`/pdf/${encodeURIComponent(docName)}`);
        currentLightboxState.pdfDoc = await loadingTask.promise;
        pdfDocCache.set(docName, currentLightboxState.pdfDoc);
      }

      currentLightboxState.totalPages = currentLightboxState.pdfDoc.numPages;
      const totalSpan = document.getElementById('lightbox-page-total');
      if (totalSpan) totalSpan.textContent = `/ ${currentLightboxState.totalPages}`;

      const pageInput = document.getElementById('lightbox-page-input');
      if (pageInput) {
        pageInput.max = currentLightboxState.totalPages;
        pageInput.value = targetPage;
      }

      updateZoomDisplay();

      // Initial page render
      await renderLightboxPage(targetPage);

    } catch (err) {
      console.error('Failed to open PDF Lightbox:', err);
      showToast(`Could not render document: ${err.message}`, 'error');
    }
  }

  async function renderLightboxPage(pageNum, isZoomOnly = false) {
    if (!currentLightboxState.pdfDoc) return;

    pageNum = Math.max(1, Math.min(pageNum, currentLightboxState.totalPages));
    currentLightboxState.currentPage = pageNum;

    const pageInput = document.getElementById('lightbox-page-input');
    if (pageInput) pageInput.value = pageNum;

    const prevBtn = document.getElementById('lightbox-prev-btn');
    const nextBtn = document.getElementById('lightbox-next-btn');
    if (prevBtn) prevBtn.style.opacity = pageNum <= 1 ? '0.35' : '1';
    if (nextBtn) nextBtn.style.opacity = pageNum >= currentLightboxState.totalPages ? '0.35' : '1';

    const canvas = document.getElementById('lightbox-pdf-canvas');
    const highlightLayer = document.getElementById('lightbox-highlight-layer');
    const stage = document.getElementById('lightbox-stage');

    if (!canvas || !highlightLayer) return;

    try {
      const page = await currentLightboxState.pdfDoc.getPage(pageNum);
      const unscaledViewport = page.getViewport({ scale: 1.0 });
      currentLightboxState.unscaledWidth = unscaledViewport.width;

      const scale = currentLightboxState.scale;
      const viewport = page.getViewport({ scale: scale });

      canvas.height = viewport.height;
      canvas.width = viewport.width;

      const context = canvas.getContext('2d');
      const renderContext = {
        canvasContext: context,
        viewport: viewport
      };

      await page.render(renderContext).promise;

      // Render Bounding Box Highlight if on target citation page
      highlightLayer.innerHTML = '';
      if (Array.isArray(currentLightboxState.bbox) && currentLightboxState.bbox.length === 4) {
        const [x0, top, x1, bottom] = currentLightboxState.bbox;
        const hLeft = x0 * scale;
        const hTop = top * scale;
        const hWidth = Math.max((x1 - x0) * scale, 24);
        const hHeight = Math.max((bottom - top) * scale, 14);

        const highlightRect = document.createElement('div');
        highlightRect.className = 'lightbox-highlight-rect';
        highlightRect.style.left = `${hLeft}px`;
        highlightRect.style.top = `${hTop}px`;
        highlightRect.style.width = `${hWidth}px`;
        highlightRect.style.height = `${hHeight}px`;

        highlightLayer.appendChild(highlightRect);

        // Smooth scroll to center the highlighted paragraph on initial open
        if (!isZoomOnly && stage) {
          setTimeout(() => {
            const highlightTop = hTop;
            stage.scrollTo({
              top: Math.max(0, highlightTop - stage.clientHeight / 2 + hHeight / 2),
              behavior: 'smooth'
            });
          }, 60);
        }
      }
    } catch (err) {
      console.error('Error rendering page in lightbox:', err);
    }
  }

  // === CITATION CLICK HANDLERS ===
  function setupCitationClickHandlers() {
    if (!messagesInner) return;

    messagesInner.addEventListener('click', (e) => {
      const badge = e.target.closest('.citation.badge');
      if (badge) {
        const cid = badge.dataset.id;
        const docName = badge.dataset.doc || 'Document';
        const pageNum = parseInt(badge.dataset.page, 10) || 1;
        let bbox = [];
        try {
          bbox = JSON.parse(badge.dataset.bbox || '[]');
        } catch (_) {}

        openPDFLightbox(docName, pageNum, bbox, cid);
      }
    });
  }

  // === TEXTAREA HANDLERS ===
  function setupTextareaHandlers() {
    [welcomeTextarea, convoTextarea].forEach(textarea => {
      if (!textarea) return;

      textarea.addEventListener('input', () => {
        autoResizeTextarea(textarea);
        const sendBtn = textarea === welcomeTextarea ? welcomeSendBtn : convoSendBtn;
        sendBtn.disabled = !textarea.value.trim();
      });

      textarea.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          const sendBtn = textarea === welcomeTextarea ? welcomeSendBtn : convoSendBtn;
          if (!sendBtn.disabled) sendBtn.click();
        }
      });
    });
  }

  // === SEND HANDLERS ===
  function setupSendHandlers() {
    welcomeSendBtn.addEventListener('click', () => {
      const query = welcomeTextarea.value.trim();
      if (query && !isProcessing) {
        transitionToConversation();
        sendQuery(query);
        welcomeTextarea.value = '';
        welcomeSendBtn.disabled = true;
      }
    });

    convoSendBtn.addEventListener('click', () => {
      const query = convoTextarea.value.trim();
      if (query && !isProcessing) {
        sendQuery(query);
        convoTextarea.value = '';
        convoTextarea.style.height = 'auto';
        convoSendBtn.disabled = true;
      }
    });
  }

  // === QUICK STARTS ===
  function setupQuickStarts() {
    if (!quickStarts) return;
    quickStarts.addEventListener('click', (e) => {
      const chip = e.target.closest('.quick-start-chip');
      if (chip && !isProcessing) {
        const query = chip.dataset.query;
        transitionToConversation();
        sendQuery(query);
      }
    });
  }

  // === STATE TRANSITION: Welcome → Conversation ===
  function transitionToConversation() {
    if (isInConversation) return;
    isInConversation = true;

    welcomeState.classList.add('hidden');
    conversationState.classList.add('active');

    setTimeout(() => convoTextarea.focus(), 400);
  }

  // === STOP BUTTON ===
  function showStopBtn() {
    if (convoStopBtn) { convoStopBtn.style.display = 'flex'; }
  }
  function hideStopBtn() {
    if (convoStopBtn) { convoStopBtn.style.display = 'none'; }
  }
  if (convoStopBtn) {
    convoStopBtn.addEventListener('click', () => {
      if (currentAbortController) {
        currentAbortController.abort();
      }
    });
  }

  // === SEND QUERY ===
  async function sendQuery(query, skipCache = false) {
    isProcessing = true;
    convoSendBtn.disabled = true;
    showStopBtn();

    currentAbortController = new AbortController();
    const signal = currentAbortController.signal;

    if (!skipCache) {
      appendUserMessage(query);
    }

    const loadingEl = appendLoadingIndicator();
    scrollToBottom();

    try {
      const response = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          question: query, 
          history: chatHistory, 
          document_id: currentDocumentId,
          selected_doc_ids: getSelectedDocIds(),
          skip_cache: skipCache
        }),
        signal
      });

      if (!response.ok) {
        const fallbackRes = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            question: query,
            history: chatHistory,
            document_id: currentDocumentId,
            selected_doc_ids: getSelectedDocIds(),
            skip_cache: skipCache
          }),
          signal
        });
        const data = await fallbackRes.json();
        loadingEl.remove();
        appendAIMessage(
          data.response,
          data.logs,
          data.cached,
          data.citations_map,
          query,
          data.response_id || null,
          data.confidence || null
        );
        chatHistory.push({ role: 'user', content: query });
        chatHistory.push({ role: 'assistant', content: data.response });
        addToHistory(query, {
          question: query,
          response: data.response,
          logs: data.logs,
          cached: data.cached,
          citationsMap: data.citations_map,
          responseId: data.response_id,
          confidence: data.confidence
        });
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let receivedTerminalEvent = false;
      const stepperBox = createAuditStepper(loadingEl);

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const jsonStr = line.slice(6).trim();
            if (!jsonStr) continue;
            try {
              const event = JSON.parse(jsonStr);
              if (event.type === 'step') {
                updateAuditStepper(stepperBox, event.step, event.title, event.details);
              } else if (event.type === 'cached') {
                receivedTerminalEvent = true;
                loadingEl.remove();
                appendAIMessage(
                  event.response,
                  event.logs || [],
                  true,
                  {},
                  query,
                  null,
                  event.confidence || null
                );
                chatHistory.push({ role: 'user', content: query });
                chatHistory.push({ role: 'assistant', content: event.response });
                addToHistory(query, {
                  question: query,
                  response: event.response,
                  logs: event.logs,
                  cached: true,
                  citationsMap: {},
                  confidence: event.confidence
                });
              } else if (event.type === 'result') {
                receivedTerminalEvent = true;
                loadingEl.remove();
                appendAIMessage(
                  event.response,
                  event.logs || [],
                  false,
                  event.citations_map || {},
                  query,
                  event.response_id || null,
                  event.confidence || null
                );
                chatHistory.push({ role: 'user', content: query });
                chatHistory.push({ role: 'assistant', content: event.response });
                addToHistory(query, {
                  question: query,
                  response: event.response,
                  logs: event.logs,
                  cached: false,
                  citationsMap: event.citations_map,
                  responseId: event.response_id,
                  confidence: event.confidence
                });
              } else if (event.type === 'error') {
                receivedTerminalEvent = true;
                loadingEl.remove();
                const errMsg = event.message || 'An error occurred while generating the response.';
                appendErrorMessage(errMsg);
                showToast(`Error: ${errMsg}`, 'error');
                await reader.cancel().catch(() => {});
                return;
              }
            } catch (e) {
              console.warn('SSE parse error:', e);
            }
          }
        }
      }

      if (!receivedTerminalEvent) {
        loadingEl.remove();
        const errMsg = 'Connection closed before a response was received.';
        appendErrorMessage(errMsg);
        showToast(`Error: ${errMsg}`, 'error');
      }

    } catch (err) {
      loadingEl.remove();
      if (err.name === 'AbortError') {
        // User pressed stop — show a quiet stopped message, not an error
        const stoppedEl = document.createElement('div');
        stoppedEl.style.cssText = 'font-size:12px; color:#94a3b8; padding:6px 12px; opacity:0.7;';
        stoppedEl.textContent = '⏹ Generation stopped.';
        messagesInner.appendChild(stoppedEl);
      } else {
        appendErrorMessage(err.message);
        showToast(`Error: ${err.message}`, 'error');
      }
    } finally {
      isProcessing = false;
      currentAbortController = null;
      hideStopBtn();
      convoSendBtn.disabled = !convoTextarea.value.trim();
      scrollToBottom();
    }
  }

  function createAuditStepper(container) {
    // Shared SVG icons as template strings
    const docIcon = `
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
           stroke-width="2" stroke-linecap="round" stroke-linejoin="round"
           style="flex-shrink:0; color:#6366f1;">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
        <polyline points="14 2 14 8 20 8"/>
        <line x1="16" y1="13" x2="8" y2="13"/>
        <line x1="16" y1="17" x2="8" y2="17"/>
        <polyline points="10 9 9 9 8 9"/>
      </svg>`;

    const steps = [
      { id: 1, label: 'Identifying Entity & Fiscal Period',           detail: 'Targeting workspace audit catalog...' },
      { id: 2, label: 'Structuring Audit Review Areas',              detail: 'Decomposing query into audit focus areas...' },
      { id: 3, label: 'Retrieving Audit Schedules & CARO Clauses',   detail: 'Searching Key Audit Matters & Annexures...' },
      { id: 4, label: 'Cross-Referencing Disclosures & Figures',     detail: 'Validating exact numbers & Note references...' },
      { id: 5, label: 'Compiling Grounded Audit Report',             detail: 'Formulating verified, cited audit conclusion...' },
    ];

    const stepsHTML = steps.map((s, idx) => `
      <div id="ast-step-${s.id}" class="ast-row"
           style="position:relative; overflow:hidden; display:flex; align-items:flex-start;
                  gap:10px; padding:7px 10px; border-radius:0px;
                  transition:background 0.3s ease, opacity 0.3s ease;
                  opacity:${idx === 0 ? '1' : '0.45'};">
        <!-- scan beam (hidden by default, shown on active) -->
        <div class="ast-beam" style="
          display:none; position:absolute; inset:0; pointer-events:none;
          background:linear-gradient(90deg,transparent 0%,rgba(81,162,255,0.16) 50%,transparent 100%);
          animation:scan-beam 1.8s ease-in-out infinite; will-change:transform;">
        </div>
        <!-- step icon badge -->
        <div class="ast-icon-wrap" style="
          flex-shrink:0; width:20px; height:20px; border-radius:50%;
          display:flex; align-items:center; justify-content:center;
          border:1.5px solid ${idx === 0 ? '#51A2FF' : 'rgba(255,255,255,0.22)'};
          background:${idx === 0 ? 'rgba(81,162,255,0.15)' : 'transparent'};
          transition:all 0.3s ease; margin-top:1px;">
          <span class="ast-icon" style="font-size:10px; line-height:1; color:${idx === 0 ? '#51A2FF' : 'rgba(255,255,255,0.4)'};">
            ${idx === 0 ? '●' : '○'}
          </span>
        </div>
        <div style="flex:1; min-width:0;">
          <div class="ast-label" style="font-weight:${idx === 0 ? '600' : '500'}; font-size:12px;
               color:${idx === 0 ? '#FFFFFF' : 'rgba(255,255,255,0.5)'};
               transition:color 0.3s ease;">${s.label}</div>
          <div class="ast-det" style="font-size:11px; margin-top:1px;
               color:${idx === 0 ? 'rgba(255,255,255,0.72)' : 'rgba(255,255,255,0.4)'};
               transition:color 0.3s ease;">${idx === 0 ? s.detail : 'Pending...'}</div>
        </div>
      </div>`).join('');

    container.innerHTML = `
      <div class="audit-stepper-box" style="
        background:#0F0F0F;
        border:1px solid rgba(255,255,255,0.16);
        border-radius:0px; padding:14px 12px;
        margin-bottom:12px; font-size:13px; min-width:320px;">
        <!-- Header with document icon + scanning beam -->
        <div style="font-weight:500; color:#FFFFFF; margin-bottom:12px;
                    display:flex; align-items:center; gap:10px; padding-bottom:10px;
                    border-bottom:1px solid rgba(255,255,255,0.12);">
          <!-- Animated document icon -->
          <div style="position:relative; width:22px; height:26px; flex-shrink:0;">
            <svg width="22" height="26" viewBox="0 0 22 26" fill="none"
                 xmlns="http://www.w3.org/2000/svg">
              <rect x="1" y="1" width="20" height="24" rx="0" ry="0"
                    fill="rgba(81,162,255,0.12)" stroke="rgba(81,162,255,0.75)" stroke-width="1.5"/>
              <line x1="5" y1="8"  x2="17" y2="8"  stroke="rgba(81,162,255,0.6)" stroke-width="1.2" stroke-linecap="round"/>
              <line x1="5" y1="12" x2="17" y2="12" stroke="rgba(81,162,255,0.4)" stroke-width="1.2" stroke-linecap="round"/>
              <line x1="5" y1="16" x2="13" y2="16" stroke="rgba(81,162,255,0.28)" stroke-width="1.2" stroke-linecap="round"/>
            </svg>
            <!-- Scanning beam line inside the doc icon -->
            <div style="
              position:absolute; left:3px; right:3px; height:1.5px;
              background:linear-gradient(90deg,transparent,#51A2FF,transparent);
              border-radius:0px; animation:doc-scan 1.6s ease-in-out infinite;
              top:40%;">
            </div>
          </div>
          <span>AuditMind Analysis Workflow</span>
        </div>
        <div class="audit-steps-list" style="display:flex; flex-direction:column; gap:2px;">
          ${stepsHTML}
        </div>
      </div>
    `;
    return container.querySelector('.audit-stepper-box');
  }

  function updateAuditStepper(stepperBox, currentStepNum, title, details) {
    if (!stepperBox) return;

    // SVG checkmark for completed steps
    const checkSVG = `<svg width="10" height="10" viewBox="0 0 24 24" fill="none"
      stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"
      style="animation:check-pop 0.3s ease both;">
      <polyline points="20 6 9 17 4 12"/>
    </svg>`;

    for (let i = 1; i <= 5; i++) {
      const row  = stepperBox.querySelector(`#ast-step-${i}`);
      if (!row) continue;
      const icon     = row.querySelector('.ast-icon');
      const iconWrap = row.querySelector('.ast-icon-wrap');
      const det      = row.querySelector('.ast-det');
      const label    = row.querySelector('.ast-label');
      const beam     = row.querySelector('.ast-beam');

      if (i < currentStepNum) {
        // ── Completed ──────────────────────────────────────────────────────
        row.style.opacity  = '1';
        row.style.background = 'rgba(81,162,255,0.06)';
        row.style.animation  = '';
        if (beam)     beam.style.display = 'none';
        if (iconWrap) {
          iconWrap.style.border     = '1.5px solid #51A2FF';
          iconWrap.style.background = 'rgba(81,162,255,0.18)';
        }
        if (icon) {
          icon.style.color = '#51A2FF';
          icon.innerHTML   = checkSVG;
        }
        if (label) { label.style.color = '#51A2FF'; label.style.fontWeight = '600'; }
        if (det)   { det.style.color   = 'rgba(255,255,255,0.68)'; }

      } else if (i === currentStepNum) {
        // ── Active ─────────────────────────────────────────────────────────
        row.style.opacity   = '1';
        row.style.background = 'rgba(255,255,255,0.06)';
        row.style.animation  = '';
        if (beam)     beam.style.display = 'block';
        if (iconWrap) {
          iconWrap.style.border     = '1.5px solid #FFFFFF';
          iconWrap.style.background = 'rgba(255,255,255,0.14)';
        }
        if (icon)  {
          icon.style.color = '#FFFFFF';
          icon.innerHTML   = '●';
        }
        if (label) { label.style.color = '#FFFFFF'; label.style.fontWeight = '600'; }
        if (det)   {
          det.style.color = 'rgba(255,255,255,0.75)';
          if (details) det.textContent = details;
        }

      } else {
        // ── Pending ────────────────────────────────────────────────────────
        row.style.opacity   = '0.42';
        row.style.background = 'transparent';
        row.style.animation  = '';
        if (beam)     beam.style.display = 'none';
        if (iconWrap) {
          iconWrap.style.border     = '1.5px solid rgba(255,255,255,0.22)';
          iconWrap.style.background = 'transparent';
        }
        if (icon)  { icon.style.color = 'rgba(255,255,255,0.4)'; icon.innerHTML = '○'; }
        if (label) { label.style.color = 'rgba(255,255,255,0.5)'; label.style.fontWeight = '500'; }
        if (det)   { det.style.color   = 'rgba(255,255,255,0.4)'; }
      }
    }
  }


  // === CONFIDENCE BADGE & SIGNALS PANEL ===
  function createConfidenceBadgeElement(confidence, cached) {
    const container = document.createElement('div');
    container.className = 'confidence-container';

    const conf = confidence || (cached ? {
      level: 'verified',
      score: null,
      reasons: [{ text: 'Previously confirmed and saved to the shared cache', tone: 'ok' }],
      signals: {}
    } : {
      level: 'unscored',
      score: null,
      reasons: [{ text: 'Retrieval scores were not available for this answer', tone: 'warn' }],
      signals: {}
    });

    const level = conf.level || 'unscored';
    const score = conf.score;
    const reasons = conf.reasons || [];
    const signals = conf.signals || {};

    const levelLabels = {
      'high': 'High evidence',
      'medium': 'Medium evidence',
      'low': 'Low evidence',
      'no_evidence': 'No evidence',
      'verified': 'Verified (previously confirmed)',
      'unscored': 'Unscored'
    };
    const labelText = levelLabels[level] || 'Unscored';

    // Badge Chip
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = `confidence-chip confidence-chip-${level}`;
    chip.setAttribute('aria-expanded', 'false');
    chip.setAttribute('aria-label', `Evidence confidence: ${labelText}. Click to toggle details.`);

    const chipIcon = document.createElement('span');
    chipIcon.className = 'confidence-chip-icon';
    chipIcon.setAttribute('aria-hidden', 'true');
    chip.appendChild(chipIcon);

    const chipText = document.createElement('span');
    chipText.className = 'confidence-chip-text';
    chipText.textContent = labelText + (score !== null && score !== undefined ? ` (${score}/100)` : '');
    chip.appendChild(chipText);

    const chevron = document.createElement('span');
    chevron.className = 'confidence-chip-chevron';
    chevron.textContent = ' ▾';
    chip.appendChild(chevron);

    container.appendChild(chip);

    // Expandable Panel
    const panel = document.createElement('div');
    panel.className = 'confidence-panel';
    panel.style.display = 'none';

    // 1. Header: Level and Score
    const header = document.createElement('div');
    header.className = 'confidence-panel-header';
    const headerText = document.createElement('strong');
    headerText.textContent = `Evidence Level: ${labelText}` + (score !== null && score !== undefined ? ` • Score: ${score}/100` : '');
    header.appendChild(headerText);
    panel.appendChild(header);

    // 2. Reasons List
    if (reasons.length > 0) {
      const reasonsTitle = document.createElement('div');
      reasonsTitle.className = 'confidence-section-title';
      reasonsTitle.textContent = 'Assessment Reasons:';
      panel.appendChild(reasonsTitle);

      const reasonsList = document.createElement('ul');
      reasonsList.className = 'confidence-reasons-list';
      reasons.forEach(r => {
        const li = document.createElement('li');
        li.className = `confidence-reason confidence-reason-${r.tone || 'ok'}`;

        const toneTag = document.createElement('span');
        toneTag.className = 'confidence-tone-tag';
        toneTag.textContent = r.tone === 'bad' ? '✖ ' : (r.tone === 'warn' ? '⚠ ' : '✔ ');
        li.appendChild(toneTag);

        const textSpan = document.createElement('span');
        textSpan.textContent = r.text || '';
        li.appendChild(textSpan);

        reasonsList.appendChild(li);
      });
      panel.appendChild(reasonsList);
    }

    // 3. Signals Table
    const signalsTitle = document.createElement('div');
    signalsTitle.className = 'confidence-section-title';
    signalsTitle.textContent = 'Diagnostic Signals:';
    panel.appendChild(signalsTitle);

    const table = document.createElement('table');
    table.className = 'confidence-signals-table';

    const rows = [
      ['Best score', signals.top_score !== null && signals.top_score !== undefined ? String(signals.top_score) : 'N/A'],
      ['Margin', signals.margin !== null && signals.margin !== undefined ? String(signals.margin) : 'N/A'],
      ['Supporting passages', signals.supporting_chunks !== undefined && signals.supporting_chunks !== null ? String(signals.supporting_chunks) : '0'],
      ['Citation coverage', signals.citation_coverage !== null && signals.citation_coverage !== undefined ? `${Math.round(signals.citation_coverage * 100)}%` : 'N/A'],
      ['Numbers checked', signals.numbers_total !== undefined && signals.numbers_total !== null ? String(signals.numbers_total) : '0'],
      ['Numbers not found', (signals.numbers_ungrounded && signals.numbers_ungrounded.length > 0) ? signals.numbers_ungrounded.join(', ') : 'None']
    ];

    rows.forEach(([label, val]) => {
      const tr = document.createElement('tr');
      const tdLabel = document.createElement('td');
      tdLabel.className = 'signal-label';
      tdLabel.textContent = label;
      const tdVal = document.createElement('td');
      tdVal.className = 'signal-value';
      tdVal.textContent = val;
      tr.appendChild(tdLabel);
      tr.appendChild(tdVal);
      table.appendChild(tr);
    });
    panel.appendChild(table);

    // 4. Footnote
    const footnote = document.createElement('div');
    footnote.className = 'confidence-footnote';
    footnote.textContent = 'Evidence confidence measures how well the retrieved text supports the answer. It does not prove the answer is correct.';
    panel.appendChild(footnote);

    container.appendChild(panel);

    // Toggle click handler
    chip.addEventListener('click', () => {
      const isExpanded = chip.getAttribute('aria-expanded') === 'true';
      chip.setAttribute('aria-expanded', String(!isExpanded));
      panel.style.display = isExpanded ? 'none' : 'block';
      chevron.textContent = isExpanded ? ' ▾' : ' ▴';
    });

    return container;
  }

  // === MESSAGE RENDERING ===
  function appendUserMessage(text) {
    const div = document.createElement('div');
    div.className = 'message message-user';
    div.innerHTML = `<div class="message-content">${escapeHtml(text)}</div>`;
    messagesInner.appendChild(div);
  }

  function appendAIMessage(responseText, logs, cached, citationsMap = {}, userQuestion = '', responseId = null, confidence = null) {
    const div = document.createElement('div');
    div.className = 'message message-ai';

    let cacheBadge = '';
    if (cached) {
      cacheBadge = '<div class="cache-badge" style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--text-muted,#aaa);background:rgba(255,255,255,0.06);padding:3px 8px;border-radius:12px;margin-bottom:8px;">⚡ Cached Response</div>';
    }

    const citationHTML = parseCitations(responseText, citationsMap);
    const logHTML = createAgentLogHTML(logs);

    const level = (confidence && confidence.level) ? confidence.level : (cached ? 'verified' : 'unscored');

    // Confirm button shown for high, medium, low and unscored answers that are not cached; hidden for no_evidence and verified.
    const canShowConfirm = !cached && responseId && level !== 'no_evidence' && level !== 'verified' &&
      (!window.AuditAuth || !window.AuditAuth.currentUser || window.AuditAuth.currentUser()?.role !== 'user');

    const actionHTML = `
      <div class="message-actions" style="margin-top:12px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <button class="btn-copy-response" style="background:var(--bg-base, #F8FAFC);border:1px solid var(--border-subtle, #E2E8F0);color:var(--text-secondary, #475569);padding:5px 12px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all 0.2s ease;">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
            <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
          </svg>
          <span class="copy-text">Copy Answer</span>
        </button>
        ${userQuestion ? `
        <button class="btn-regenerate" data-question="${escapeHtml(userQuestion)}" style="background:var(--bg-base, #F8FAFC);border:1px solid var(--border-subtle, #E2E8F0);color:var(--text-secondary, #475569);padding:5px 12px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all 0.2s ease;">
          Regenerate Answer
        </button>
        ` : ''}
        ${canShowConfirm ? `
        <button class="btn-confirm-cache" data-response-id="${escapeHtml(responseId)}" data-level="${escapeHtml(level)}" title="Save this answer to the semantic cache for future queries" style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.4);color:#10b981;padding:5px 12px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all 0.2s ease;">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
          <span class="confirm-text">Confirm Answer (Save to Cache)</span>
        </button>
        ` : ''}
      </div>
      ${canShowConfirm && (level === 'low' || level === 'unscored') ? `
      <div class="confirm-note-form" style="display:none;margin-top:10px;padding:12px;background:var(--bg-surface,#fff);border:1px solid var(--border-subtle,#e2e8f0);border-radius:var(--radius-md,8px);max-width:540px;">
        <label style="display:block;font-size:12px;font-weight:600;margin-bottom:6px;color:var(--text-secondary,#334155);">
          Confirming this answer requires an explanatory note (at least 10 characters):
        </label>
        <textarea class="confirm-note-input" rows="2" style="width:100%;padding:8px;font-size:12px;border:1px solid var(--border-subtle,#e2e8f0);border-radius:var(--radius-sm,6px);box-sizing:border-box;resize:vertical;" placeholder="Explain why this answer should be confirmed to cache..."></textarea>
        <div class="confirm-note-error" style="color:var(--accent-rose,#e11d48);font-size:11px;margin-top:4px;display:none;"></div>
        <div style="display:flex;gap:8px;margin-top:8px;">
          <button type="button" class="btn-confirm-submit" style="background:var(--accent-emerald,#059669);color:#fff;border:none;padding:5px 12px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;">Confirm anyway</button>
          <button type="button" class="btn-confirm-cancel" style="background:transparent;border:1px solid var(--border-subtle,#e2e8f0);color:var(--text-secondary,#334155);padding:5px 12px;border-radius:6px;font-size:12px;cursor:pointer;">Cancel</button>
        </div>
      </div>
      ` : ''}
    `;

    // ── Timestamp (IST) ──────────────────────────────────────────────────────
    const msgTimestamp = new Date();
    const istTimeStr = msgTimestamp.toLocaleTimeString('en-IN', {
      timeZone: 'Asia/Kolkata',
      hour: '2-digit',
      minute: '2-digit',
      hour12: true
    }) + ' IST';

    div.innerHTML = `
      <div class="message-content">
        ${cacheBadge}
        <div class="response-text">${citationHTML}</div>
        ${logHTML}
        ${actionHTML}
        <div class="message-timestamp" data-iso="${msgTimestamp.toISOString()}" title="${istTimeStr}" style="display:flex;align-items:center;gap:5px;margin-top:10px;font-size:11px;color:var(--text-muted,#94a3b8);user-select:none;">
          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="opacity:0.6;flex-shrink:0;"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>
          <span class="timestamp-label">just now</span>
        </div>
      </div>
    `;

    // Insert confidence chip & panel right under response-text / logHTML, before actions
    const contentEl = div.querySelector('.message-content');
    const actionsEl = div.querySelector('.message-actions');
    const badgeEl = createConfidenceBadgeElement(confidence, cached);
    if (contentEl && actionsEl) {
      contentEl.insertBefore(badgeEl, actionsEl);
    } else if (contentEl) {
      contentEl.appendChild(badgeEl);
    }

    messagesInner.appendChild(div);
    _updateTimestamps();

    // Copy Answer click handler
    const copyBtn = div.querySelector('.btn-copy-response');
    if (copyBtn) {
      copyBtn.addEventListener('click', async () => {
        try {
          const textEl = div.querySelector('.response-text');
          let cleanText = responseText || (textEl ? textEl.innerText.trim() : '');
          cleanText = cleanText
            .replace(/\[[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\]/gi, '')
            .trim();

          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(cleanText);
          } else {
            const textarea = document.createElement('textarea');
            textarea.value = cleanText;
            document.body.appendChild(textarea);
            textarea.select();
            document.execCommand('copy');
            document.body.removeChild(textarea);
          }

          const copySpan = copyBtn.querySelector('.copy-text');
          if (copySpan) copySpan.textContent = 'Copied!';
          copyBtn.classList.add('is-copied');

          showToast('Answer copied to clipboard!', 'success');

          setTimeout(() => {
            if (copySpan) copySpan.textContent = 'Copy Answer';
            copyBtn.classList.remove('is-copied');
          }, 2000);
        } catch (err) {
          showToast('Could not copy text: ' + err.message, 'error');
        }
      });
    }

    // Regenerate click handler
    const regenBtn = div.querySelector('.btn-regenerate');
    if (regenBtn) {
      regenBtn.addEventListener('click', () => {
        const questionText = regenBtn.dataset.question;
        if (!questionText) return;
        showToast('Regenerating answer (bypassing cache)...', 'info');
        sendQuery(questionText, true);
      });
    }

    // Confirm Answer (Save to Cache) click handler
    const confirmBtn = div.querySelector('.btn-confirm-cache');
    const noteForm = div.querySelector('.confirm-note-form');

    if (confirmBtn) {
      const rid = confirmBtn.dataset.responseId;
      const btnLevel = confirmBtn.dataset.level || level;

      if (btnLevel === 'low' || btnLevel === 'unscored') {
        // Low/unscored answers: open inline note form
        confirmBtn.addEventListener('click', () => {
          if (noteForm) {
            noteForm.style.display = 'block';
            confirmBtn.style.display = 'none';
            const noteInput = noteForm.querySelector('.confirm-note-input');
            if (noteInput) noteInput.focus();
          }
        });

        if (noteForm) {
          const submitBtn = noteForm.querySelector('.btn-confirm-submit');
          const cancelBtn = noteForm.querySelector('.btn-confirm-cancel');
          const noteInput = noteForm.querySelector('.confirm-note-input');
          const errDiv = noteForm.querySelector('.confirm-note-error');

          cancelBtn.addEventListener('click', () => {
            noteForm.style.display = 'none';
            confirmBtn.style.display = 'inline-flex';
            if (errDiv) {
              errDiv.style.display = 'none';
              errDiv.textContent = '';
            }
          });

          submitBtn.addEventListener('click', async () => {
            const noteVal = (noteInput.value || '').trim();
            if (noteVal.length < 10) {
              if (errDiv) {
                errDiv.textContent = 'Note must be at least 10 characters explaining the confirmation rationale.';
                errDiv.style.display = 'block';
              }
              return;
            }

            submitBtn.disabled = true;
            submitBtn.textContent = 'Saving...';
            if (errDiv) {
              errDiv.style.display = 'none';
              errDiv.textContent = '';
            }

            try {
              const res = await fetch('/cache/confirm', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ response_id: rid, note: noteVal })
              });

              const data = await res.json().catch(() => ({}));
              if (!res.ok) {
                throw new Error(data.detail || `Server error ${res.status}`);
              }

              if (data.saved === false) {
                const reason = data.reason || 'Guardrail refused cache save';
                if (errDiv) {
                  errDiv.textContent = 'Cache save refused: ' + reason;
                  errDiv.style.display = 'block';
                }
                showToast('Cache save refused: ' + reason, 'warn');
                submitBtn.disabled = false;
                submitBtn.textContent = 'Confirm anyway';
                return;
              }

              // Successful save
              noteForm.style.display = 'none';
              confirmBtn.style.display = 'inline-flex';
              confirmBtn.disabled = true;
              confirmBtn.style.background = 'rgba(16,185,129,0.25)';
              confirmBtn.style.borderColor = '#10b981';
              confirmBtn.style.opacity = '1';
              confirmBtn.style.cursor = 'default';
              const confirmSpan = confirmBtn.querySelector('.confirm-text');
              if (confirmSpan) confirmSpan.textContent = 'Saved to Cache';
              showToast('Answer confirmed and saved to semantic cache.', 'success');

            } catch (err) {
              submitBtn.disabled = false;
              submitBtn.textContent = 'Confirm anyway';
              if (errDiv) {
                errDiv.textContent = err.message;
                errDiv.style.display = 'block';
              }
              showToast('Could not save to cache: ' + err.message, 'error');
            }
          });
        }

      } else {
        // High or medium answers: confirm directly
        confirmBtn.addEventListener('click', async () => {
          confirmBtn.disabled = true;
          confirmBtn.style.opacity = '0.6';
          const confirmSpan = confirmBtn.querySelector('.confirm-text');
          if (confirmSpan) confirmSpan.textContent = 'Saving...';

          try {
            const res = await fetch('/cache/confirm', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ response_id: rid })
            });

            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
              throw new Error(data.detail || `Server error ${res.status}`);
            }

            if (data.saved === false) {
              const reason = data.reason || 'Guardrail refused cache save';
              confirmBtn.disabled = false;
              confirmBtn.style.opacity = '1';
              if (confirmSpan) confirmSpan.textContent = 'Confirm Answer (Save to Cache)';
              showToast('Cache save refused: ' + reason, 'warn');
              return;
            }

            // Swap to confirmed state
            confirmBtn.style.background = 'rgba(16,185,129,0.25)';
            confirmBtn.style.borderColor = '#10b981';
            confirmBtn.style.opacity = '1';
            confirmBtn.style.cursor = 'default';
            if (confirmSpan) confirmSpan.textContent = 'Saved to Cache';
            showToast('Answer confirmed and saved to semantic cache.', 'success');

          } catch (err) {
            confirmBtn.disabled = false;
            confirmBtn.style.opacity = '1';
            if (confirmSpan) confirmSpan.textContent = 'Confirm Answer (Save to Cache)';
            showToast('Could not save to cache: ' + err.message, 'error');
          }
        });
      }
    }

    scrollToBottom();
  }

  function appendErrorMessage(errorText) {
    const div = document.createElement('div');
    div.className = 'message message-ai';
    div.innerHTML = `
      <div class="message-content" style="border-left: 3px solid var(--accent-rose);">
        <strong style="color: var(--accent-rose);">Error</strong><br>
        ${escapeHtml(errorText)}
      </div>
    `;
    messagesInner.appendChild(div);
  }

  function appendLoadingIndicator() {
    const div = document.createElement('div');
    div.className = 'loading-indicator active';
    div.innerHTML = `
      <div class="spinner-ring"></div>
    `;
    messagesInner.appendChild(div);
    scrollToBottom();
    return div;
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      messagesContainer.scrollTop = messagesContainer.scrollHeight;
    });
  }

  // === SIDEBAR HISTORY ===
  function createHistoryIcon() {
    return `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
      </svg>
    `;
  }

  function addToHistory(query, turnData = null) {
    if (historyEmpty) historyEmpty.style.display = 'none';

    if (turnData) {
      historyThreadStore.set(query, turnData);
    }
    
    document.querySelectorAll('.history-item').forEach(el => el.classList.remove('active'));

    const li = document.createElement('li');
    li.className = 'history-item active';
    li.innerHTML = `${createHistoryIcon()} <span>${escapeHtml(query)}</span>`;
    li.title = query;

    historyList.insertBefore(li, historyList.firstChild);
  }

  async function loadHistory() {
    try {
      const response = await fetch('/history');
      if (!response.ok) return;

      const items = await response.json();
      if (items.length > 0 && historyEmpty) {
        historyEmpty.style.display = 'none';
      }

      items.forEach(item => {
        historyThreadStore.set(item.question, {
          question: item.question,
          response: item.response,
          logs: item.logs || [],
          cached: item.cached || false,
          citationsMap: item.citations_map || {}
        });

        const li = document.createElement('li');
        li.className = 'history-item';
        li.innerHTML = `${createHistoryIcon()} <span>${escapeHtml(item.question)}</span>`;
        li.title = item.question;
        historyList.appendChild(li);
      });
    } catch (err) {
      console.log('Could not load history:', err.message);
    }
  }

  // === FILE UPLOAD ===
  function setupUpload() {
    if (!uploadZone || !fileInput || !uploadProgress || !progressRing || !uploadFilename) {
      return;
    }
    uploadZone.addEventListener('click', () => fileInput.click());

    [welcomeAttachBtn, convoAttachBtn].forEach(btn => {
      if (btn) btn.addEventListener('click', () => fileInput.click());
    });

    fileInput.addEventListener('change', () => {
      if (fileInput.files.length > 0) {
        uploadFile(fileInput.files[0]);
      }
    });

    uploadZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      uploadZone.classList.add('drag-over');
    });

    uploadZone.addEventListener('dragleave', () => {
      uploadZone.classList.remove('drag-over');
    });

    uploadZone.addEventListener('drop', (e) => {
      e.preventDefault();
      uploadZone.classList.remove('drag-over');
      if (e.dataTransfer.files.length > 0) {
        uploadFile(e.dataTransfer.files[0]);
      }
    });
  }

  async function uploadFile(file) {
    const allowedExts = ['.pdf', '.txt', '.text'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();

    if (!allowedExts.includes(ext)) {
      showToast('Only PDF and TXT files are supported.', 'warning');
      return;
    }

    uploadZone.style.display = 'none';
    uploadProgress.classList.add('active');
    uploadFilename.textContent = file.name;

    const circumference = 2 * Math.PI * 40;
    progressRing.style.strokeDashoffset = circumference;

    let progress = 0;
    const progressInterval = setInterval(() => {
      progress = Math.min(progress + 15, 85);
      const offset = circumference - (progress / 100) * circumference;
      progressRing.style.strokeDashoffset = offset;
    }, 200);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch('/upload', {
        method: 'POST',
        body: formData
      });

      clearInterval(progressInterval);

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || 'Upload failed');
      }

      const data = await response.json();
      currentDocumentId = data.document_id;

      progressRing.style.strokeDashoffset = 0;
      showToast(`✓ ${data.filename} ingested (${data.chunks_count} chunks)`, 'success');

      // Update right-hand document pane header and content
      if (documentTitle) {
        documentTitle.textContent = `📄 ${data.filename}`;
      }
      if (documentPane) {
        documentPane.classList.remove('hidden');
      }
      if (documentContent) {
        documentContent.innerHTML = `
          <div class="citation-card-preview">
            <div class="meta-tag">📄 ${escapeHtml(data.filename)}</div>
            <div style="font-weight: 600; font-size: 13px; color: var(--text-primary); margin-bottom: 4px;">Document Ingested</div>
            <div class="excerpt-body">Ingested ${data.chunks_count} layout-aware chunks into vector store. Ask questions in the chat or click citations [1], [2] to inspect exact source text passages.</div>
          </div>
        `;
      }
      checkDocumentStatus();

    } catch (err) {
      clearInterval(progressInterval);
      showToast(`Upload failed: ${err.message}`, 'error');
    } finally {
      setTimeout(() => {
        uploadProgress.classList.remove('active');
        uploadZone.style.display = '';
        progressRing.style.strokeDashoffset = 251.2;
        fileInput.value = '';
      }, 1500);
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})();
