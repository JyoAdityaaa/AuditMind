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
  const convoAttachBtn = document.getElementById('convo-attach-btn');

  // Upload
  const uploadZone = document.getElementById('upload-zone');
  const fileInput = document.getElementById('file-input');
  const uploadProgress = document.getElementById('upload-progress');
  const progressRing = document.getElementById('progress-ring');
  const uploadFilename = document.getElementById('upload-filename');

  let isInConversation = false;
  let isProcessing = false;
  let chatHistory = [];
  let currentDocumentId = null;

  // === INITIALIZATION ===
  function init() {
    if (!welcomeState) return; // Guard clause if loaded on a page without these elements
    setupSidebarToggle();
    setupTextareaHandlers();
    setupSendHandlers();
    setupQuickStarts();
    setupUpload();
    loadHistory();
  }

  function setupSidebarToggle() {
    if (!sidebarToggleBtn || !sidebar) return;
    
    // Load saved state
    const isCollapsed = localStorage.getItem('auditmind_sidebar_collapsed') === 'true';
    if (isCollapsed) {
      sidebar.classList.add('collapsed');
    }

    sidebarToggleBtn.addEventListener('click', () => {
      sidebar.classList.toggle('collapsed');
      localStorage.setItem('auditmind_sidebar_collapsed', sidebar.classList.contains('collapsed'));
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

    // Focus the conversation textarea after transition
    setTimeout(() => convoTextarea.focus(), 400);
  }

  // === SEND QUERY ===
  async function sendQuery(query) {
    isProcessing = true;
    convoSendBtn.disabled = true;

    // Add user message
    appendUserMessage(query);

    // Show loading indicator
    const loadingEl = appendLoadingIndicator();

    // Scroll to bottom
    scrollToBottom();

    try {
      const response = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: query, history: chatHistory, document_id: currentDocumentId })
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error: ${response.status}`);
      }

      const data = await response.json();

      // Remove loading indicator
      loadingEl.remove();

      // Append AI response
      appendAIMessage(data.response, data.logs, data.cached, data.citations_map);
      chatHistory.push({ role: 'user', content: query });
      chatHistory.push({ role: 'assistant', content: data.response });

      // Add to sidebar history
      addToHistory(query);

    } catch (err) {
      loadingEl.remove();
      appendErrorMessage(err.message);
      showToast(`Error: ${err.message}`, 'error');
    } finally {
      isProcessing = false;
      convoSendBtn.disabled = !convoTextarea.value.trim();
      scrollToBottom();
    }
  }

  // === MESSAGE RENDERING ===
  function appendUserMessage(text) {
    const div = document.createElement('div');
    div.className = 'message message-user';
    div.innerHTML = `<div class="message-content">${escapeHtml(text)}</div>`;
    messagesInner.appendChild(div);
  }

  function appendAIMessage(responseText, logs, cached, citationsMap = {}) {
    const div = document.createElement('div');
    div.className = 'message message-ai';

    let cacheBadge = '';
    if (cached) {
      cacheBadge = '<div class="cache-badge">Cached Response</div>';
    }

    const citationHTML = parseCitations(responseText, citationsMap);
    const logHTML = createAgentLogHTML(logs);

    div.innerHTML = `
      <div class="message-content">
        ${cacheBadge}
        <div class="response-text">${citationHTML}</div>
        ${logHTML}
      </div>
    `;

    messagesInner.appendChild(div);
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

  function addToHistory(query) {
    if (historyEmpty) historyEmpty.style.display = 'none';
    
    document.querySelectorAll('.history-item').forEach(el => el.classList.remove('active'));

    const li = document.createElement('li');
    li.className = 'history-item active';
    li.innerHTML = `${createHistoryIcon()} <span>${escapeHtml(query)}</span>`;
    li.title = query;

    // Insert at the top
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
        const li = document.createElement('li');
        li.className = 'history-item';
        li.innerHTML = `${createHistoryIcon()} <span>${escapeHtml(item.question)}</span>`;
        li.title = item.question;
        historyList.appendChild(li);
      });
    } catch (err) {
      // Silently fail — sidebar history is non-critical
      console.log('Could not load history:', err.message);
    }
  }

  // === FILE UPLOAD ===
  function setupUpload() {
    if (!uploadZone || !fileInput || !uploadProgress || !progressRing || !uploadFilename) {
      return;
    }
    // Click to upload
    uploadZone.addEventListener('click', () => fileInput.click());

    // Attach buttons trigger file input too
    [welcomeAttachBtn, convoAttachBtn].forEach(btn => {
      if (btn) btn.addEventListener('click', () => fileInput.click());
    });

    // File selected
    fileInput.addEventListener('change', () => {
      if (fileInput.files.length > 0) {
        uploadFile(fileInput.files[0]);
      }
    });

    // Drag and drop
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
    const allowedTypes = ['application/pdf', 'text/plain'];
    const allowedExts = ['.pdf', '.txt', '.text'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();

    if (!allowedExts.includes(ext)) {
      showToast('Only PDF and TXT files are supported.', 'warning');
      return;
    }

    // Show progress
    uploadZone.style.display = 'none';
    uploadProgress.classList.add('active');
    uploadFilename.textContent = file.name;

    // Animate progress ring
    const circumference = 2 * Math.PI * 40; // r=40
    progressRing.style.strokeDashoffset = circumference;

    // Simulate progress steps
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

      // Complete the ring
      progressRing.style.strokeDashoffset = 0;

      showToast(`✓ ${data.filename} ingested (${data.chunks_count} chunks)`, 'success');

    } catch (err) {
      clearInterval(progressInterval);
      showToast(`Upload failed: ${err.message}`, 'error');
    } finally {
      // Reset upload UI after a delay
      setTimeout(() => {
        uploadProgress.classList.remove('active');
        uploadZone.style.display = '';
        progressRing.style.strokeDashoffset = 251.2;
        fileInput.value = '';
      }, 1500);
    }
  }

  // === BOOT ===
  document.addEventListener('DOMContentLoaded', init);
})();
