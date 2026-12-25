/* ============================================
   AuditMind — Upload Dashboard Logic
   upload.js
   ============================================ */

(function () {
  'use strict';

  const dropzone = document.getElementById('upload-dropzone');
  const fileInput = document.getElementById('file-input');
  const fileListContainer = document.getElementById('file-list-container');
  const fileList = document.getElementById('file-list');
  const btnProcess = document.getElementById('btn-process');

  let selectedFiles = [];

  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  async function init() {
    if (window.AuditAuth && window.AuditAuth.me) {
      const u = await window.AuditAuth.me();
      if (!u || u.role !== 'admin') {
        showAccessDenied();
        return;
      }
      if (window.AuditAuth.applyRoleUI) {
        window.AuditAuth.applyRoleUI(u);
      }
    }
    setupDragAndDrop();
    setupProcessButton();
    setupClearButton();
    loadWorkspaceDocs();

    // Check for active job on page refresh
    const savedJobStr = localStorage.getItem('auditmind_active_upload_job');
    if (savedJobStr) {
      try {
        const savedJob = JSON.parse(savedJobStr);
        if (savedJob && savedJob.job_id) {
          const restoredItem = {
            file: { name: savedJob.filename || 'Document', size: 0 },
            status: 'processing',
            progress: 15,
            subtitle: 'Resuming status check...',
            job_id: savedJob.job_id,
            is_restored: true
          };
          selectedFiles.push(restoredItem);
          renderFileList();
          pollJobStatus(restoredItem, savedJob.job_id);
        }
      } catch (e) {
        localStorage.removeItem('auditmind_active_upload_job');
      }
    }
  }

  function showAccessDenied() {
    const banner = document.querySelector('.upload-banner');
    if (banner) banner.style.display = 'none';
    const main = document.querySelector('.dashboard-container');
    if (main && !document.getElementById('upload-forbidden-card')) {
      main.innerHTML = '';
      const card = document.createElement('div');
      card.className = 'dashboard-card';
      card.id = 'upload-forbidden-card';
      card.style.cssText = 'text-align: center; padding: 48px 24px; margin-top: 40px;';

      const title = document.createElement('h2');
      title.style.cssText = 'font-size: 24px; font-weight: 700; color: var(--accent-rose, #ef4444); margin-bottom: 12px;';
      title.textContent = '403 — Forbidden';

      const msg = document.createElement('p');
      msg.style.cssText = 'font-size: 15px; color: var(--text-secondary, #94a3b8); margin-bottom: 24px;';
      msg.textContent = 'Admin access required.';

      const link = document.createElement('a');
      link.href = '/app';
      link.className = 'btn btn-primary';
      link.style.cssText = 'display: inline-block; padding: 10px 20px; text-decoration: none;';
      link.textContent = 'Return to Workspace';

      card.appendChild(title);
      card.appendChild(msg);
      card.appendChild(link);
      main.appendChild(card);
    }
  }

  async function loadWorkspaceDocs() {
    const container = document.getElementById('workspace-docs-list');
    const headerGoApp = document.getElementById('header-go-to-app');
    const btnGoApp = document.getElementById('btn-go-app');
    if (!container) return;

    try {
      const response = await fetch('/workspace/documents');
      if (!response.ok) {
        container.innerHTML = `<div style="font-size:12px; color:#D92D20;">Could not load workspace documents (HTTP ${response.status}).</div>`;
        return;
      }

      const docs = await response.json();
      container.innerHTML = '';

      const hasDoneUpload = selectedFiles.some(f => f.status === 'done');

      if (docs.length === 0) {
        container.innerHTML = hasDoneUpload
          ? `<div style="font-size:12px; color:#888;">No indexed documents returned by vector database yet. Refresh or check Qdrant connection.</div>`
          : `<div style="font-size:12px; color:#888;">No documents currently in workspace. Upload one below.</div>`;
        if (headerGoApp) headerGoApp.style.display = hasDoneUpload ? 'inline-block' : 'none';
        if (btnGoApp) btnGoApp.style.display = hasDoneUpload ? 'inline-flex' : 'none';
        return;
      }

      if (headerGoApp) headerGoApp.style.display = 'inline-block';
      if (btnGoApp) btnGoApp.style.display = 'inline-flex';

      docs.forEach(doc => {
        const item = document.createElement('div');
        item.className = 'workspace-doc-item';
        item.style.cssText = 'padding: 12px 14px; border-radius: 8px; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06); display: flex; align-items: center; justify-content: space-between; gap: 12px;';

        item.innerHTML = `
          <div style="display:flex; align-items:center; gap:12px; flex:1; overflow:hidden;">
            <div class="workspace-doc-icon" style="width:34px; height:34px; border-radius:6px; background:rgba(99,102,241,0.15); color:var(--landing-accent,#6366f1); display:flex; align-items:center; justify-content:center; font-weight:bold; font-size:16px;">📄</div>
            <div style="overflow:hidden;">
              <div style="font-size:13px; font-weight:600; color:var(--text-primary); text-overflow:ellipsis; overflow:hidden; white-space:nowrap;">${escapeHtml(doc.doc_name)}</div>
              <div style="font-size:11px; color:#888;">${escapeHtml(doc.entity_name)} • ${escapeHtml(doc.fiscal_year)} • ${doc.chunk_count} Chunks (${doc.page_count} Pages)</div>
            </div>
          </div>
          <div style="display:flex; align-items:center; gap:8px; flex-shrink:0;">
            <a href="/app" class="workspace-doc-ask" style="background:#EEF2FF; border:1px solid #C7D2FE; color:#4338CA; padding:5px 12px; border-radius:6px; font-size:12px; font-weight:600; text-decoration:none; white-space:nowrap; transition:all 0.2s;">Ask Questions →</a>
            ${(window.AuditAuth && window.AuditAuth.isAdmin && window.AuditAuth.isAdmin()) ? `
            <button class="btn-delete-workspace-doc" data-id="${escapeHtml(doc.doc_id)}" style="background:rgba(239,68,68,0.12); border:1px solid rgba(239,68,68,0.3); color:#ef4444; padding:5px 10px; border-radius:6px; font-size:12px; font-weight:600; cursor:pointer;">Delete</button>
            ` : ''}
          </div>
        `;
        container.appendChild(item);

        const delBtn = item.querySelector('.btn-delete-workspace-doc');
        if (delBtn) {
          delBtn.addEventListener('click', async () => {
            if (!confirm(`Delete '${doc.doc_name}' from vector store?`)) return;
            delBtn.disabled = true;
            delBtn.textContent = 'Deleting...';
            try {
              const res = await fetch(`/documents/${encodeURIComponent(doc.doc_id)}`, { method: 'DELETE' });
              if (res.ok) {
                loadWorkspaceDocs();
              } else {
                alert('Failed to delete document');
                delBtn.disabled = false;
                delBtn.textContent = 'Delete';
              }
            } catch (err) {
              alert('Error: ' + err.message);
              delBtn.disabled = false;
              delBtn.textContent = 'Delete';
            }
          });
        }
      });

    } catch (err) {
      console.log('Error loading workspace docs:', err.message);
      container.innerHTML = `<div style="font-size:12px; color:#D92D20;">Could not reach server to load workspace documents.</div>`;
    }
  }

  function setupClearButton() {
    const btnClear = document.getElementById('btn-clear');
    if (!btnClear) return;

    btnClear.addEventListener('click', async () => {
      const confirmed = confirm(
        'This will permanently delete ALL documents from the database and clear chat history.\n\n' +
        'Are you sure you want to continue?'
      );
      if (!confirmed) return;

      btnClear.disabled = true;
      btnClear.textContent = 'Clearing...';

      try {
        const response = await fetch('/documents', { method: 'DELETE' });
        if (response.ok) {
          btnClear.textContent = '✓ Cleared!';
          btnClear.style.background = '#059669';
          loadWorkspaceDocs();
          setTimeout(() => {
            btnClear.textContent = 'Clear All Documents';
            btnClear.style.background = '';
            btnClear.disabled = false;
          }, 2000);
        } else {
          const err = await response.json();
          alert('Failed to clear: ' + (err.detail || 'Unknown error'));
          btnClear.textContent = 'Clear All Documents';
          btnClear.disabled = false;
        }
      } catch (error) {
        alert('Network error: ' + error.message);
        btnClear.textContent = 'Clear All Documents';
        btnClear.disabled = false;
      }
    });
  }

  function setupDragAndDrop() {
    dropzone.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
      handleFiles(e.target.files);
    });

    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzone.classList.add('drag-over');
    });

    dropzone.addEventListener('dragleave', () => {
      dropzone.classList.remove('drag-over');
    });

    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('drag-over');
      handleFiles(e.dataTransfer.files);
    });
  }

  function handleFiles(files) {
    if (!files || files.length === 0) return;

    const allowedExts = ['.pdf', '.txt', '.text'];

    Array.from(files).forEach(file => {
      const ext = '.' + file.name.split('.').pop().toLowerCase();
      if (allowedExts.includes(ext)) {
        if (!selectedFiles.some(f => f.file && f.file.name === file.name)) {
          selectedFiles.push({ file, status: 'queued', progress: 0 });
        }
      } else {
        alert(`File type not supported: ${file.name}`);
      }
    });

    renderFileList();
  }

  function formatBytes(bytes, decimals = 2) {
    if (!bytes || bytes === 0) return '0 Bytes';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
  }

  function renderFileList() {
    if (selectedFiles.length > 0) {
      fileListContainer.style.display = 'block';
      const anyActive = selectedFiles.some(f => f.status === 'processing');
      btnProcess.disabled = anyActive;
    } else {
      fileListContainer.style.display = 'none';
      btnProcess.disabled = true;
    }

    fileList.innerHTML = '';

    selectedFiles.forEach((item, index) => {
      const li = document.createElement('li');
      li.className = 'file-item';
      li.style.position = 'relative';
      li.style.flexDirection = 'column';
      li.style.alignItems = 'stretch';

      const statusClass = `status-${item.status}`;
      const statusText = item.status === 'error' ? 'Failed' : (item.status.charAt(0).toUpperCase() + item.status.slice(1));

      let warningsHtml = '';
      if (item.warnings && item.warnings.length > 0) {
        const lowPages = [];
        const unrelPages = [];
        item.warnings.forEach(w => {
          const m = w.match(/Page\s+(\d+):/i);
          const p = m ? m[1] : null;
          if (/confidence under|low OCR confidence/i.test(w)) {
            if (p && !lowPages.includes(p)) lowPages.push(p);
          } else if (/unreliable|ocr_number_risk/i.test(w)) {
            if (p && !unrelPages.includes(p)) unrelPages.push(p);
          }
        });

        const lowStr = lowPages.length > 1 ? `pages ${lowPages.join(', ')}` : (lowPages.length === 1 ? `page ${lowPages[0]}` : '');
        const unrelStr = unrelPages.length > 1 ? `pages ${unrelPages.join(', ')}` : (unrelPages.length === 1 ? `page ${unrelPages[0]}` : '');
        const summaryText = item.warnings_summary || `${lowPages.length} pages have low OCR confidence (${lowStr}) and ${unrelPages.length} pages have unreliable numbers (${unrelStr}).`;

        warningsHtml = `
          <div class="file-warnings" style="margin-top: 8px; font-size: 12px; color: #b45309; background: #fffbeb; padding: 8px 12px; border-radius: 6px; border: 1px solid #fde68a; z-index: 1;">
            <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
              <span><strong>⚠️ Warning:</strong> ${escapeHtml(summaryText)}</span>
              <button type="button" class="btn-toggle-warnings" onclick="const d = this.parentElement.nextElementSibling; const h = d.style.display==='none'; d.style.display=h?'block':'none'; this.textContent=h?'Hide details':'Show details';" style="background: none; border: none; color: #b45309; font-size: 11px; text-decoration: underline; cursor: pointer; padding: 0;">Show details</button>
            </div>
            <div class="warnings-details-list" style="display: none; margin-top: 6px; padding-top: 6px; border-top: 1px dashed #fde68a;">
              <ul style="margin: 4px 0 0 16px; padding: 0;">
                ${item.warnings.map(w => `<li>${escapeHtml(w)}</li>`).join('')}
              </ul>
            </div>
          </div>
        `;
      }

      let errorHtml = '';
      if (item.error) {
        errorHtml = `
          <div class="file-error" style="margin-top: 8px; font-size: 12px; color: #b91c1c; background: #fef2f2; padding: 8px 12px; border-radius: 6px; border: 1px solid #fecaca; z-index: 1;">
            <strong>❌ Error:</strong> ${escapeHtml(item.error)}
          </div>
        `;
      }

      li.innerHTML = `
        <div class="file-progress-bg" style="width: ${item.progress}%"></div>
        <div style="display:flex; align-items:center; justify-content:space-between; width:100%; z-index:1;">
          <div class="file-item-info">
            <div class="file-icon">
              <svg viewBox="0 0 24 24">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                <polyline points="14 2 14 8 20 8"></polyline>
                <line x1="16" y1="13" x2="8" y2="13"></line>
                <line x1="16" y1="17" x2="8" y2="17"></line>
                <polyline points="10 9 9 9 8 9"></polyline>
              </svg>
            </div>
            <div>
              <div class="file-name">${escapeHtml(item.file.name)}</div>
              <div class="file-size">${item.subtitle || formatBytes(item.file.size)}</div>
            </div>
          </div>
          <div style="display:flex; align-items:center; gap:8px;">
            <div class="file-status ${statusClass}">${statusText}</div>
            ${item.status === 'queued' ? `<button class="btn-remove" data-index="${index}" aria-label="Remove file">✕</button>` : ''}
          </div>
        </div>
        ${warningsHtml}
        ${errorHtml}
      `;
      fileList.appendChild(li);
    });

    document.querySelectorAll('.btn-remove').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const idx = parseInt(e.target.dataset.index, 10);
        selectedFiles.splice(idx, 1);
        renderFileList();
      });
    });
  }

  function pollJobStatus(item, jobId) {
    return new Promise((resolve) => {
      const pollInterval = 2000;
      const intervalId = setInterval(async () => {
        try {
          const res = await fetch(`/upload/status/${encodeURIComponent(jobId)}`);
          if (!res.ok) {
            if (res.status === 404) {
              clearInterval(intervalId);
              localStorage.removeItem('auditmind_active_upload_job');
              item.status = 'error';
              item.error = 'Job not found.';
              item.progress = 0;
              renderFileList();
              resolve(false);
              return;
            }
            const errJson = await res.json().catch(() => ({}));
            clearInterval(intervalId);
            localStorage.removeItem('auditmind_active_upload_job');
            item.status = 'error';
            item.error = errJson.detail || `Server error (${res.status})`;
            item.progress = 0;
            renderFileList();
            resolve(false);
            return;
          }

          const job = await res.json();
          const pagesTotal = (job.pages_total !== undefined && job.pages_total !== null) ? job.pages_total : 0;
          const pagesDone = (job.pages_done !== undefined && job.pages_done !== null) ? job.pages_done : 0;
          const pagesProcessed = (job.pages_processed !== undefined && job.pages_processed !== null) ? job.pages_processed : pagesDone;
          const stage = job.stage || 'processing';

          if (job.status === 'done') {
            clearInterval(intervalId);
            localStorage.removeItem('auditmind_active_upload_job');
            item.status = 'done';
            item.progress = 100;
            item.subtitle = `Completed (${pagesProcessed} of ${pagesTotal || pagesProcessed} pages) • Stage: done`;
            item.warnings = job.warnings || [];
            item.warnings_summary = job.warnings_summary || null;
            renderFileList();
            await loadWorkspaceDocs();
            resolve(true);
            return;
          }

          if (job.status === 'failed') {
            clearInterval(intervalId);
            localStorage.removeItem('auditmind_active_upload_job');
            const baseReason = job.reason || job.error || 'Ingestion failed.';
            const processedLabel = `${pagesProcessed} of ${pagesTotal} pages processed`;
            const fullError = /pages?\s+processed/i.test(baseReason)
              ? baseReason
              : `${baseReason} (${processedLabel})`;
            item.status = 'error';
            item.error = fullError;
            item.subtitle = `Failed (${processedLabel}) • Stage: ${stage}`;
            item.progress = 0;
            renderFileList();
            resolve(false);
            return;
          }

          // Status running or queued
          item.status = 'processing';
          item.subtitle = `Page ${pagesDone} of ${Math.max(1, pagesTotal)} • Stage: ${stage}`;
          const pct = Math.max(10, Math.min(95, Math.round((pagesDone / Math.max(1, pagesTotal)) * 100)));
          item.progress = pct;
          renderFileList();
        } catch (err) {
          console.error('Polling error:', err);
        }
      }, pollInterval);
    });
  }

  function setupProcessButton() {
    btnProcess.addEventListener('click', () => {
      if (selectedFiles.length === 0) return;
      btnProcess.disabled = true;
      processUploads();
    });
  }

  async function processUploads() {
    for (let i = 0; i < selectedFiles.length; i++) {
      let item = selectedFiles[i];
      if (item.status === 'done') continue;

      item.status = 'processing';
      item.progress = 10;
      item.subtitle = 'Uploading file...';
      renderFileList();

      const formData = new FormData();
      formData.append('file', item.file);

      try {
        const response = await fetch('/upload', {
          method: 'POST',
          body: formData
        });

        if (response.status === 202) {
          const result = await response.json();
          const jobId = result.job_id;
          localStorage.setItem('auditmind_active_upload_job', JSON.stringify({
            job_id: jobId,
            filename: item.file.name
          }));
          item.subtitle = 'Queued for processing...';
          item.progress = 20;
          renderFileList();

          await pollJobStatus(item, jobId);
        } else {
          const err = await response.json().catch(() => ({}));
          item.status = 'error';
          item.progress = 0;
          item.error = err.detail || 'Upload failed.';
          renderFileList();
        }
      } catch (error) {
        console.error('Network error:', error);
        item.status = 'error';
        item.progress = 0;
        item.error = 'Network error during upload.';
        renderFileList();
      }
    }

    loadWorkspaceDocs();
    btnProcess.disabled = false;
  }

  document.addEventListener('DOMContentLoaded', init);
})();
