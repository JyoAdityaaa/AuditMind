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

  function init() {
    setupDragAndDrop();
    setupProcessButton();
    setupClearButton();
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
    // Click to open file dialog
    dropzone.addEventListener('click', () => fileInput.click());

    // File input change
    fileInput.addEventListener('change', (e) => {
      handleFiles(e.target.files);
    });

    // Drag events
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
        // Prevent duplicates
        if (!selectedFiles.some(f => f.name === file.name)) {
          selectedFiles.push({ file, status: 'queued', progress: 0 });
        }
      } else {
        alert(`File type not supported: ${file.name}`);
      }
    });

    renderFileList();
  }

  function formatBytes(bytes, decimals = 2) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
  }

  function renderFileList() {
    if (selectedFiles.length > 0) {
      fileListContainer.style.display = 'block';
      btnProcess.disabled = false;
    } else {
      fileListContainer.style.display = 'none';
      btnProcess.disabled = true;
    }

    fileList.innerHTML = '';

    selectedFiles.forEach((item, index) => {
      const li = document.createElement('li');
      li.className = 'file-item';

      const statusClass = `status-${item.status}`;
      const statusText = item.status.charAt(0).toUpperCase() + item.status.slice(1);

      li.innerHTML = `
        <div class="file-progress-bg" style="width: ${item.progress}%"></div>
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
            <div class="file-name">${item.file.name}</div>
            <div class="file-size">${formatBytes(item.file.size)}</div>
          </div>
        </div>
        <div class="file-status ${statusClass}">${statusText}</div>
        ${item.status === 'queued' ? `<button class="btn-remove" data-index="${index}" aria-label="Remove file">✕</button>` : ''}
      `;
      fileList.appendChild(li);
    });

    // Attach remove handlers
    document.querySelectorAll('.btn-remove').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const idx = parseInt(e.target.dataset.index, 10);
        selectedFiles.splice(idx, 1);
        renderFileList();
      });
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
      item.progress = 25; // Indicate started
      renderFileList();

      const formData = new FormData();
      formData.append('file', item.file);

      try {
        const response = await fetch('/upload', {
          method: 'POST',
          body: formData
        });
        
        item.progress = 75; // Indicate uploaded, waiting for processing
        renderFileList();

        if (response.ok) {
          const result = await response.json();
          console.log('Success:', result);
          item.status = 'done';
          item.progress = 100;
        } else {
          const err = await response.json();
          console.error('Error:', err);
          item.status = 'error';
          item.progress = 0;
          alert('Failed to upload ' + item.file.name + ': ' + (err.detail || 'Unknown error'));
        }
      } catch (error) {
        console.error('Network error:', error);
        item.status = 'error';
        item.progress = 0;
        alert('Network error uploading ' + item.file.name);
      }
      
      renderFileList();
    }

    // Check if all queued/processing are done (ignoring errors)
    if (selectedFiles.some(f => f.status === 'done') && !selectedFiles.some(f => f.status === 'queued' || f.status === 'processing')) {
      setTimeout(() => {
        window.location.href = '/app';
      }, 1000);
    } else {
      btnProcess.disabled = false; // allow retry
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})();
