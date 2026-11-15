/**
 * static/js/auth.js — Auth state helpers for AuditMind frontend.
 *
 * Loaded before app.js and upload.js.
 * Exposes:
 *   window.AuditAuth.me()          → Promise<{username, role, user_id} | null>
 *   window.AuditAuth.currentUser()  → cached user object | null
 *   window.AuditAuth.logout()      → POSTs /api/auth/logout then redirects
 *   window.AuditAuth.requireLogin()→ redirects to /login if not authenticated
 *   window.AuditAuth.isAdmin()     → bool
 *   window.AuditAuth.isReviewer()  → bool (reviewer OR admin)
 *   window.AuditAuth.applyRoleUI() → hides/shows DOM elements by role
 *
 * Automatically intercepts window.fetch: any 401 response redirects to /login.
 */
(function () {
  'use strict';

  let _meCache = null;

  // Intercept all window.fetch calls: redirect to /login on 401 (except when on /login)
  const _rawFetch = window.fetch;
  window.fetch = async function (...args) {
    const resp = await _rawFetch.apply(this, args);
    if (resp && resp.status === 401) {
      if (!window.location.pathname.startsWith('/login')) {
        const next = encodeURIComponent(window.location.pathname + window.location.search);
        window.location.href = '/login?next=' + next;
      }
    }
    return resp;
  };

  async function fetchMe() {
    try {
      const resp = await _rawFetch('/api/auth/me', { credentials: 'same-origin' });
      if (resp.status === 401 || resp.status === 302) return null;
      if (!resp.ok) return null;
      _meCache = await resp.json();
      return _meCache;
    } catch (e) {
      return null;
    }
  }

  async function me() {
    if (_meCache) return _meCache;
    return fetchMe();
  }

  function currentUser() {
    return _meCache;
  }

  async function logout() {
    try {
      await _rawFetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
    } catch (e) { /* ignore */ }
    window.location.href = '/login';
  }

  async function requireLogin() {
    const user = await me();
    if (!user) {
      const next = encodeURIComponent(window.location.pathname + window.location.search);
      window.location.href = '/login?next=' + next;
      return null;
    }
    return user;
  }

  function isAdmin() {
    return !!(_meCache && _meCache.role === 'admin');
  }

  function isReviewer() {
    return !!(_meCache && (_meCache.role === 'admin' || _meCache.role === 'reviewer'));
  }

  function applyRoleUI(user) {
    if (!user) return;

    // Header user info & logout
    const userInfoEl = document.getElementById('header-user-info');
    if (userInfoEl) {
      userInfoEl.textContent = `${user.username} (${user.role})`;
    }

    const logoutBtn = document.getElementById('header-logout-btn');
    if (logoutBtn) {
      logoutBtn.style.display = 'inline-block';
      logoutBtn.onclick = logout;
    }

    const adminLink = document.getElementById('header-admin-link');
    if (adminLink) {
      adminLink.style.display = (user.role === 'admin') ? 'inline-block' : 'none';
    }

    // Role-based controls
    if (user.role === 'admin') {
      // Show upload controls for admins
      document.querySelectorAll('.add-doc-link, .nav-upload-link').forEach(el => {
        el.style.display = 'inline-block';
      });
    } else {
      // Hide upload and delete controls for non-admins
      const uploadZone = document.getElementById('upload-dropzone');
      if (uploadZone) uploadZone.style.display = 'none';

      const btnProcess = document.getElementById('btn-process');
      if (btnProcess) btnProcess.style.display = 'none';

      const clearSection = document.getElementById('clear-section');
      if (clearSection) clearSection.style.display = 'none';

      // Hide "+ Add Doc", "+ Upload More", and any other link to /upload or /admin
      document.querySelectorAll('.add-doc-link, .nav-upload-link, a[href="/upload"], a[href^="/upload"], a[href="/admin"]:not(#header-admin-link)').forEach(el => {
        el.style.display = 'none';
      });

      // Remove any upload action buttons inside #doc-status-actions
      const actionsEl = document.getElementById('doc-status-actions');
      if (actionsEl) {
        actionsEl.querySelectorAll('a[href="/upload"], a[href^="/upload"]').forEach(el => {
          el.remove();
        });
      }

      // Hide delete buttons in document lists
      document.querySelectorAll('.btn-del-doc, .btn-delete-workspace-doc').forEach(el => {
        el.style.display = 'none';
      });

      // If non-admin is directly on /upload page, show server refusal and hide upload form
      if (window.location.pathname.startsWith('/upload')) {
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
    }

    if (user.role === 'user') {
      // Hide Confirm Answer (Save to Cache) button for user role
      document.querySelectorAll('.btn-confirm-cache').forEach(el => {
        el.style.display = 'none';
      });
    }
  }

  // Setup on page load
  document.addEventListener('DOMContentLoaded', async () => {
    if (window.location.pathname.startsWith('/login')) return;
    const user = await me();
    if (user) {
      applyRoleUI(user);
    }
  });

  window.AuditAuth = {
    me,
    currentUser,
    logout,
    requireLogin,
    isAdmin,
    isReviewer,
    applyRoleUI
  };
})();
