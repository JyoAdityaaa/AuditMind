/**
 * static/js/admin.js — Admin panel logic for AuditMind.
 * Uses textContent (never innerHTML) for user-supplied strings to prevent XSS.
 */
(function () {
  'use strict';

  // ── Utility ────────────────────────────────────────────────────────────────

  async function apiFetch(url, options) {
    const resp = await fetch(url, Object.assign({ credentials: 'same-origin' }, options));
    if (resp.status === 401) {
      window.location.href = '/login?next=/admin';
      return null;
    }
    return resp;
  }

  function formatDate(iso) {
    if (!iso) return '—';
    try { return new Date(iso).toLocaleString(); } catch { return iso; }
  }

  // ── Load current user ─────────────────────────────────────────────────────

  async function loadMe() {
    const resp = await apiFetch('/api/auth/me');
    if (!resp || !resp.ok) return;
    const data = await resp.json();
    const el = document.getElementById('header-user');
    if (el) {
      el.textContent = data.username + ' (' + data.role + ')';
    }
  }

  // ── Load users ────────────────────────────────────────────────────────────

  async function loadUsers() {
    const resp = await apiFetch('/api/admin/users');
    if (!resp) return;
    if (!resp.ok) {
      document.getElementById('users-tbody').innerHTML = '';
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 7;
      td.textContent = 'Failed to load users.';
      tr.appendChild(td);
      document.getElementById('users-tbody').appendChild(tr);
      return;
    }
    const users = await resp.json();
    renderUsers(users);
  }

  function renderUsers(users) {
    const tbody = document.getElementById('users-tbody');
    tbody.innerHTML = '';
    if (!users.length) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 7;
      td.textContent = 'No users found.';
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    users.forEach(function (u) {
      const tr = document.createElement('tr');

      // ID
      const tdId = document.createElement('td');
      tdId.textContent = u.id;
      tr.appendChild(tdId);

      // Username
      const tdUser = document.createElement('td');
      tdUser.textContent = u.username;
      tr.appendChild(tdUser);

      // Role
      const tdRole = document.createElement('td');
      const roleBadge = document.createElement('span');
      roleBadge.className = 'badge badge-' + u.role;
      roleBadge.textContent = u.role;
      tdRole.appendChild(roleBadge);
      tr.appendChild(tdRole);

      // Status
      const tdStatus = document.createElement('td');
      const statusBadge = document.createElement('span');
      statusBadge.className = u.is_active ? 'badge badge-active' : 'badge badge-inactive';
      statusBadge.textContent = u.is_active ? 'active' : 'inactive';
      tdStatus.appendChild(statusBadge);
      tr.appendChild(tdStatus);

      // Created
      const tdCreated = document.createElement('td');
      tdCreated.textContent = formatDate(u.created_at);
      tr.appendChild(tdCreated);

      // Last login
      const tdLogin = document.createElement('td');
      tdLogin.textContent = formatDate(u.last_login_at);
      tr.appendChild(tdLogin);

      // Actions
      const tdActions = document.createElement('td');
      const actionsDiv = document.createElement('div');
      actionsDiv.style.display = 'flex';
      actionsDiv.style.gap = '6px';
      actionsDiv.style.flexWrap = 'wrap';

      // Activate / Deactivate toggle
      const btnToggle = document.createElement('button');
      if (u.is_active) {
        btnToggle.className = 'action-btn btn-deactivate';
        btnToggle.textContent = 'Deactivate';
        btnToggle.addEventListener('click', function () { patchUser(u.id, { is_active: false }); });
      } else {
        btnToggle.className = 'action-btn btn-activate';
        btnToggle.textContent = 'Activate';
        btnToggle.addEventListener('click', function () { patchUser(u.id, { is_active: true }); });
      }
      actionsDiv.appendChild(btnToggle);

      // Role cycle button
      const roleOrder = ['user', 'reviewer', 'admin'];
      const nextRole = roleOrder[(roleOrder.indexOf(u.role) + 1) % roleOrder.length];
      const btnRole = document.createElement('button');
      btnRole.className = 'action-btn btn-role';
      btnRole.textContent = 'Set ' + nextRole;
      btnRole.addEventListener('click', function () { patchUser(u.id, { role: nextRole }); });
      actionsDiv.appendChild(btnRole);

      // Reset password button
      const btnPw = document.createElement('button');
      btnPw.className = 'action-btn btn-role';
      btnPw.textContent = 'Reset PW';
      btnPw.addEventListener('click', function () {
        const newPw = window.prompt('Enter new password for ' + u.username + ' (min 10 chars):');
        if (newPw && newPw.length >= 10) {
          patchUser(u.id, { new_password: newPw });
        } else if (newPw !== null) {
          alert('Password must be at least 10 characters.');
        }
      });
      actionsDiv.appendChild(btnPw);

      tdActions.appendChild(actionsDiv);
      tr.appendChild(tdActions);
      tbody.appendChild(tr);
    });
  }

  async function patchUser(userId, patch) {
    const resp = await apiFetch('/api/admin/users/' + userId, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (!resp) return;
    if (resp.ok) {
      await loadUsers();
      await loadActivity();
    } else {
      const data = await resp.json().catch(function () { return {}; });
      alert('Error: ' + (data.detail || 'Request failed.'));
    }
  }

  // ── Create user ───────────────────────────────────────────────────────────

  document.getElementById('btn-create').addEventListener('click', async function () {
    const username = document.getElementById('new-username').value.trim();
    const password = document.getElementById('new-password').value;
    const role     = document.getElementById('new-role').value;
    const errEl    = document.getElementById('create-error');
    const okEl     = document.getElementById('create-success');

    errEl.style.display = 'none';
    okEl.style.display  = 'none';

    if (!username) { errEl.textContent = 'Username is required.'; errEl.style.display = 'block'; return; }
    if (password.length < 10) { errEl.textContent = 'Password must be at least 10 characters.'; errEl.style.display = 'block'; return; }

    const resp = await apiFetch('/api/admin/users', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password, role }),
    });
    if (!resp) return;

    if (resp.ok) {
      okEl.textContent = 'User created successfully.';
      okEl.style.display = 'block';
      document.getElementById('new-username').value = '';
      document.getElementById('new-password').value = '';
      await loadUsers();
    } else {
      const data = await resp.json().catch(function () { return {}; });
      errEl.textContent = data.detail || 'Failed to create user.';
      errEl.style.display = 'block';
    }
  });

  // ── Load activity ─────────────────────────────────────────────────────────

  async function loadActivity() {
    const resp = await apiFetch('/api/admin/activity?limit=50');
    if (!resp || !resp.ok) return;
    const rows = await resp.json();
    renderActivity(rows);
  }

  function renderActivity(rows) {
    const tbody = document.getElementById('activity-tbody');
    tbody.innerHTML = '';
    if (!rows.length) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 5;
      td.textContent = 'No activity recorded yet.';
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    rows.forEach(function (row) {
      const tr = document.createElement('tr');
      tr.className = 'activity-row';

      const tdTime = document.createElement('td');
      tdTime.textContent = formatDate(row.created_at);
      tr.appendChild(tdTime);

      const tdEvent = document.createElement('td');
      const pill = document.createElement('span');
      pill.className = 'event-pill';
      pill.textContent = row.event;
      tdEvent.appendChild(pill);
      tr.appendChild(tdEvent);

      const tdUser = document.createElement('td');
      tdUser.textContent = row.username || '—';
      tr.appendChild(tdUser);

      const tdDetail = document.createElement('td');
      tdDetail.textContent = row.detail || '—';
      tr.appendChild(tdDetail);

      const tdIp = document.createElement('td');
      tdIp.textContent = row.ip_address || '—';
      tr.appendChild(tdIp);

      tbody.appendChild(tr);
    });
  }

  // ── Logout ────────────────────────────────────────────────────────────────

  document.getElementById('btn-logout').addEventListener('click', async function () {
    await apiFetch('/api/auth/logout', { method: 'POST' });
    window.location.href = '/login';
  });

  // ── Init ──────────────────────────────────────────────────────────────────

  loadMe();
  loadUsers();
  loadActivity();
})();

