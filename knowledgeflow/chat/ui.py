from __future__ import annotations


def build_chat_ui_html(version: str) -> str:
    """Builds the HTML document for the FastAPI chat interface."""

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>KnowledgeFlow Chat</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0b1020;
      --panel: rgba(17, 24, 39, 0.78);
      --panel-strong: #111827;
      --border: rgba(148, 163, 184, 0.18);
      --text: #e5eefc;
      --muted: #94a3b8;
      --accent: #7dd3fc;
      --accent-2: #a78bfa;
      --user: #1d4ed8;
      --assistant: #182235;
      --danger: #ef4444;
      --shadow: 0 24px 80px rgba(0, 0, 0, 0.45);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(125, 211, 252, 0.16), transparent 30%),
        radial-gradient(circle at top right, rgba(167, 139, 250, 0.16), transparent 28%),
        linear-gradient(180deg, #050816 0%, #0b1020 100%);
    }}
    .app {{
      display: grid;
      grid-template-columns: 320px 1fr;
      min-height: 100vh;
    }}
    .sidebar, .main {{
      padding: 24px;
    }}
    .sidebar {{
      border-right: 1px solid var(--border);
      background: rgba(7, 11, 24, 0.68);
      backdrop-filter: blur(18px);
    }}
    .brand {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 20px;
    }}
    .brand h1 {{
      font-size: 20px;
      margin: 0;
      letter-spacing: 0.02em;
    }}
    .badge {{
      font-size: 12px;
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 6px 10px;
      border-radius: 999px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 20px;
      box-shadow: var(--shadow);
    }}
    .stack {{
      display: grid;
      gap: 14px;
    }}
    .section-title {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.14em;
      color: var(--muted);
      margin: 6px 0 0;
    }}
    .session-list {{
      display: grid;
      gap: 10px;
      max-height: 48vh;
      overflow: auto;
      padding-right: 4px;
    }}
    .session-item {{
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 12px 14px;
      background: rgba(15, 23, 42, 0.7);
      color: var(--text);
      cursor: pointer;
      text-align: left;
      transition: transform 120ms ease, border-color 120ms ease, background 120ms ease;
    }}
    .session-item:hover {{
      transform: translateY(-1px);
      border-color: rgba(125, 211, 252, 0.45);
    }}
    .session-item.active {{
      background: linear-gradient(135deg, rgba(29, 78, 216, 0.32), rgba(167, 139, 250, 0.16));
      border-color: rgba(125, 211, 252, 0.55);
    }}
    .session-title {{
      font-weight: 600;
      margin-bottom: 4px;
    }}
    .session-meta {{
      font-size: 12px;
      color: var(--muted);
      word-break: break-all;
    }}
    .actions {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }}
    button {{
      font: inherit;
    }}
    .btn {{
      border: 1px solid var(--border);
      border-radius: 14px;
      background: rgba(15, 23, 42, 0.72);
      color: var(--text);
      padding: 12px 14px;
      cursor: pointer;
      transition: transform 120ms ease, border-color 120ms ease, background 120ms ease;
    }}
    .btn:hover {{
      transform: translateY(-1px);
      border-color: rgba(125, 211, 252, 0.45);
    }}
    .btn.primary {{
      background: linear-gradient(135deg, #2563eb, #7c3aed);
      border-color: transparent;
    }}
    .btn.danger {{
      color: #fecaca;
      border-color: rgba(239, 68, 68, 0.35);
    }}
    .main {{
      display: grid;
      grid-template-rows: auto 1fr auto;
      gap: 16px;
    }}
    .hero {{
      display: flex;
      justify-content: space-between;
      align-items: end;
      gap: 16px;
      padding: 18px 20px;
    }}
    .hero h2 {{
      margin: 0 0 8px;
      font-size: 28px;
    }}
    .hero p {{
      margin: 0;
      color: var(--muted);
    }}
    .history {{
      padding: 18px;
      overflow: auto;
      min-height: 55vh;
      display: grid;
      align-content: start;
      gap: 14px;
    }}
    .message {{
      max-width: 820px;
      padding: 14px 16px;
      border-radius: 18px;
      border: 1px solid var(--border);
      white-space: pre-wrap;
      line-height: 1.55;
      animation: rise 180ms ease;
    }}
    .message.user {{
      margin-left: auto;
      background: linear-gradient(135deg, rgba(37, 99, 235, 0.92), rgba(29, 78, 216, 0.78));
    }}
    .message.assistant {{
      margin-right: auto;
      background: var(--assistant);
    }}
    .meta-row {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .composer {{
      display: grid;
      gap: 10px;
      padding: 16px;
    }}
    textarea {{
      width: 100%;
      min-height: 88px;
      resize: vertical;
      border-radius: 18px;
      border: 1px solid var(--border);
      background: rgba(15, 23, 42, 0.86);
      color: var(--text);
      padding: 14px 16px;
      font: inherit;
      outline: none;
    }}
    textarea:focus {{
      border-color: rgba(125, 211, 252, 0.55);
      box-shadow: 0 0 0 3px rgba(125, 211, 252, 0.12);
    }}
    .composer-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }}
    .small {{
      font-size: 12px;
      color: var(--muted);
    }}
    .sources {{
      margin-top: 10px;
      font-size: 12px;
      color: var(--muted);
    }}
    .pill {{
      display: inline-block;
      margin: 4px 6px 0 0;
      padding: 4px 8px;
      border-radius: 999px;
      background: rgba(125, 211, 252, 0.12);
      border: 1px solid rgba(125, 211, 252, 0.22);
    }}
    .status {{
      min-height: 20px;
      font-size: 13px;
      color: var(--muted);
    }}
    .status.error {{
      color: #fecaca;
    }}
    @keyframes rise {{
      from {{ opacity: 0; transform: translateY(8px); }}
      to {{ opacity: 1; transform: translateY(0); }}
    }}
    @media (max-width: 960px) {{
      .app {{
        grid-template-columns: 1fr;
      }}
      .sidebar {{
        border-right: 0;
        border-bottom: 1px solid var(--border);
      }}
      .history {{
        min-height: 44vh;
      }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="brand">
        <div>
          <h1>KnowledgeFlow</h1>
          <div class="small">FastAPI chat workspace</div>
        </div>
        <div class="badge">{version}</div>
      </div>
      <div class="stack">
        <div class="panel" style="padding: 16px;">
          <div class="section-title">Sessions</div>
          <div class="actions" style="margin-top: 12px;">
            <button class="btn primary" id="newSessionBtn">New session</button>
            <button class="btn danger" id="deleteSessionBtn">Delete session</button>
          </div>
          <div class="small" style="margin-top: 12px;">Saved in your browser; sessions are server-backed by UUID.</div>
        </div>
        <div class="panel" style="padding: 16px;">
          <div class="section-title">Your sessions</div>
          <div class="session-list" id="sessionList" style="margin-top: 12px;"></div>
        </div>
      </div>
    </aside>

    <main class="main">
      <section class="panel hero">
        <div>
          <h2>Ask follow-up questions without losing context.</h2>
          <p>Each browser tab can hold multiple independent chat sessions.</p>
        </div>
        <div class="badge" id="activeSessionBadge">No session</div>
      </section>

      <section class="panel history" id="history"></section>

      <section class="panel composer">
        <div class="status" id="status"></div>
        <textarea id="messageInput" placeholder="Ask a question, then press Enter to send. Shift+Enter inserts a line break."></textarea>
        <div class="composer-row">
          <div class="small">Tip: switch sessions from the left to keep separate conversations.</div>
          <button class="btn primary" id="sendBtn">Send</button>
        </div>
      </section>
    </main>
  </div>

  <script>
    const apiBase = window.location.origin;
    const storageKey = "knowledgeflow_chat_sessions";
    const currentKey = "knowledgeflow_current_session";

    const sessionListEl = document.getElementById("sessionList");
    const historyEl = document.getElementById("history");
    const statusEl = document.getElementById("status");
    const inputEl = document.getElementById("messageInput");
    const sendBtn = document.getElementById("sendBtn");
    const newSessionBtn = document.getElementById("newSessionBtn");
    const deleteSessionBtn = document.getElementById("deleteSessionBtn");
    const activeSessionBadge = document.getElementById("activeSessionBadge");

    let sessions = loadSessions();
    let currentSessionId = localStorage.getItem(currentKey) || "";
    let busy = false;

    function loadSessions() {{
      try {{
        return JSON.parse(localStorage.getItem(storageKey) || "[]");
      }} catch {{
        return [];
      }}
    }}

    function saveSessions() {{
      localStorage.setItem(storageKey, JSON.stringify(sessions));
    }}

    function saveCurrent(sessionId) {{
      currentSessionId = sessionId;
      localStorage.setItem(currentKey, sessionId);
    }}

    function setStatus(message, kind = "") {{
      statusEl.textContent = message;
      statusEl.className = kind === "error" ? "status error" : "status";
    }}

    function fmtTime(value) {{
      try {{
        return new Date(value).toLocaleString();
      }} catch {{
        return value || "";
      }}
    }}

    function sessionLabel(session) {{
      return session.created_at ? `Created ${{fmtTime(session.created_at)}}` : "New session";
    }}

    function renderSessions() {{
      sessionListEl.innerHTML = "";
      if (!sessions.length) {{
        sessionListEl.innerHTML = '<div class="small">No sessions yet.</div>';
        activeSessionBadge.textContent = "No session";
        return;
      }}
      for (const session of sessions.slice().reverse()) {{
        const button = document.createElement("button");
        button.className = "session-item" + (session.session_id === currentSessionId ? " active" : "");
        button.innerHTML = `
          <div class="session-title">${{session.session_id.slice(0, 8)}}</div>
          <div class="session-meta">${{sessionLabel(session)}}</div>
        `;
        button.addEventListener("click", async () => {{
          saveCurrent(session.session_id);
          activeSessionBadge.textContent = session.session_id.slice(0, 8);
          renderSessions();
          await loadHistory(session.session_id);
        }});
        sessionListEl.appendChild(button);
      }}
      if (currentSessionId) {{
        activeSessionBadge.textContent = currentSessionId.slice(0, 8);
      }}
    }}

    function addMessageBubble(role, content, meta = "") {{
      const wrapper = document.createElement("div");
      wrapper.className = `message ${{role}}`;
      wrapper.innerHTML = `
        <div class="meta-row">
          <span>${{role === "user" ? "You" : "Assistant"}}</span>
          <span>${{meta}}</span>
        </div>
        <div>${{escapeHtml(content)}}</div>
      `;
      historyEl.appendChild(wrapper);
      historyEl.scrollTop = historyEl.scrollHeight;
      return wrapper;
    }}

    function escapeHtml(text) {{
      return text
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
    }}

    async function createSession() {{
      const response = await fetch(`${{apiBase}}/chat/session`, {{ method: "POST" }});
      if (!response.ok) {{
        throw new Error(`Failed to create session (${{response.status}})`);
      }}
      const session = await response.json();
      const record = {{
        session_id: session.session_id,
        created_at: session.created_at,
      }};
      sessions.push(record);
      saveSessions();
      saveCurrent(session.session_id);
      renderSessions();
      historyEl.innerHTML = "";
      setStatus(`Created session ${{session.session_id.slice(0, 8)}}.`);
      return session.session_id;
    }}

    async function ensureSession() {{
      if (currentSessionId) {{
        const exists = sessions.some((item) => item.session_id === currentSessionId);
        if (exists) {{
          return currentSessionId;
        }}
      }}
      return await createSession();
    }}

    async function loadHistory(sessionId) {{
      historyEl.innerHTML = "";
      setStatus("Loading history...");
      const response = await fetch(`${{apiBase}}/chat/session/${{sessionId}}/history`);
      if (!response.ok) {{
        setStatus(`No stored history for ${{sessionId.slice(0, 8)}}.`, "error");
        return;
      }}
      const data = await response.json();
      const messages = data.messages || [];
      for (const message of messages) {{
        addMessageBubble(message.role, message.content, fmtTime(message.timestamp));
      }}
      setStatus(messages.length ? `Loaded ${{messages.length}} messages.` : "Session is empty.");
    }}

    async function sendMessage() {{
      const message = inputEl.value.trim();
      if (!message || busy) {{
        return;
      }}
      busy = true;
      sendBtn.disabled = true;
      newSessionBtn.disabled = true;
      deleteSessionBtn.disabled = true;
      setStatus("Thinking...");
      try {{
        const sessionId = await ensureSession();
        if (!historyEl.querySelector(".message.user:last-child")) {{
          // no-op, keep the layout stable
        }}
        addMessageBubble("user", message, "sending");
        inputEl.value = "";
        const response = await fetch(`${{apiBase}}/chat/session/${{sessionId}}/message`, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ message }}),
        }});
        if (!response.ok) {{
          const error = await response.json().catch(() => ({{ detail: "Request failed" }}));
          throw new Error(error.detail || `Request failed (${{response.status}})`);
        }}
        const data = await response.json();
        addMessageBubble(
          "assistant",
          data.answer || "",
          `query_type=${{data.query_type}} | confidence=${{Number(data.confidence_score).toFixed(2)}}`
        );
        if (Array.isArray(data.sources) && data.sources.length) {{
          const sourceBox = document.createElement("div");
          sourceBox.className = "sources";
          sourceBox.innerHTML = "<strong>Sources</strong><br/>" + data.sources.map((item) => `<span class='pill'>${{escapeHtml(item)}}</span>`).join("");
          historyEl.appendChild(sourceBox);
          historyEl.scrollTop = historyEl.scrollHeight;
        }}
        setStatus(`Reply received. message_index=${{data.message_index}}.`);
      }} catch (error) {{
        setStatus(error.message || String(error), "error");
      }} finally {{
        busy = false;
        sendBtn.disabled = false;
        newSessionBtn.disabled = false;
        deleteSessionBtn.disabled = false;
      }}
    }}

    async function deleteCurrentSession() {{
      if (!currentSessionId) {{
        setStatus("No session selected.", "error");
        return;
      }}
      if (!confirm("Delete the current session?")) {{
        return;
      }}
      const response = await fetch(`${{apiBase}}/chat/session/${{currentSessionId}}`, {{
        method: "DELETE",
      }});
      if (!response.ok) {{
        throw new Error(`Failed to delete session (${{response.status}})`);
      }}
      sessions = sessions.filter((item) => item.session_id !== currentSessionId);
      saveSessions();
      localStorage.removeItem(currentKey);
      currentSessionId = "";
      historyEl.innerHTML = "";
      activeSessionBadge.textContent = "No session";
      renderSessions();
      setStatus("Session deleted.");
    }}

    newSessionBtn.addEventListener("click", async () => {{
      busy = true;
      try {{
        await createSession();
        await loadHistory(currentSessionId);
      }} catch (error) {{
        setStatus(error.message || String(error), "error");
      }} finally {{
        busy = false;
      }}
    }});
    deleteSessionBtn.addEventListener("click", async () => {{
      try {{
        await deleteCurrentSession();
      }} catch (error) {{
        setStatus(error.message || String(error), "error");
      }}
    }});
    sendBtn.addEventListener("click", sendMessage);
    inputEl.addEventListener("keydown", (event) => {{
      if (event.key === "Enter" && !event.shiftKey) {{
        event.preventDefault();
        sendMessage();
      }}
    }});

    (async () => {{
      renderSessions();
      try {{
        if (currentSessionId) {{
          await loadHistory(currentSessionId);
        }} else {{
          await createSession();
        }}
      }} catch (error) {{
        setStatus(error.message || String(error), "error");
      }}
      renderSessions();
    }})();
  </script>
</body>
</html>"""
