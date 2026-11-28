/**
 * Academic Advisor Front-End Controller
 * Connected to src.memory (auth, sessions, profile, semantic memories) & chat_turn.
 */

let currentUser = null;
let currentSessionId = null;
let currentProfile = {
  Hours_Studied: 15,
  Attendance: 85,
  Sleep_Hours: 7,
  Previous_Scores: 78,
};
let userAvatarUrl = null;   // Stored avatar URL (or null = show initials)
let pendingImageDataUrl = null; // Base64 of image the user wants to attach to next message

window.addEventListener("DOMContentLoaded", () => {
  const savedUser = localStorage.getItem("advisor_user_v2");
  if (savedUser) {
    try {
      currentUser = JSON.parse(savedUser);
      onAuthSuccess();
    } catch {
      localStorage.removeItem("advisor_user_v2");
    }
  }
});

function switchAuthTab(tab) {
  const loginForm = document.getElementById("login-form");
  const regForm = document.getElementById("register-form");
  const loginBtn = document.getElementById("tab-login-btn");
  const regBtn = document.getElementById("tab-register-btn");
  document.getElementById("auth-alert").classList.add("hidden");

  if (tab === "login") {
    loginForm.classList.remove("hidden");
    regForm.classList.add("hidden");
    loginBtn.classList.add("active");
    regBtn.classList.remove("active");
  } else {
    loginForm.classList.add("hidden");
    regForm.classList.remove("hidden");
    loginBtn.classList.remove("active");
    regBtn.classList.add("active");
  }
}

function showAuthAlert(msg) {
  const alertBox = document.getElementById("auth-alert");
  alertBox.textContent = msg;
  alertBox.classList.remove("hidden");
}

async function handleLogin(e) {
  e.preventDefault();
  const username = document.getElementById("login-username").value.trim();
  const password = document.getElementById("login-password").value;

  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json();
    if (!res.ok) {
      showAuthAlert(data.detail || "Login failed");
      return;
    }
    currentUser = data.user;
    if (data.user.profile) currentProfile = { ...currentProfile, ...data.user.profile };
    localStorage.setItem("advisor_user_v2", JSON.stringify(currentUser));
    onAuthSuccess(data.user.memories || []);
  } catch (err) {
    showAuthAlert("Network error connecting to advisor server: " + err);
  }
}

async function handleRegister(e) {
  e.preventDefault();
  const full_name = document.getElementById("reg-fullname").value.trim();
  const username = document.getElementById("reg-username").value.trim();
  const password = document.getElementById("reg-password").value;

  try {
    const res = await fetch("/api/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ full_name, username, password }),
    });
    const data = await res.json();
    if (!res.ok) {
      showAuthAlert(data.detail || "Registration failed");
      return;
    }
    currentUser = data.user;
    localStorage.setItem("advisor_user_v2", JSON.stringify(currentUser));
    onAuthSuccess(data.user.memories || []);
  } catch (err) {
    showAuthAlert("Network error registering student: " + err);
  }
}

async function onAuthSuccess(initialMemories = null) {
  document.getElementById("auth-modal").classList.remove("active");
  document.getElementById("user-name-display").textContent = currentUser.full_name;
  document.getElementById("user-username-display").textContent = "@" + currentUser.username;

  const initials = currentUser.full_name
    .split(" ")
    .map((n) => n[0])
    .join("")
    .substring(0, 2)
    .toUpperCase();

  // Load avatar if exists
  try {
    const avRes = await fetch(`/api/user/avatar/${currentUser.id}`);
    if (avRes.ok) {
      const avData = await avRes.json();
      if (avData.avatar_url) {
        userAvatarUrl = avData.avatar_url;
        _applyAvatar(avData.avatar_url, initials);
      } else {
        document.getElementById("user-avatar").textContent = initials || "ST";
      }
    } else {
      document.getElementById("user-avatar").textContent = initials || "ST";
    }
  } catch {
    document.getElementById("user-avatar").textContent = initials || "ST";
  }

  syncSlidersFromProfile();
  if (initialMemories) {
    renderMemories(initialMemories);
  } else {
    await refreshMemoriesAndProfile();
  }
  await loadChatHistory();
}

/** Update every avatar element on the page. */
function _applyAvatar(url, initials) {
  const sidebarAv = document.getElementById("user-avatar");
  if (url) {
    sidebarAv.innerHTML = `<img src="${url}" alt="avatar"><span class="avatar-upload-overlay"><i class="fa-solid fa-camera"></i></span>`;
  } else {
    sidebarAv.innerHTML = `${initials || "ST"}<span class="avatar-upload-overlay"><i class="fa-solid fa-camera"></i></span>`;
  }
  sidebarAv.onclick = () => document.getElementById("avatar-file-input").click();
}

function handleLogout() {
  localStorage.removeItem("advisor_user_v2");
  currentUser = null;
  currentSessionId = null;
  document.getElementById("messages-box").innerHTML = "";
  document.getElementById("auth-modal").classList.add("active");
}

async function refreshMemoriesAndProfile() {
  if (!currentUser) return;
  try {
    const res = await fetch(`/api/memories/${currentUser.id}`);
    if (!res.ok) {
      if (res.status === 404) handleLogout();
      return;
    }
    const data = await res.json();
    if (data.profile) {
      currentProfile = { ...currentProfile, ...data.profile };
      syncSlidersFromProfile();
    }
    renderMemories(data.memories || []);
  } catch (err) {
    console.error("Failed to fetch memories", err);
  }
}

function renderMemories(memories) {
  const list = document.getElementById("memories-list");
  const badge = document.getElementById("memory-count-badge");
  if (!list) return;
  badge.textContent = `${memories.length} saved`;
  list.innerHTML = "";
  if (memories.length === 0) {
    list.innerHTML = `<div class="section-desc">No memories yet. Use + or type <code>/remember ...</code></div>`;
    return;
  }
  memories.forEach((m) => {
    const chip = document.createElement("div");
    chip.className = "memory-chip";
    chip.title = m.text;
    chip.innerHTML = `<span>${escapeHtml(m.text)}</span><button class="memory-del-btn" onclick="handleDeleteMemory(${m.id})" title="Forget"><i class="fa-solid fa-xmark"></i></button>`;
    list.appendChild(chip);
  });
}

async function handleAddMemory() {
  const input = document.getElementById("new-memory-input");
  const text = input.value.trim();
  if (!text || !currentUser) return;
  try {
    const res = await fetch("/api/memories/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: currentUser.id, text }),
    });
    const data = await res.json();
    if (res.ok) {
      input.value = "";
      renderMemories(data.memories || []);
    } else {
      appendMessage("assistant", `⚠️ ${data.detail || "Could not save memory."}`);
    }
  } catch (err) {
    console.error(err);
  }
}

async function handleDeleteMemory(memoryId) {
  if (!currentUser) return;
  try {
    const res = await fetch(`/api/memories/${currentUser.id}/${memoryId}`, { method: "DELETE" });
    const data = await res.json();
    if (res.ok) renderMemories(data.memories || []);
  } catch (err) {
    console.error(err);
  }
}

function syncSlidersFromProfile() {
  const h = currentProfile.Hours_Studied ?? 15;
  const a = currentProfile.Attendance ?? 85;
  const s = currentProfile.Sleep_Hours ?? 7;
  const p = currentProfile.Previous_Scores ?? 78;
  const t = currentProfile.Tutoring_Sessions ?? 1;

  document.getElementById("input-hours").value = h;
  document.getElementById("val-hours").textContent = h + "h";
  document.getElementById("input-attendance").value = a;
  document.getElementById("val-attendance").textContent = a + "%";
  document.getElementById("input-sleep").value = s;
  document.getElementById("val-sleep").textContent = s + "h";
  document.getElementById("input-scores").value = p;
  document.getElementById("val-scores").textContent = p;
  const tutInput = document.getElementById("input-tutoring");
  if (tutInput) {
    tutInput.value = t;
    document.getElementById("val-tutoring").textContent = t;
  }
}

function updateSlider(type, val, suffix) {
  document.getElementById("val-" + type).textContent = val + suffix;
  if (type === "hours") currentProfile.Hours_Studied = parseFloat(val);
  if (type === "attendance") currentProfile.Attendance = parseFloat(val);
  if (type === "sleep") currentProfile.Sleep_Hours = parseFloat(val);
  if (type === "scores") currentProfile.Previous_Scores = parseFloat(val);
  if (type === "tutoring") currentProfile.Tutoring_Sessions = parseInt(val, 10);
}

async function saveProfileChanges() {
  if (!currentUser) return;
  try {
    const res = await fetch("/api/profile/update", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: currentUser.id, profile: currentProfile }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data.profile) {
        currentProfile = { ...currentProfile, ...data.profile };
      }
      appendMessage(
        "assistant",
        `✨ Profile saved! I'll remember: **${currentProfile.Hours_Studied}h study/wk**, **${currentProfile.Attendance}% attendance**, **${currentProfile.Sleep_Hours}h sleep**, **${currentProfile.Previous_Scores} previous score**, and **${currentProfile.Tutoring_Sessions ?? 1} tutoring sessions**.`
      );
    }
  } catch (err) {
    console.error("Failed to update profile", err);
  }
}

// Multi-session Chat History
async function loadChatHistory() {
  if (!currentUser) return;
  try {
    const res = await fetch(`/api/chat/sessions/${currentUser.id}`);
    if (!res.ok) {
      if (res.status === 404) handleLogout();
      return;
    }
    const data = await res.json();
    const sessions = data.sessions || [];
    if (sessions.length === 0) {
      await startNewChat();
    } else {
      if (!currentSessionId || !sessions.some((s) => s.id === currentSessionId)) {
        currentSessionId = sessions[0].id;
      }
      renderSessionsList(sessions);
      await loadSessionMessages(currentSessionId);
    }
  } catch {
    renderWelcomeMessage();
  }
}

function renderSessionsList(sessions) {
  const list = document.getElementById("sessions-list");
  if (!list) return;
  list.innerHTML = "";
  sessions.forEach((sess) => {
    const item = document.createElement("div");
    item.className = `session-item ${sess.id === currentSessionId ? "active" : ""}`;
    item.title = sess.title || "New chat";
    item.innerHTML = `<i class="fa-regular fa-comment-dots"></i> <span>${escapeHtml(sess.title || "New chat")}</span>`;
    item.onclick = () => selectSession(sess.id);
    list.appendChild(item);
  });
}

async function selectSession(sessionId) {
  currentSessionId = sessionId;
  await loadChatHistory();
}

async function startNewChat() {
  if (!currentUser) return;
  try {
    const res = await fetch("/api/chat/sessions/new", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: currentUser.id, title: "New chat" }),
    });
    const data = await res.json();
    if (data.session) {
      currentSessionId = data.session.id;
      await loadChatHistory();
    }
  } catch (err) {
    console.error("Failed to create new chat", err);
  }
}

async function loadSessionMessages(sessionId) {
  const box = document.getElementById("messages-box");
  box.innerHTML = "";
  try {
    const res = await fetch(`/api/chat/session/${sessionId}/messages/${currentUser.id}`);
    const data = await res.json();
    if (data.messages && data.messages.length > 0) {
      data.messages.forEach((turn) => appendMessage(turn.role, turn.content));
    } else {
      renderWelcomeMessage();
    }
  } catch {
    renderWelcomeMessage();
  }
}

function renderWelcomeMessage() {
  appendMessage(
    "assistant",
    `Hello **${currentUser.full_name}**! 🎓 Welcome back to your **Student Performance Advisor**.\n\nI remember your profile, conversation history, and long-term study notes across sessions.\n\nAsk me about course prerequisites, study strategies, exam score predictions, or save a note with \`/remember <fact>\`!`
  );
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function appendMessage(role, text, toolsUsed = [], imageDataUrl = null) {
  const box = document.getElementById("messages-box");
  const row = document.createElement("div");
  row.className = `message-row ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  if (role === "user" && userAvatarUrl) {
    avatar.innerHTML = `<img src="${userAvatarUrl}" alt="avatar">`;
  } else if (role === "user") {
    avatar.innerHTML = '<i class="fa-solid fa-user"></i>';
  } else {
    avatar.innerHTML = '<i class="fa-solid fa-graduation-cap"></i>';
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  // Attached image preview (user side only)
  if (imageDataUrl) {
    const img = document.createElement("img");
    img.src = imageDataUrl;
    img.className = "chat-image-preview";
    bubble.appendChild(img);
    const br = document.createElement("br");
    bubble.appendChild(br);
  }

  const textSpan = document.createElement("span");
  let formatted = escapeHtml(text)
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/`(.*?)`/g, "<code>$1</code>")
    .replace(/\n/g, "<br>");
  textSpan.innerHTML = formatted;
  bubble.appendChild(textSpan);

  if (toolsUsed && toolsUsed.length > 0) {
    const badgesContainer = document.createElement("div");
    badgesContainer.style.marginTop = "0.6rem";
    toolsUsed.forEach((tool) => {
      const badge = document.createElement("span");
      badge.className = "tool-used-badge";
      let icon = "fa-wrench";
      if (tool.includes("predict")) icon = "fa-chart-line";
      if (tool.includes("graph")) icon = "fa-diagram-project";
      if (tool.includes("document") || tool.includes("vector")) icon = "fa-book-open";
      badge.innerHTML = `<i class="fa-solid ${icon}"></i> ${escapeHtml(tool)}`;
      badgesContainer.appendChild(badge);
    });
    bubble.appendChild(badgesContainer);
  }

  row.appendChild(avatar);
  row.appendChild(bubble);
  box.appendChild(row);
  box.scrollTop = box.scrollHeight;
  return { row, bubble, textSpan };
}

/** Create an empty streaming assistant bubble and return helpers to update it. */
function _createStreamingBubble() {
  const box = document.getElementById("messages-box");
  const row = document.createElement("div");
  row.className = "message-row assistant";

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.innerHTML = '<i class="fa-solid fa-graduation-cap"></i>';

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const textSpan = document.createElement("span");
  bubble.appendChild(textSpan);

  const cursor = document.createElement("span");
  cursor.className = "streaming-cursor";
  bubble.appendChild(cursor);

  row.appendChild(avatar);
  row.appendChild(bubble);
  box.appendChild(row);
  box.scrollTop = box.scrollHeight;

  return {
    appendToken(token) {
      textSpan.textContent += token;
      box.scrollTop = box.scrollHeight;
    },
    finalize(toolsUsed = []) {
      cursor.remove();
      // convert plain text to rich HTML
      const formatted = escapeHtml(textSpan.textContent)
        .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
        .replace(/`(.*?)`/g, "<code>$1</code>")
        .replace(/\n/g, "<br>");
      textSpan.innerHTML = formatted;

      if (toolsUsed.length > 0) {
        const badgesContainer = document.createElement("div");
        badgesContainer.style.marginTop = "0.6rem";
        toolsUsed.forEach((tool) => {
          const badge = document.createElement("span");
          badge.className = "tool-used-badge";
          let icon = "fa-wrench";
          if (tool.includes("predict")) icon = "fa-chart-line";
          if (tool.includes("graph")) icon = "fa-diagram-project";
          if (tool.includes("document") || tool.includes("vector")) icon = "fa-book-open";
          badge.innerHTML = `<i class="fa-solid ${icon}"></i> ${escapeHtml(tool)}`;
          badgesContainer.appendChild(badge);
        });
        bubble.appendChild(badgesContainer);
      }
      box.scrollTop = box.scrollHeight;
    },
  };
}

async function handleSendMessage(e) {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  const query = input.value.trim();
  if (!query || !currentUser) return;

  const attachedImage = pendingImageDataUrl;
  appendMessage("user", query, [], attachedImage);
  input.value = "";
  _clearPendingImage();

  const activityBar = document.getElementById("agent-activity");
  const activityLabel = document.getElementById("activity-label");
  const mascot = document.getElementById("ai-mascot");
  activityLabel.textContent = "Agent is reasoning & dispatching tool calls...";
  activityBar.classList.remove("hidden");
  if (mascot) mascot.classList.add("thinking");

  const streamer = _createStreamingBubble();
  let metaHandled = false;

  try {
    const response = await fetch("/api/agent/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: currentUser.id,
        session_id: currentSessionId,
        message: query,
      }),
    });

    if (!response.ok) {
      activityBar.classList.add("hidden");
      if (mascot) mascot.classList.remove("thinking");
      const data = await response.json();
      streamer.finalize([]);
      appendMessage("assistant", `⚠️ **Error:** ${data.detail || "Unable to complete reasoning."}`);
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop(); // last incomplete line stays in buffer

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6).trim();
        if (payload === "[DONE]") {
          activityBar.classList.add("hidden");
          if (mascot) mascot.classList.remove("thinking");
          if (!metaHandled) streamer.finalize([]);
          break;
        }
        try {
          const evt = JSON.parse(payload);
          if (evt.type === "thinking") {
            activityLabel.textContent = "Agent is thinking...";
          } else if (evt.type === "token") {
            activityBar.classList.add("hidden");
            if (mascot) mascot.classList.remove("thinking");
            streamer.appendToken(evt.text);
          } else if (evt.type === "meta") {
            metaHandled = true;
            streamer.finalize(evt.tools_used || []);
            if (evt.session_id && evt.session_id !== currentSessionId) {
              currentSessionId = evt.session_id;
            }
            if (evt.memories) renderMemories(evt.memories);
            if (evt.profile) {
              currentProfile = { ...currentProfile, ...evt.profile };
              syncSlidersFromProfile();
            }
            const tracker = document.getElementById("iteration-tracker");
            if (typeof evt.iteration === "number") {
              tracker.innerHTML = `<span class="iter-dot"></span> ${evt.iteration} / 5 Iterations Used`;
            }
            // refresh session list titles
            const sessRes = await fetch(`/api/chat/sessions/${currentUser.id}`);
            const sessData = await sessRes.json();
            if (sessData.sessions) renderSessionsList(sessData.sessions);
          } else if (evt.type === "error") {
            activityBar.classList.add("hidden");
            if (mascot) mascot.classList.remove("thinking");
            streamer.finalize([]);
            appendMessage("assistant", `⚠️ **Error:** ${evt.detail}`);
          }
        } catch {
          // malformed SSE line — skip
        }
      }
    }
  } catch (err) {
    activityBar.classList.add("hidden");
    if (mascot) mascot.classList.remove("thinking");
    streamer.finalize([]);
    appendMessage("assistant", "⚠️ **Connection Error:** Could not contact agent server. " + err);
  }
}

function askQuickPrompt(promptText) {
  document.getElementById("chat-input").value = promptText;
  document.getElementById("send-btn").click();
}

// ─── Avatar upload ───────────────────────────────────────────────────────────
async function handleAvatarUpload(inputEl) {
  const file = inputEl.files[0];
  if (!file || !currentUser) return;
  const form = new FormData();
  form.append("user_id", currentUser.id);
  form.append("file", file);
  try {
    const res = await fetch("/api/user/avatar", { method: "POST", body: form });
    if (res.ok) {
      const data = await res.json();
      userAvatarUrl = data.avatar_url;
      const initials = currentUser.full_name.split(" ").map((n) => n[0]).join("").substring(0, 2).toUpperCase();
      _applyAvatar(userAvatarUrl, initials);
    }
  } catch (err) {
    console.error("Avatar upload failed", err);
  }
  inputEl.value = ""; // reset so same file can be re-uploaded
}

// ─── Image attachment (send image in chat message) ───────────────────────────
function handleAttachImage() {
  document.getElementById("image-attach-input").click();
}

function handleImageAttachChange(inputEl) {
  const file = inputEl.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    pendingImageDataUrl = e.target.result;
    _showPendingImageStrip();
  };
  reader.readAsDataURL(file);
  inputEl.value = "";
}

function _showPendingImageStrip() {
  let strip = document.getElementById("pending-image-strip");
  if (!strip) {
    strip = document.createElement("div");
    strip.id = "pending-image-strip";
    strip.className = "pending-image-strip";
    const wrapper = document.querySelector(".chat-input-wrapper");
    wrapper.insertBefore(strip, wrapper.firstChild);
  }
  strip.innerHTML = `
    <img src="${pendingImageDataUrl}" class="pending-thumb" alt="attachment">
    <span style="font-size:0.78rem;color:var(--text-muted);">Image attached</span>
    <button class="pending-remove-btn" onclick="_clearPendingImage()">✕ Remove</button>
  `;
}

function _clearPendingImage() {
  pendingImageDataUrl = null;
  const strip = document.getElementById("pending-image-strip");
  if (strip) strip.remove();
}
