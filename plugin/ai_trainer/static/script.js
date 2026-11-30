// ============================================================
// AUTO INJECT HTML ke body (untuk Moodle integration)
// ============================================================
(function injectChatWidget() {
    // Cek apakah sudah ada (hindari duplikat)
    if (document.getElementById("chat-toggle")) return;

    // Inject Inter font (widget hidup di halaman Moodle yang tidak punya font ini)
    if (!document.getElementById("ava-inter-font")) {
        const fontLink = document.createElement("link");
        fontLink.id = "ava-inter-font";
        fontLink.rel = "stylesheet";
        fontLink.href = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap";
        document.head.appendChild(fontLink);
    }

    const html = `
        <button id="chat-toggle" aria-label="Ask AI Trainer">
            <span class="chat-toggle-icon icon-messenger ava-spark" aria-hidden="true">&#10022;</span>
            <i class="fas fa-xmark chat-toggle-icon icon-close"></i>
            <span id="chat-badge" hidden>1</span>
        </button>

        <!-- Welcome launcher: greeting bubble + 3 KB materi chips (shown after 1s when Redis chat is empty) -->
        <div id="ava-launcher" class="ava-launcher" hidden>
            <button id="ava-launcher-close" class="ava-launcher-close" type="button" aria-label="Tutup sapaan" title="Tutup">
                <i class="fas fa-times"></i>
            </button>
            <div id="ava-launcher-bubble" class="ava-launcher-bubble" role="button" tabindex="0">
                <span id="ava-launcher-text"></span>
            </div>
            <div id="ava-launcher-chips" class="ava-launcher-chips"></div>
        </div>

        <!-- Pending-response popup (see index.html for full comment) -->
        <div id="ava-popup" class="ava-popup" hidden>
            <div class="ava-popup-body">
                <div class="ava-popup-text"></div>
                <button class="ava-popup-close" title="Dismiss">
                    <i class="fas fa-times"></i>
                </button>
            </div>
        </div>

        <div id="chat-box" class="animate__animated">
            <div id="chat-header">
                <div class="header-info">
                    <div class="online-dot"></div>
                    <div style="display:flex; flex-direction:column;">
                        <span>AI Trainer</span>
                        <small style="font-size:11px; opacity:.8;">AI Trainer can make mistake</small>
                    </div>
                </div>
                <div style="display:flex; gap:20px; align-items:center;">
                    <button id="coach-cta-btn" class="mode-switch" role="switch" aria-checked="false" title="Ganti mode: Mentoring / Coaching">
                        <span class="mode-switch-label" id="mode-switch-label">Mentoring</span>
                        <span class="mode-switch-track">
                            <span class="mode-switch-thumb">
                                <i class="fas fa-graduation-cap mode-ico-mentor"></i>
                                <i class="fas fa-person-chalkboard mode-ico-coach"></i>
                            </span>
                        </span>
                    </button>
                    <i class="fas fa-trash-alt header-icon" onclick="clearChat()" title="Clear chat" style="cursor:pointer; font-size:14px; opacity:0.8;"></i>
                </div>
            </div>

            <div id="chat-messages"></div>
            <div id="chat-input">
                <button id="topics-btn" class="topics-btn" onclick="openSectionPanel()" title="Daftar topik">
                    <i class="fas fa-book"></i>
                </button>
                <textarea id="prompt" rows="1" placeholder="Ketik pesan..." onkeydown="handleKey(event)"></textarea>
                <button id="send-btn" class="send-btn" onclick="handleSendClick()">
                    <i class="fas fa-paper-plane"></i>
                </button>
            </div>
        </div>

        <!-- Onboarding tutorial elements (see index.html for full comment) -->
        <div id="ava-tour-overlay" class="ava-tour-overlay" hidden></div>
        <div id="ava-tour-cutout" class="ava-tour-cutout" hidden></div>
        <div id="ava-tour-tooltip" class="ava-tour-tooltip" hidden>
            <strong id="ava-tour-title"></strong>
            <div id="ava-tour-body"></div>
            <div class="ava-tour-actions">
                <div class="ava-tour-dots" id="ava-tour-dots"></div>
                <div>
                    <button id="ava-tour-skip" class="ava-tour-btn ava-tour-btn-ghost">Skip</button>
                    <button id="ava-tour-next" class="ava-tour-btn ava-tour-btn-primary">Lanjut →</button>
                </div>
            </div>
        </div>
    `;

    const wrapper = document.createElement("div");
    wrapper.innerHTML = html;
    document.body.appendChild(wrapper);
})();

// ============================================================
// INIT — tunggu DOM siap
// ============================================================
const chatBox = document.getElementById("chat-box");
const messages = document.getElementById("chat-messages");
const textarea = document.getElementById("prompt");
let introduced = false;
let isStreaming = false; // Prevent double-sends during streaming
let currentAbortController = null;
// Monotonic token. Each send() bumps it; async workers from an older send()
// compare against it and stop touching the DOM once superseded (e.g. after an
// auto-retry). Fixes the "answer printed twice" bug on reconnect: the truncated
// stream's typing worker would keep rendering into a stale bubble while the
// retry rendered the same answer into a fresh one.
let _streamGeneration = 0;
let typingInterval = null;
let _popupHideTimer = null;

// ── Ban countdown state ──────────────────────────────────────────────────────
let _banCountdownInterval = null;     // setInterval handle for running countdown
let _banBubbleEl = null;              // the DOM element showing the countdown
let _banActive = false;

// ── Quiz lock state (blocks chat while a Moodle quiz attempt is inprogress) ──
let _quizLockActive = (typeof AVA_QUIZ_LOCKED !== 'undefined') ? !!AVA_QUIZ_LOCKED : false;
let _quizStatusPromise = null;
let _checkingQuizBeforeSend = false;
let _quizBubbleDismissed = false;

function getQuizLockMessage() {
    return (typeof AVA_QUIZ_LOCK_MSG !== 'undefined' && AVA_QUIZ_LOCK_MSG)
        ? AVA_QUIZ_LOCK_MSG
        : "Ai Trainer tidak dapat dipakai, selesaikan ujian terlebih dahulu";
}

function showQuizLockLauncher() {
    const launcher = document.getElementById("ava-launcher");
    const textEl = document.getElementById("ava-launcher-text");
    const chipsEl = document.getElementById("ava-launcher-chips");
    const bubbleEl = document.getElementById("ava-launcher-bubble");
    if (!launcher || !textEl) return;

    textEl.textContent = getQuizLockMessage();
    if (chipsEl) chipsEl.innerHTML = "";
    if (bubbleEl) {
        bubbleEl.removeAttribute("role");
        bubbleEl.removeAttribute("tabindex");
    }
    hideChatBadge();
    launcher.classList.remove("fadeout");
    launcher.hidden = false;
}

function applyQuizLockState(locked) {
    const prevLocked = _quizLockActive;
    _quizLockActive = !!locked;

    document.body.classList.toggle("ava-quiz-locked", _quizLockActive);
    const fab = document.getElementById("chat-toggle");

    if (_quizLockActive) {
        if (!prevLocked) {
            _quizBubbleDismissed = false;
        }
        if (typeof MOODLE_JWT !== 'undefined') {
            MOODLE_JWT = "";
        }
        if (currentAbortController) {
            currentAbortController.abort();
            currentAbortController = null;
        }
        isStreaming = false;
        removeTyping();
        dismissPendingPopup();
        hideChatBadge();

        const panel = document.getElementById("ava-section-panel");
        if (panel) panel.remove();
        const modal = document.getElementById("ava-modal");
        if (modal) modal.remove();

        if (chatBox) {
            chatBox.style.display = "none";
            chatBox.classList.remove("animate__fadeInUp", "animate__fadeOutDown");
        }
        document.body.classList.remove("chat-open");

        if (fab) {
            fab.classList.remove("pulse", "intensify");
            fab.setAttribute("aria-disabled", "true");
        }

        if (!_quizBubbleDismissed) {
            showQuizLockLauncher();
        }
    } else {
        _quizBubbleDismissed = false;
        const bubbleEl = document.getElementById("ava-launcher-bubble");
        if (bubbleEl) {
            bubbleEl.setAttribute("role", "button");
            bubbleEl.setAttribute("tabindex", "0");
        }
        if (prevLocked) {
            hideWelcomeLauncher(true);
        }
        if (fab) {
            fab.removeAttribute("aria-disabled");
            if (_isChatboxHidden()) {
                fab.classList.add("pulse");
            }
        }
    }

    setSendButtonState(isStreaming);
}

async function refreshQuizLockStatus() {
    if (typeof AVA_QUIZ_STATUS_URL === 'undefined' || !AVA_QUIZ_STATUS_URL) {
        return _quizLockActive;
    }
    if (_quizStatusPromise) return _quizStatusPromise;

    _quizStatusPromise = (async () => {
        const prevLocked = _quizLockActive;
        try {
            const sess = (typeof MOODLE_SESSKEY !== 'undefined' && MOODLE_SESSKEY)
                ? encodeURIComponent(MOODLE_SESSKEY)
                : "";
            const sep = AVA_QUIZ_STATUS_URL.includes("?") ? "&" : "?";
            const url = `${AVA_QUIZ_STATUS_URL}${sep}sesskey=${sess}&_=${Date.now()}`;
            const res = await fetch(url, {
                method: "GET",
                credentials: "same-origin",
                cache: "no-store"
            });
            if (!res.ok) throw new Error(`quiz_status returned ${res.status}`);
            const data = await res.json();
            if (typeof data?.locked !== 'boolean') {
                throw new Error("Invalid quiz_status payload");
            }

            const locked = data.locked;
            if (locked && data.message && typeof AVA_QUIZ_LOCK_MSG !== 'undefined') {
                AVA_QUIZ_LOCK_MSG = data.message;
            }
            if (!locked && data.jwt && typeof MOODLE_JWT !== 'undefined') {
                MOODLE_JWT = data.jwt;
            }
            applyQuizLockState(locked);

            if (prevLocked && !locked) {
                _historyLoadPromise = null;
                if (messages && !messages.querySelector(".msg")) {
                    await loadHistory();
                }
            }
            return locked;
        } catch (err) {
            console.warn("Failed to refresh quiz lock status:", err);
            return _quizLockActive;
        } finally {
            _quizStatusPromise = null;
        }
    })();

    return _quizStatusPromise;
}

// Only send ngrok header when backend URL actually uses ngrok (local dev tunnels).
function _shouldAddNgrokHeader(baseUrl) {
    return typeof baseUrl === "string" && baseUrl.includes("ngrok");
}

function banStorageKey() {
    const userKey = (typeof MOODLE_USER_ID !== 'undefined' && MOODLE_USER_ID > 0)
        ? MOODLE_USER_ID
        : getSessionId();
    return `ava_ban_until_${userKey}`;
}

function clearStoredBanCountdown() {
    try {
        localStorage.removeItem(banStorageKey());
    } catch (_) { }
}

function storeBanCountdown(remainingSeconds) {
    try {
        localStorage.setItem(banStorageKey(), String(Date.now() + remainingSeconds * 1000));
    } catch (_) { }
}

function restoreStoredBanCountdown() {
    let banUntil = 0;
    try {
        banUntil = Number(localStorage.getItem(banStorageKey()) || 0);
    } catch (_) { }
    const remainingSeconds = Math.ceil((banUntil - Date.now()) / 1000);
    if (remainingSeconds > 0) {
        renderBanCountdown(remainingSeconds);
        return true;
    }
    clearStoredBanCountdown();
    return false;
}

async function refreshBanStatus() {
    const baseUrl = (typeof API_BASE_URL !== 'undefined' && API_BASE_URL) ? API_BASE_URL : "";
    const headers = {
        "Content-Type": "application/json"
    };
    if (_shouldAddNgrokHeader(baseUrl)) headers["ngrok-skip-browser-warning"] = "true";
    if (typeof MOODLE_JWT !== 'undefined' && MOODLE_JWT) {
        headers["Authorization"] = `Bearer ${MOODLE_JWT}`;
    }

    try {
        const res = await fetch(`${baseUrl}/api/v1/chat/ban-status`, { headers });
        if (!res.ok) throw new Error("ban-status failed");
        const data = await res.json();
        const remainingSeconds = Math.max(0, Math.floor(data?.ban_remaining_seconds || 0));
        if (remainingSeconds > 0) {
            renderBanCountdown(remainingSeconds);
            return true;
        }
        clearStoredBanCountdown();
        if (_banBubbleEl && _banBubbleEl.isConnected) _banBubbleEl.remove();
        _banBubbleEl = null;
        _banActive = false;
        setSendButtonState(false);
        return false;
    } catch (err) {
        console.warn("Failed to refresh ban status:", err);
        return _banActive;
    }
}

/**
 * Start (or refresh) a ban countdown bubble.
 * @param {number} remainingSeconds - seconds left on the ban
 */
function renderBanCountdown(remainingSeconds) {
    // If there's already a countdown running, just update the remaining time
    // so multiple "you're banned" replies don't stack up.
    if (_banCountdownInterval) {
        clearInterval(_banCountdownInterval);
        _banCountdownInterval = null;
    }

    let secs = Math.max(0, Math.floor(remainingSeconds));
    _banActive = secs > 0;
    if (_banActive) storeBanCountdown(secs);
    setSendButtonState(isStreaming);

    const formatTime = (s) => {
        const h = Math.floor(s / 3600);
        const m = Math.floor((s % 3600) / 60);
        const sec = s % 60;
        return [h, m, sec].map(v => String(v).padStart(2, '0')).join(':');
    };

    const messagesEl = document.getElementById('chat-messages');
    const lastAiMsg = messagesEl ? [...messagesEl.querySelectorAll('.msg.ai')].pop() : null;

    // Reuse existing status if it's still in the DOM, else create a new one
    if (!_banBubbleEl || !_banBubbleEl.isConnected) {
        _banBubbleEl = document.createElement('div');
        _banBubbleEl.className = 'ban-countdown-msg';
        _banBubbleEl.innerHTML = `
            <span class="ban-countdown-text"></span>`;
    }
    if (messagesEl) {
        lastAiMsg
            ? lastAiMsg.insertAdjacentElement('afterend', _banBubbleEl)
            : messagesEl.appendChild(_banBubbleEl);
    }

    const textEl = _banBubbleEl.querySelector('.ban-countdown-text');
    const update = () => {
        if (secs <= 0) {
            clearInterval(_banCountdownInterval);
            _banCountdownInterval = null;
            if (textEl) textEl.textContent = 'Ai Trainer sudah aktif kembali. Silakan bertanya lagi.';
            _banBubbleEl = null;
            _banActive = false;
            clearStoredBanCountdown();
            setSendButtonState(false);
            return;
        }
        if (textEl) textEl.textContent = `Ai Trainer dinonaktifkan. Aktif kembali dalam ${formatTime(secs)}.`;
        secs--;
    };

    update(); // render immediately without waiting 1s
    _banCountdownInterval = setInterval(update, 1000);
    if (messages) messages.scrollTop = messages.scrollHeight;
}

// ── Kebab menu config: extensible for future features (roleplay, etc.) ──
// Each item:
//   id      unique key
// Add event listener for the CTA button
const ctaBtn = document.getElementById("coach-cta-btn");
if (ctaBtn) {
    ctaBtn.addEventListener("click", () => {
        const isCurrentlyOn = document.body.classList.contains("coaching-active");
        setCoaching(!isCurrentlyOn, true);
    });
}

// ── Pending popup click handlers ──
// Click the popup body → open the chatbox (the answer is already streamed
// into the chat, but the user might have closed it mid-stream — re-opening
// shows the full bubble). Click × → just dismiss.
document.addEventListener("click", (e) => {
    const popup = document.getElementById("ava-popup");
    if (!popup || popup.hidden) return;

    // × button: dismiss only, don't open chat
    if (e.target.closest(".ava-popup-close")) {
        e.stopPropagation();
        dismissPendingPopup();
        return;
    }
    // Anywhere else on popup: open chat + dismiss
    if (popup.contains(e.target)) {
        if (_isChatboxHidden()) {
            toggleChat();
        } else {
            dismissPendingPopup();
        }
    }
});

// Anchor the coaching tab to the chatbox's left edge. Re-run on resize
// so the tab follows the chatbox on desktop ↔ mobile width changes.


function setSendButtonState(streaming) {
    const blocked = _banActive || _quizLockActive;
    const btns = document.querySelectorAll(".send-btn");
    btns.forEach(btn => {
        const icon = btn.querySelector("i");
        btn.disabled = blocked && !streaming;
        if (icon) {
            if (streaming) {
                icon.className = "fas fa-stop"; // Stop icon
                btn.classList.add("cancel-mode");
            } else {
                icon.className = "fas fa-paper-plane"; // Send icon
                btn.classList.remove("cancel-mode");
            }
        }
    });
    if (textarea) {
        textarea.disabled = blocked;
        if (_quizLockActive) {
            textarea.placeholder = "AI Trainer dikunci selama ujian";
        } else if (_banActive) {
            textarea.placeholder = "AI Trainer dinonaktifkan sementara";
        } else {
            textarea.placeholder = "Ketik pesan...";
        }
    }
    const topicsBtn = document.getElementById("topics-btn");
    if (topicsBtn) topicsBtn.disabled = _quizLockActive;
    const coachBtn = document.getElementById("coach-cta-btn");
    if (coachBtn) coachBtn.disabled = _quizLockActive;
}

function handleSendClick() {
    if ((_banActive || _quizLockActive) && !isStreaming) return;
    if (isStreaming) {
        // Cancel the ongoing request
        if (currentAbortController) {
            currentAbortController.abort();
            currentAbortController = null;
        }
        isStreaming = false;
        setSendButtonState(false);
    } else {
        send();
    }
}

applyQuizLockState(_quizLockActive);

window.addEventListener("focus", () => {
    refreshQuizLockStatus();
});
document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
        refreshQuizLockStatus();
    }
});

/* AKTIFKAN PULSE */
const toggleBtn = document.getElementById("chat-toggle");
if (toggleBtn) {
    if (!_quizLockActive) {
        toggleBtn.classList.add("pulse");
    }
    toggleBtn.onclick = toggleChat;
}

// ============================================================
// TOGGLE CHAT
// ============================================================
// ============================================================
// COACHING MODE — single source of truth for the slider + chips
// ============================================================
// setCoaching(on, showMsg): sets the flag read by send() (coaching_mode in
// the request body), syncs the CTA button, and — when showMsg — injects an
// awareness message so the user SEES the mode change. Both on AND off respond,
// so the switch never flips silently.
function setCoaching(on, showMsg) {
    if (_quizLockActive) return;
    window.COACHING_MODE = !!on;
    document.body.classList.toggle("coaching-active", !!on);

    // Sync the mode switch (label + aria + on-state). The switch shares
    // #coach-cta-btn so every existing caller — text command, auto-hook,
    // welcome chip — drives the same control.
    const sw = document.getElementById("coach-cta-btn");
    const lbl = document.getElementById("mode-switch-label");
    if (sw) {
        sw.classList.toggle("active", !!on);
        sw.setAttribute("aria-checked", on ? "true" : "false");
    }
    if (lbl) lbl.textContent = on ? "Coaching" : "Mentoring";

    if (showMsg) {
        if (on) {
            addMessage(
                "Oke, kita brainstorming bareng ya. Aku pandu kamu sampai nemu jawabannya sendiri. Mau mulai dari mana, materi Amarthapedia atau soal kerjaan kamu di Amartha?",
                "ai"
            );
        } else {
            addMessage("Yuk, tanya apa aja soal materi Amarthapedia, aku temani kamu belajar.", "ai");
        }
    }
}

// Welcome-screen chip: "Topik" → fetch the topic list straight from the
// instant endpoint (Postgres, no LLM) and render it client-side, so the list
// appears immediately instead of waiting on the chat pipeline's generate step.
async function chipTopik() {
    if (_quizLockActive) return;
    removeWelcome();
    const baseUrl = (typeof API_BASE_URL !== 'undefined' && API_BASE_URL) ? API_BASE_URL : "";
    const headers = {};
    if (_shouldAddNgrokHeader(baseUrl)) headers["ngrok-skip-browser-warning"] = "true";
    if (typeof MOODLE_JWT !== 'undefined' && MOODLE_JWT) {
        headers["Authorization"] = `Bearer ${MOODLE_JWT}`;
    }
    try {
        const res = await fetch(`${baseUrl}/api/v1/chat/topics`, { method: "GET", headers });
        const data = await res.json();
        const topics = (data && data.topics) || [];
        if (topics.length) {
            const list = topics.map(t => `* ${t}`).join("\n");
            addMessage("Topik yang tersedia di Amarthapedia:\n\n" + list, "ai");
        } else {
            addMessage("Belum ada topik yang bisa aku tampilkan saat ini.", "ai");
        }
    } catch (e) {
        console.error("chipTopik failed:", e);
        addMessage("Aku belum bisa nampilin daftar topik sekarang. Coba lagi ya.", "ai");
    }
}

// Welcome-screen chip: "Coaching" → flip the slider ON and show the canned
// guiding prompt instantly (client-side, no backend round-trip).
function chipCoaching() {
    if (_quizLockActive) return;
    setCoaching(true, true);
}

// ── Topic-list button → in-chatbox section/item picker ───────────────────────
// Fetches /chat/sections (deterministic, no LLM) and renders an accordion INSIDE
// #chat-box (clipped by overflow:hidden, like the delete modal). Click a section
// to expand its items; click an item to send "jelaskan tentang <item>" as a
// normal KNOWLEDGE query. Replaces the old fragile free-text section parsing.
function _esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

async function openSectionPanel() {
    if (_quizLockActive) return;
    if (await refreshQuizLockStatus()) return;
    if (document.getElementById("ava-section-panel")) return;  // already open
    const baseUrl = (typeof API_BASE_URL !== 'undefined' && API_BASE_URL) ? API_BASE_URL : "";
    const headers = {};
    if (_shouldAddNgrokHeader(baseUrl)) headers["ngrok-skip-browser-warning"] = "true";
    if (typeof MOODLE_JWT !== 'undefined' && MOODLE_JWT) {
        headers["Authorization"] = `Bearer ${MOODLE_JWT}`;
    }
    let sections = {};
    try {
        const res = await fetch(`${baseUrl}/api/v1/chat/sections`, { method: "GET", headers });
        const data = await res.json();
        sections = (data && data.sections) || {};
    } catch (e) {
        console.error("openSectionPanel fetch failed:", e);
    }

    const overlay = document.createElement("div");
    overlay.id = "ava-section-panel";
    overlay.className = "ava-panel-overlay";

    const names = Object.keys(sections);
    let rows = "";
    if (names.length) {
        rows = names.map(sec => {
            const items = (sections[sec] || []).map(it =>
                `<button class="ava-panel-item" data-item="${_esc(it)}">${_esc(it)}</button>`
            ).join("");
            return `<div class="ava-panel-section">
                <button class="ava-panel-sec-head"><span>${_esc(sec)}</span><i class="fas fa-chevron-down"></i></button>
                <div class="ava-panel-items">${items}</div>
            </div>`;
        }).join("");
    } else {
        rows = `<div class="ava-panel-empty">Belum ada topik yang bisa ditampilkan.</div>`;
    }

    overlay.innerHTML = `
        <div class="ava-panel-card">
            <div class="ava-panel-head">
                <span>Daftar Topik</span>
                <i class="fas fa-times ava-panel-close" title="Tutup"></i>
            </div>
            <div class="ava-panel-body">${rows}</div>
        </div>`;

    const close = () => overlay.remove();
    overlay.querySelector(".ava-panel-close").onclick = close;
    overlay.addEventListener("click", (e) => { if (e.target === overlay) close(); });
    // Accordion: toggle a section open/closed.
    overlay.querySelectorAll(".ava-panel-sec-head").forEach(h => {
        h.onclick = () => h.parentElement.classList.toggle("open");
    });
    // Click an item → close panel + ask about it as a normal question.
    overlay.querySelectorAll(".ava-panel-item").forEach(b => {
        b.onclick = () => {
            const item = b.getAttribute("data-item");
            close();
            send(`jelaskan tentang ${item}`);
        };
    });
    chatBox.appendChild(overlay);
}

// ── Auto-hook: OFFER coaching after a reflective question ────────────────────
// Detects a diagnostic/"how-should-I" question about the user's OWN work and
// (when mentoring is OFF) appends a soft OFFER below the answer. It never
// auto-activates — the user must click "Ya, pandu aku" to opt in (which turns
// the switch green). Frontend-only: the answer already streamed normally.
function _looksReflective(t) {
    if (!t) return false;
    const s = " " + t.toLowerCase() + " ";
    const why = /\b(kok|kenapa|mengapa|knp|ngapa|napa)\b/.test(s);
    const work = /\b(aku|ku|saya|mitra|nasabah|target|tim|point|portfolio|portofolio|repayment|tagih|ditagih|kabur|nunggak|setoran|angsuran)\b/.test(s);
    if (why && work) return true;
    // "gimana caranya aku ...", "gimana aku bisa/harus ..."
    if (/\b(gimana|gmn|gmana|bagaimana)\b[^.?!\n]{0,25}\b(aku|ku|saya)\b/.test(s)) return true;
    return false;
}

function removeCoachOffer() {
    const el = document.getElementById("ava-coach-offer");
    if (el) el.remove();
}

// backendSuggest: the server's suggest_coaching flag (true/false), or null/
// undefined when absent. When present it's AUTHORITATIVE (semantic affinity OR
// topic-streak); the regex _looksReflective is only the fallback when the
// backend didn't send a signal (e.g. fallback/non-stream path or older backend).
// topic: when the server's offer was triggered by a topic streak, the dominant
// topic name — used to word the offer around that topic.
function maybeOfferCoaching(userText, backendSuggest, topic) {
    if (window.COACHING_MODE) return;                        // already on
    if (document.getElementById("ava-coach-offer")) return;  // one at a time
    const show = (backendSuggest === true || backendSuggest === false)
        ? backendSuggest
        : _looksReflective(userText);
    if (!show) return;
    window._lastReflectiveQ = userText;  // remembered for the accept handler
    const wrap = document.createElement("div");
    wrap.id = "ava-coach-offer";
    wrap.className = "ava-coach-offer animate__animated animate__fadeIn animate__faster";
    const text = topic
        ? 'Kayaknya kamu lagi tertarik banget sama <b>' + _esc(topic) +
        '</b> nih. Mau brainstorming bareng?'
        : 'Mau kita bahas ini lebih dalam bareng-bareng? Aku temani kamu brainstorming.';
    wrap.innerHTML =
        '<span class="ava-offer-text">' + text + '</span>' +
        '<button class="ava-offer-btn" onclick="acceptCoachingOffer()"><i class="fas fa-graduation-cap"></i> Gas Coaching</button>';
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
}

// ── Trigger #3 (explicit): user literally asks to be coached/mentored ────────
// "coaching", "mentor", "aku mau dimentorin", "pandu aku", "mode coaching",
// "belajar bareng" → offer the mode immediately instead of answering in normal
// mode. Bare "coach"/"mentor" counts, EXCEPT when the turn is a content question
// ABOUT mentors/coaches as a topic ("apa itu mentor", "tugas mentor apa") —
// those must be answered, not intercepted. Generic "ajarin aku X" is NOT matched
// (normal teach request — Ava already teaches by default).
function _wantsCoaching(t) {
    if (!t) return false;
    const s = " " + t.toLowerCase() + " ";
    // Specific mode-request phrasings — always intercept.
    if (/\b(mode (coaching|coach|mentor)|(coaching|coach|mentor) mode)\b/.test(s)) return true;
    if (/\b(aktif(in|kan)?|nyalain|hidupin)\s+(mode\s+)?(coaching|coach|mentor)\b/.test(s)) return true;
    if (/\b(pandu|bimbing|tuntun)\s+(aku|saya|gw|gue|ku)\b/.test(s)) return true;
    if (/\b(belajar|ngulik)\s+bareng\b/.test(s)) return true;
    // Bare "coach"/"mentor"/"mentorin" → mode request, UNLESS it's a definitional/
    // content question about mentors/coaches as a topic.
    if (/\b(coaching|coach|(di)?mentor(in|i|kan)?)\b/.test(s)) {
        const aboutTopic =
            /\b(apa\s*itu|apa\s*sih|apa|siapa|tugas|peran|fungsi|gimana|bagaimana|jelas(in|kan)?)\b[^?\n]{0,20}\b(coach|mentor)\w*\b/.test(s)
            || /\b(coach|mentor)\w*\b[^?\n]{0,12}\b(itu|tuh)\s+(apa|siapa|gimana)\b/.test(s);
        return !aboutTopic;
    }
    return false;
}

// Pull the TOPIC out of an explicit request so accepting re-asks it Socratically
// ("aku mau dimentorin soal cara nagih" → "cara nagih"). "" when no topic given.
function _stripCoachingPhrase(t) {
    let s = (t || "");
    s = s.replace(/\b(coaching|coach|(di)?mentor(in|i|kan)?)\b/gi, " ");
    s = s.replace(/\b(mode (coaching|coach|mentor)|(coaching|coach|mentor) mode)\b/gi, " ");
    s = s.replace(/\b(aktif(in|kan)?|nyalain|hidupin)\b/gi, " ");
    s = s.replace(/\b(pandu|bimbing|tuntun)\b/gi, " ");
    s = s.replace(/\b(belajar|ngulik)\s+bareng\b/gi, " ");
    s = s.replace(/\b(aku|saya|gw|gue|ku)\b/gi, " ");
    s = s.replace(/\b(mau|pengen|pingin|pgn|minta|tolong|dong|donk|ya|nih|deh|coba)\b/gi, " ");
    s = s.replace(/\b(soal|tentang|mengenai|terkait|buat|untuk|ttg)\b/gi, " ");
    s = s.replace(/\bstep by step\b/gi, " ");
    s = s.replace(/[?!.]+/g, " ").replace(/\s+/g, " ").trim();
    return s;
}

// Render the offer card with custom text + the standard accept button.
function _renderCoachOffer(innerHtml) {
    if (document.getElementById("ava-coach-offer")) return;
    const wrap = document.createElement("div");
    wrap.id = "ava-coach-offer";
    wrap.className = "ava-coach-offer animate__animated animate__fadeIn animate__faster";
    wrap.innerHTML =
        '<span class="ava-offer-text">' + innerHtml + '</span>' +
        '<button class="ava-offer-btn" onclick="acceptCoachingOffer()"><i class="fas fa-graduation-cap"></i> Gas Coaching</button>';
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
}

// Offer shown when the user EXPLICITLY asked to be coached. Worded as an
// acknowledgement so it doesn't feel like the bot ignored the request.
function offerExplicitCoaching() {
    _renderCoachOffer("Siap! Aku bisa pandu kamu mikir step by step. Aktifin mode Coaching sekarang?");
}

function _isChatboxHidden() {
    return chatBox.style.display === "none" || chatBox.style.display === "";
}

// message) and re-ask their last question in mentoring mode so the answer
// continues straight into Socratic coaching ON THAT topic — not a reset to
// "apa yang bikin kamu bingung?". skipBubble: the question is already shown
// above, don't duplicate it.
function acceptCoachingOffer() {
    removeCoachOffer();
    setCoaching(true, false);   // green slider, no canned message
    const q = window._lastReflectiveQ;
    if (q) {
        window._lastReflectiveQ = null;
        send(q, { skipBubble: true });
    } else {
        // No remembered question (shouldn't happen from the offer) — fall back
        // to the canned guiding prompt.
        addMessage("Oke, aku pandu kamu belajar ya. Apa yang lagi pengen kamu ulik?", "ai");
    }
}

// ── Mirror of the coaching offer: OFFER to leave Coaching → back to Mentoring ──
// Fires when the backend signals the Socratic loop is done (coaching_done): Ava
// delivered a wrap-up/direct answer instead of a guiding question. Clicking
// flips the toggle OFF, exactly symmetric to the "Gas Coaching" offer flipping
// it ON. The signal is computed server-side (gated on the real COACHING intent),
// so no marker ever streams to the user — nothing to leak.
function maybeOfferBackToMentoring(coachingDone) {
    if (!window.COACHING_MODE) return;                       // only while coaching ON
    if (document.getElementById("ava-coach-offer")) return;  // one offer card at a time
    if (!coachingDone) return;                               // still in the loop
    const wrap = document.createElement("div");
    wrap.id = "ava-coach-offer";
    wrap.className = "ava-coach-offer animate__animated animate__fadeIn animate__faster";
    wrap.innerHTML =
        '<span class="ava-offer-text">Kayaknya kita udah kelar ngulik bareng nih. Mau aku balik jawab langsung aja?</span>' +
        '<button class="ava-offer-btn" onclick="acceptBackToMentoring()"><i class="fas fa-comments"></i> Balik ke Mentoring</button>';
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
}

function acceptBackToMentoring() {
    removeCoachOffer();
    setCoaching(false, true);   // flip slider off + the canned "balik jawab langsung" message
}

// ── Pending-response popup ────────────────────────────────────────────────────
// Shown ABOVE the FAB when the AI finishes answering while the chatbox is
// closed. Single slot: each new pending response REPLACES the previous preview
// (no stacking, no queue). FAB pulse intensifies (6s → 1.8s) so the
// "something's waiting" cue is multi-channel.
//
// Triggers:
//   - SSE `done` event fires while chatbox is hidden → showPendingPopup(text)
//   - User clicks popup (anywhere) OR × button → open chatbox + dismiss
//   - 12s idle → auto-dismiss (popup fades, FAB returns to normal pulse)
//   - User manually opens chatbox (toggleChat) → also dismiss in case still up
const POPUP_AUTO_HIDE_MS = 12000;

function _stripMarkdownForPreview(text) {
    // Crude but safe enough for a 2-line preview. Strips code fences, links,
    // headers, list bullets, bold/italic markers. We DON'T use marked.parse()
    // here because we'd be parsing into HTML and the popup-text is plain text
    // (we want it to inherit font + word-break from the popup, not bubble styles).
    if (!text) return "";
    return text
        .replace(/```[\s\S]*?```/g, "")           // code blocks
        .replace(/`([^`]+)`/g, "$1")              // inline code
        .replace(/!\[[^\]]*\]\([^)]*\)/g, "")     // images
        .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")  // links → text only
        .replace(/^#+\s+/gm, "")                  // headers
        .replace(/^\s*[-*+]\s+/gm, "")            // list bullets
        .replace(/^\s*\d+\.\s+/gm, "")            // ordered list
        .replace(/\*\*([^*]+)\*\*/g, "$1")        // bold
        .replace(/\*([^*]+)\*/g, "$1")            // italic
        .replace(/__([^_]+)__/g, "$1")            // bold (underscore)
        .replace(/_([^_]+)_/g, "$1")              // italic (underscore)
        .replace(/\s+/g, " ")
        .trim();
}

function showPendingPopup(fullText) {
    if (_quizLockActive) return;
    const popup = document.getElementById("ava-popup");
    const fab = document.getElementById("chat-toggle");
    if (!popup || !fab) return;

    // Render preview (strip markdown, clamp via CSS line-clamp to 2 lines)
    const preview = _stripMarkdownForPreview(fullText);
    const textEl = popup.querySelector(".ava-popup-text");
    if (textEl) textEl.textContent = preview || "(Ava udah jawab — buka chat buat liat)";

    // Reveal with IN animation. If was hidden, set hidden=false then re-add class.
    popup.classList.remove("fadeout");
    popup.hidden = false;
    // Force reflow so animation restarts cleanly on re-show
    void popup.offsetWidth;

    // Intensify FAB pulse (6s → 1.8s). This also overrides the regular
    // .pulse class — they're mutually exclusive, .intensify wins.
    fab.classList.remove("pulse");
    fab.classList.add("intensify");

    // Reset the auto-hide timer
    if (_popupHideTimer) clearTimeout(_popupHideTimer);
    _popupHideTimer = setTimeout(() => {
        dismissPendingPopup();
    }, POPUP_AUTO_HIDE_MS);
}

function dismissPendingPopup() {
    const popup = document.getElementById("ava-popup");
    const fab = document.getElementById("chat-toggle");
    if (!popup || popup.hidden) return;

    if (_popupHideTimer) {
        clearTimeout(_popupHideTimer);
        _popupHideTimer = null;
    }

    // Fade out then hide
    popup.classList.add("fadeout");
    setTimeout(() => {
        popup.classList.remove("fadeout");
        popup.hidden = true;
    }, 220);

    // Restore normal FAB pulse
    if (fab) {
        fab.classList.remove("intensify");
        // Re-add the standard pulse so the icon feels "alive" again
        fab.classList.add("pulse");
    }
}

function hideChatBadge() {
    const badge = document.getElementById("chat-badge");
    if (badge) {
        badge.hidden = true;
        badge.style.display = "none";
    }
}

function showChatBadge() {
    const badge = document.getElementById("chat-badge");
    if (badge) {
        badge.hidden = false;
        badge.style.display = "flex";
    }
}

function hideWelcomeLauncher(instant) {
    const launcher = document.getElementById("ava-launcher");
    if (!launcher || launcher.hidden) return;
    if (instant) {
        launcher.hidden = true;
        launcher.classList.remove("fadeout");
        return;
    }
    launcher.classList.add("fadeout");
    setTimeout(() => {
        launcher.hidden = true;
        launcher.classList.remove("fadeout");
    }, 220);
}

function toggleChat() {
    const toggleBtn = document.getElementById("chat-toggle");

    if (_quizLockActive) {
        _quizBubbleDismissed = false;
        showQuizLockLauncher();
        refreshQuizLockStatus().then((locked) => {
            if (!locked && _isChatboxHidden()) {
                toggleChat();
            }
        });
        return;
    }

    if (chatBox.style.display === "none" || chatBox.style.display === "") {
        // ===== OPEN =====
        refreshQuizLockStatus().then((locked) => {
            if (locked) {
                _quizBubbleDismissed = false;
                showQuizLockLauncher();
                return;
            }
            if (!_isChatboxHidden()) return;

            // Opening the chatbox dismisses any pending popup and welcome launcher.
            dismissPendingPopup();
            hideWelcomeLauncher(true);
            hideChatBadge();

            chatBox.style.display = "flex";
            chatBox.classList.remove("animate__fadeOutDown");
            chatBox.classList.add("animate__fadeInUp");

            // FAB stays visible but morphs into a CLOSE (X) icon. The morph
            // is driven by .chat-open class on <body> (see CSS — both icons
            // cross-fade + rotate).
            document.body.classList.add("chat-open");

            if (!introduced) {
                loadHistory();
                introduced = true;
            }
        });
    } else {
        // ===== CLOSE =====
        chatBox.classList.remove("animate__fadeInUp");
        chatBox.classList.add("animate__fadeOutDown");

        setTimeout(() => {
            chatBox.style.display = "none";
            // FAB morphs back to messenger icon + resume the pulse loop
            // so the user notices the (now-closed) chat is still available.
            document.body.classList.remove("chat-open");
            if (!_quizLockActive && toggleBtn) {
                toggleBtn.classList.add("pulse");
            }
        }, 500);
    }
}

// ============================================================
// INTRO — welcome screen terpusat (sapa user pakai nama Moodle)
// ============================================================

/**
 * Greeting berbasis waktu lokal browser (dihitung fresh tiap dibuka).
 *   5–10  → Selamat pagi
 *   11–14 → Selamat siang
 *   15–17 → Selamat sore
 *   else  → Selamat malam
 */
function getGreeting() {
    const h = new Date().getHours();
    if (h >= 5 && h <= 10) return "Selamat pagi";
    if (h >= 11 && h <= 14) return "Selamat siang";
    if (h >= 15 && h <= 17) return "Selamat sore";
    return "Selamat malam";
}

/** Hapus welcome screen kalau ada (dipanggil saat pesan pertama muncul). */
function removeWelcome() {
    const el = document.getElementById("ava-welcome");
    if (el) el.remove();
}

function showIntro() {
    if (_banActive || _quizLockActive) return;
    // Hindari duplikat welcome
    if (document.getElementById("ava-welcome")) return;
    // Welcome = empty-state ONLY. Kalau sudah ada bubble chat (mis. user klik
    // chip Topik/Mentoring lalu close+open), JANGAN munculkan welcome lagi di
    // bawah konten — itu bug "Selamat siang muncul lagi".
    if (messages.querySelector(".msg")) return;

    const nama = (typeof MOODLE_USER_NAME !== 'undefined' && MOODLE_USER_NAME)
        ? MOODLE_USER_NAME.split(' ')[0]
        : 'A-Team';

    const welcome = document.createElement("div");
    welcome.id = "ava-welcome";
    welcome.className = "animate__animated animate__fadeIn animate__faster";
    welcome.innerHTML = `
        <div style="text-align: center; padding: 20px 0;">
            <h2 class="ava-welcome-title">${getGreeting()}, ${nama}</h2>
            <p class="ava-welcome-subtitle">Ada yang bisa aku bantu hari ini?</p>
        </div>
    `;

    messages.appendChild(welcome);
}

let _historyLoadPromise = null;

async function loadHistory() {
    if (_quizLockActive) {
        applyQuizLockState(true);
        return { hasHistory: false, banned: false, quizLocked: true };
    }
    if (_historyLoadPromise) return _historyLoadPromise;
    _historyLoadPromise = (async () => {
        introduced = true;
        restoreStoredBanCountdown();

        const baseUrl = (typeof API_BASE_URL !== 'undefined' && API_BASE_URL) ? API_BASE_URL : "";
        const headers = {
            "Content-Type": "application/json"
        };
        if (_shouldAddNgrokHeader(baseUrl)) headers["ngrok-skip-browser-warning"] = "true";

        if (typeof MOODLE_JWT !== 'undefined' && MOODLE_JWT) {
            headers["Authorization"] = `Bearer ${MOODLE_JWT}`;
        }

        let hasHistory = false;
        try {
            const sessionId = getSessionId();
            const res = await fetch(`${baseUrl}/api/v1/chat/history/${sessionId}`, {
                method: "GET",
                headers: headers
            });

            if (!res.ok) throw new Error("No history found");

            const history = await res.json();

            if (Array.isArray(history) && history.length > 0) {
                hasHistory = true;
                if (!messages.querySelector(".msg")) {
                    history.forEach(msg => {
                        const role = msg.role === 'user' ? 'user' : 'ai';
                        const content = msg.content || msg.text || "";
                        addMessage(content, role);
                    });
                }
            }
        } catch (err) {
            console.error("Failed to load history:", err);
        }

        const banned = await refreshBanStatus();
        if (_quizLockActive) return { hasHistory: false, banned: false, quizLocked: true };
        if (!banned && !hasHistory) setTimeout(showIntro, 100);
        return { hasHistory, banned, quizLocked: false };
    })();
    return _historyLoadPromise;
}

function clearChat() {
    if (_quizLockActive) return;
    // Custom in-chatbox confirm modal (replaces native confirm()).
    showConfirmModal(
        "Hapus semua chat?",
        "Riwayat percakapan ini akan dihapus dan tidak bisa dikembalikan.",
        doClearChat
    );
}

// In-chatbox confirm modal. Overlay is appended INTO #chat-box, which is
// position:fixed + overflow:hidden, so it's clipped to the chat window (not the
// whole page). Buttons resolve by calling onConfirm or just closing.
function showConfirmModal(title, body, onConfirm) {
    if (document.getElementById("ava-modal")) return;
    const overlay = document.createElement("div");
    overlay.id = "ava-modal";
    overlay.className = "ava-modal-overlay";
    overlay.innerHTML = `
        <div class="ava-modal-card">
            <h3 class="ava-modal-title">${title}</h3>
            <p class="ava-modal-body">${body}</p>
            <div class="ava-modal-actions">
                <button class="ava-modal-btn ava-modal-cancel">Batal</button>
                <button class="ava-modal-btn ava-modal-confirm">Hapus</button>
            </div>
        </div>
    `;
    const close = () => overlay.remove();
    overlay.querySelector(".ava-modal-cancel").onclick = close;
    overlay.querySelector(".ava-modal-confirm").onclick = () => { close(); onConfirm(); };
    overlay.addEventListener("click", (e) => { if (e.target === overlay) close(); });
    chatBox.appendChild(overlay);
}

async function doClearChat() {
    const sessionId = getSessionId();
    const baseUrl = (typeof API_BASE_URL !== 'undefined' && API_BASE_URL) ? API_BASE_URL : "";
    const headers = {
        "Content-Type": "application/json"
    };
    if (_shouldAddNgrokHeader(baseUrl)) headers["ngrok-skip-browser-warning"] = "true";

    if (typeof MOODLE_JWT !== 'undefined' && MOODLE_JWT) {
        headers["Authorization"] = `Bearer ${MOODLE_JWT}`;
    }

    try {
        await fetch(`${baseUrl}/api/v1/chat/history/${sessionId}`, {
            method: 'DELETE',
            headers: headers
        });
        messages.innerHTML = '';
        _historyLoadPromise = null;
        introduced = true;
        window._lastReflectiveQ = null;
        setCoaching(false, false);   // clear = balik ke default Mentoring (silent)
        const banned = await refreshBanStatus();
        if (!banned) showIntro();
    } catch (e) {
        console.error("Error clearing chat history:", e);
    }
}

// ============================================================
// HELPERS
// ============================================================
function addMessage(text, type) {
    removeWelcome();
    const wrap = document.createElement("div");
    wrap.className = `msg ${type} animate__animated animate__zoomIn animate__faster`;

    const bubble = document.createElement("div");
    bubble.className = `bubble ${type}`;

    bubble.innerHTML = `
        <div class="content">${renderMarkdownSafe(text)}</div>
    `;

    wrap.appendChild(bubble);
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;

    return wrap;
}

const loadingPhrases = [
    'Empowering', 'Delivering', 'Adapting', 'Above-and-beyond-ing', 'Leveling-up',
    'Upgrading', 'Solving', 'Planning', 'Organizing', 'Learning', 'Growing',
    'Innovating', 'Collaborating', 'Communicating', 'Impacting', 'Prioritizing',
    'Executing', 'Achieving', 'Never-settling', 'Structuring'
];

function showTyping() {
    const typingDiv = document.createElement("div");
    typingDiv.id = "typing-id";
    typingDiv.className = "msg ai animate__animated animate__fadeIn";

    let randomPhrase = loadingPhrases[Math.floor(Math.random() * loadingPhrases.length)];

    typingDiv.innerHTML = `
        <div class="bubble ai" style="display: flex; align-items: center; gap: 9px;">
            <span class="ava-think-spark" aria-hidden="true">&#10022;</span>
            <div id="typing-text-id" style="font-size: 0.85em; font-style: italic; opacity: 0.8; transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275); transform: translateY(0) scale(1);">${randomPhrase}</div>
        </div>
    `;
    messages.appendChild(typingDiv);
    messages.scrollTop = messages.scrollHeight;

    if (typingInterval) clearInterval(typingInterval);

    typingInterval = setInterval(() => {
        const textEl = document.getElementById("typing-text-id");
        if (textEl) {
            textEl.style.opacity = '0';
            textEl.style.transform = 'translateY(5px) scale(0.95)';
            setTimeout(() => {
                randomPhrase = loadingPhrases[Math.floor(Math.random() * loadingPhrases.length)];
                textEl.innerText = randomPhrase;
                textEl.style.opacity = '0.8';
                textEl.style.transform = 'translateY(0) scale(1)';
            }, 400);
        }
    }, 3000);
}

function removeTyping() {
    const el = document.getElementById("typing-id");
    if (el) el.remove();
    if (typingInterval) {
        clearInterval(typingInterval);
        typingInterval = null;
    }
}

// Configure marked for safe, clean rendering
marked.setOptions({ breaks: true, gfm: true });

function sanitizeRenderedMarkdown(html) {
    const template = document.createElement("template");
    template.innerHTML = html || "";
    template.content
        .querySelectorAll("script, iframe, object, embed, link, meta, style")
        .forEach(node => node.remove());
    template.content.querySelectorAll("*").forEach(el => {
        [...el.attributes].forEach(attr => {
            const name = attr.name.toLowerCase();
            const value = (attr.value || "").trim().replace(/\s+/g, "").toLowerCase();
            const isUrlAttr = name === "href" || name === "src" || name === "xlink:href";
            if (
                name.startsWith("on") ||
                name === "srcdoc" ||
                (isUrlAttr && /^(javascript|data):/.test(value))
            ) {
                el.removeAttribute(attr.name);
            }
        });
    });
    return template.innerHTML;
}

function renderMarkdownSafe(text) {
    const tempDiv = document.createElement("div");
    tempDiv.innerHTML = sanitizeRenderedMarkdown(marked.parse(text || ""));
    tempDiv.querySelectorAll("a").forEach(link => {
        link.setAttribute("target", "_blank");
        link.setAttribute("rel", "noopener noreferrer");
    });
    return tempDiv.innerHTML;
}

// ============================================================
// SESSION ID — pakai Moodle User ID kalau tersedia
// ============================================================
function getSessionId() {
    if (typeof MOODLE_USER_ID !== 'undefined' && MOODLE_USER_ID > 0) {
        // MUST match $user_id_readable in block_ai_trainer.php byte-for-byte
        // Slug rule mirrors PHP: spaces→underscore, lowercase, then fallback.
        const slug = (v, fallback) => {
            const s = (typeof v === 'string' && v)
                ? v.replace(/\s+/g, '_').toLowerCase()
                : '';
            return s || fallback;
        };
        const nama = slug(typeof MOODLE_USER_NAME !== 'undefined' ? MOODLE_USER_NAME : '', 'user');
        const loc = slug(typeof MOODLE_LOCATION !== 'undefined' ? MOODLE_LOCATION : '', 'na');
        const pos = slug(typeof MOODLE_POSITION !== 'undefined' ? MOODLE_POSITION : '', 'na');
        const point = slug(typeof MOODLE_POINT !== 'undefined' ? MOODLE_POINT : '', 'na');

        const fullSessionId = `${MOODLE_USER_ID}_${nama}_${loc}_${pos}_${point}`;
        return fullSessionId.substring(0, 64);
    }
    let sid = sessionStorage.getItem("ava_sid");
    if (!sid) {
        sid = "sid-" + Math.random().toString(36).substring(2, 9);
        sessionStorage.setItem("ava_sid", sid);
    }
    return sid;
}

function resetChat() {
    sessionStorage.removeItem("ava_sid");
    window.location.reload();
}

// ============================================================
// STREAMING BUBBLE HELPERS
// ============================================================

/**
 * Create an empty AI message bubble ready for streaming tokens into.
 * Returns { wrap, contentDiv, bubble } to allow progressive updates.
 */
function createStreamBubble() {
    removeWelcome();
    let wrap = document.getElementById("typing-id");
    let bubble;

    const contentDiv = document.createElement("div");
    contentDiv.className = "content";

    if (wrap) {
        // Reuse existing bubble to prevent visual drop
        wrap.removeAttribute("id");
        bubble = wrap.querySelector(".bubble");
        if (bubble) {
            bubble.classList.add("streaming");
            bubble.removeAttribute("style"); // Remove flexbox style used for loading

            if (typingInterval) {
                clearInterval(typingInterval);
                typingInterval = null;
            }

            const typingText = bubble.querySelector("#typing-text-id");
            if (typingText) typingText.remove();

            const typingDiv = bubble.querySelector(".typing");
            if (typingDiv) typingDiv.remove();

            const thinkSpark = bubble.querySelector(".ava-think-spark");
            if (thinkSpark) thinkSpark.remove();

            bubble.appendChild(contentDiv);
        }
    } else {
        wrap = document.createElement("div");
        wrap.className = "msg ai";

        bubble = document.createElement("div");
        bubble.className = "bubble ai streaming";

        bubble.appendChild(contentDiv);
        wrap.appendChild(bubble);
        messages.appendChild(wrap);
    }

    return { wrap, contentDiv, bubble };
}

/**
 * Finalize the streaming bubble: remove cursor, remove streaming class.
 */
function finalizeStreamBubble(contentDiv, bubble, fullText) {
    bubble.classList.remove("streaming");

    // Final accurate render
    contentDiv.innerHTML = renderMarkdownSafe(fullText);
}

function showStreamRetryStatus(wrap, onRetry) {
    if (!wrap) return;
    let status = wrap.querySelector(".stream-status");
    if (!status) {
        status = document.createElement("div");
        status.className = "stream-status visible";
        wrap.appendChild(status);
    }

    status.textContent = "";
    const label = document.createElement("span");
    label.textContent = "Connection Failed.";

    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "stream-retry-btn";
    retryBtn.textContent = "Retry";
    retryBtn.addEventListener("click", () => {
        if (isStreaming) return;
        status.remove();
        if (wrap) {
            wrap.remove();
        }
        onRetry();
    });

    status.append(label, retryBtn);
    messages.scrollTop = messages.scrollHeight;
}

// ============================================================
// SEND MESSAGE — True SSE Streaming
// ============================================================
async function send(presetText, opts) {
    // presetText: send this instead of the textarea value (used by the
    // "Ya, pandu aku" accept handler to re-ask the user's last question in
    // mentoring mode). opts.skipBubble: don't add a user bubble (the question
    // is already shown above, so re-asking shouldn't duplicate it).
    opts = opts || {};
    const text = (presetText != null ? presetText : textarea.value).trim();
    if (!text || isStreaming || _banActive || _quizLockActive || _checkingQuizBeforeSend) return;

    _checkingQuizBeforeSend = true;
    try {
        const lockedNow = await refreshQuizLockStatus();
        if (lockedNow) return;
    } finally {
        _checkingQuizBeforeSend = false;
    }

    removeCoachOffer();
    if (!opts.skipBubble) {
        addMessage(text, "user");
    }
    if (presetText == null) {
        textarea.value = "";
        textarea.style.height = "auto";
    }

    // Trigger #3 (explicit): user literally asked to be mentored while the mode
    // is OFF — show the offer instead of answering in normal mode. skipBubble is
    // the "Ya, pandu aku" re-ask path; never intercept it or we'd loop. The user
    // request already shows as a bubble above; the offer card appears below it.
    if (!window.COACHING_MODE && !opts.skipBubble && _wantsCoaching(text)) {
        const topic = _stripCoachingPhrase(text);
        window._lastReflectiveQ = topic || null;
        offerExplicitCoaching();
        return;
    }

    showTyping();
    isStreaming = true;
    currentAbortController = new AbortController();
    const _myGen = ++_streamGeneration;   // this send()'s identity; stale workers bail
    setSendButtonState(true);
    let streamWrap = null;
    let contentDiv = null;
    let bubble = null;
    let _streamStarted = false;
    let _targetText = "";
    let _displayedText = "";
    let _streamActive = true;
    let _finalized = false;
    let _streamFailed = false;
    let _receivedDone = false;
    let _suggestCoaching = null;
    let _coachingTopic = null;
    let _coachingDone = false;

    function startStreamBubble() {
        if (!_streamStarted) {
            const bubbleObj = createStreamBubble();
            streamWrap = bubbleObj.wrap;
            contentDiv = bubbleObj.contentDiv;
            bubble = bubbleObj.bubble;
            _streamStarted = true;
        }
    }

    const baseUrl = (typeof API_BASE_URL !== 'undefined' && API_BASE_URL)
        ? API_BASE_URL
        : "";

    const headers = {
        "Content-Type": "application/json"
    };
    if (_shouldAddNgrokHeader(baseUrl)) headers["ngrok-skip-browser-warning"] = "true";

    if (typeof MOODLE_JWT !== 'undefined' && MOODLE_JWT) {
        headers["Authorization"] = `Bearer ${MOODLE_JWT}`;
    }

    const body = JSON.stringify({
        query: text,
        conversation_id: getSessionId(),
        course_id: typeof MOODLE_COURSE_ID !== 'undefined' ? MOODLE_COURSE_ID : 0,
        course_name: typeof MOODLE_COURSE_NAME !== 'undefined' ? MOODLE_COURSE_NAME : '',
        coaching_mode: !!window.COACHING_MODE
    });

    try {
        const res = await fetch(`${baseUrl}/api/v1/chat/stream`, {
            method: "POST",
            headers: headers,
            body: body,
            signal: currentAbortController.signal
        });

        if (!res.ok) {
            if (res.status === 429) {
                throw new Error("RATE_LIMIT");
            }
            throw new Error(`Server returned ${res.status}`);
        }

        // ── Init SSE reader ──
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        contentDiv = null;
        bubble = null;
        _streamStarted = false;
        _targetText = "";
        _displayedText = "";
        _streamActive = true;
        _finalized = false;
        _streamFailed = false;
        _receivedDone = false;
        _suggestCoaching = null;  // backend auto-hook signal (set in done event)
        _coachingTopic = null;     // topic name when the offer was streak-triggered
        _coachingDone = false;     // backend signal: Socratic loop wrapped up (set in done event)

        function smoothStreamWorker() {
            // Superseded by a newer send() (e.g. auto-retry)? Stop dead — do not
            // touch the DOM. Prevents the truncated stream from rendering its
            // partial answer into a bubble while the retry renders the full one.
            if (_myGen !== _streamGeneration) return;

            if (!_streamStarted) {
                if (_streamActive) setTimeout(smoothStreamWorker, 20);
                return;
            }

            if (_displayedText.length < _targetText.length) {
                const remaining = _targetText.length - _displayedText.length;
                // Reveal chunk by chunk smoothly (capped so burst/cache chunks still animate)
                const chunkSize = Math.min(14, Math.max(2, Math.ceil(remaining / 12)));
                _displayedText += _targetText.substring(_displayedText.length, _displayedText.length + chunkSize);

                // Add inline cursor BEFORE parsing markdown so it stays inside paragraph blocks <p>
                const renderText = _displayedText + '<span class="streaming-cursor-inline" aria-hidden="true">✦</span>';

                contentDiv.innerHTML = renderMarkdownSafe(renderText);
                if (messages) messages.scrollTop = messages.scrollHeight;
            }

            if (_streamActive || _displayedText.length < _targetText.length) {
                setTimeout(smoothStreamWorker, 20); // Fast but smooth 20ms frame
            } else if (!_finalized) {
                _finalized = true;
                // If stream ended without done event, this is a truncation (MiMo/ngrok drop) — do not render partial as success.
                const finalText = _receivedDone ? (_targetText || (_streamFailed ? "" : "Hmm, jawabanku barusan nggak kekirim nih, kayaknya ada gangguan sebentar. Coba ketik ulang pertanyaannya dengan kalimat yang agak beda ya 🙏")) : (_streamFailed ? _targetText : "");
                if (!_receivedDone && !_streamFailed) return;
                finalizeStreamBubble(contentDiv, bubble, finalText);
                if (_streamFailed) return;
                // Auto-hook: after the answer lands, offer coaching. Backend
                // signal (_suggestCoaching) is authoritative when present
                // (semantic affinity OR topic-streak); regex _looksReflective is
                // the fallback when it's absent. _coachingTopic words the offer
                // around the streak topic when the streak triggered it.
                maybeOfferCoaching(text, _suggestCoaching, _coachingTopic);
                maybeOfferBackToMentoring(_coachingDone);
                // Pending-response popup: if the chatbox was closed BEFORE the
                // answer finished streaming, show the answer as a popup above
                // the FAB. This is the "user walked away while Ava was typing"
                // case — they come back, FAB is pulsing fast, popup shows the
                // answer preview, click → opens chatbox to full answer.
                // Skip the empty-answer fallback (no point popping up an error).
                if (_targetText && _isChatboxHidden()) {
                    showPendingPopup(finalText);
                }
            }
        }

        smoothStreamWorker();

        let currentEventType = "";
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });

            const lines = buffer.split("\n");
            buffer = lines.pop() || "";

            for (const line of lines) {
                if (line.startsWith("event: ")) {
                    currentEventType = line.substring(7).trim();
                    continue;
                }

                if (line.startsWith("data: ")) {
                    const jsonStr = line.substring(6);

                    try {
                        const parsed = JSON.parse(jsonStr);

                        if (currentEventType === "resolved") {
                            // Biarkan UI natural, tidak perlu me-replace chat user dengan rewrite dari AI
                            currentEventType = "";
                            continue;
                        }

                        if (currentEventType === "done") {
                            _receivedDone = true;
                            if (parsed.suggest_coaching !== undefined) _suggestCoaching = parsed.suggest_coaching;
                            if (parsed.coaching_topic !== undefined) _coachingTopic = parsed.coaching_topic;
                            if (parsed.coaching_done !== undefined) _coachingDone = parsed.coaching_done;
                            if (parsed.ban_remaining_seconds) {
                                removeTyping();
                                renderBanCountdown(parsed.ban_remaining_seconds);
                                _streamActive = false;
                                currentEventType = "";
                                continue;
                            }
                            startStreamBubble();
                            _streamActive = false;
                            currentEventType = "";
                            continue;
                        }

                        if (currentEventType === "banned") {
                            // Server sent a dedicated banned event before done
                            removeTyping();
                            if (parsed.ban_remaining_seconds) {
                                renderBanCountdown(parsed.ban_remaining_seconds);
                            }
                            currentEventType = "";
                            continue;
                        }

                        if (currentEventType === "error") {
                            startStreamBubble();
                            _streamFailed = true;
                            _streamActive = false;
                            showStreamRetryStatus(streamWrap, () => send(text, { skipBubble: true }));
                            currentEventType = "";
                            continue;
                        }

                        if (parsed.token !== undefined) {
                            startStreamBubble();
                            _targetText += parsed.token;
                        }

                    } catch (parseErr) {
                        console.warn("SSE parse error:", parseErr, jsonStr);
                    }

                    currentEventType = "";
                    continue;
                }

                if (line.trim() === "") {
                    currentEventType = "";
                }
            }
        }

        // Guard: reader closed without done -> truncation (OpenRouter/MiMo drop). Auto 1x retry else Retry button.
        if (!_receivedDone && !_streamFailed) {
            _streamFailed = true;
            _streamActive = false;
            removeTyping();
            if (!_streamStarted) startStreamBubble();

            if (!opts._autoRetry) {
                console.warn("Stream truncated without done event — auto-retrying once");
                // Tear the truncated attempt down completely BEFORE retrying so
                // nothing from it can render. Bumping _streamGeneration (via the
                // next send()) already neuters this worker; we also drop the
                // bubble and reset the shared display state defensively.
                _streamActive = false;
                _targetText = "";
                _displayedText = "";
                if (streamWrap && streamWrap.isConnected) streamWrap.remove();
                isStreaming = false;
                setSendButtonState(false);
                currentAbortController = null;
                setTimeout(() => send(text, { skipBubble: true, _autoRetry: true }), 600);
                return;
            }

            // Finalize partial as failed so cursor disappears, but keep text for context
            if (bubble && contentDiv && _targetText && !_finalized) {
                _finalized = true;
                finalizeStreamBubble(contentDiv, bubble, _targetText);
            }
            showStreamRetryStatus(streamWrap, () => send(text, { skipBubble: true }));
            return;
        }
        // Signal stream logic is finished receiving
        _streamActive = false;

    } catch (err) {
        _streamActive = false; // Ensure stream is flagged as inactive
        if (err.name === 'AbortError' && !_streamFailed) {
            console.log("Request cancelled by user.");
            removeTyping();
            return;
        }
        // Auto 1x retry on transient network errors before showing Retry button
        const isTransient = err.name !== 'AbortError' && err.message !== 'RATE_LIMIT' && !opts._autoRetry;
        if (isTransient) {
            console.warn("Transient stream error — auto-retrying once:", err.message);
            removeTyping();
            _streamActive = false;
            _targetText = "";
            _displayedText = "";
            if (streamWrap && streamWrap.isConnected) streamWrap.remove();
            isStreaming = false;
            setSendButtonState(false);
            currentAbortController = null;
            setTimeout(() => send(text, { skipBubble: true, _autoRetry: true }), 600);
            return;
        }
        console.error("Stream Error:", err);

        if (err.message === "RATE_LIMIT") {
            removeTyping();
            addMessage("⏳ Sabar dulu ya! Kamu udah ngelebihin batas 20 chat per menit. Tunggu sebentar lagi baru tanya lagi. 😊", "ai");
            return;
        }

        removeTyping();
        if (!_streamStarted) {
            startStreamBubble();
        }
        _streamFailed = true;
        _streamActive = false;
        if (bubble && contentDiv && !_targetText) {
            finalizeStreamBubble(contentDiv, bubble, "");
        }
        showStreamRetryStatus(streamWrap, () => send(text, { skipBubble: true }));
    } finally {
        isStreaming = false;
        setSendButtonState(false);
        currentAbortController = null;
    }
}

// ============================================================
// FALLBACK: Client-side simulated streaming (when SSE fails)
// ============================================================
function streamMessageFallback(fullText, type) {
    removeWelcome();
    const wrap = document.createElement("div");
    wrap.className = `msg ${type}`;

    const bubble = document.createElement("div");
    bubble.className = `bubble ${type}`;

    const contentDiv = document.createElement("div");
    contentDiv.className = "content";

    bubble.appendChild(contentDiv);
    wrap.appendChild(bubble);
    messages.appendChild(wrap);

    let currentText = "";
    let i = 0;

    const speed = Math.max(10, Math.min(30, 2000 / fullText.length));

    function typeChar() {
        if (i < fullText.length) {
            const chunkSize = Math.max(1, Math.floor(fullText.length / 100));
            currentText += fullText.substring(i, i + chunkSize);
            i += chunkSize;

            const renderText = currentText + '<span class="streaming-cursor-inline" aria-hidden="true">✦</span>';
            contentDiv.innerHTML = renderMarkdownSafe(renderText);
            setTimeout(typeChar, speed);
        } else {
            finalizeStreamBubble(contentDiv, bubble, fullText);
        }
    }

    typeChar();
    return wrap;
}

function addAIResponse(text) {
    streamMessageFallback(text, "ai");
}

function handleKey(e) {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!isStreaming) {
            handleSendClick();
        }
    }
}

// Auto resize textarea
const promptNode = document.getElementById("prompt");
if (promptNode) {
    promptNode.addEventListener("input", function () {
        this.style.height = "auto";
        this.style.height = (this.scrollHeight) + "px";
    });
}



// ============================================================
// WELCOME LAUNCHER — Badge "1" + Greeting Bubble + 3 KB Chips
// Shown after 1s delay on page load when Redis chat history is empty.
// ============================================================
(function initWelcomeLauncher() {
    const enterTs = Date.now();
    const launcher = document.getElementById("ava-launcher");
    const closeBtn = document.getElementById("ava-launcher-close");
    const bubbleEl = document.getElementById("ava-launcher-bubble");
    const textEl = document.getElementById("ava-launcher-text");
    const chipsEl = document.getElementById("ava-launcher-chips");
    const fab = document.getElementById("chat-toggle");

    if (!launcher || !bubbleEl || !textEl || !chipsEl || !fab) return;

    function openFromLauncher() {
        if (_quizLockActive) return;
        hideWelcomeLauncher(true);
        hideChatBadge();
        if (_isChatboxHidden()) toggleChat();
        if (textarea) textarea.focus();
    }

    if (closeBtn) {
        closeBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            if (_quizLockActive) {
                _quizBubbleDismissed = true;
            }
            hideWelcomeLauncher(false);
        });
    }

    bubbleEl.addEventListener("click", openFromLauncher);
    bubbleEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openFromLauncher();
        }
    });

    function _shuffle(arr) {
        const a = arr.slice();
        for (let i = a.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            const tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
        return a;
    }

    function _truncateChip(str, maxLen) {
        const s = String(str || "").trim();
        return s.length > maxLen ? s.slice(0, maxLen - 3).trimEnd() + "..." : s;
    }

    async function fetchWelcomeTopics() {
        const baseUrl = (typeof API_BASE_URL !== "undefined" && API_BASE_URL) ? API_BASE_URL : "";
        const headers = {};
        if (_shouldAddNgrokHeader(baseUrl)) headers["ngrok-skip-browser-warning"] = "true";
        if (typeof MOODLE_JWT !== "undefined" && MOODLE_JWT) {
            headers["Authorization"] = `Bearer ${MOODLE_JWT}`;
        }

        const items = [];
        try {
            const res = await fetch(`${baseUrl}/api/v1/chat/sections`, { method: "GET", headers });
            if (res.ok) {
                const data = await res.json();
                const h2List = (data && Array.isArray(data.h2_topics)) ? data.h2_topics : [];
                for (const h2 of h2List) {
                    if (h2 && !items.includes(h2)) items.push(h2);
                }
                if (!items.length) {
                    const sections = (data && data.sections) || {};
                    for (const sec of Object.keys(sections)) {
                        for (const it of (sections[sec] || [])) {
                            if (it && !items.includes(it)) items.push(it);
                        }
                    }
                    if (!items.length) {
                        for (const sec of Object.keys(sections)) {
                            if (sec && !items.includes(sec)) items.push(sec);
                        }
                    }
                }
            }
        } catch (e) {
            console.warn("fetchWelcomeTopics sections failed:", e);
        }

        if (!items.length) {
            try {
                const res = await fetch(`${baseUrl}/api/v1/chat/topics`, { method: "GET", headers });
                if (res.ok) {
                    const data = await res.json();
                    const list = (data && Array.isArray(data.h2_topics) && data.h2_topics.length)
                        ? data.h2_topics
                        : ((data && data.topics) || []);
                    for (const t of list) {
                        if (t && !items.includes(t)) items.push(t);
                    }
                }
            } catch (e) {
                console.warn("fetchWelcomeTopics topics fallback failed:", e);
            }
        }

        return _shuffle(items).slice(0, 3);
    }

    if (_quizLockActive) return;

    Promise.all([loadHistory(), fetchWelcomeTopics()]).then(([histRes, topics]) => {
        if (!histRes || histRes.hasHistory || histRes.banned || histRes.quizLocked || _quizLockActive) return;

        const elapsed = Date.now() - enterTs;
        const waitMs = Math.max(0, 1000 - elapsed);

        setTimeout(() => {
            if (!_isChatboxHidden() || _banActive || _quizLockActive) return;

            const nama = (typeof MOODLE_USER_NAME !== "undefined" && MOODLE_USER_NAME)
                ? MOODLE_USER_NAME.split(" ")[0]
                : "A-Team";

            textEl.textContent = `\uD83D\uDC4B Hi, ${nama}. Aku Ai Trainer, mau refresh pengetahuan atau brainstorming strategi hari ini?`;

            chipsEl.innerHTML = "";
            (topics || []).slice(0, 3).forEach((topic) => {
                const btn = document.createElement("button");
                btn.type = "button";
                btn.className = "ava-launcher-chip";
                btn.textContent = _truncateChip(topic, 35);
                btn.title = topic;
                btn.addEventListener("click", () => {
                    hideWelcomeLauncher(true);
                    hideChatBadge();
                    if (_isChatboxHidden()) toggleChat();
                    send(`Jelaskan tentang ${topic}`);
                });
                chipsEl.appendChild(btn);
            });

            showChatBadge();
            launcher.classList.remove("fadeout");
            launcher.hidden = false;
        }, waitMs);
    });
})();

