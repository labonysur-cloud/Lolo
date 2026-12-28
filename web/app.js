(() => {
    const STORAGE_KEY_MSGS = 'lolo_chat_history_v1';
    const STORAGE_KEY_API = 'lolo_api_base_url_v1';

    const thread = document.getElementById('thread');
    const chatScroll = document.getElementById('chat-scroll');
    const welcomeState = document.getElementById('welcome-state');
    const chatInput = document.getElementById('chat-input');
    const sendBtn = document.getElementById('send-btn');
    const newChatBtn = document.getElementById('new-chat-btn');
    const clearBtn = document.getElementById('clear-btn');
    const statusDot = document.getElementById('status-dot');
    const statusText = document.getElementById('status-text');
    const modelLabel = document.getElementById('model-label');

    const sidebar = document.getElementById('sidebar');
    const sidebarBackdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('menu-btn');

    const settingsBtn = document.getElementById('settings-btn');
    const settingsModal = document.getElementById('settings-modal');
    const closeModalBtn = document.getElementById('close-modal-btn');
    const apiUrlInput = document.getElementById('api-url-input');
    const saveUrlBtn = document.getElementById('save-url-btn');
    const resetUrlBtn = document.getElementById('reset-url-btn');

    const cfg = window.LOLO_CONFIG || {};
    if (cfg.MODEL_LABEL) modelLabel.textContent = cfg.MODEL_LABEL;

    let messages = [];
    let busy = false;

    function getApiBase() {
        const stored = localStorage.getItem(STORAGE_KEY_API);
        const raw = (stored !== null ? stored : (cfg.API_BASE_URL || '')).trim();
        return raw.replace(/\/+$/, '');
    }

    function apiEndpoint(path) {
        const base = getApiBase();
        return base ? `${base}${path}` : path;
    }

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function renderSafeMarkdown(text) {
        return escapeHtml(text)
            .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
            .replace(/`([^`]+)`/g, '<code>$1</code>')
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/^\s*[-•]\s+/g, '&bull; ')
            .replace(/\n\s*[-•]\s+/g, '<br>&bull; ')
            .replace(/\n/g, '<br>');
    }

    function scrollToBottom() {
        chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    function setWelcomeVisible(show) {
        if (welcomeState) {
            welcomeState.style.display = show ? 'flex' : 'none';
        }
    }

    function appendMessageDom(msg) {
        setWelcomeVisible(false);
        const row = document.createElement('div');
        row.className = `msg-row ${msg.role === 'user' ? 'user' : 'assistant'}`;

        if (msg.role !== 'user') {
            const avatar = document.createElement('img');
            avatar.src = 'assets/lolo-icon.png';
            avatar.alt = 'Lolo';
            avatar.className = 'msg-avatar';
            row.appendChild(avatar);
        }

        const body = document.createElement('div');
        body.className = 'msg-body';

        const bubble = document.createElement('div');
        bubble.className = 'msg-bubble';
        if (msg.role === 'user') {
            bubble.textContent = msg.content;
        } else {
            bubble.innerHTML = renderSafeMarkdown(msg.content);
        }
        body.appendChild(bubble);

        if (msg.role !== 'user') {
            const meta = document.createElement('div');
            meta.className = 'msg-meta';

            if (Array.isArray(msg.sources)) {
                msg.sources.slice(0, 3).forEach((src) => {
                    if (!src || !src.title) return;
                    const chip = document.createElement('span');
                    chip.className = 'source-chip';
                    chip.textContent = src.title;
                    meta.appendChild(chip);
                });
            }

            const copyBtn = document.createElement('button');
            copyBtn.type = 'button';
            copyBtn.className = 'copy-btn';
            copyBtn.textContent = 'Copy';
            copyBtn.addEventListener('click', () => {
                navigator.clipboard?.writeText(msg.content).then(() => {
                    copyBtn.textContent = 'Copied';
                    setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1400);
                }).catch(() => {});
            });
            meta.appendChild(copyBtn);
            body.appendChild(meta);
        }

        row.appendChild(body);
        thread.appendChild(row);
        scrollToBottom();
    }

    function appendTyping() {
        setWelcomeVisible(false);
        const row = document.createElement('div');
        row.id = 'typing-row';
        row.className = 'msg-row assistant';
        row.innerHTML =
            '<img src="assets/lolo-icon.png" alt="Lolo" class="msg-avatar">' +
            '<div class="msg-body"><div class="typing-dots"><span></span><span></span><span></span></div></div>';
        thread.appendChild(row);
        scrollToBottom();
    }

    function removeTyping() {
        document.getElementById('typing-row')?.remove();
    }

    function saveHistory() {
        try {
            localStorage.setItem(STORAGE_KEY_MSGS, JSON.stringify(messages.slice(-40)));
        } catch (_) {}
    }

    function loadHistory() {
        try {
            const saved = JSON.parse(localStorage.getItem(STORAGE_KEY_MSGS) || '[]');
            if (Array.isArray(saved) && saved.length > 0) {
                messages = saved;
                messages.forEach(appendMessageDom);
            }
        } catch (_) {}
    }

    function resetChat() {
        messages = [];
        saveHistory();
        thread.querySelectorAll('.msg-row').forEach((el) => el.remove());
        setWelcomeVisible(true);
        closeSidebar();
    }

    async function checkHealth() {
        statusDot.className = 'status-dot';
        statusText.textContent = 'Checking backend...';
        try {
            const res = await fetch(apiEndpoint('/health'), { method: 'GET' });
            if (!res.ok) throw new Error('Health check failed');
            const data = await res.json();
            if (data.mode === 'hybrid_sillyrag_transformer' || data.mode === 'live_transformer') {
                statusDot.className = 'status-dot online';
                statusText.textContent = 'Live: SillyLM + SillyRAG';
            } else {
                statusDot.className = 'status-dot rag';
                statusText.textContent = 'Preview: SillyRAG mode';
            }
        } catch (_) {
            statusDot.className = 'status-dot offline';
            statusText.textContent = 'Backend unreachable';
        }
    }

    async function sendMessage(overrideText) {
        if (busy) return;
        const text = (overrideText !== undefined ? overrideText : chatInput.value).trim();
        if (!text) return;

        busy = true;
        sendBtn.disabled = true;
        chatInput.value = '';
        autoResize();
        closeSidebar();

        const userMsg = { role: 'user', content: text };
        messages.push(userMsg);
        appendMessageDom(userMsg);
        saveHistory();
        appendTyping();

        try {
            const res = await fetch(apiEndpoint('/api/chat'), {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    messages: messages.slice(-10).map((m) => ({ role: m.role, content: m.content })),
                }),
            });

            if (!res.ok) {
                throw new Error(`HTTP ${res.status}`);
            }

            const data = await res.json();
            const replyText = data?.choices?.[0]?.message?.content || 'No response received from backend.';
            const assistantMsg = {
                role: 'assistant',
                content: replyText,
                sources: Array.isArray(data?.sources) ? data.sources : [],
            };
            removeTyping();
            messages.push(assistantMsg);
            appendMessageDom(assistantMsg);
            saveHistory();
        } catch (err) {
            removeTyping();
            const base = getApiBase() || window.location.origin;
            const errMsg = {
                role: 'assistant',
                content: `Could not reach backend at \`${base}/api/chat\`. Start \`python scripts/serve.py\` locally or configure your Hugging Face Space URL in Endpoint settings.`,
                sources: [],
            };
            messages.push(errMsg);
            appendMessageDom(errMsg);
            saveHistory();
        } finally {
            busy = false;
            sendBtn.disabled = false;
            chatInput.focus();
        }
    }

    function autoResize() {
        chatInput.style.height = 'auto';
        chatInput.style.height = `${Math.min(chatInput.scrollHeight, 150)}px`;
    }

    function closeSidebar() {
        sidebar.classList.remove('open');
        sidebarBackdrop.classList.remove('open');
    }

    chatInput.addEventListener('input', autoResize);
    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    sendBtn.addEventListener('click', () => sendMessage());
    newChatBtn.addEventListener('click', resetChat);
    clearBtn.addEventListener('click', resetChat);

    document.querySelectorAll('[data-prompt]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const p = btn.getAttribute('data-prompt');
            if (p) sendMessage(p);
        });
    });

    menuBtn.addEventListener('click', () => {
        sidebar.classList.toggle('open');
        sidebarBackdrop.classList.toggle('open');
    });
    sidebarBackdrop.addEventListener('click', closeSidebar);

    settingsBtn.addEventListener('click', () => {
        apiUrlInput.value = getApiBase();
        settingsModal.classList.remove('hidden');
    });
    closeModalBtn.addEventListener('click', () => settingsModal.classList.add('hidden'));
    settingsModal.addEventListener('click', (e) => {
        if (e.target === settingsModal) settingsModal.classList.add('hidden');
    });
    saveUrlBtn.addEventListener('click', () => {
        localStorage.setItem(STORAGE_KEY_API, apiUrlInput.value.trim());
        settingsModal.classList.add('hidden');
        checkHealth();
    });
    resetUrlBtn.addEventListener('click', () => {
        localStorage.removeItem(STORAGE_KEY_API);
        apiUrlInput.value = cfg.API_BASE_URL || '';
        settingsModal.classList.add('hidden');
        checkHealth();
    });

    loadHistory();
    checkHealth();
})();
