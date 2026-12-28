(() => {
    const STORAGE_KEY_MSGS = 'lolo_chat_history_v2';
    const STORAGE_KEY_API = 'lolo_api_base_url_v1';
    const STORAGE_KEY_LANG = 'lolo_ui_lang_v1';
    const STORAGE_KEY_THEME = 'lolo_ui_theme_v1';

    const I18N = {
        en: {
            brandSub: 'SillyLM + SillyRAG',
            newChat: 'New chat',
            quickPrompts: 'Quick Prompts',
            sidebarNote: 'Lolo only knows about Labony Sur and basic greetings. If she does not know something, she will tell you honestly (•‿•)',
            endpoint: 'Endpoint',
            clear: 'Clear',
            welcomeTitle: 'Hi, I am Lolo',
            welcomeDesc: 'I am a small personal AI built from scratch for Labony Sur. I know about her education, research papers, projects, website, skills, and favorite things, plus simple greetings like hi, hello, thanks, and bye. I do not know general world trivia, and if I cannot answer something, I will let you know politely.',
            placeholder: 'Say hi or ask about Labony...',
            composerHint: 'Built from scratch with zero external APIs or pretrained models. Ask in English, Banglish, or Bangla (•‿•)',
            modalTitle: 'Backend Endpoint',
            modalDesc: 'Leave blank for same-origin local serving (scripts/serve.py), or paste your deployed Hugging Face Space URL.',
            apiLabel: 'API Base URL',
            useDefault: 'Use Default',
            saveCheck: 'Save & Check',
            copy: 'Copy',
            copied: 'Copied',
            statusChecking: 'Checking backend...',
            statusLive: 'Online: SillyLM + SillyRAG',
            statusRag: 'Online: SillyRAG mode',
            statusOffline: 'Backend offline',
            errReach: 'Sorry, I could not reach the backend right now (｡•́︿•̀｡) Start scripts/serve.py locally or set your endpoint URL.',
            capabilities: [
                'About Labony',
                'Projects & Work',
                'Research Papers',
                'Basic Greetings',
                'Honest Abstention',
            ],
            prompts: [
                { label: 'Who is Labony Sur?', q: 'Who is Labony Sur?' },
                { label: 'BanglaVoice paper', q: 'Tell me about BanglaVoice and its DOI.' },
                { label: 'BGLC-KG thesis', q: 'What is the BGLC-KG thesis AUROC?' },
                { label: 'All projects list', q: 'What projects has Labony built?' },
                { label: 'Education & CGPA', q: 'Where does Labony study and what is her CGPA?' },
                { label: 'What can you do?', q: 'What can you do?' },
            ],
            suggestions: [
                { title: 'About Labony', sub: 'Education, CGPA, skills, and interests', q: 'Who is Labony Sur?' },
                { title: 'Research Papers', sub: 'BanglaVoice, OSDR, and BGLC-KG thesis', q: 'Tell me about her published paper and her thesis' },
                { title: 'Projects & Code', sub: 'Kotha, LC25000, Tingo-Bingo, Scribbleee', q: 'What projects has Labony built?' },
                { title: 'Say Hello', sub: 'Try a simple greeting or ask what Lolo can do', q: 'What can you do?' },
            ],
        },
        bn: {
            brandSub: 'SillyLM + SillyRAG',
            newChat: 'নতুন চ্যাট',
            quickPrompts: 'দ্রুত প্রশ্ন',
            sidebarNote: 'লোলো শুধু লাবণ্য শূর সম্পর্কে আর সাধারণ শুভেচ্ছা বিনিময় জানে। কোনো কিছু না জানলে সে ভদ্রভাবে বলে দেবে (•‿•)',
            endpoint: 'সার্ভার',
            clear: 'মুছে ফেলুন',
            welcomeTitle: 'হ্যালো, আমি লোলো',
            welcomeDesc: 'আমি লাবণ্য শূরের জন্য একেবারে শূন্য থেকে বানানো একটি ছোট্ট ব্যক্তিগত এআই। আমি ওর পড়াশোনা, রিসার্চ পেপার, প্রজেক্ট, ওয়েবসাইট, স্কিল আর পছন্দের জিনিস সম্পর্কে জানি। পাশাপাশি হাই, হ্যালো, ধন্যবাদ বা বাই এর মতো সাধারণ কথাবার্তা বলতে পারি। কোনো প্রশ্ন না জানলে আমি ভদ্রভাবে জানিয়ে দিই।',
            placeholder: 'হাই বলো অথবা লাবণ্য সম্পর্কে জিজ্ঞাসা করো...',
            composerHint: 'কোনো বাহ্যিক API বা pretrained model ছাড়াই তৈরি। ইংরেজি, বাংলিশ অথবা বাংলায় লিখতে পারো (•‿•)',
            modalTitle: 'ব্যাকএন্ড লিংক',
            modalDesc: 'লোকালে চালানোর জন্য খালি রাখো (scripts/serve.py), অথবা Hugging Face Space এর URL বসাও।',
            apiLabel: 'API Base URL',
            useDefault: 'ডিফল্ট',
            saveCheck: 'সংরক্ষণ করুন',
            copy: 'কপি',
            copied: 'কপি হয়েছে',
            statusChecking: 'ব্যাকএন্ড চেক হচ্ছে...',
            statusLive: 'অনলাইন: SillyLM + SillyRAG',
            statusRag: 'অনলাইন: SillyRAG মোড',
            statusOffline: 'ব্যাকএন্ড পাওয়া যায়নি',
            errReach: 'দুঃখিত, এই মুহূর্তে ব্যাকএন্ডের সাথে যোগাযোগ করা যায়নি (｡•́︿•̀｡) scripts/serve.py চালু করো অথবা Endpoint সেট করো।',
            capabilities: [
                'লাবণ্য সম্পর্কে',
                'প্রজেক্ট ও কাজ',
                'রিসার্চ পেপার',
                'সাধারণ কথাবার্তা',
                'না জানলে স্বীকার করে',
            ],
            prompts: [
                { label: 'লাবণ্য শূর কে?', q: 'লাবণ্য শূর কে?' },
                { label: 'লাবণ্যের পড়াশোনা', q: 'লাবণ্য কী নিয়ে পড়াশোনা করে?' },
                { label: 'লাবণ্যের CGPA কত?', q: 'লাবণ্যের CGPA কত?' },
                { label: 'সব প্রজেক্টের তালিকা', q: 'লাবণ্যের কী কী প্রজেক্ট আছে?' },
                { label: 'প্রিয় পানীয় কী?', q: 'লাবণ্যের প্রিয় পানীয় কী?' },
                { label: 'তুমি কী করতে পারো?', q: 'তুমি কী করতে পারো?' },
            ],
            suggestions: [
                { title: 'লাবণ্য সম্পর্কে', sub: 'পড়াশোনা, CGPA এবং পছন্দের বিষয়', q: 'লাবণ্য কী নিয়ে পড়াশোনা করে?' },
                { title: 'রিসার্চ ও থিসিস', sub: 'BanglaVoice পেপার এবং BGLC-KG থিসিস', q: 'Tell me about her published paper and her thesis' },
                { title: 'প্রজেক্ট তালিকা', sub: 'লাবণ্যের নথিভুক্ত সব প্রজেক্ট দেখো', q: 'লাবণ্যের কী কী প্রজেক্ট আছে?' },
                { title: 'হ্যালো বলো', sub: 'সাধারণ শুভেচ্ছা অথবা লোলোর কাজ জানো', q: 'তুমি কী করতে পারো?' },
            ],
        },
    };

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
    const promptList = document.getElementById('prompt-list');
    const capabilityRow = document.getElementById('capability-row');
    const suggestionGrid = document.getElementById('suggestion-grid');

    const sidebar = document.getElementById('sidebar');
    const sidebarBackdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('menu-btn');

    const settingsBtn = document.getElementById('settings-btn');
    const themeToggleBtn = document.getElementById('theme-toggle-btn');
    const settingsModal = document.getElementById('settings-modal');
    const closeModalBtn = document.getElementById('close-modal-btn');
    const apiUrlInput = document.getElementById('api-url-input');
    const saveUrlBtn = document.getElementById('save-url-btn');
    const resetUrlBtn = document.getElementById('reset-url-btn');

    const cfg = window.LOLO_CONFIG || {};
    if (cfg.MODEL_LABEL) modelLabel.textContent = cfg.MODEL_LABEL;

    let currentLang = localStorage.getItem(STORAGE_KEY_LANG) === 'bn' ? 'bn' : 'en';
    let currentTheme = localStorage.getItem(STORAGE_KEY_THEME) === 'light' ? 'light' : 'dark';
    let lastHealthState = 'checking';
    let messages = [];
    let busy = false;

    function applyTheme(theme) {
        currentTheme = theme === 'light' ? 'light' : 'dark';
        localStorage.setItem(STORAGE_KEY_THEME, currentTheme);
        document.documentElement.setAttribute('data-theme', currentTheme);
    }

    function t(key) {
        return I18N[currentLang][key];
    }

    function updateStatusText() {
        if (lastHealthState === 'live') {
            statusDot.className = 'status-dot online';
            statusText.textContent = t('statusLive');
        } else if (lastHealthState === 'rag') {
            statusDot.className = 'status-dot rag';
            statusText.textContent = t('statusRag');
        } else if (lastHealthState === 'offline') {
            statusDot.className = 'status-dot offline';
            statusText.textContent = t('statusOffline');
        } else {
            statusDot.className = 'status-dot';
            statusText.textContent = t('statusChecking');
        }
    }

    function applyLanguage(lang) {
        currentLang = lang === 'bn' ? 'bn' : 'en';
        localStorage.setItem(STORAGE_KEY_LANG, currentLang);
        document.documentElement.lang = currentLang;

        if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', () => {
            applyTheme(currentTheme === 'dark' ? 'light' : 'dark');
        });
    }

    document.querySelectorAll('.lang-btn').forEach((btn) => {
            btn.classList.toggle('active', btn.getAttribute('data-lang') === currentLang);
        });

        document.querySelectorAll('[data-i18n]').forEach((el) => {
            const key = el.getAttribute('data-i18n');
            if (key && I18N[currentLang][key] !== undefined) {
                el.textContent = I18N[currentLang][key];
            }
        });

        chatInput.placeholder = t('placeholder');

        // Rebuild capability pills
        capabilityRow.innerHTML = '';
        I18N[currentLang].capabilities.forEach((label) => {
            const pill = document.createElement('span');
            pill.className = 'cap-pill';
            pill.textContent = label;
            capabilityRow.appendChild(pill);
        });

        // Rebuild sidebar prompts
        promptList.innerHTML = '';
        I18N[currentLang].prompts.forEach((item) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'prompt-item';
            btn.textContent = item.label;
            btn.addEventListener('click', () => sendMessage(item.q));
            promptList.appendChild(btn);
        });

        // Rebuild welcome suggestion cards
        suggestionGrid.innerHTML = '';
        I18N[currentLang].suggestions.forEach((item) => {
            const card = document.createElement('button');
            card.type = 'button';
            card.className = 'suggestion-card';
            const strong = document.createElement('strong');
            strong.textContent = item.title;
            const span = document.createElement('span');
            span.textContent = item.sub;
            card.appendChild(strong);
            card.appendChild(span);
            card.addEventListener('click', () => sendMessage(item.q));
            suggestionGrid.appendChild(card);
        });

        // Update existing Copy button labels
        document.querySelectorAll('.copy-btn').forEach((btn) => {
            if (btn.textContent !== I18N.en.copied && btn.textContent !== I18N.bn.copied) {
                btn.textContent = t('copy');
            }
        });

        updateStatusText();
    }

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
            copyBtn.textContent = t('copy');
            copyBtn.addEventListener('click', () => {
                navigator.clipboard?.writeText(msg.content).then(() => {
                    copyBtn.textContent = t('copied');
                    setTimeout(() => { copyBtn.textContent = t('copy'); }, 1400);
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
        lastHealthState = 'checking';
        updateStatusText();
        try {
            const res = await fetch(apiEndpoint('/health'), { method: 'GET' });
            if (!res.ok) throw new Error('Health check failed');
            const data = await res.json();
            if (data.mode === 'hybrid_sillyrag_transformer' || data.mode === 'live_transformer') {
                lastHealthState = 'live';
            } else {
                lastHealthState = 'rag';
            }
        } catch (_) {
            lastHealthState = 'offline';
        }
        updateStatusText();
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
            const replyText = data?.choices?.[0]?.message?.content || 'No response received.';
            const assistantMsg = {
                role: 'assistant',
                content: replyText,
                sources: Array.isArray(data?.sources) ? data.sources : [],
            };
            removeTyping();
            messages.push(assistantMsg);
            appendMessageDom(assistantMsg);
            saveHistory();
        } catch (_) {
            removeTyping();
            const errMsg = {
                role: 'assistant',
                content: t('errReach'),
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

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', () => {
            applyTheme(currentTheme === 'dark' ? 'light' : 'dark');
        });
    }

    document.querySelectorAll('.lang-btn').forEach((btn) => {
        btn.addEventListener('click', () => applyLanguage(btn.getAttribute('data-lang')));
    });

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

    applyTheme(currentTheme);
    applyLanguage(currentLang);
    loadHistory();
    checkHealth();
})();
