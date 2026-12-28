(() => {
    const STORAGE_KEY_MSGS = 'lolo_chat_history_v2';
    const STORAGE_KEY_LANG = 'lolo_ui_lang_v1';
    const STORAGE_KEY_THEME = 'lolo_ui_theme_v1';

    const I18N = {
        en: {
            tabChat: 'Chat',
            tabAbout: 'About Lolo',
            newChat: 'New chat',
            quickPrompts: 'Quick Prompts',
            welcomeTitle: 'Hi, I am Lolo',
            welcomeDesc: 'I am a small personal AI built from scratch for Labony Sur. I know about her education, research papers, projects, website, skills, and favorite things, plus simple greetings like hi, hello, thanks, and bye. I do not know general world trivia, and if I cannot answer something, I will let you know politely.',
            exploreModelLink: 'Explore architecture, verified metrics, limitations, and roadmap',
            placeholder: 'Say hi or ask about Labony...',
            composerHint: 'made by Labony Sur',
            copy: 'Copy',
            copied: 'Copied',
            errReach: 'Sorry, I could not reach the backend right now. Please try again in a moment.',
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
            about: {
                kicker: 'Model Overview / Zero-API Architecture',
                title: 'Lolo: A Small Personal AI Built From Scratch',
                lead: 'Lolo is not a wrapper around an external LLM API. Every core layer, from the UTF-8 Byte-Level BPE tokenizer and the 11.02M-parameter causal Transformer (SillyLM) to the sparse-plus-graph retrieval engine (SillyRAG v1.0), was implemented, trained from random initialization, evaluated, and deployed for free by Labony Sur.',
                ctaChat: 'Start chatting',
                ctaGithub: 'GitHub Source',
                ctaHf: 'Hugging Face Model',
                ctaPortfolio: 'Portfolio',
                secObjTitle: 'Objectives & Motivation',
                secObjSub: 'Why build a small custom language model instead of calling a hosted API.',
                objectives: [
                    {
                        num: '01',
                        title: 'Understand Every Layer',
                        body: 'Build tokenization, Rotary Positional Embeddings, Grouped-Query Attention, SwiGLU, KV caching, and backpropagation directly in PyTorch so nothing stays hidden behind a black box.',
                    },
                    {
                        num: '02',
                        title: 'Zero External LLM APIs',
                        body: 'No OpenAI, Gemini, or pretrained model weights are loaded anywhere in the inference pipeline. Weights are hosted publicly and served on free-tier infrastructure.',
                    },
                    {
                        num: '03',
                        title: 'Honest, Grounded Answers',
                        body: 'Pair a focused small model with explicit retrieval and guardrails so verified portfolio facts stay accurate, private credentials stay protected, and unknown questions get honest abstention.',
                    },
                ],
                secArchTitle: 'End-to-End System Architecture',
                secArchSub: 'Three cleanly separated layers running completely on free-tier services with stateless privacy.',
                archNodes: [
                    { step: 'STEP 01', title: 'Browser UI (Cloudflare Workers)', desc: 'Monochrome light/dark chat interface with EN/Bangla toggle. Chat history stays in each visitor browser localStorage.' },
                    { step: 'STEP 02', title: 'Backend API (Hugging Face Space)', desc: 'Gradio and FastAPI server exposing /health and /api/chat on CPU. Stateless design saves zero visitor messages.' },
                    { step: 'STEP 03', title: 'LoloEngine Routing', desc: 'Handles greetings, private session name recall, secret-leak guardrails, playful banter, and abstention checks.' },
                    { step: 'STEP 04', title: 'SillyRAG v1.0 Retrieval', desc: 'Pure-Python BM25, TF-IDF, and character 3-gram search over 73 hierarchical chunks, fused via entropy-weighted RRF.' },
                    { step: 'STEP 05', title: 'Knowledge Graph Expansion', desc: '34 subject-relation-object triplets expand relational and multi-hop portfolio queries before final re-ranking.' },
                    { step: 'STEP 06', title: 'SillyLM (11.02M Transformer)', desc: 'Custom decoder-only causal model trained from random weights generates open-ended replies with KV-cache decoding.' },
                ],
                secSpecTitle: 'Verified Technical Specifications',
                secSpecSub: 'Exact configuration verified directly from the exported model manifest and tokenizer artifacts.',
                modelCardTitle: 'SillyLM (mini preset)',
                modelSpecs: [
                    ['Total parameters', '11,015,040'],
                    ['Architecture', 'Decoder-only Transformer'],
                    ['Layers / Q / KV heads', '6 / 6 / 2 (GQA)'],
                    ['Embedding / FFN dim', '384 / 1024 (SwiGLU)'],
                    ['Context length', '512 tokens'],
                    ['Positional encoding', 'RoPE (theta 10000.0)'],
                    ['Normalization', 'RMSNorm (eps 1e-6)'],
                    ['Weight tying & KV cache', 'Enabled'],
                    ['Exported weights', '56 float16 tensors (21.01 MB)'],
                ],
                tokCardTitle: 'Custom Byte-Level BPE & Training',
                tokSpecs: [
                    ['Total vocabulary', '4,096 tokens'],
                    ['Vocab breakdown', '8 special + 256 bytes + 3,832 merges'],
                    ['Multilingual support', 'English, Bangla, Banglish (UTF-8)'],
                    ['Stage 1 pretraining', 'TinyStories + train-only domain text'],
                    ['Pretrain tokens', '21.6M train / 1.13M unseen val'],
                    ['Pretrain steps & GPU', '12,000 steps (~74 min, Tesla T4)'],
                    ['Pretrain loss', 'Train 8.35 to 1.45 / Val 2.61 to 1.56'],
                    ['Stage 2 SFT data', 'Dolly-15k + curated portfolio pairs'],
                    ['SFT result', 'Best val 3.0464 / personal 0.0403'],
                ],
                secEvalTitle: 'SillyRAG v1.0 Verified Evaluation',
                secEvalSub: 'Measured on a custom 40-query portfolio evaluation set (39 retrieval queries plus 1 secret-guard test) over 22 documents, 73 chunks, and 34 triplets.',
                kpis: [
                    { val: '1.000', lbl: 'Recall@3' },
                    { val: '0.949', lbl: 'MRR@10' },
                    { val: '0.958', lbl: 'nDCG@10' },
                    { val: '1.50 ms', lbl: 'CPU Latency' },
                    { val: '12 / 12', lbl: 'Bilingual Tests' },
                ],
                evalNote: 'Transparency note: these retrieval scores come from a small internal portfolio evaluation set, not an official external benchmark such as MIRAGE. Stage 1 pretraining used raw synthetic English stories from TinyStories alongside domain text with zero pretrained model weights.',
                secLimitTitle: 'Current Limitations',
                limits: [
                    'Small parameter budget (11.02M): designed as a focused personal assistant, not a general world-knowledge chatbot.',
                    'Knowledge scope is limited to curated portfolio records, published research, projects, and basic conversation.',
                    'Open-ended neural phrasing can still be less fluent than billion-parameter hosted models, which is why verified facts use grounded retrieval.',
                    'Free Hugging Face Spaces sleep after inactivity, so the first request after idle time may take extra seconds to wake up.',
                    'Small internal evaluation set (40 queries) means results validate the portfolio use case rather than broad NLP benchmarks.',
                ],
                secPlanTitle: 'Future Plan',
                roadmap: [
                    'Expand the bilingual (English, Bangla, Banglish) held-out evaluation benchmark with more paraphrased and hard-negative queries.',
                    'Improve multi-hop question decomposition and graph traversal for richer cross-project comparisons.',
                    'Experiment with larger clean training corpora and refined SFT curation to improve natural response variety.',
                    'Explore lightweight quantized inference and browser-side WebAssembly or WebGPU serving experiments.',
                ],
                footerNote: 'Built and maintained by Labony Sur. Open weights, transparent metrics, zero paid APIs.',
            },
        },
        bn: {
            tabChat: 'চ্যাট',
            tabAbout: 'লোলো সম্পর্কে',
            newChat: 'নতুন চ্যাট',
            quickPrompts: 'দ্রুত প্রশ্ন',
            welcomeTitle: 'হ্যালো, আমি লোলো',
            welcomeDesc: 'আমি লাবণ্য শূরের জন্য একেবারে শূন্য থেকে বানানো একটি ছোট্ট ব্যক্তিগত এআই। আমি ওর পড়াশোনা, রিসার্চ পেপার, প্রজেক্ট, ওয়েবসাইট, স্কিল আর পছন্দের জিনিস সম্পর্কে জানি। পাশাপাশি হাই, হ্যালো, ধন্যবাদ বা বাই এর মতো সাধারণ কথাবার্তা বলতে পারি। কোনো প্রশ্ন না জানলে আমি ভদ্রভাবে জানিয়ে দিই।',
            exploreModelLink: 'আর্কিটেকচার, বাস্তব মেট্রিক্স, সীমাবদ্ধতা ও ভবিষ্যৎ পরিকল্পনা দেখো',
            placeholder: 'হাই বলো অথবা লাবণ্য সম্পর্কে জিজ্ঞাসা করো...',
            composerHint: 'made by Labony Sur',
            copy: 'কপি',
            copied: 'কপি হয়েছে',
            errReach: 'দুঃখিত, এই মুহূর্তে ব্যাকএন্ডের সাথে যোগাযোগ করা যায়নি। একটু পরে আবার চেষ্টা করো।',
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
            about: {
                kicker: 'মডেল পরিচিতি / জিরো-এপিআই আর্কিটেকচার',
                title: 'লোলো: শূন্য থেকে তৈরি একটি ব্যক্তিগত এআই',
                lead: 'লোলো কোনো এক্সটার্নাল এলএলএম এপিআই র্যাপার নয়। UTF-8 বাইট-লেভেল BPE টোকেনাইজার, ১১.০২ মিলিয়ন প্যারামিটারের কজাল ট্রান্সফরমার (SillyLM), এবং স্পার্স ও গ্রাফ রিট্রিভাল ইঞ্জিন (SillyRAG v1.0) পর্যন্ত সবকিছু লাবণ্য শূর নিজে ডিজাইন, ট্রেইন, মূল্যায়ন এবং বিনামূল্যে ডিপ্লয় করেছেন।',
                ctaChat: 'চ্যাট শুরু করো',
                ctaGithub: 'GitHub সোর্স',
                ctaHf: 'Hugging Face মডেল',
                ctaPortfolio: 'পোর্টফোলিও',
                secObjTitle: 'উদ্দেশ্য ও অনুপ্রেরণা',
                secObjSub: 'হোস্টেড এপিআই ব্যবহার না করে নিজে একটি ছোট ল্যাঙ্গুয়েজ মডেল বানানোর কারণ।',
                objectives: [
                    {
                        num: '01',
                        title: 'প্রতিটি স্তর গভীরভাবে বোঝা',
                        body: 'টোকেনাইজেশন, RoPE, Grouped-Query Attention, SwiGLU, KV cache এবং ব্যাকপ্রোপাগেশন সরাসরি PyTorch-এ তৈরি করা, যাতে কিছুই ব্ল্যাক বক্স না থাকে।',
                    },
                    {
                        num: '02',
                        title: 'কোনো এক্সটার্নাল এপিআই নেই',
                        body: 'ইনফারেন্স পাইপলাইনের কোথাও OpenAI, Gemini বা কোনো প্রিট্রেইনড ওয়েট লোড করা হয়নি। মডেলের ওয়েট পাবলিক এবং ফ্রি-টিয়ার সার্ভিসে হোস্ট করা।',
                    },
                    {
                        num: '03',
                        title: 'সৎ ও তথ্যভিত্তিক উত্তর',
                        body: 'ছোট মডেলের সাথে রিট্রিভাল ও গার্ডরেইল যুক্ত করা, যাতে যাচাইকৃত তথ্য সঠিক থাকে, গোপন তথ্য সুরক্ষিত থাকে এবং অজানা প্রশ্নে ভদ্রভাবে স্বীকার করে।',
                    },
                ],
                secArchTitle: 'সম্পূর্ণ সিস্টেম আর্কিটেকচার',
                secArchSub: 'তিনটি আলাদা লেয়ারে সাজানো ফ্রি-টিয়ার ও প্রাইভেসি-বান্ধব আর্কিটেকচার।',
                archNodes: [
                    { step: 'STEP 01', title: 'ব্রাউজার ইউআই (Cloudflare Workers)', desc: 'ডার্ক/লাইট মোনোক্রোম ইন্টারফেস ও বাংলা/ইংরেজি সুইচ। চ্যাট হিস্ট্রি প্রতিটি ব্যবহারকারীর নিজের ব্রাউজারের localStorage-এ থাকে।' },
                    { step: 'STEP 02', title: 'ব্যাকএন্ড এপিআই (Hugging Face Space)', desc: 'CPU-তে Gradio ও FastAPI সার্ভার (/health ও /api/chat)। স্টেটলেস ডিজাইন হওয়ায় কোনো মেসেজ সার্ভারে সেভ হয় না।' },
                    { step: 'STEP 03', title: 'LoloEngine রাউটিং', desc: 'শুভেচ্ছা, সেশনের নাম মনে রাখা, সিক্রেট গার্ডরেইল, মজার উত্তর এবং না-জানা প্রশ্নে অ্যাবস্টেনশন সামলায়।' },
                    { step: 'STEP 04', title: 'SillyRAG v1.0 রিট্রিভাল', desc: '৭৩টি হায়ারার্কিক্যাল চাঙ্কের উপর BM25, TF-IDF ও character 3-gram সার্চ, এন্ট্রপি-ওয়েটেড RRF দিয়ে যুক্ত।' },
                    { step: 'STEP 05', title: 'নলেজ গ্রাফ এক্সপ্যানশন', desc: '৩৪টি subject-relation-object ট্রিপ্লেট দিয়ে সম্পর্কযুক্ত প্রশ্নগুলোর তথ্য প্রসারিত ও রি-র্যাঙ্ক করা হয়।' },
                    { step: 'STEP 06', title: 'SillyLM (11.02M ট্রান্সফরমার)', desc: 'র্যান্ডম ওয়েট থেকে ট্রেইন করা ডিকোডার-অনলি কজাল মডেল KV cache সহ উন্মুক্ত প্রশ্নগুলোর উত্তর তৈরি করে।' },
                ],
                secSpecTitle: 'যাচাইকৃত টেকনিক্যাল স্পেসিফিকেশন',
                secSpecSub: 'এক্সপোর্ট করা মডেল ম্যানিফেস্ট ও টোকেনাইজার থেকে সরাসরি যাচাই করা তথ্য।',
                modelCardTitle: 'SillyLM (mini preset)',
                modelSpecs: [
                    ['মোট প্যারামিটার', '11,015,040'],
                    ['আর্কিটেকচার', 'Decoder-only Transformer'],
                    ['লেয়ার / Q / KV হেড', '6 / 6 / 2 (GQA)'],
                    ['Embedding / FFN dim', '384 / 1024 (SwiGLU)'],
                    ['কনটেক্সট লেন্থ', '512 tokens'],
                    ['পজিশনাল এনকোডিং', 'RoPE (theta 10000.0)'],
                    ['নরমালাইজেশন', 'RMSNorm (eps 1e-6)'],
                    ['Weight tying ও KV cache', 'Enabled'],
                    ['এক্সপোর্ট ওয়েট', '56 float16 tensors (21.01 MB)'],
                ],
                tokCardTitle: 'কাস্টম Byte-Level BPE ও ট্রেনিং',
                tokSpecs: [
                    ['মোট ভোকাবুলারি', '4,096 tokens'],
                    ['ভোকাব বিভাজন', '8 special + 256 bytes + 3,832 merges'],
                    ['ভাষা সাপোর্ট', 'ইংরেজি, বাংলা, বাংলিশ (UTF-8)'],
                    ['Stage 1 প্রিট্রেনিং', 'TinyStories + train-only domain text'],
                    ['প্রিট্রেন টোকেন', '21.6M train / 1.13M unseen val'],
                    ['স্টেপ ও জিপিইউ', '12,000 steps (~74 min, Tesla T4)'],
                    ['প্রিট্রেন লস', 'Train 8.35 to 1.45 / Val 2.61 to 1.56'],
                    ['Stage 2 SFT ডেটা', 'Dolly-15k + কিউরেটেড পোর্টফোলিও ডেটা'],
                    ['SFT ফলাফল', 'Best val 3.0464 / personal 0.0403'],
                ],
                secEvalTitle: 'SillyRAG v1.0 যাচাইকৃত মূল্যায়ন',
                secEvalSub: '২২টি ডকুমেন্ট, ৭৩টি চাঙ্ক এবং ৩৪টি ট্রিপ্লেটের উপর কাস্টম ৪০-প্রশ্নের পোর্টফোলিও ইভ্যালুয়েশন সেটের ফলাফল।',
                kpis: [
                    { val: '1.000', lbl: 'Recall@3' },
                    { val: '0.949', lbl: 'MRR@10' },
                    { val: '0.958', lbl: 'nDCG@10' },
                    { val: '1.50 ms', lbl: 'CPU লেটেন্সি' },
                    { val: '12 / 12', lbl: 'দ্বিভাষিক টেস্ট' },
                ],
                evalNote: 'স্বচ্ছতার নোট: এই স্কোরগুলো একটি ছোট কাস্টম পোর্টফোলিও ইভ্যালুয়েশন সেট থেকে নেওয়া, MIRAGE-এর মতো কোনো অফিশিয়াল এক্সটার্নাল বেঞ্চমার্ক নয়। Stage 1 প্রিট্রেনিংয়ে TinyStories-এর কাঁচা ইংরেজি টেক্সট ব্যবহার করা হয়েছে, কোনো প্রিট্রেইনড ওয়েট লোড করা হয়নি।',
                secLimitTitle: 'বর্তমান সীমাবদ্ধতা',
                limits: [
                    'ছোট প্যারামিটার (১১.০২ মিলিয়ন): এটি একটি ফোকাসড ব্যক্তিগত অ্যাসিস্ট্যান্ট, সাধারণ বিশ্বজ্ঞানের চ্যাটবট নয়।',
                    'জ্ঞানের পরিধি কিউরেটেড পোর্টফোলিও তথ্য, রিসার্চ, প্রজেক্ট ও সাধারণ কথাবার্তার মধ্যে সীমাবদ্ধ।',
                    'ওপেন-এন্ডেড নিউরাল উত্তরের ভাষা বড় মডেলের মতো সাবলীল নাও হতে পারে; তাই যাচাইকৃত তথ্যের ক্ষেত্রে রিট্রিভাল ব্যবহার করা হয়।',
                    'ফ্রি Hugging Face Space নিষ্ক্রিয় থাকলে ঘুমিয়ে পড়ে, তাই প্রথম রিকোয়েস্টে চালু হতে কয়েক সেকেন্ড সময় লাগতে পারে।',
                    '৪০টি প্রশ্নের ছোট ইভ্যালুয়েশন সেট পোর্টফোলিও ব্যবহারের উপযোগিতা যাচাই করে, বৃহৎ NLP বেঞ্চমার্ক নয়।',
                ],
                secPlanTitle: 'ভবিষ্যৎ পরিকল্পনা',
                roadmap: [
                    'ইংরেজি, বাংলা ও বাংলিশ প্যারাফ্রেজ এবং হার্ড-নেগেটিভ প্রশ্নসহ আরও বড় হেল্ড-আউট ইভ্যালুয়েশন সেট তৈরি করা।',
                    'মাল্টি-হপ প্রশ্ন বিশ্লেষণ ও গ্রাফ ট্রাভার্সাল আরও শক্তিশালী করা।',
                    'আরও বড় ক্লিন ট্রেনিং কর্পাস ও উন্নত SFT ডেটা দিয়ে উত্তরের বৈচিত্র্য বাড়ানো।',
                    'কোয়ান্টাইজড ইনফারেন্স এবং ব্রাউজার-সাইড WebAssembly/WebGPU চালানোর পরীক্ষা করা।',
                ],
                footerNote: 'তৈরি ও রক্ষণাবেক্ষণ: লাবণ্য শূর। ওপেন ওয়েট, স্বচ্ছ মেট্রিক্স, কোনো পেইড এপিআই নেই।',
            },
        },
    };

    const thread = document.getElementById('thread');
    const chatScroll = document.getElementById('chat-scroll');
    const aboutView = document.getElementById('about-view');
    const composerWrap = document.getElementById('composer-wrap');
    const welcomeState = document.getElementById('welcome-state');
    const chatInput = document.getElementById('chat-input');
    const sendBtn = document.getElementById('send-btn');
    const newChatBtn = document.getElementById('new-chat-btn');
    const promptList = document.getElementById('prompt-list');
    const capabilityRow = document.getElementById('capability-row');
    const suggestionGrid = document.getElementById('suggestion-grid');
    const openAboutLink = document.getElementById('open-about-link');

    const sidebar = document.getElementById('sidebar');
    const sidebarBackdrop = document.getElementById('sidebar-backdrop');
    const menuBtn = document.getElementById('menu-btn');
    const themeToggleBtn = document.getElementById('theme-toggle-btn');

    const cfg = window.LOLO_CONFIG || {};

    let currentLang = localStorage.getItem(STORAGE_KEY_LANG) === 'bn' ? 'bn' : 'en';
    let currentTheme = localStorage.getItem(STORAGE_KEY_THEME) === 'light' ? 'light' : 'dark';
    let currentView = 'chat';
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

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function syncHeroMascotSlot() {
        const mascot = document.getElementById('lolo-3d-hero');
        if (!mascot) return;
        if (currentView === 'about') {
            const aboutSlot = document.getElementById('about-hero-mascot');
            if (aboutSlot && mascot.parentElement !== aboutSlot) {
                aboutSlot.appendChild(mascot);
            }
        } else {
            const welcomeKaomoji = welcomeState?.querySelector('.welcome-kaomoji');
            if (welcomeState && mascot.parentElement !== welcomeState) {
                welcomeState.insertBefore(mascot, welcomeKaomoji || welcomeState.firstChild);
            }
        }
    }

    function setView(view) {
        currentView = view === 'about' ? 'about' : 'chat';
        const isAbout = currentView === 'about';

        document.querySelectorAll('.view-tab').forEach((tab) => {
            const active = tab.getAttribute('data-view') === currentView;
            tab.classList.toggle('active', active);
            tab.setAttribute('aria-selected', String(active));
        });

        chatScroll.classList.toggle('hidden', isAbout);
        composerWrap.classList.toggle('hidden', isAbout);
        aboutView.classList.toggle('hidden', !isAbout);
        syncHeroMascotSlot();

        if (isAbout) {
            aboutView.scrollTop = 0;
        }
        closeSidebar();
    }

    function renderAboutPage() {
        // Rescue the live 3D mascot before replacing aboutView.innerHTML
        const mascot = document.getElementById('lolo-3d-hero');
        if (mascot && aboutView.contains(mascot) && welcomeState) {
            const welcomeKaomoji = welcomeState.querySelector('.welcome-kaomoji');
            welcomeState.insertBefore(mascot, welcomeKaomoji || welcomeState.firstChild);
        }

        const a = I18N[currentLang].about;
        const specRows = (rows) => rows.map(([k, v]) =>
            `<div class="spec-row"><span>${escapeHtml(k)}</span><code>${escapeHtml(v)}</code></div>`
        ).join('');

        aboutView.innerHTML = `
            <div class="about-inner">
                <section class="about-hero">
                    <div class="about-hero-copy">
                        <div class="about-kicker">${escapeHtml(a.kicker)}</div>
                        <h1>${escapeHtml(a.title)}</h1>
                        <p class="about-lead">${escapeHtml(a.lead)}</p>
                        <div class="about-actions">
                            <button type="button" class="about-btn primary" id="about-start-chat">${escapeHtml(a.ctaChat)}</button>
                            <a class="about-btn" href="https://github.com/labonysur-cloud/Lolo" target="_blank" rel="noopener noreferrer">${escapeHtml(a.ctaGithub)}</a>
                            <a class="about-btn" href="https://huggingface.co/Labony/Lolo" target="_blank" rel="noopener noreferrer">${escapeHtml(a.ctaHf)}</a>
                            <a class="about-btn" href="https://labony-sur.vercel.app" target="_blank" rel="noopener noreferrer">${escapeHtml(a.ctaPortfolio)}</a>
                        </div>
                    </div>
                    <div id="about-hero-mascot" class="about-hero-mascot"></div>
                </section>

                <section class="about-section">
                    <div class="about-section-head">
                        <h2>${escapeHtml(a.secObjTitle)}</h2>
                        <p>${escapeHtml(a.secObjSub)}</p>
                    </div>
                    <div class="about-grid-3">
                        ${a.objectives.map((item) => `
                            <article class="about-card">
                                <span class="about-card-num">${escapeHtml(item.num)}</span>
                                <h3>${escapeHtml(item.title)}</h3>
                                <p>${escapeHtml(item.body)}</p>
                            </article>
                        `).join('')}
                    </div>
                </section>

                <section class="about-section">
                    <div class="about-section-head">
                        <h2>${escapeHtml(a.secArchTitle)}</h2>
                        <p>${escapeHtml(a.secArchSub)}</p>
                    </div>
                    <div class="arch-flow">
                        ${a.archNodes.map((n) => `
                            <div class="arch-node">
                                <span class="arch-step">${escapeHtml(n.step)}</span>
                                <strong>${escapeHtml(n.title)}</strong>
                                <span>${escapeHtml(n.desc)}</span>
                            </div>
                        `).join('')}
                    </div>
                </section>

                <section class="about-section">
                    <div class="about-section-head">
                        <h2>${escapeHtml(a.secSpecTitle)}</h2>
                        <p>${escapeHtml(a.secSpecSub)}</p>
                    </div>
                    <div class="about-grid-2">
                        <div class="about-card">
                            <h3>${escapeHtml(a.modelCardTitle)}</h3>
                            <div class="spec-table">${specRows(a.modelSpecs)}</div>
                        </div>
                        <div class="about-card">
                            <h3>${escapeHtml(a.tokCardTitle)}</h3>
                            <div class="spec-table">${specRows(a.tokSpecs)}</div>
                        </div>
                    </div>
                </section>

                <section class="about-section">
                    <div class="about-section-head">
                        <h2>${escapeHtml(a.secEvalTitle)}</h2>
                        <p>${escapeHtml(a.secEvalSub)}</p>
                    </div>
                    <div class="kpi-strip">
                        ${a.kpis.map((k) => `
                            <div class="kpi-box">
                                <div class="kpi-val">${escapeHtml(k.val)}</div>
                                <div class="kpi-lbl">${escapeHtml(k.lbl)}</div>
                            </div>
                        `).join('')}
                    </div>
                    <div class="about-note">${escapeHtml(a.evalNote)}</div>
                </section>

                <section class="about-section">
                    <div class="about-grid-2">
                        <div class="about-card">
                            <h3>${escapeHtml(a.secLimitTitle)}</h3>
                            <ul class="about-list">
                                ${a.limits.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}
                            </ul>
                        </div>
                        <div class="about-card">
                            <h3>${escapeHtml(a.secPlanTitle)}</h3>
                            <ul class="about-list">
                                ${a.roadmap.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}
                            </ul>
                        </div>
                    </div>
                </section>

                <footer class="about-footer">
                    <span>${escapeHtml(a.footerNote)}</span>
                    <div class="about-footer-links">
                        <a href="https://lolo.labonysur473.workers.dev/" target="_blank" rel="noopener noreferrer">Web App</a>
                        <a href="https://github.com/labonysur-cloud/Lolo" target="_blank" rel="noopener noreferrer">GitHub</a>
                        <a href="https://huggingface.co/Labony/Lolo" target="_blank" rel="noopener noreferrer">Model Hub</a>
                        <a href="https://huggingface.co/spaces/Labony/lolo" target="_blank" rel="noopener noreferrer">HF Space</a>
                        <a href="https://labony-sur.vercel.app" target="_blank" rel="noopener noreferrer">Portfolio</a>
                    </div>
                </footer>
            </div>
        `;

        document.getElementById('about-start-chat')?.addEventListener('click', () => {
            setView('chat');
            chatInput.focus();
        });

        syncHeroMascotSlot();
    }

    function applyLanguage(lang) {
        currentLang = lang === 'bn' ? 'bn' : 'en';
        localStorage.setItem(STORAGE_KEY_LANG, currentLang);
        document.documentElement.lang = currentLang;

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

        capabilityRow.innerHTML = '';
        I18N[currentLang].capabilities.forEach((label) => {
            const pill = document.createElement('span');
            pill.className = 'cap-pill';
            pill.textContent = label;
            capabilityRow.appendChild(pill);
        });

        promptList.innerHTML = '';
        I18N[currentLang].prompts.forEach((item) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'prompt-item';
            btn.textContent = item.label;
            btn.addEventListener('click', () => {
                setView('chat');
                sendMessage(item.q);
            });
            promptList.appendChild(btn);
        });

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
            card.addEventListener('click', () => {
                setView('chat');
                sendMessage(item.q);
            });
            suggestionGrid.appendChild(card);
        });

        document.querySelectorAll('.copy-btn').forEach((btn) => {
            if (btn.textContent !== I18N.en.copied && btn.textContent !== I18N.bn.copied) {
                btn.textContent = t('copy');
            }
        });

        renderAboutPage();
    }

    function getApiBase() {
        return (cfg.API_BASE_URL || '').trim().replace(/\/+$/, '');
    }

    function apiEndpoint(path) {
        const base = getApiBase();
        return base ? `${base}${path}` : path;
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
        setView('chat');
        window.setLoloMood?.('happy', 1200);
    }

    async function sendMessage(overrideText) {
        if (busy) return;
        const text = (overrideText !== undefined ? overrideText : chatInput.value).trim();
        if (!text) return;

        busy = true;
        sendBtn.disabled = true;
        chatInput.value = '';
        autoResize();
        setView('chat');
        window.setLoloMood?.('happy', 1400);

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

    document.querySelectorAll('.view-tab').forEach((tab) => {
        tab.addEventListener('click', () => setView(tab.getAttribute('data-view')));
    });

    if (openAboutLink) {
        openAboutLink.addEventListener('click', () => setView('about'));
    }

    chatInput.addEventListener('input', () => {
        autoResize();
        if (chatInput.value.trim().length > 0 && currentView === 'chat') {
            window.setLoloMood?.('curious', 1200);
        }
    });
    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    sendBtn.addEventListener('click', () => sendMessage());
    newChatBtn.addEventListener('click', resetChat);

    menuBtn.addEventListener('click', () => {
        sidebar.classList.toggle('open');
        sidebarBackdrop.classList.toggle('open');
    });
    sidebarBackdrop.addEventListener('click', closeSidebar);

    applyTheme(currentTheme);
    applyLanguage(currentLang);
    loadHistory();
})();
