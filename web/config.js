// Backend configuration for Lolo standalone web application (Cloudflare Pages / Workers).
// Leave API_BASE_URL empty ("") for same-origin local serving via `python scripts/serve.py`.
// After deploying SillyLM Brain to Hugging Face Spaces, set this to your Space URL, e.g.:
//   "https://your-username-sillylm-api.hf.space"
window.LOLO_CONFIG = {
    API_BASE_URL: "https://labony-lolo.hf.space",
    APP_NAME: "Lolo",
    MODEL_LABEL: "SillyLM + SillyRAG v1.0",
};
