// Backend configuration for Lolo standalone web application (Cloudflare Workers).
// Leave API_BASE_URL empty ("") for same-origin local serving via `python scripts/serve.py`.
window.LOLO_CONFIG = {
    API_BASE_URL: "https://labony-lolo.hf.space",
    APP_NAME: "Lolo",
    MODEL_LABEL: "SillyLM + SillyRAG v1.0",
};
