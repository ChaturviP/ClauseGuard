import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// API calls go to the same origin (/api) and Vite forwards them to FastAPI.
// This avoids CORS and browser blocks on cross-port localhost requests (e.g. Brave Shields).
export default defineConfig({
  plugins: [react()],
  server: {
    // Accept requests that arrive through a Cloudflare Tunnel (random *.trycloudflare.com hostname).
    allowedHosts: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        timeout: 15 * 60 * 1000,       // analysis with the LLM can take several minutes
        proxyTimeout: 15 * 60 * 1000,
      },
    },
  },
});
