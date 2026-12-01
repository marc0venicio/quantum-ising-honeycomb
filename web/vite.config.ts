import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the Vite server forwards /api to the FastAPI process
// (QIH_API_URL, default http://localhost:8000).  In the container the same
// job is done by nginx (web/nginx.conf), and on AWS by CloudFront.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: process.env.QIH_API_URL ?? "http://localhost:8000", changeOrigin: true },
    },
  },
});
