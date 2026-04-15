import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";
import fs from "node:fs";

/**
 * Serve /docs/* directly from public/docs/ and bypass the SPA fallback.
 * Sphinx HTML is copied there by `make docs-ui`.
 */
function serveDocsPlugin(): Plugin {
  const publicDocsDir = path.resolve(__dirname, "public/docs");

  return {
    name: "serve-docs",
    configureServer(server) {
      // Run before Vite's built-in middleware so we beat the SPA fallback.
      server.middlewares.use((req, res, next) => {
        const url = req.url?.split("?")[0] ?? "";
        if (!url.startsWith("/docs")) return next();

        // Map URL to file path
        let filePath: string;
        if (url === "/docs" || url === "/docs/") {
          filePath = path.join(publicDocsDir, "index.html");
        } else {
          const relative = url.slice("/docs/".length);
          filePath = path.join(publicDocsDir, relative);
          // If it's a directory, try index.html inside it
          if (
            fs.existsSync(filePath) &&
            fs.statSync(filePath).isDirectory()
          ) {
            filePath = path.join(filePath, "index.html");
          }
        }

        if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
          // Determine content type
          const ext = path.extname(filePath).toLowerCase();
          const types: Record<string, string> = {
            ".html": "text/html",
            ".css": "text/css",
            ".js": "application/javascript",
            ".json": "application/json",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".woff": "font/woff",
            ".woff2": "font/woff2",
            ".ttf": "font/ttf",
            ".ico": "image/x-icon",
          };
          const contentType = types[ext] || "application/octet-stream";
          res.setHeader("Content-Type", contentType);
          fs.createReadStream(filePath).pipe(res);
          return;
        }

        next();
      });
    },
  };
}

// Vite config for the disTensor console.
//
// In dev mode all /api/* and /ws/* requests are proxied to the local
// FastAPI cloud server (default http://localhost:8000), so the SPA
// can be served on http://localhost:5173 without CORS headaches.
export default defineConfig({
  plugins: [serveDocsPlugin(), react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.VITE_API_TARGET || "http://localhost:8000",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ""),
      },
      "/ws": {
        target: process.env.VITE_API_TARGET || "http://localhost:8000",
        changeOrigin: true,
        ws: true,
      },
      "/install": {
        target: process.env.VITE_API_TARGET || "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
});
