import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { QueryClientProvider } from "@tanstack/react-query";
import { configureClient } from "@distensor/api-client";

import App from "./App";
import { queryClient } from "./lib/queryClient";
import { useAuth } from "./lib/store";
import "@distensor/design-tokens/tokens.css";
import "./styles.css";

// Tell the api-client where the API lives. In dev Vite proxies /api to
// the FastAPI server; in prod the bundle is served from the same origin
// behind a reverse proxy that owns /api and /ws.
configureClient({ baseUrl: "/api" });

// Hydrate persisted auth state before the first render so the router
// can decide whether to show the login screen or the app shell.
useAuth.getState().hydrate();

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </React.StrictMode>,
);
