/**
 * Native-WebSocket helpers with exponential-backoff reconnect.
 *
 * Used by the worker detail and run detail pages to render live metrics
 * and progress without polling.
 */

import { getBaseUrl } from "./client";

export type WsMessage = { type: string; [k: string]: unknown };
export type WsHandler = (msg: WsMessage) => void;

function wsUrl(path: string): string {
  const base = getBaseUrl();
  let absolute: URL;
  if (base.startsWith("http")) {
    absolute = new URL(path, base);
  } else {
    absolute = new URL(`${base}${path}`, window.location.origin);
  }
  absolute.protocol = absolute.protocol === "https:" ? "wss:" : "ws:";
  return absolute.toString();
}

export class ReconnectingSocket {
  private ws: WebSocket | null = null;
  private closed = false;
  private reconnectAttempt = 0;
  private pingInterval: number | null = null;

  constructor(
    private readonly path: string,
    private readonly onMessage: WsHandler,
    private readonly onStatus?: (alive: boolean) => void,
  ) {
    this.connect();
  }

  private connect(): void {
    if (this.closed) return;
    try {
      this.ws = new WebSocket(wsUrl(this.path));
    } catch (e) {
      console.error("WebSocket open failed", e);
      this.scheduleReconnect();
      return;
    }

    this.ws.onopen = () => {
      this.reconnectAttempt = 0;
      this.onStatus?.(true);
      // Send a ping every 25s to keep the connection warm.
      this.pingInterval = window.setInterval(() => {
        if (this.ws?.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({ type: "ping" }));
        }
      }, 25_000);
    };

    this.ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as WsMessage;
        if (msg.type === "pong" || msg.type === "keepalive") return;
        this.onMessage(msg);
      } catch (e) {
        console.warn("WebSocket parse error", e);
      }
    };

    this.ws.onclose = () => {
      this.cleanupSocket();
      this.onStatus?.(false);
      this.scheduleReconnect();
    };

    this.ws.onerror = () => {
      // onclose will fire next; nothing to do here.
    };
  }

  private cleanupSocket(): void {
    if (this.pingInterval !== null) {
      window.clearInterval(this.pingInterval);
      this.pingInterval = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.closed) return;
    const delay = Math.min(30_000, 1_000 * Math.pow(2, this.reconnectAttempt));
    this.reconnectAttempt++;
    window.setTimeout(() => this.connect(), delay);
  }

  close(): void {
    this.closed = true;
    this.cleanupSocket();
    this.ws?.close();
  }
}
