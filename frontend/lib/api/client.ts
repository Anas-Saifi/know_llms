import type {
  BackendMessage,
  ChatSummary,
  Citation,
  Role,
} from "./types";

// Defaults to same-origin (""), which is how Vercel multi-service routing
// reaches the backend at /api/*. Set NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
// only for local development against a separately running backend.
const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

type Token = string | null;

function authHeaders(token: Token): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") return body.detail;
    if (Array.isArray(body?.detail)) return "Invalid request — check your input and try again.";
  } catch {
    // fall through to status text
  }
  if (response.status === 401) return "Your session expired. Please sign in again.";
  if (response.status === 403) return "You don't have access to that chat.";
  if (response.status === 404) return "Chat not found.";
  if (response.status === 429) return "You're sending messages too quickly. Wait a moment and retry.";
  if (response.status === 503) return "Chat saving is temporarily unavailable (auth not configured on the server).";
  return `Request failed (${response.status}). Please try again.`;
}

async function requestJson<T>(
  path: string,
  token: Token,
  init: RequestInit = {},
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        ...(init.body ? { "Content-Type": "application/json" } : {}),
        ...authHeaders(token),
        ...(init.headers ?? {}),
      },
    });
  } catch {
    throw new ApiError(0, "Couldn't reach the server. Is the backend running?");
  }
  if (!response.ok) {
    throw new ApiError(response.status, await errorMessage(response));
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function listChats(token: Token): Promise<ChatSummary[]> {
  return requestJson<ChatSummary[]>("/api/v1/chats", token);
}

export function createChat(token: Token): Promise<ChatSummary> {
  return requestJson<ChatSummary>("/api/v1/chats", token, {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export function getMessages(
  token: Token,
  chatId: string,
): Promise<BackendMessage[]> {
  return requestJson<BackendMessage[]>(
    `/api/v1/chats/${chatId}/messages`,
    token,
  );
}

export function deleteChat(token: Token, chatId: string): Promise<void> {
  return requestJson<void>(`/api/v1/chats/${chatId}`, token, {
    method: "DELETE",
  });
}

export interface ImportMessage {
  role: Role;
  content: string;
  citations?: Citation[];
}

export function importChat(
  token: Token,
  messages: ImportMessage[],
): Promise<ChatSummary> {
  return requestJson<ChatSummary>("/api/v1/chats/import", token, {
    method: "POST",
    body: JSON.stringify({ messages }),
  });
}

/**
 * Start a streaming request. Throws ApiError for non-2xx responses so callers
 * can surface the backend detail; on success the caller consumes the SSE body.
 */
export async function openStream(
  path: string,
  body: unknown,
  token: Token,
  signal: AbortSignal,
): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders(token) },
      body: JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "Couldn't reach the server. Is the backend running?");
  }
  if (!response.ok) {
    throw new ApiError(response.status, await errorMessage(response));
  }
  return response;
}
