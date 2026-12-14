export interface Citation {
  chunk_id?: string | number | null;
  title: string;
  citation: string;
  pages: string;
  snippet: string;
}

export type Role = "user" | "assistant";

export interface UiMessage {
  id: string;
  role: Role;
  content: string;
  citations?: Citation[];
  pending?: boolean;
  error?: string;
}

/** Shape returned by the backend for persisted chats/messages. */
export interface ChatSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count?: number | null;
}

export interface BackendMessage {
  id: string;
  chat_id: string;
  role: string;
  content: string;
  citations: Citation[];
  created_at: string;
}

export type StreamStage =
  | "validating"
  | "rewriting"
  | "searching"
  | "generating"
  | string;

export interface DoneEventData {
  response: string;
  citations: Citation[];
  standalone_query?: string;
  valid_query?: boolean;
}

export interface ErrorEventData {
  code: string;
  message: string;
}
