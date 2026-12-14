"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useAuth, useUser } from "@clerk/nextjs";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import {
  ApiError,
  createChat,
  deleteChat as deleteChatRequest,
  getMessages,
  importChat,
  openStream,
} from "@/lib/api/client";
import { consumeSse } from "@/lib/api/sse";
import type {
  Citation,
  DoneEventData,
  ErrorEventData,
  UiMessage,
} from "@/lib/api/types";

function newId(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `msg-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function errorText(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return "Something went wrong. Please try again.";
}

export function useChat() {
  const { isLoaded, isSignedIn } = useUser();
  const { getToken } = useAuth();
  const queryClient = useQueryClient();

  const [messages, setMessagesState] = useState<UiMessage[]>([]);
  const [activeChatId, setActiveChatIdState] = useState<string | null>(null);
  const [stage, setStage] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showSaveBanner, setShowSaveBanner] = useState(false);
  const [isOpeningChat, setIsOpeningChat] = useState(false);

  const messagesRef = useRef<UiMessage[]>([]);
  const activeChatIdRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const generationRef = useRef(0);
  const streamingRef = useRef(false);
  const guestOnlyRef = useRef(false);
  const claimStateRef = useRef<"idle" | "claiming" | "claimed">("idle");
  const prevSignedInRef = useRef<boolean | null>(null);

  const setMessages = useCallback((updater: (prev: UiMessage[]) => UiMessage[]) => {
    setMessagesState((prev) => {
      const next = updater(prev);
      messagesRef.current = next;
      return next;
    });
  }, []);

  const setActiveChatId = useCallback((id: string | null) => {
    activeChatIdRef.current = id;
    setActiveChatIdState(id);
  }, []);

  const invalidateChats = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ["chats"] });
  }, [queryClient]);

  const resetConversation = useCallback(() => {
    generationRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    streamingRef.current = false;
    guestOnlyRef.current = false;
    claimStateRef.current = "idle";
    messagesRef.current = [];
    setMessagesState([]);
    setActiveChatId(null);
    setStage(null);
    setIsStreaming(false);
    setError(null);
    setShowSaveBanner(false);
    setIsOpeningChat(false);
  }, [setActiveChatId]);

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  // --- Sign-out: wipe the screen back to a fresh guest conversation. ---
  useEffect(() => {
    if (!isLoaded) return;
    const signedIn = !!isSignedIn;
    if (prevSignedInRef.current === true && !signedIn) {
      resetConversation();
    }
    prevSignedInRef.current = signedIn;
  }, [isLoaded, isSignedIn, resetConversation]);

  // --- Claim a guest transcript into the account right after sign-up. ---
  useEffect(() => {
    if (!isSignedIn || activeChatId || !guestOnlyRef.current) return;
    if (claimStateRef.current !== "idle") return;
    const transcript = messagesRef.current.filter(
      (m) => !m.pending && !m.error && m.content.trim().length > 0,
    );
    if (transcript.length === 0) return;

    claimStateRef.current = "claiming";
    (async () => {
      try {
        const token = await getToken();
        if (!token) throw new Error("Not signed in");
        const chat = await importChat(
          token,
          transcript.map((m) => ({
            role: m.role,
            content: m.content,
            citations: m.role === "assistant" ? m.citations ?? [] : [],
          })),
        );
        claimStateRef.current = "claimed";
        guestOnlyRef.current = false;
        setActiveChatId(chat.id);
        setShowSaveBanner(false);
        invalidateChats();
        toast.success("Chat saved to your account");
      } catch (err) {
        claimStateRef.current = "idle"; // allow retry via banner
        toast.error(`Couldn't save this chat: ${errorText(err)}`);
      }
    })();
  }, [isSignedIn, activeChatId, messages.length, getToken, setActiveChatId, invalidateChats]);

  const sendMessage = useCallback(
    async (rawText: string) => {
      const text = rawText.trim();
      if (!text || streamingRef.current || !isLoaded) return;

      const signedIn = !!isSignedIn;
      if (!signedIn) guestOnlyRef.current = true;
      setError(null);

      const generation = ++generationRef.current;
      const isCurrent = () => generationRef.current === generation;
      const controller = new AbortController();
      abortRef.current = controller;
      streamingRef.current = true;
      setIsStreaming(true);
      setStage("validating");

      const userMessage: UiMessage = { id: newId(), role: "user", content: text };
      const guestHistory = messagesRef.current
        .filter((m) => !m.error)
        .map((m) => ({
          role: m.role,
          content: m.content,
          citations: m.role === "assistant" ? m.citations ?? [] : [],
        }));
      setMessages((prev) => [...prev, userMessage]);

      const placeholderId = newId();
      let placeholderCreated = false;
      let accumulated = "";
      let citations: Citation[] = [];
      let sawDone = false;
      let streamError: string | null = null;

      const ensurePlaceholder = () => {
        if (placeholderCreated || !isCurrent()) return;
        placeholderCreated = true;
        setMessages((prev) =>
          prev.some((m) => m.id === placeholderId)
            ? prev
            : [
                ...prev,
                {
                  id: placeholderId,
                  role: "assistant" as const,
                  content: "",
                  citations,
                  pending: true,
                },
              ],
        );
      };
      const updatePlaceholder = (patch: (m: UiMessage) => UiMessage) => {
        if (!isCurrent()) return;
        ensurePlaceholder();
        setMessages((prev) =>
          prev.map((m) => (m.id === placeholderId ? patch(m) : m)),
        );
      };

      try {
        let response: Response;
        if (signedIn) {
          const token = await getToken();
          if (!token) throw new ApiError(401, "Your session expired. Please sign in again.");
          let chatId = activeChatIdRef.current;
          if (!chatId) {
            const chat = await createChat(token);
            chatId = chat.id;
            if (isCurrent()) setActiveChatId(chatId);
          }
          response = await openStream(
            `/api/v1/chats/${chatId}/messages/stream`,
            { content: text },
            token,
            controller.signal,
          );
        } else {
          response = await openStream(
            "/api/v1/guest/chat/stream",
            { messages: [...guestHistory, { role: "user", content: text, citations: [] }] },
            null,
            controller.signal,
          );
        }

        let raf = 0;
        let pendingDelta = "";
        const flushPending = () => {
          raf = 0;
          if (!pendingDelta || !isCurrent()) return;
          const delta = pendingDelta;
          pendingDelta = "";
          updatePlaceholder((m) => ({ ...m, content: m.content + delta }));
        };

        await consumeSse(response, (event, rawData) => {
          if (!isCurrent()) return;
          const data = (rawData ?? {}) as Record<string, unknown>;
          switch (event) {
            case "status":
              setStage(typeof data.stage === "string" ? data.stage : null);
              break;
            case "citations": {
              citations = Array.isArray(data.citations)
                ? (data.citations as Citation[])
                : [];
              ensurePlaceholder();
              updatePlaceholder((m) => ({ ...m, citations }));
              setStage((s) => (s === "searching" ? "generating" : s));
              break;
            }
            case "token": {
              const delta = typeof data.delta === "string" ? data.delta : "";
              if (!delta) break;
              ensurePlaceholder();
              accumulated += delta;
              pendingDelta += delta;
              if (!raf) raf = requestAnimationFrame(flushPending);
              break;
            }
            case "done": {
              sawDone = true;
              if (raf) cancelAnimationFrame(raf);
              const done = data as unknown as DoneEventData;
              const finalText = done.response || accumulated;
              citations = done.citations ?? citations;
              pendingDelta = "";
              updatePlaceholder((m) => ({
                ...m,
                content: finalText,
                citations,
                pending: false,
              }));
              accumulated = finalText;
              break;
            }
            case "error": {
              const e = data as unknown as Partial<ErrorEventData>;
              streamError = e.message ?? "The assistant couldn't respond. Please try again.";
              break;
            }
          }
        });
        if (raf) cancelAnimationFrame(raf);
        if (pendingDelta) {
          const rest = pendingDelta;
          pendingDelta = "";
          updatePlaceholder((m) => ({ ...m, content: m.content + rest }));
        }

        if (!isCurrent()) return;
        if (streamError) {
          updatePlaceholder((m) => ({ ...m, pending: false, error: streamError! }));
          setError(streamError);
          toast.error(streamError);
        } else if (!sawDone) {
          throw new Error("The connection ended before the answer finished. Please try again.");
        } else {
          if (!signedIn) setShowSaveBanner(true);
          if (signedIn) invalidateChats();
        }
      } catch (err) {
        if (!isCurrent()) return;
        const aborted =
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError");
        if (aborted) {
          updatePlaceholder((m) => ({ ...m, pending: false }));
          return;
        }
        const message = errorText(err);
        ensurePlaceholder();
        updatePlaceholder((m) => ({ ...m, pending: false, error: message }));
        setError(message);
        toast.error(message);
      } finally {
        if (isCurrent()) {
          if (abortRef.current === controller) abortRef.current = null;
          streamingRef.current = false;
          setIsStreaming(false);
          setStage(null);
        }
      }
    },
    [isLoaded, isSignedIn, getToken, setActiveChatId, setMessages, invalidateChats],
  );

  const openChat = useCallback(
    async (chatId: string) => {
      if (!isSignedIn || streamingRef.current) return;
      setIsOpeningChat(true);
      setError(null);
      try {
        const token = await getToken();
        if (!token) throw new ApiError(401, "Your session expired. Please sign in again.");
        const msgs = await getMessages(token, chatId);
        generationRef.current += 1;
        guestOnlyRef.current = false;
        claimStateRef.current = "claimed";
        setShowSaveBanner(false);
        setActiveChatId(chatId);
        setMessages(() =>
          msgs.map((m) => ({
            id: m.id,
            role: m.role === "assistant" ? ("assistant" as const) : ("user" as const),
            content: m.content,
            citations: m.citations ?? [],
          })),
        );
      } catch (err) {
        toast.error(`Couldn't open that chat: ${errorText(err)}`);
      } finally {
        setIsOpeningChat(false);
      }
    },
    [isSignedIn, getToken, setActiveChatId, setMessages],
  );

  const deleteChat = useCallback(
    async (chatId: string) => {
      if (!isSignedIn) return;
      try {
        const token = await getToken();
        if (!token) throw new ApiError(401, "Your session expired. Please sign in again.");
        await deleteChatRequest(token, chatId);
        invalidateChats();
        if (activeChatIdRef.current === chatId) resetConversation();
        toast.success("Chat deleted");
      } catch (err) {
        toast.error(`Couldn't delete that chat: ${errorText(err)}`);
      }
    },
    [isSignedIn, getToken, invalidateChats, resetConversation],
  );

  return {
    messages,
    activeChatId,
    stage,
    isStreaming,
    isOpeningChat,
    error,
    showSaveBanner,
    isAuthLoaded: isLoaded,
    isSignedIn: !!isSignedIn,
    sendMessage,
    stop,
    newChat: resetConversation,
    openChat,
    deleteChat,
    clearError: () => setError(null),
  };
}
