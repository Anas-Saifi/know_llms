"use client";

import { useEffect, useRef } from "react";
import { Brain, Layers, MessageSquareText, Scale, Sparkles } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import type { UiMessage } from "@/lib/api/types";
import { MessageItem } from "./message-item";

const SUGGESTIONS = [
  {
    icon: Sparkles,
    title: "Attention",
    label: "What is the attention mechanism in transformers?",
    prompt: "What is the attention mechanism in transformers?",
  },
  {
    icon: Layers,
    title: "Tokenization",
    label: "How do modern LLM tokenizers split text into tokens?",
    prompt: "How do modern LLM tokenizers split text into tokens?",
  },
  {
    icon: Brain,
    title: "Fine-tuning",
    label: "What is LoRA and how does it reduce fine-tuning cost?",
    prompt: "What is LoRA and how does it reduce fine-tuning cost?",
  },
  {
    icon: Scale,
    title: "Evaluation",
    label: "How are LLMs evaluated for factuality and faithfulness?",
    prompt: "How are LLMs evaluated for factuality and faithfulness?",
  },
];

const STAGE_LABELS: Record<string, string> = {
  validating: "Checking your question…",
  rewriting: "Rewriting as a standalone query…",
  searching: "Searching the papers…",
  generating: "Writing answer…",
};

interface MessageListProps {
  messages: UiMessage[];
  stage: string | null;
  isStreaming: boolean;
  showSaveBanner: boolean;
  isSignedIn: boolean;
  onSuggestion: (prompt: string) => void;
  onSignUp: () => void;
}

export function MessageList({
  messages,
  stage,
  isStreaming,
  showSaveBanner,
  isSignedIn,
  onSuggestion,
  onSignUp,
}: MessageListProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);

  // Stick to the bottom while streaming unless the user scrolled up.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages, stage, isStreaming]);

  useEffect(() => {
    const last = messages[messages.length - 1];
    if (last?.role === "user") stickRef.current = true;
  }, [messages]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 100;
  };

  if (messages.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center overflow-y-auto p-6">
        <div className="w-full max-w-2xl text-center">
          <div className="mx-auto mb-4 flex size-12 items-center justify-center rounded-full bg-muted">
            <MessageSquareText className="size-6 text-muted-foreground" />
          </div>
          <h1 className="text-2xl font-semibold tracking-tight">
            Know LLMs
          </h1>
          <p className="mx-auto mt-2 max-w-md text-sm text-muted-foreground">
            How can I help? Ask about transformers, tokenization, fine-tuning,
            decoding, RAG, or evaluation. Answers are grounded in the indexed
            arXiv papers.
          </p>
          <div className="mt-8 grid gap-3 text-left sm:grid-cols-2">
            {SUGGESTIONS.map((s) => {
              const Icon = s.icon;
              return (
                <Button
                  key={s.prompt}
                  variant="outline"
                  onClick={() => onSuggestion(s.prompt)}
                  className="h-auto justify-start gap-3 p-4 text-left whitespace-normal"
                >
                  <Icon className="size-5 shrink-0 text-muted-foreground" />
                  <span className="min-w-0">
                    <span className="block text-sm font-medium">{s.title}</span>
                    <span className="block text-sm font-normal text-muted-foreground">
                      {s.label}
                    </span>
                  </span>
                </Button>
              );
            })}
          </div>
          {!isSignedIn && (
            <p className="mt-6 text-xs text-muted-foreground">
              Chatting as a guest — nothing is saved. Sign up anytime to keep
              this conversation and sync your history.
            </p>
          )}
        </div>
      </div>
    );
  }

  const last = messages[messages.length - 1];
  const showStage =
    isStreaming &&
    stage &&
    !(last?.role === "assistant" && last.pending);

  return (
    <div
      ref={scrollRef}
      onScroll={handleScroll}
      className="min-h-0 flex-1 overflow-y-auto [scrollbar-width:thin]"
    >
      <div className="mx-auto w-full max-w-3xl space-y-6 px-4 py-6">
        {messages.map((m) => (
          <MessageItem key={m.id} message={m} />
        ))}

        {showStage && (
          <div
            className="flex items-center gap-2 pl-10 text-sm text-muted-foreground"
            aria-live="polite"
          >
            <span className="inline-flex items-center gap-1" aria-hidden="true">
              {[0, 150, 300].map((delay) => (
                <span
                  key={delay}
                  className="size-1.5 animate-bounce rounded-full bg-muted-foreground"
                  style={{ animationDelay: `${delay}ms` }}
                />
              ))}
            </span>
            {STAGE_LABELS[stage] ?? "Working…"}
          </div>
        )}

        {showSaveBanner && !isSignedIn && (
          <Card className="flex-row items-center justify-between gap-4 border-primary/25 bg-accent/50 p-4 shadow-none">
            <div className="min-w-0">
              <p className="text-sm font-medium">Sign up to save this chat</p>
              <p className="text-sm text-muted-foreground">
                Create a free account to keep this conversation and sync your
                history across devices.
              </p>
            </div>
            <Button onClick={onSignUp} className="shrink-0">
              Sign up
            </Button>
          </Card>
        )}
      </div>
    </div>
  );
}
