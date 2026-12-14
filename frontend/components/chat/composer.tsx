"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUp, Square } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

const MAX_CHARS = 4000;

interface ComposerProps {
  onSend: (text: string) => void;
  onStop: () => void;
  isStreaming: boolean;
  disabled?: boolean;
}

export function Composer({ onSend, onStop, isStreaming, disabled }: ComposerProps) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);
  const tooLong = value.length > MAX_CHARS;
  const canSend = value.trim().length > 0 && !tooLong && !disabled;

  useEffect(() => {
    ref.current?.focus();
  }, []);

  const submit = () => {
    if (!canSend || isStreaming) return;
    onSend(value);
    setValue("");
    ref.current?.focus();
  };

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
      className="rounded-3xl border bg-background shadow-sm transition-shadow focus-within:ring-2 focus-within:ring-ring/40"
    >
      <div className="flex items-end gap-2 p-2 pl-3">
        <Textarea
          ref={ref}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
          placeholder="Ask about LLMs or NLP…"
          aria-label="Message"
          rows={1}
          disabled={disabled}
          className={cn(
            "max-h-40 min-h-0 flex-1 resize-none border-0 bg-transparent px-1 py-1.5 shadow-none",
            "focus-visible:border-transparent focus-visible:ring-0 dark:bg-transparent",
          )}
        />
        {isStreaming ? (
          <Button
            type="button"
            variant="secondary"
            size="icon"
            onClick={onStop}
            aria-label="Stop generating"
            className="rounded-full"
          >
            <Square className="size-4 fill-current" />
          </Button>
        ) : (
          <Button
            type="submit"
            size="icon"
            disabled={!canSend}
            aria-label="Send message"
            className="rounded-full"
          >
            <ArrowUp className="size-4" />
          </Button>
        )}
      </div>
      <div className="flex items-center justify-between px-4 pb-2.5 text-[11px] text-muted-foreground">
        <span>Enter to send · Shift + Enter for a new line</span>
        <span className={cn(tooLong && "font-medium text-destructive")}>
          {value.length} / {MAX_CHARS}
        </span>
      </div>
    </form>
  );
}
