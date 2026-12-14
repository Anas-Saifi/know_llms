"use client";

import { useState } from "react";
import { BookOpen, ChevronDown } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";
import type { Citation } from "@/lib/api/types";

export function CitationList({ citations }: { citations: Citation[] }) {
  const [open, setOpen] = useState(false);
  if (!citations?.length) return null;

  return (
    <Collapsible open={open} onOpenChange={setOpen} className="mt-3 max-w-2xl">
      <CollapsibleTrigger
        render={
          <Button
            variant="ghost"
            size="sm"
            className="h-7 gap-1.5 px-2 text-xs text-muted-foreground hover:text-foreground"
          >
            <BookOpen className="size-3.5" />
            {citations.length} {citations.length === 1 ? "source" : "sources"}
            <ChevronDown
              className={cn("size-3.5 transition-transform", open && "rotate-180")}
            />
          </Button>
        }
      />
      <CollapsibleContent className="space-y-2 pt-2">
        {citations.map((c, i) => (
          <Card key={`${c.chunk_id ?? "src"}-${i}`} className="gap-1 p-3 shadow-none">
            <div className="flex items-start justify-between gap-2">
              <p className="text-sm font-medium">{c.title || "Untitled source"}</p>
              {c.pages && (
                <Badge variant="secondary" className="shrink-0 text-[11px]">
                  pages {c.pages}
                </Badge>
              )}
            </div>
            {c.citation && (
              <p className="text-xs text-muted-foreground">{c.citation}</p>
            )}
            {c.snippet && (
              <p className="mt-1 line-clamp-3 text-sm text-muted-foreground whitespace-pre-wrap">
                {c.snippet}
              </p>
            )}
          </Card>
        ))}
      </CollapsibleContent>
    </Collapsible>
  );
}
