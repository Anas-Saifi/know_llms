"use client";

import { useMemo, useState } from "react";
import { UserButton, useUser } from "@clerk/nextjs";
import {
  ExternalLink,
  FileText,
  Lock,
  MoreHorizontal,
  Plus,
  Search,
  Trash2,
} from "lucide-react";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import type { ChatSummary } from "@/lib/api/types";

interface SidebarProps {
  chats: ChatSummary[];
  isLoading: boolean;
  isAuthLoaded: boolean;
  isSignedIn: boolean;
  activeChatId: string | null;
  onNewChat: () => void;
  onSelect: (chatId: string) => void;
  onDelete: (chatId: string) => void;
  onSignUp: () => void;
  onNavigate?: () => void;
}

function groupLabel(iso: string): string {
  const d = new Date(iso);
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const diffDays = Math.floor(
    (startOfToday.getTime() - new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()) /
      86_400_000,
  );
  if (diffDays <= 0) return "Today";
  if (diffDays <= 7) return "Previous 7 days";
  return "Older";
}

const GROUP_ORDER = ["Today", "Previous 7 days", "Older"];

function formatDay(iso: string): string {
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
  }).format(new Date(iso));
}

function EvaluationReportCard() {
  return (
    <Card className="gap-2.5 p-3 shadow-none">
      <div className="flex items-start gap-2.5">
        <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
          <FileText className="size-4" />
        </div>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium">Evaluation Report</p>
          <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">
            DeepEval over 107 turns — 96.2% validation accuracy, 99.2%
            faithfulness.
          </p>
        </div>
      </div>
      <a
        href="/RAG_Evaluation_Report.pdf"
        target="_blank"
        rel="noopener noreferrer"
        className={cn(buttonVariants({ variant: "outline", size: "sm" }), "w-full gap-1.5")}
      >
        View report
        <ExternalLink className="size-3.5" />
      </a>
    </Card>
  );
}

export function SidebarContent(props: SidebarProps) {
  const {
    chats,
    isLoading,
    isAuthLoaded,
    isSignedIn,
    activeChatId,
    onNewChat,
    onSelect,
    onDelete,
    onSignUp,
    onNavigate,
  } = props;
  const { user } = useUser();
  const [query, setQuery] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<ChatSummary | null>(null);

  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const visible = q
      ? chats.filter((c) => c.title.toLowerCase().includes(q))
      : chats;
    const map = new Map<string, ChatSummary[]>();
    for (const chat of visible) {
      const label = groupLabel(chat.updated_at);
      const list = map.get(label) ?? [];
      list.push(chat);
      map.set(label, list);
    }
    return GROUP_ORDER.filter((g) => map.has(g)).map(
      (g) => [g, map.get(g)!] as const,
    );
  }, [chats, query]);

  const handleNew = () => {
    onNewChat();
    onNavigate?.();
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="p-3 pb-2">
        <Button onClick={handleNew} variant="outline" className="w-full justify-start gap-2 bg-background">
          <Plus className="size-4" />
          New chat
        </Button>
      </div>

      {!isAuthLoaded ? (
        <div className="space-y-2 px-3 pt-2">
          {Array.from({ length: 5 }).map((_, i) => (
            <Skeleton key={i} className="h-9 w-full" />
          ))}
        </div>
      ) : !isSignedIn ? (
        <div className="px-3 pt-2">
          <Card className="p-4 shadow-none">
            <Lock className="mb-2 size-5 text-muted-foreground" />
            <p className="text-sm font-medium">Sign up to save chats</p>
            <p className="mt-1 text-sm text-muted-foreground">
              Guest chats are not stored. Create a free account to keep your
              history and pick up on any device.
            </p>
            <Button onClick={onSignUp} className="mt-3 w-full">
              Sign up
            </Button>
          </Card>
        </div>
      ) : (
        <>
          <div className="px-3 pb-2">
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search chats"
                aria-label="Search chats"
                className="h-9 pl-8"
              />
            </div>
          </div>
          <ScrollArea className="min-h-0 flex-1 px-3">
            <div className="pb-3">
              {isLoading ? (
                <div className="space-y-2 pt-1">
                  {Array.from({ length: 5 }).map((_, i) => (
                    <Skeleton key={i} className="h-9 w-full" />
                  ))}
                </div>
              ) : chats.length === 0 ? (
                <p className="px-2 py-6 text-center text-sm text-muted-foreground">
                  No chats yet.
                  <br />
                  Start a new conversation above.
                </p>
              ) : grouped.length === 0 ? (
                <p className="px-2 py-6 text-center text-sm text-muted-foreground">
                  No chats match “{query}”.
                </p>
              ) : (
                grouped.map(([label, items]) => (
                  <div key={label} className="mb-3">
                    <p className="px-2 pt-1 pb-1.5 text-xs font-medium text-muted-foreground">
                      {label}
                    </p>
                    <div className="space-y-0.5">
                      {items.map((chat) => (
                        <div key={chat.id} className="group relative">
                          <button
                            type="button"
                            onClick={() => {
                              onSelect(chat.id);
                              onNavigate?.();
                            }}
                            className={cn(
                              "w-full rounded-lg px-2.5 py-2 pr-9 text-left transition-colors hover:bg-accent",
                              chat.id === activeChatId &&
                                "bg-accent text-accent-foreground",
                            )}
                          >
                            <span className="block truncate text-sm font-medium">
                              {chat.title}
                            </span>
                            <span className="block text-xs text-muted-foreground">
                              {formatDay(chat.updated_at)}
                              {chat.message_count != null && (
                                <> · {chat.message_count} messages</>
                              )}
                            </span>
                          </button>
                          <DropdownMenu>
                            <DropdownMenuTrigger
                              render={
                                <Button
                                  variant="ghost"
                                  size="icon-sm"
                                  aria-label="Chat options"
                                  className="absolute top-1/2 right-1 -translate-y-1/2 opacity-0 group-hover:opacity-100 focus-visible:opacity-100 data-[popup-open]:opacity-100"
                                >
                                  <MoreHorizontal className="size-4" />
                                </Button>
                              }
                            />
                            <DropdownMenuContent align="end">
                              <DropdownMenuItem
                                variant="destructive"
                                onClick={() => setDeleteTarget(chat)}
                              >
                                <Trash2 className="size-4" />
                                Delete
                              </DropdownMenuItem>
                            </DropdownMenuContent>
                          </DropdownMenu>
                        </div>
                      ))}
                    </div>
                  </div>
                ))
              )}
            </div>
          </ScrollArea>
        </>
      )}

      <div className="mt-auto px-3 pt-3 pb-3">
        <EvaluationReportCard />
      </div>

      {isSignedIn && user && (
        <>
          <Separator />
          <div className="flex items-center gap-2.5 px-3 py-3">
            <UserButton
              appearance={{
                elements: { avatarBox: { width: 32, height: 32 } },
              }}
            />
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium">
                {user.fullName || "Signed in"}
              </p>
              <p className="truncate text-xs text-muted-foreground">
                {user.primaryEmailAddress?.emailAddress ?? ""}
              </p>
            </div>
          </div>
        </>
      )}

      <AlertDialog
        open={deleteTarget !== null}
        onOpenChange={(open) => {
          if (!open) setDeleteTarget(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete this chat?</AlertDialogTitle>
            <AlertDialogDescription>
              “{deleteTarget?.title}” will be permanently deleted. This cannot
              be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                if (deleteTarget) void onDelete(deleteTarget.id);
                setDeleteTarget(null);
              }}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}

export function AppSidebar(props: SidebarProps) {
  return (
    <aside className="hidden w-72 shrink-0 border-r bg-sidebar text-sidebar-foreground md:flex md:flex-col">
      <SidebarContent {...props} />
    </aside>
  );
}
