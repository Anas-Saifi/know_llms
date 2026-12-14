"use client";

import { useState } from "react";
import { useClerk } from "@clerk/nextjs";
import { X } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { useChat } from "@/hooks/use-chat";
import { useChats } from "@/hooks/use-chats";
import { AppSidebar, SidebarContent } from "./app-sidebar";
import { ChatHeader } from "./chat-header";
import { Composer } from "./composer";
import { MessageList } from "./message-list";

export function ChatShell() {
  const chat = useChat();
  const { data: chats = [], isLoading: chatsLoading } = useChats();
  const { openSignUp } = useClerk();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const sidebarProps = {
    chats,
    isLoading: chatsLoading,
    isAuthLoaded: chat.isAuthLoaded,
    isSignedIn: chat.isSignedIn,
    activeChatId: chat.activeChatId,
    onNewChat: () => {
      chat.newChat();
      setSidebarOpen(false);
    },
    onSelect: (id: string) => {
      void chat.openChat(id);
      setSidebarOpen(false);
    },
    onDelete: (id: string) => void chat.deleteChat(id),
    onSignUp: () => openSignUp(),
  };

  return (
    <div className="flex h-dvh overflow-hidden bg-background text-foreground">
      <AppSidebar {...sidebarProps} />

      <div className="flex min-w-0 flex-1 flex-col">
        <ChatHeader
          onNewChat={() => chat.newChat()}
          onOpenSidebar={() => setSidebarOpen(true)}
        />

        <MessageList
          messages={chat.messages}
          stage={chat.stage}
          isStreaming={chat.isStreaming}
          showSaveBanner={chat.showSaveBanner}
          isSignedIn={chat.isSignedIn}
          onSuggestion={(prompt) => void chat.sendMessage(prompt)}
          onSignUp={() => openSignUp()}
        />

        <div className="mx-auto w-full max-w-3xl shrink-0 px-3 pb-3 sm:px-4 sm:pb-4">
          {chat.error && (
            <Alert variant="destructive" className="mb-2">
              <AlertTitle>Something went wrong</AlertTitle>
              <AlertDescription className="flex items-start justify-between gap-2">
                <span>{chat.error}</span>
                <Button
                  variant="ghost"
                  size="icon-xs"
                  onClick={chat.clearError}
                  aria-label="Dismiss error"
                  className="-mt-0.5 shrink-0"
                >
                  <X className="size-3.5" />
                </Button>
              </AlertDescription>
            </Alert>
          )}

          <Composer
            onSend={(text) => void chat.sendMessage(text)}
            onStop={chat.stop}
            isStreaming={chat.isStreaming}
            disabled={!chat.isAuthLoaded || chat.isOpeningChat}
          />
          <p className="mt-2 text-center text-[11px] text-muted-foreground">
            Answers are grounded in indexed arXiv papers and may be inaccurate.
            Verify important details in the cited sources.
          </p>
        </div>
      </div>

      <Sheet open={sidebarOpen} onOpenChange={setSidebarOpen}>
        <SheetContent side="left" className="w-72 p-0 md:hidden">
          <SheetTitle className="sr-only">Chats</SheetTitle>
          <SidebarContent
            {...sidebarProps}
            onNavigate={() => setSidebarOpen(false)}
          />
        </SheetContent>
      </Sheet>
    </div>
  );
}
