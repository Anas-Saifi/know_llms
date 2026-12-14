"use client";

import { UserButton, useClerk, useUser } from "@clerk/nextjs";
import { BookOpen, Moon, PanelLeft, Plus, Sun } from "lucide-react";
import { useTheme } from "next-themes";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();

  if (!resolvedTheme) return <Skeleton className="size-9 rounded-full" />;
  const isDark = resolvedTheme === "dark";
  return (
    <Button
      variant="ghost"
      size="icon"
      aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
      onClick={() => setTheme(isDark ? "light" : "dark")}
    >
      {isDark ? <Sun className="size-4" /> : <Moon className="size-4" />}
    </Button>
  );
}

interface ChatHeaderProps {
  onNewChat: () => void;
  onOpenSidebar: () => void;
}

export function ChatHeader({ onNewChat, onOpenSidebar }: ChatHeaderProps) {
  const { isLoaded, isSignedIn } = useUser();
  const { openSignIn, openSignUp } = useClerk();

  return (
    <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between gap-2 border-b bg-background/80 px-3 backdrop-blur sm:px-4">
      <div className="flex min-w-0 items-center gap-1.5">
        <Button
          variant="ghost"
          size="icon"
          onClick={onOpenSidebar}
          aria-label="Open sidebar"
          className="md:hidden"
        >
          <PanelLeft className="size-4" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={onNewChat}
          aria-label="New chat"
          className="md:hidden"
        >
          <Plus className="size-4" />
        </Button>
        <div className="hidden items-center gap-2 md:flex">
          <BookOpen className="size-4 text-muted-foreground" />
          <span className="truncate text-sm font-medium">Know LLMs</span>
        </div>
      </div>

      <div className="flex items-center gap-1.5">
        <ThemeToggle />
        {!isLoaded ? (
          <Skeleton className="h-9 w-24 rounded-full" />
        ) : isSignedIn ? (
          <div className="md:hidden">
            <UserButton
              appearance={{
                elements: { avatarBox: { width: 32, height: 32 } },
              }}
            />
          </div>
        ) : (
          <>
            <Button variant="ghost" size="sm" onClick={() => openSignIn()}>
              Log in
            </Button>
            <Button size="sm" onClick={() => openSignUp()}>
              Sign up
            </Button>
          </>
        )}
      </div>
    </header>
  );
}
