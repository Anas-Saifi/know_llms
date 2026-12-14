"use client";

import { useAuth, useUser } from "@clerk/nextjs";
import { useQuery } from "@tanstack/react-query";

import { listChats } from "@/lib/api/client";
import type { ChatSummary } from "@/lib/api/types";

/** The signed-in user's saved chats (sidebar). Disabled while signed out. */
export function useChats() {
  const { user } = useUser();
  const { getToken, isSignedIn } = useAuth();

  return useQuery<ChatSummary[]>({
    queryKey: ["chats", user?.id],
    enabled: !!isSignedIn,
    queryFn: async () => {
      const token = await getToken();
      if (!token) throw new Error("Not signed in");
      return listChats(token);
    },
  });
}
