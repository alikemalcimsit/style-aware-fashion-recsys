import { Customer, Item, ModelKey, Recommendation } from "./types";

export const API_URL = process.env.EXPO_PUBLIC_API_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, init);
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Sunucu hatası (${response.status}): ${detail}`);
  }
  return (await response.json()) as T;
}

export const imageUrl = (articleId: number) => `${API_URL}/images/${articleId}.jpg`;

export const getCustomers = (onlyNew: boolean) =>
  request<Customer[]>(`/customers?limit=60&only_new=${onlyNew}`);

export const getHistory = (user: number) => request<Item[]>(`/customers/${user}/history`);

export type RecommendInput = {
  user: number;
  model: ModelKey;
  coldSlots: number;
  liked: number[];
  disliked: number[];
};

export const getRecommendations = (input: RecommendInput) =>
  request<Recommendation>("/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user: input.user,
      model: input.model,
      cold_slots: input.coldSlots,
      liked: input.liked,
      disliked: input.disliked,
    }),
  });
