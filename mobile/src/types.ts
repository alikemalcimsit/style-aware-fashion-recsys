export type Customer = { user: number; id: string; purchases: number };

export type Item = {
  item: number;
  article_id: number;
  name: string;
  type: string;
  colour: string;
  is_new: boolean;
  reason: string;
  bought_next_week?: boolean;
};

export type ModelKey = "best" | "hybrid" | "lightgcn";

export type Recommendation = {
  model: string;
  items: Item[];
  bought_next_week: number;
  hits: number;
};
