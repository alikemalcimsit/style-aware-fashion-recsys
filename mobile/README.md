# Mobile app (React Native / Expo)

A phone client for the recommender. It talks to the HTTP API in `api/`, which serves the
same models as the Streamlit demo.

```bash
# 1. API (from the repository root)
PYTHONPATH=src:. .venv/bin/uvicorn api.server:app --host 0.0.0.0 --port 8000

# 2. App
cd mobile && npm install
npx expo start --web                                        # in the browser
EXPO_PUBLIC_API_URL=http://<computer-ip>:8000 npx expo start  # on a phone with Expo Go
```

Screens: customer list (optionally only customers who bought a new arrival), then the
customer's latest purchases, a model switch (best = repurchase + new-arrival slots,
LightGCN + slots, LightGCN), the number of new-arrival slots, 12 recommendations with
reasons and like/dislike buttons, and how many of them the customer really bought.
Screenshots are in `docs/screenshots/`.
