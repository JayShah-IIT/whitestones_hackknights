import httpx
import json

r = httpx.post(
    "https://hackathon-blk-23.onrender.com/v1/chat/completions",
    json={
        "messages": [{"role": "user", "content": 'Return ONLY valid JSON: {"test": true}'}],
        "temperature": 0,
    },
    headers={"x-user-token": "PJs5Nmqq9M"},
    timeout=30,
)
print(f"Status: {r.status_code}")
print(f"Response: {r.text[:500]}")
