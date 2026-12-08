#!/usr/bin/env python3
"""Test embedding API connections."""

import httpx
import json
import os

# Test OpenAI directly
print("=== Testing OpenAI API directly ===")
try:
    resp = httpx.post(
        "https://api.openai.com/v1/embeddings",
        headers={
            "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}",
            "Content-Type": "application/json",
        },
        json={"model": "text-embedding-3-small", "input": "test"},
        timeout=30,
    )
    data = resp.json()
    if "data" in data:
        dims = len(data["data"][0]["embedding"])
        print(f"SUCCESS: text-embedding-3-small returns {dims} dimensions")
    else:
        print(f"Error: {json.dumps(data, indent=2)}")
except Exception as e:
    print(f"Connection Error: {e}")

# Test hosted gateway → local embed-server (dead hosted route replaced by M9)
print("\n=== Testing local embed-server (bge-m3) ===")
try:
    resp = httpx.post(
        os.getenv("NAH_EMBED_URL", "http://127.0.0.1:52343") + "/v1/embeddings",
        headers={"Content-Type": "application/json"},
        json={"model": "local/bge-m3", "input": "test"},
        timeout=30,
    )
    data = resp.json()
    if "data" in data:
        dims = len(data["data"][0]["embedding"])
        print(f"SUCCESS: local/bge-m3 returns {dims} dimensions")
    else:
        print(f"Error: {json.dumps(data, indent=2)}")
except Exception as e:
    print(f"Connection Error: {e}")
