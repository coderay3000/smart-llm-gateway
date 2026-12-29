import os
import random

from locust import HttpUser, between, task

API_KEY = os.getenv("GATEWAY_API_KEY", "sk-gw-local-dev-key")

CACHEABLE_PROMPTS = [
    "Explain what HTTP 429 means in one sentence.",
    "What is the capital of Australia?",
    "Define circuit breaker in microservices briefly.",
]

DYNAMIC_PROMPTS = [
    "Write a Python function to reverse a list.",
    "Calculate 18 percent of 45500.",
    "Compare Redis and Memcached trade-offs.",
    "Summarize these release notes: v1.2 improved latency by 20 percent.",
    "Draft a short thank you email after an interview.",
]


class GatewayUser(HttpUser):
    wait_time = between(0.5, 1.5)

    def on_start(self) -> None:
        self.headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }

    @task(4)
    def cached_chat_prompt(self) -> None:
        prompt = random.choice(CACHEABLE_PROMPTS)
        self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            },
            name="/v1/chat/completions [cacheable]",
        )

    @task(2)
    def routed_prompt(self) -> None:
        prompt = random.choice(DYNAMIC_PROMPTS)
        self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
            },
            name="/v1/chat/completions [routed]",
        )

    @task(1)
    def health_check(self) -> None:
        self.client.get("/health/ready", name="/health/ready")
