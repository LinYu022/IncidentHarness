import json
from collections import deque
from collections.abc import Iterable
from copy import deepcopy
from time import perf_counter
from typing import Annotated

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from pydantic import BaseModel, Field, TypeAdapter

from incident_harness.config import DeepSeekConfig
from incident_harness.core.models import ModelResponse, Payload, TaskBudget, ToolCall, UsageMetrics

TokenCount = Annotated[int, Field(strict=True, ge=0)]
arguments = TypeAdapter(Payload)
FRAME_OVERHEAD = 128


class _ProviderUsage(BaseModel):
    prompt_tokens: TokenCount
    prompt_cache_hit_tokens: TokenCount
    prompt_cache_miss_tokens: TokenCount
    completion_tokens: TokenCount


class DeepSeekModelBackend:
    def __init__(self, config: DeepSeekConfig, client: AsyncOpenAI):
        self.config = config
        self.client = client.with_options(base_url="https://api.deepseek.com", max_retries=0)

    async def complete(
        self, messages: list[ChatCompletionMessageParam], budget: TaskBudget,
        *, tools: list[ChatCompletionToolParam] | None = None,
    ) -> ModelResponse:
        pricing = self.config.pricing
        tool_params = {"tools": tools} if tools else {}
        frame = json.dumps({"messages": messages, **tool_params}, ensure_ascii=False, separators=(",", ":"))
        input_bound = min(self.config.context_window, len(frame.encode("utf-8")) + FRAME_OVERHEAD)
        reservation = (
            input_bound * max(pricing.hit, pricing.miss)
            + self.config.max_tokens * pricing.output
        ) / 1_000_000
        budget.reserve(reservation)
        start = perf_counter()
        response = await self.client.chat.completions.create(
            model=self.config.model, messages=messages, **tool_params,
            max_tokens=self.config.max_tokens, stream=False,
            extra_body={"thinking": {"type": "disabled"}} if self.config.disable_thinking else None,
        )
        elapsed = (perf_counter() - start) * 1000
        if response.usage is None:
            raise ValueError("missing DeepSeek usage")
        usage = _ProviderUsage.model_validate(response.usage.model_dump())
        hit, miss = usage.prompt_cache_hit_tokens, usage.prompt_cache_miss_tokens
        if hit + miss != usage.prompt_tokens:
            raise ValueError("cache counts do not match prompt_tokens")
        cost = pricing.cost(hit, miss, usage.completion_tokens)
        budget.settle(reservation, cost)
        message = response.choices[0].message
        calls = []
        for call in message.tool_calls or []:
            if call.type != "function":
                raise ValueError(f"unsupported tool call type {call.type}")
            calls.append(ToolCall(
                id=call.id, name=call.function.name,
                arguments=arguments.validate_json(call.function.arguments),
            ))
        return ModelResponse(
            content=message.content, reasoning_content=(message.model_extra or {}).get("reasoning_content"),
            tool_calls=calls, usage=UsageMetrics(
                prompt_cache_hit_tokens=hit, prompt_cache_miss_tokens=miss,
                completion_tokens=usage.completion_tokens, cost_cny=cost, latency_ms=elapsed,
            ),
        )


class MockModelBackend:
    def __init__(self, responses: Iterable[ModelResponse]):
        self.responses = deque(responses)
        self.calls: list[tuple[list[ChatCompletionMessageParam], list[ChatCompletionToolParam] | None]] = []

    async def complete(
        self, messages: list[ChatCompletionMessageParam], budget: TaskBudget,
        *, tools: list[ChatCompletionToolParam] | None = None,
    ) -> ModelResponse:
        if not self.responses:
            raise RuntimeError("mock response queue exhausted")
        cost = self.responses[0].usage.cost_cny
        budget.reserve(cost)
        self.calls.append(deepcopy((messages, tools)))
        budget.settle(cost, cost)
        return self.responses.popleft()
