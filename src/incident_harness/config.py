import tomllib
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt


class Pricing(BaseModel):
    """CNY per million tokens for the configured model."""

    model_config = ConfigDict(frozen=True)
    hit: Decimal = Field(ge=0)
    miss: Decimal = Field(ge=0)
    output: Decimal = Field(ge=0)

    def cost(self, hit: int, miss: int, output: int) -> Decimal:
        return (hit * self.hit + miss * self.miss + output * self.output) / 1_000_000


class DeepSeekConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    model: str
    # Provider's full model context window (including any hidden prompt overhead).
    context_window: PositiveInt
    max_tokens: PositiveInt
    pricing: Pricing
    disable_thinking: bool = False


class BudgetLimits(BaseModel):
    model_config = ConfigDict(frozen=True)
    max_steps: NonNegativeInt
    max_cny: Decimal = Field(ge=0)


class Config(BaseModel):
    deepseek: DeepSeekConfig
    budget: BudgetLimits

    @classmethod
    def load(cls, path: Path) -> "Config":
        with path.open("rb") as source:
            return cls.model_validate(tomllib.load(source, parse_float=Decimal))
