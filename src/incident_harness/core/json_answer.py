"""Extract a single structured model answer without interpreting prose."""
import re

from pydantic import BaseModel, ValidationError


def parse_answer(schema: type[BaseModel], answer: str):
    body = answer.strip()
    try:
        return schema.model_validate_json(body, strict=True)
    except ValidationError:
        # A standalone object that fails the schema must stay invalid.
        if body.startswith("{"):
            raise
    fenced = re.findall(r"(?ms)^```json[ \t]*\r?\n(.*?)^\x60{3}[ \t]*(?=\r?$)", body)
    if len(fenced) == 1:
        return schema.model_validate_json(fenced[0], strict=True)
    if not fenced:
        for line in re.finditer(r"(?m)^[ \t]*\{", body):
            try:
                return schema.model_validate_json(body[line.start():], strict=True)
            except ValidationError:
                continue
    return schema.model_validate_json(body, strict=True)
