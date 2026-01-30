from typing import Any, Dict, List
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser


class Summary(BaseModel):
    summary: str = Field(description="Interesting facts about the person")
    facts: List[str] = Field(description="Short Summary about the person")

    def to_dict(self) -> Dict[str, Any]:
        return {"summary": self.summary, "facts": self.facts}


summary_parser = PydanticOutputParser(pydantic_object=Summary)
