from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    question: str
    answer: object
    instruction: str = ""
    prompt_template: str = ""


@dataclass(frozen=True)
class DocumentItem:
    doc_id: str
    title: str
    content: str

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) for value in (self.doc_id, self.title, self.content)):
            raise ValueError("document ID, title, and content must be strings")

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.content}" if self.title else self.content


@dataclass(frozen=True)
class MultiDocExample:
    example_id: str
    question: str
    answer: object
    documents: tuple[DocumentItem, ...]
    task: str = "generic"
    level: int | None = None
    set_id: int | None = None
    instruction: str = ""
    prompt_template: str = ""

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) for value in (
            self.example_id, self.question, self.task, self.instruction, self.prompt_template,
        )):
            raise ValueError("example ID, question, task, instruction, and prompt template must be strings")
        if not self.example_id.strip() or not self.documents:
            raise ValueError("an example requires a nonempty ID and at least one document")
