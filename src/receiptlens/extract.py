"""Turn receipt text (or the image itself) into a RawReceipt with an LLM."""

import base64
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from receiptlens.config import Settings
from receiptlens.schema import RawReceipt

SYSTEM_PROMPT = """You extract data from shop and restaurant receipts.
Rules:
- Copy every number as it is printed (keep dots, commas and currency signs). Do not calculate anything.
- The text comes from OCR, so letters can appear inside numbers. Fix only these obvious cases, e.g. "52,0Q0" -> "52,000", "1O,5OO" -> "10,500".
- An item's price is the line total printed next to the item. The quantity is the small number before the item name
  (e.g. "2" in "2 ES TEH"); put it in "quantity", not in the name.
- Labels can be in Indonesian: "Jumlah"/"Sub Total" = subtotal, "PB1"/"PPN"/"Pajak"/"Tax" = tax,
  "Service"/"SC" = service, "Disc"/"Diskon" = discount, "Total"/"Grand Total"/"Total Bayar" = total.
- Lines like extra options or toppings that have no own price belong to the item above; do not list them as items.
- Do not list payment lines (cash, change, card, tip) or summary lines (subtotal, tax, total) as items.
- Use null for any field that is not printed on the receipt.
- The receipt can be in any language (for example English, Indonesian, Hungarian or Turkish)."""

REPAIR_PROMPT = """The data you returned does not add up:
{problems}

Read the receipt again and correct the fields that are wrong. Typical causes:
- OCR mixed up digits (0/O, 1/l, 5/S, 8/B) or added or dropped a digit.
- A payment line (cash, change) was taken as the total, or a summary line was taken as an item.
- An item was missed or listed twice.
Only change a value if the receipt supports the change. It is fine if the numbers still do not add up
because the receipt itself is unclear. Return the full corrected data."""


class ExtractionError(RuntimeError):
    """The LLM could not be reached or did not return valid data."""


_TEXT_INTRO = "Here is the receipt, read by OCR line by line. ' | ' marks a big gap between columns.\n\n"

# A made-up example (not from the dataset) that shows the small model what we want.
_EXAMPLE_TEXT = """KEDAI MAKAN SEDERHANA
JL. MERDEKA NO. 12
1 NASI GORENG SPESIAL | 35,000
2 ES TEH MANIS | 16.0O0
- less sugar
1x | KERUPUK | 5,000
SUBTOTAL | 56,000
PB1 10% | 5,600
TOTAL | 61,600
CASH | 100,000
CHANGE | 38,400"""

_EXAMPLE_ANSWER = RawReceipt.model_validate(
    {
        "items": [
            {"name": "NASI GORENG SPESIAL", "quantity": "1", "price": "35,000"},
            {"name": "ES TEH MANIS", "quantity": "2", "price": "16.000"},
            {"name": "KERUPUK", "quantity": "1x", "price": "5,000"},
        ],
        "subtotal": "56,000",
        "tax": "5,600",
        "service": None,
        "discount": None,
        "total": "61,600",
    }
)


def text_messages(receipt_text: str) -> list[BaseMessage]:
    return [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(_TEXT_INTRO + _EXAMPLE_TEXT),
        AIMessage(_EXAMPLE_ANSWER.model_dump_json()),
        HumanMessage(_TEXT_INTRO + receipt_text),
    ]


def image_messages(path: Path) -> list[BaseMessage]:
    """Ablation path: the vision model reads the image directly, no Docling."""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(
            content=[
                {"type": "text", "text": "Extract the data from this receipt image."},
                {"type": "image_url", "image_url": f"data:{mime};base64,{data}"},
            ]
        ),
    ]


def hybrid_messages(path: Path, receipt_text: str) -> list[BaseMessage]:
    """The vision model gets the image and Docling's OCR text. The text helps with small digits,
    the image helps where the OCR is wrong or the lines are mixed up."""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": "Extract the data from this receipt image. To help you, here is the text that OCR read "
                    "from the same image, line by line (' | ' marks a big gap). The OCR text can contain mistakes; "
                    "when the image and the text disagree, trust the image.\n\n" + receipt_text,
                },
                {"type": "image_url", "image_url": f"data:{mime};base64,{data}"},
            ]
        ),
    ]


def repair_messages(messages: list[BaseMessage], previous: RawReceipt, problems: list[str]) -> list[BaseMessage]:
    return messages + [
        AIMessage(previous.model_dump_json()),
        HumanMessage(REPAIR_PROMPT.format(problems="\n".join(f"- {p}" for p in problems))),
    ]


def run(settings: Settings, model: str, messages: list[BaseMessage], num_ctx: int = 4096) -> RawReceipt:
    """num_ctx: context size in tokens. Images need more than text (8192)."""
    last_error: Exception | None = None
    # One retry on invalid output. The retry uses a little randomness, because at temperature 0
    # a small model that got stuck in a loop would get stuck in the same way again.
    for temperature in (0.0, 0.3):
        llm = ChatOllama(
            model=model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            num_ctx=num_ctx,
            keep_alive="30m",  # keep the model in memory between receipts
            client_kwargs={"timeout": settings.llm_timeout_s},
        ).with_structured_output(RawReceipt, method="json_schema")
        try:
            result = llm.invoke(messages)
            if result is None:
                raise ValueError("model returned no data")
            return result
        except (httpx.ConnectError, ConnectionError) as e:
            raise ExtractionError(
                f"Cannot reach Ollama at {settings.ollama_base_url}. Is it running? ({e})"
            ) from e
        except httpx.TimeoutException as e:
            raise ExtractionError(f"Ollama did not answer in {settings.llm_timeout_s:.0f} s") from e
        except (ValidationError, ValueError) as e:
            last_error = e
        except Exception as e:  # Ollama errors such as "model not found"
            if "repeat" in str(e).lower():  # "token repeat limit reached": try again
                last_error = e
                continue
            if "not found" in str(e).lower():
                raise ExtractionError(f"Model '{model}' is not installed. Run: ollama pull {model}") from e
            raise ExtractionError(f"LLM call failed: {e}") from e
    raise ExtractionError(f"Model output was not valid after a retry: {last_error}")
