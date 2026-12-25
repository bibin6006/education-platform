import os
import re
from datetime import date, datetime
from typing import Literal

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from db import (
    update_classification,
    update_formatted_content,
    update_published_status,
    update_raw_content,
    update_validation,
)
from state import ArticleState
from tools import fetch_pib_content_tool

# ---------------------------------------------------------------------------
# 1. Ollama Configuration (Synced with docker-compose.yml)
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
NUM_CTX = int(os.getenv("OLLAMA_CONTEXT_LENGTH", "8192"))
MODEL_NAME = os.getenv("FORMAT_MODEL", "llama3.2:3b")

CHARS_PER_TOKEN = 3
PROMPT_OVERHEAD = 500
MAX_OUTPUT_TOKENS = 2000

# Safe input limit so (input + prompt + output) never exceeds NUM_CTX (8192)
SAFE_INPUT_TOKENS = max(1000, NUM_CTX - PROMPT_OVERHEAD - MAX_OUTPUT_TOKENS)


def _build_llm(num_predict: int) -> ChatOllama:
    return ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        num_ctx=NUM_CTX,
        num_predict=num_predict,
        repeat_penalty=1.15,
        repeat_last_n=128,
        reasoning=False,
        client_kwargs={"timeout": 180.0},
    )


short_llm = _build_llm(num_predict=256)
format_llm = _build_llm(num_predict=MAX_OUTPUT_TOKENS)


# ---------------------------------------------------------------------------
# 2. Text Helpers
# ---------------------------------------------------------------------------
def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def split_oversized_paragraph(paragraph: str, max_tokens: int = SAFE_INPUT_TOKENS) -> list[str]:
    """Split a single paragraph that exceeds max_tokens along sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    parts: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        s_tokens = estimate_tokens(sentence)

        # Fallback: if a single sentence is larger than max_tokens, hard-split by chars
        if s_tokens > max_tokens:
            if current:
                parts.append(" ".join(current))
                current, current_tokens = [], 0
            char_limit = max_tokens * CHARS_PER_TOKEN
            for i in range(0, len(sentence), char_limit):
                chunk = sentence[i : i + char_limit].strip()
                if chunk:
                    parts.append(chunk)
            continue

        if current_tokens + s_tokens > max_tokens and current:
            parts.append(" ".join(current))
            current, current_tokens = [sentence], s_tokens
        else:
            current.append(sentence)
            current_tokens += s_tokens

    if current:
        parts.append(" ".join(current))

    return parts


def parse_title_and_body(markdown_text: str, fallback_title: str) -> tuple[str, str]:
    lines = markdown_text.strip().splitlines()
    title = fallback_title
    body_start = 0

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            body_start = i + 1
        break

    body = "\n".join(lines[body_start:]).strip()
    return title, body or markdown_text.strip()


def parse_pib_date(text: str | None) -> date | None:
    if not text:
        return None
    match = re.search(r"(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})", text)
    if match:
        dt_str = " ".join(match.group(1).split())
        try:
            return datetime.strptime(dt_str, "%d %b %Y").date()
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# 3. Generalizable 3-Gate Rubric Schemas (Higher Education Only)
# ---------------------------------------------------------------------------
class ClassificationResult(BaseModel):
    primary_domain: Literal[
        "HIGHER_EDUCATION",
        "K12_SCHOOL_EDUCATION",
        "GENERAL_SPEECH_OR_WELFARE",
        "OTHER_NON_EDUCATION",
    ] = Field(description="The single primary domain of this headline.")
    reason: str = Field(description="Brief 1-sentence justification.")
    should_scrape: bool = Field(
        description="True ONLY if primary_domain is HIGHER_EDUCATION."
    )


class ValidationResult(BaseModel):
    targets_post_secondary: bool = Field(
        description=(
            "True ONLY if the primary subject/audience is post-Class 12 education "
            "(colleges, universities, UG/PG/PhD, technical/medical institutes, "
            "national entrance exams, or university research). "
            "False if mainly about children, K-12 schools, rural libraries, or general public."
        )
    )
    is_substantive_announcement: bool = Field(
        description=(
            "True ONLY if the article reports concrete higher-education news: "
            "policy, guidelines, admissions, exams, results, scholarships, fellowships, "
            "grants, accreditation, rankings, MoUs, or new academic programmes. "
            "False if it is mainly a ceremonial speech, generic slogan, or only mentions "
            "higher education in passing."
        )
    )
    is_readable_complete: bool = Field(
        description="True if the scraped text is complete and readable, False if broken or empty."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence level in this evaluation."
    )
    reason: str = Field(description="Brief 1-sentence justification.")


classifier_llm = short_llm.with_structured_output(ClassificationResult)
validator_llm = short_llm.with_structured_output(ValidationResult)


# ---------------------------------------------------------------------------
# 4. Graph Nodes
# ---------------------------------------------------------------------------
def classify_node(state: ArticleState) -> dict:
    prompt = (
        "You are a strict news desk editor for an Indian HIGHER EDUCATION portal.\n"
        "Classify the primary domain of the headline below using these universal rules:\n\n"
        "1. HIGHER_EDUCATION: The headline's MAIN subject is post-Class 12 education—"
        "universities, colleges, technical/medical/management institutes, higher-ed regulators "
        "(UGC, AICTE, NTA, NMC, NAAC, NIRF), UG/PG/PhD programmes, college admissions, "
        "entrance exams, university research, fellowships, or college scholarships.\n"
        "2. K12_SCHOOL_EDUCATION: Primary/secondary schools, Class 1–12 boards, teachers/students "
        "in schools, Anganwadi, midday meals, or child literacy.\n"
        "3. GENERAL_SPEECH_OR_WELFARE: Politician speeches, broad slogans about education/youth/"
        "women/development, community libraries, general skilling, or constituency events.\n"
        "4. OTHER_NON_EDUCATION: Any other ministry or topic (economy, defense, railways, health, etc.).\n\n"
        "Rule: Do NOT choose HIGHER_EDUCATION just because the word 'education', 'youth', "
        "or 'students' appears. Choose it ONLY when higher education is the core subject.\n\n"
        f"Headline: {state['raw_title']}"
    )
    result = classifier_llm.invoke(prompt)
    is_higher_ed = bool(
        result.should_scrape and result.primary_domain == "HIGHER_EDUCATION"
    )

    update_classification(state["id"], is_higher_ed)
    print(
        f"[Classify] ID={state['id']} | {result.primary_domain} -> {is_higher_ed} | "
        f"{result.reason} | {state['raw_title']}"
    )
    return {"is_education": is_higher_ed}


async def fetch_content_node(state: ArticleState) -> dict:
    print(f"[Fetch Content] ID={state['id']} | Scraping {state['url']}...")
    result_data = await fetch_pib_content_tool.ainvoke({"url": state["url"]})

    content = result_data.get("content")
    parsed_date = parse_pib_date(result_data.get("published_at_str"))

    update_raw_content(state["id"], content, parsed_date)

    if content:
        print(f"[Fetch Content] ID={state['id']} | Saved {len(content)} chars.")
    else:
        print(f"[Fetch Content] ID={state['id']} | Failed to extract content.")

    return {"raw_content": content}


def validate_node(state: ArticleState) -> dict:
    raw_content = clean_text(state.get("raw_content") or "")

    if len(raw_content) < 150:
        update_validation(state["id"], False)
        print(f"[Validate] ID={state['id']} | FAILED (content too short)")
        return {"is_valid": False}

    prompt = (
        "Evaluate this full press release against three strict gates for a HIGHER EDUCATION news site.\n\n"
        "Gate 1 (targets_post_secondary): Is the MAIN subject post-Class 12 education "
        "(colleges, universities, institutes, UG/PG/PhD, higher-ed entrance exams, or university research)? "
        "A brief passing mention of 'higher education' inside a school/rural/welfare story is False.\n"
        "Gate 2 (is_substantive_announcement): Does it deliver concrete higher-education news "
        "(policy, exam, admission, scholarship, fellowship, grant, ranking, MoU, or programme)? "
        "A general speech, ceremonial inauguration, or broad social-welfare event is False.\n"
        "Gate 3 (is_readable_complete): Is the text clean, complete, and readable?\n\n"
        f"Title: {state['raw_title']}\n\n"
        f"Content:\n{raw_content[:3000]}"
    )
    result = validator_llm.invoke(prompt)
    is_valid = bool(
        result.targets_post_secondary
        and result.is_substantive_announcement
        and result.is_readable_complete
        and result.confidence in ("high", "medium")
    )

    update_validation(state["id"], is_valid)
    print(
        f"[Validate] ID={state['id']} | valid={is_valid} "
        f"(post_sec={result.targets_post_secondary}, substantive={result.is_substantive_announcement}, "
        f"conf={result.confidence}) | {result.reason}"
    )
    return {"is_valid": is_valid}


def _format_direct(title: str, content: str) -> tuple[str, str]:
    prompt = (
        "You are a journalist writing for a national news website (like The Hindu or The Indian Express).\n"
        "Rewrite this official press release as a natural, well-written news article.\n\n"
        "Style rules:\n"
        "- Line 1 MUST be a crisp newspaper headline starting with '# ' (normal Title Case, NOT all caps).\n"
        "- Start with a strong 2-3 sentence lead paragraph summarizing the main announcement (who, what, when, where).\n"
        "- Write the rest in smooth, readable journalistic paragraphs (2-4 sentences each).\n"
        "- DO NOT use 'Key Points:', 'Key Features:', 'Highlights:', or 'Summary:' labels.\n"
        "- DO NOT turn every section into headings and bullet lists. Write in natural prose.\n"
        "- Use a short bullet list ONLY if the release lists concrete dates, deadlines, fee tables, eligibility criteria, or official URLs.\n"
        "- Use subheadings ('## ') sparingly—only if the article is long (more than 450 words).\n"
        "- Keep all facts, figures, institutions, dates, and official URLs strictly accurate. Do not invent anything.\n\n"
        f"Original Title: {title}\n\n"
        f"Press Release:\n{content}"
    )
    res = format_llm.invoke(prompt)
    return parse_title_and_body(res.content, fallback_title=title)


def _format_single_piece(title: str, piece: str) -> str:
    prompt = (
        "Rewrite this excerpt from an official higher education press release in smooth, natural newspaper prose.\n"
        "- Write clean paragraphs (2-4 sentences each).\n"
        "- Do NOT add a '# ' title, 'Key Points:', or unnecessary bullet lists.\n"
        "- Preserve every fact, date, deadline, number, scheme, and official URL accurately.\n\n"
        f"Article Title: {title}\n\n"
        f"Excerpt:\n{piece}"
    )
    res = format_llm.invoke(prompt)
    return res.content.strip()


def format_node(state: ArticleState) -> dict:
    title = state["raw_title"]
    cleaned = clean_text(state.get("raw_content") or "")
    total_tokens = estimate_tokens(cleaned)

    # 1. Direct format if the whole article fits safely inside NUM_CTX
    if total_tokens <= SAFE_INPUT_TOKENS:
        print(f"[Format] ID={state['id']} | Direct mode (~{total_tokens} tok <= {SAFE_INPUT_TOKENS})")
        formatted_title, formatted_content = _format_direct(title, cleaned)

    # 2. Otherwise, format paragraph by paragraph (splitting oversized paragraphs)
    else:
        print(f"[Format] ID={state['id']} | Paragraph mode (~{total_tokens} tok > {SAFE_INPUT_TOKENS})")
        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        formatted_parts: list[str] = []

        for idx, para in enumerate(paragraphs, start=1):
            para_tokens = estimate_tokens(para)

            if para_tokens > SAFE_INPUT_TOKENS:
                print(f"[Format] ID={state['id']} | Paragraph {idx} oversized (~{para_tokens} tok) -> splitting")
                sub_parts = split_oversized_paragraph(para, max_tokens=SAFE_INPUT_TOKENS)
                for sub_idx, sub in enumerate(sub_parts, start=1):
                    print(f"[Format] ID={state['id']} | Formatting paragraph {idx}.{sub_idx}")
                    formatted_parts.append(_format_single_piece(title, sub))
            else:
                print(f"[Format] ID={state['id']} | Formatting paragraph {idx}/{len(paragraphs)} (~{para_tokens} tok)")
                formatted_parts.append(_format_single_piece(title, para))

        formatted_title = title
        formatted_content = "\n\n".join(p for p in formatted_parts if p)

    update_formatted_content(state["id"], formatted_title, formatted_content)
    print(f"[Format] ID={state['id']} | Done: {formatted_title}")

    return {
        "formatted_title": formatted_title,
        "formatted_content": formatted_content,
    }


def publish_node(state: ArticleState) -> dict:
    update_published_status(state["id"], True)
    print(f"[Publish] ID={state['id']} | Live on website!")
    return {"published": True}