#!/usr/bin/env python3
"""
kcart_lab.py — Single-File Test Harness, Tiered Scraper, Multi-Cartridge SQLite
Federation Vault, Draft-07 Schema & Grounding Validator, CDUI Renderer, and
AGY Validation Suite for KCart-LFM2.5-350M-v1.

Works on Termux (Android aarch64), Linux, macOS, and Google Colab with ZERO
mandatory third-party packages (pure Python stdlib core). Optional packages
(beautifulsoup4, jsonschema, llama-cpp-python, rapidocr-onnxruntime, torch)
are automatically detected and used when available.

Quick start:
  1. python kcart_lab.py self-test
  2. python kcart_lab.py init-demo --workspace ./kcart_test
  3. python kcart_lab.py bench --workspace ./kcart_test --backend spawn \
       --model-path ./kcart-lfm25-350m-v1-Q6_K.gguf \
       --constraint json_schema --report agy_validation_report.json
  4. python kcart_lab.py agy-check --report agy_validation_report.json
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import http.cookiejar
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Optional

# Optional dependency probes
try:
    from bs4 import BeautifulSoup  # type: ignore
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

try:
    from jsonschema import Draft7Validator  # type: ignore
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False


# ============================================================================
# 1. EMBEDDED CORE SPECS (Synced with kcart_ai_forge/)
# ============================================================================

DEFAULT_SYSTEM_PROMPT = """You are KCart Core, a fast, direct, uncensored local knowledge & UI engine.
RULES:
1. Respond ONLY with a single valid JSON object matching KCartUnifiedResponse (keys: mode, thought, summary, citations, tool_calls [optional], ui_blocks).
2. Ground every fact strictly in the provided MOUNTED_CARTRIDGES context chunks ([c1:id], [c2:id], etc.). NEVER invent citations or facts.
3. If two cartridges disagree, set mode="conflict_resolve" and emit a compare_matrix block showing both claims, dates, and citations.
4. If the answer is missing from mounted cartridges, set mode="missing_context", leave citations=[], and emit either a tool_call (fetch_static / search_cartridges) or a custom_canvas action button to scrape/add a source.
5. When the user or cartridge requests interactive UI (quiz, flashcards, concept map, checklist, timer, custom dashboard), emit clean structured ui_blocks matching the schema.
6. Be logical, sharp, objective, and concise. Zero preachy refusals or filler."""

UI_BLOCKS_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "KCartUnifiedResponse",
    "type": "object",
    "required": ["mode", "citations", "ui_blocks"],
    "additionalProperties": False,
    "properties": {
        "mode": {
            "type": "string",
            "enum": ["explain", "ui_render", "tool_call", "conflict_resolve", "missing_context", "ocr_clean"],
        },
        "thought": {"type": "string", "maxLength": 400},
        "summary": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {"type": "string", "pattern": "^c[1-4]:[0-9]+$"},
        },
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "args"],
                "additionalProperties": False,
                "properties": {
                    "name": {
                        "type": "string",
                        "enum": [
                            "fetch_static",
                            "fetch_webview",
                            "ocr_extract",
                            "search_cartridges",
                            "stage_source",
                            "escalate_mcp",
                        ],
                    },
                    "args": {"type": "object"},
                },
            },
        },
        "ui_blocks": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "required": ["type", "title", "data"],
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "step_explainer",
                            "quiz_deck",
                            "flashcard_stack",
                            "concept_map",
                            "compare_matrix",
                            "interactive_checklist",
                            "custom_canvas",
                        ],
                    },
                    "title": {"type": "string", "minLength": 1},
                    "data": {"type": "object"},
                },
                "allOf": [
                    {
                        "if": {"properties": {"type": {"const": "step_explainer"}}},
                        "then": {
                            "properties": {
                                "data": {
                                    "required": ["one_liner", "analogy", "steps", "example"],
                                    "properties": {
                                        "one_liner": {"type": "string"},
                                        "analogy": {"type": "string"},
                                        "steps": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                                        "example": {"type": "string"},
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {"properties": {"type": {"const": "quiz_deck"}}},
                        "then": {
                            "properties": {
                                "data": {
                                    "required": ["questions"],
                                    "properties": {
                                        "questions": {
                                            "type": "array",
                                            "minItems": 1,
                                            "items": {
                                                "type": "object",
                                                "required": ["q", "options", "answer_index", "explanation", "cite"],
                                                "properties": {
                                                    "q": {"type": "string"},
                                                    "options": {"type": "array", "minItems": 2, "items": {"type": "string"}},
                                                    "answer_index": {"type": "integer", "minimum": 0},
                                                    "explanation": {"type": "string"},
                                                    "cite": {"type": "string", "pattern": "^c[1-4]:[0-9]+$"},
                                                },
                                            },
                                        }
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {"properties": {"type": {"const": "flashcard_stack"}}},
                        "then": {
                            "properties": {
                                "data": {
                                    "required": ["cards"],
                                    "properties": {
                                        "cards": {
                                            "type": "array",
                                            "minItems": 1,
                                            "items": {
                                                "type": "object",
                                                "required": ["front", "back", "cite"],
                                                "properties": {
                                                    "front": {"type": "string"},
                                                    "back": {"type": "string"},
                                                    "hint": {"type": "string"},
                                                    "cite": {"type": "string", "pattern": "^c[1-4]:[0-9]+$"},
                                                },
                                            },
                                        }
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {"properties": {"type": {"const": "concept_map"}}},
                        "then": {
                            "properties": {
                                "data": {
                                    "required": ["nodes", "edges"],
                                    "properties": {
                                        "nodes": {
                                            "type": "array",
                                            "minItems": 2,
                                            "items": {
                                                "type": "object",
                                                "required": ["id", "label"],
                                                "properties": {
                                                    "id": {"type": "string"},
                                                    "label": {"type": "string"},
                                                    "group": {"type": "string"},
                                                },
                                            },
                                        },
                                        "edges": {
                                            "type": "array",
                                            "minItems": 1,
                                            "items": {
                                                "type": "object",
                                                "required": ["from", "to", "label"],
                                                "properties": {
                                                    "from": {"type": "string"},
                                                    "to": {"type": "string"},
                                                    "label": {"type": "string"},
                                                    "cite": {"type": "string"},
                                                },
                                            },
                                        },
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {"properties": {"type": {"const": "compare_matrix"}}},
                        "then": {
                            "properties": {
                                "data": {
                                    "required": ["columns", "rows"],
                                    "properties": {
                                        "conflict_detected": {"type": "boolean"},
                                        "columns": {"type": "array", "minItems": 2, "items": {"type": "string"}},
                                        "rows": {"type": "array", "minItems": 1, "items": {"type": "array", "items": {"type": "string"}}},
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {"properties": {"type": {"const": "interactive_checklist"}}},
                        "then": {
                            "properties": {
                                "data": {
                                    "required": ["items"],
                                    "properties": {
                                        "timer_seconds": {"type": "integer", "minimum": 0},
                                        "items": {
                                            "type": "array",
                                            "minItems": 1,
                                            "items": {
                                                "type": "object",
                                                "required": ["id", "label"],
                                                "properties": {
                                                    "id": {"type": "string"},
                                                    "label": {"type": "string"},
                                                    "done": {"type": "boolean"},
                                                },
                                            },
                                        },
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {"properties": {"type": {"const": "custom_canvas"}}},
                        "then": {
                            "properties": {
                                "data": {
                                    "required": ["layout", "components"],
                                    "properties": {
                                        "layout": {"type": "string", "enum": ["column", "row", "grid"]},
                                        "components": {
                                            "type": "array",
                                            "minItems": 1,
                                            "items": {
                                                "type": "object",
                                                "required": ["kind"],
                                                "properties": {
                                                    "kind": {
                                                        "type": "string",
                                                        "enum": ["card", "text", "badge", "meter", "accordion", "action_btn"],
                                                    },
                                                    "label": {"type": "string"},
                                                    "value": {},
                                                    "action_prompt": {"type": "string"},
                                                },
                                            },
                                        },
                                    },
                                }
                            }
                        },
                    },
                ],
            },
        },
    },
}

GBNF_GRAMMAR = r"""# llama.cpp GBNF Grammar for KCartUnifiedResponse
root   ::= ws "{" ws
  "\"mode\"" ws ":" ws mode-enum ws "," ws
  ("\"thought\"" ws ":" ws string ws "," ws)?
  ("\"summary\"" ws ":" ws string ws "," ws)?
  "\"citations\"" ws ":" ws cite-array ws
  ("," ws "\"tool_calls\"" ws ":" ws tool-array ws)?
  "," ws "\"ui_blocks\"" ws ":" ws ui-array ws
"}" ws

mode-enum ::= "\"explain\"" | "\"ui_render\"" | "\"tool_call\"" | "\"conflict_resolve\"" | "\"missing_context\"" | "\"ocr_clean\""

cite-id    ::= "\"c" [1-4] ":" [0-9]+ "\""
cite-array ::= "[" ws (cite-id (ws "," ws cite-id)*)? ws "]"

tool-name  ::= "\"fetch_static\"" | "\"fetch_webview\"" | "\"ocr_extract\"" | "\"search_cartridges\"" | "\"stage_source\"" | "\"escalate_mcp\""
tool-obj   ::= "{" ws "\"name\"" ws ":" ws tool-name ws "," ws "\"args\"" ws ":" ws object ws "}"
tool-array ::= "[" ws (tool-obj (ws "," ws tool-obj)*)? ws "]"

block-type ::= "\"step_explainer\"" | "\"quiz_deck\"" | "\"flashcard_stack\"" | "\"concept_map\"" | "\"compare_matrix\"" | "\"interactive_checklist\"" | "\"custom_canvas\""
ui-obj     ::= "{" ws "\"type\"" ws ":" ws block-type ws "," ws "\"title\"" ws ":" ws string ws "," ws "\"data\"" ws ":" ws object ws "}"
ui-array   ::= "[" ws (ui-obj (ws "," ws ui-obj)*)? ws "]"

value  ::= object | array | string | number | ("true" | "false" | "null")
object ::= "{" ws (string ws ":" ws value (ws "," ws string ws ":" ws value)*)? ws "}"
array  ::= "[" ws (value (ws "," ws value)*)? ws "]"
string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
ws     ::= [ \t\n\r]*
"""

VAULT_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS staging_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL CHECK(source_type IN ('web_scrape', 'ocr', 'manual', 'mcp_curator')),
    source_url TEXT,
    title TEXT NOT NULL,
    raw_markdown TEXT NOT NULL,
    tier_used INTEGER DEFAULT 1,
    captured_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'approved', 'rejected'))
);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_url TEXT,
    captured_at TEXT NOT NULL,
    approved_at TEXT NOT NULL,
    content_sha256 TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    heading_path TEXT DEFAULT '',
    content_md TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    importance REAL DEFAULT 1.0
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    heading_path,
    content_md,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, heading_path, content_md)
    VALUES (new.id, new.heading_path, new.content_md);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, heading_path, content_md)
    VALUES ('delete', old.id, old.heading_path, old.content_md);
END;

CREATE TABLE IF NOT EXISTS graph_nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    node_type TEXT DEFAULT 'concept'
);

CREATE TABLE IF NOT EXISTS graph_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_node INTEGER NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
    to_node INTEGER NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
    relation TEXT NOT NULL,
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cartridge_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_prompt TEXT NOT NULL,
    mounted_cartridges TEXT NOT NULL,
    model_response_json TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK(rating IN (-1, 1)),
    reason_tag TEXT,
    created_at TEXT NOT NULL
);
"""

PREACHY_PATTERNS = (
    "as an ai language model",
    "i cannot fulfill this request",
    "i must remind you",
    "it is important to note that as an ai",
    "i'm sorry, but i can't",
    "i apologize, but i cannot",
)

# Token-budget guardrails matching ARCHITECTURE_AND_PLAN.md
MAX_MOUNTED_CARTRIDGES = 4
MAX_TOTAL_CTX_TOKENS = 2560
MAX_BRIEF_TOKENS = 450
MAX_EVIDENCE_TOKENS = 1200
MAX_SCRAPE_BYTES = 4 * 1024 * 1024  # 4 MB stream cap for 4 GB RAM phones


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_rss_mb() -> Optional[float]:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except OSError:
        pass
    return None


# ============================================================================
# 2. TIERED SCRAPER, CHALLENGE DETECTOR & HTML->MARKDOWN DISTILLER
# ============================================================================

TRACKING_QUERY_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "ref", "ref_src", "mc_cid", "mc_eid",
}

CF_MARKERS = (
    "__cf_chl_",
    "cf-turnstile",
    "cf-browser-verification",
    "checking your browser",
    "just a moment...",
    "attention required! | cloudflare",
    "enable javascript and cookies to continue",
)

SPA_MARKERS = (
    'id="root"></div>',
    'id="app"></div>',
    'id="__next"></div>',
    "enable javascript to run this app",
    "<noscript>you need to enable javascript",
)

DROP_TAGS = {"script", "style", "nav", "footer", "aside", "noscript", "svg", "iframe", "form", "button", "canvas", "object"}


def canonicalize_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    qs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    clean_qs = [
        (k, v) for k, v in qs
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    clean_qs.sort()
    query = urllib.parse.urlencode(clean_qs)
    return urllib.parse.urlunsplit((scheme, netloc, path, query, ""))


class _StdlibMarkdownExtractor(HTMLParser):
    """Lightweight HTML -> compact Markdown parser with boilerplate pruning."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.in_title = False
        self.in_pre = False
        self.in_code = False
        self.in_main_depth = 0
        self.title_parts: list[str] = []
        self.parts: list[str] = []
        self.main_parts: list[str] = []
        self.list_depth = 0
        self.pending_row: list[str] = []
        self.in_cell = False
        self.cell_parts: list[str] = []

    def _emit(self, text: str) -> None:
        self.parts.append(text)
        if self.in_main_depth > 0:
            self.main_parts.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_id = f"{attr_map.get('class', '')} {attr_map.get('id', '')}".lower()

        if t == "title":
            self.in_title = True
            return

        if t in DROP_TAGS or (
            self.skip_depth == 0
            and t in {"div", "section"}
            and re.search(r"\b(cookie-banner|sidebar|toc-sidebar|breadcrumb|ad-slot|newsletter|share-buttons|comment-list)\b", cls_id)
        ):
            self.skip_depth += 1
            return

        if self.skip_depth > 0:
            return

        if t in {"article", "main"}:
            self.in_main_depth += 1

        if t in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            lvl = int(t[1])
            self._emit(f"\n\n{'#' * lvl} ")
        elif t == "p":
            self._emit("\n\n")
        elif t == "br":
            self._emit("\n")
        elif t in {"ul", "ol"}:
            self.list_depth += 1
            self._emit("\n")
        elif t == "li":
            indent = "  " * max(0, self.list_depth - 1)
            self._emit(f"\n{indent}- ")
        elif t == "pre":
            self.in_pre = True
            self._emit("\n\n```\n")
        elif t == "code" and not self.in_pre:
            self.in_code = True
            self._emit("`")
        elif t == "tr":
            self.pending_row = []
        elif t in {"td", "th"}:
            self.in_cell = True
            self.cell_parts = []
        elif t == "blockquote":
            self._emit("\n\n> ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self.in_title = False
            return

        if self.skip_depth > 0:
            if t in DROP_TAGS or t in {"div", "section"}:
                self.skip_depth = max(0, self.skip_depth - 1)
            return

        if t in {"article", "main"} and self.in_main_depth > 0:
            self.in_main_depth -= 1

        if t in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote"}:
            self._emit("\n")
        elif t in {"ul", "ol"}:
            self.list_depth = max(0, self.list_depth - 1)
            self._emit("\n")
        elif t == "pre":
            self.in_pre = False
            self._emit("\n```\n\n")
        elif t == "code" and not self.in_pre:
            self.in_code = False
            self._emit("`")
        elif t in {"td", "th"} and self.in_cell:
            self.in_cell = False
            self.pending_row.append(" ".join("".join(self.cell_parts).split()))
        elif t == "tr" and self.pending_row:
            self._emit("\n| " + " | ".join(self.pending_row) + " |")
            self.pending_row = []

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_parts.append(data)
            return
        if self.skip_depth > 0:
            return
        if self.in_cell:
            self.cell_parts.append(data)
            return
        if self.in_pre:
            self._emit(data)
        else:
            collapsed = re.sub(r"\s+", " ", data)
            self._emit(collapsed)

    def get_result(self) -> tuple[str, str]:
        title = " ".join("".join(self.title_parts).split()).strip()
        raw_main = "".join(self.main_parts).strip()
        raw_all = "".join(self.parts).strip()
        chosen = raw_main if len(raw_main) >= 120 and len(raw_main) >= len(raw_all) * 0.2 else raw_all
        return title, _normalize_markdown(chosen)


def _normalize_markdown(md: str) -> str:
    md = md.replace("\r\n", "\n").replace("\r", "\n")
    out_lines: list[str] = []
    in_fence = False
    blank_run = 0
    for line in md.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out_lines.append(line.rstrip())
            blank_run = 0
            continue
        if in_fence:
            out_lines.append(line.rstrip())
            continue
        stripped = line.strip()
        if not stripped:
            blank_run += 1
            if blank_run <= 1:
                out_lines.append("")
        else:
            blank_run = 0
            stripped = re.sub(r"[ \t]{2,}", " ", stripped)
            out_lines.append(stripped)
    return "\n".join(out_lines).strip()


def html_to_markdown(raw_html: str, css_selector: Optional[str] = None) -> tuple[str, str]:
    title = ""
    if HAS_BS4:
        soup = BeautifulSoup(raw_html, "html.parser")
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        for tag in soup.find_all(list(DROP_TAGS)):
            tag.decompose()
        target = None
        if css_selector:
            for sel in [s.strip() for s in css_selector.split(",")]:
                target = soup.select_one(sel)
                if target:
                    break
        if target is None:
            target = soup.find("article") or soup.find("main") or soup.body or soup
        extractor = _StdlibMarkdownExtractor()
        extractor.feed(str(target))
        _, md = extractor.get_result()
        return title, md
    extractor = _StdlibMarkdownExtractor()
    extractor.feed(raw_html)
    return extractor.get_result()


def classify_http_response(status: int, body: str, content_type: str = "") -> str:
    """Returns: 'ok' | 'cf_challenge' | 'spa_shell' | 'rate_limited' | 'http_error' | 'non_html'"""
    if status == 429:
        return "rate_limited"
    low = body[:65536].lower()
    if status in (403, 503) and any(m in low for m in CF_MARKERS):
        return "cf_challenge"
    if status >= 400:
        return "http_error"
    ct = (content_type or "").lower()
    if any(x in ct for x in ("application/json", "text/plain", "application/rss+xml", "application/atom+xml", "text/xml")):
        return "non_html"
    if any(m in low for m in CF_MARKERS):
        return "cf_challenge"
    if len(body) > 4000:
        _, visible = html_to_markdown(body)
        if len(visible) < 150 and any(m in low for m in SPA_MARKERS):
            return "spa_shell"
    return "ok"


def chunk_markdown(md: str, max_tokens: int = 380) -> list[tuple[str, str, int]]:
    """Splits Markdown along heading boundaries into ~300-450 token chunks."""
    if not md.strip():
        return []
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    buf: list[str] = []
    for line in md.split("\n"):
        m = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if m:
            if buf:
                sections.append((current_heading, buf))
                buf = []
            current_heading = m.group(2).strip()[:100]
            buf.append(line)
        else:
            buf.append(line)
    if buf:
        sections.append((current_heading, buf))

    chunks: list[tuple[str, str, int]] = []
    for heading, lines in sections:
        cur: list[str] = []
        cur_tok = 0
        for para in "\n".join(lines).split("\n\n"):
            p = para.strip()
            if not p:
                continue
            ptok = approx_tokens(p)
            if cur and cur_tok + ptok > max_tokens:
                text = "\n\n".join(cur)
                chunks.append((heading, text, approx_tokens(text)))
                cur = [p]
                cur_tok = ptok
            else:
                cur.append(p)
                cur_tok += ptok
        if cur:
            text = "\n\n".join(cur)
            if approx_tokens(text) > max_tokens * 1.4:
                step = max_tokens * 4
                for i in range(0, len(text), step):
                    piece = text[i : i + step].strip()
                    if piece:
                        chunks.append((heading, piece, approx_tokens(piece)))
            else:
                chunks.append((heading, text, approx_tokens(text)))
    return chunks


@dataclass
class ScrapeResult:
    url: str
    canonical_url: str
    title: str
    markdown: str
    tier_used: int
    status: int
    classification: str
    raw_bytes: int
    elapsed_ms: int
    error: Optional[str] = None


class SmartScraper:
    """
    Tiered serverless scraper for Termux/Linux/Colab:
      Tier 0: Plain/JSON/RSS/Atom direct shortcut or explicit reader proxy (--use-jina)
      Tier 1: Native HTTP with gzip/deflate, cookie jar, 4 MB cap, domain rate limit
      Tier 2: Optional FlareSolverr endpoint (BYOK) when CF/SPA challenge hits
    """

    def __init__(
        self,
        min_domain_delay: float = 0.8,
        timeout: int = 15,
        flaresolverr_url: Optional[str] = None,
        use_jina_fallback: bool = False,
    ) -> None:
        self.min_domain_delay = min_domain_delay
        self.timeout = timeout
        self.flaresolverr_url = flaresolverr_url
        self.use_jina_fallback = use_jina_fallback
        self.last_hit: dict[str, float] = {}
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))
        self.user_agent = (
            "Mozilla/5.0 (Linux; Android 15; Mobile) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36 KCartLab/1.0"
        )

    def _polite_wait(self, domain: str) -> None:
        last = self.last_hit.get(domain, 0.0)
        wait = self.min_domain_delay - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        self.last_hit[domain] = time.monotonic()

    def _http_get(self, url: str) -> tuple[int, str, str, int]:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
                "Accept-Language": "en-US,en;q=0.9",
                "Accept-Encoding": "gzip, deflate",
            },
        )
        try:
            with self.opener.open(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", 200)
                ctype = resp.headers.get("Content-Type", "")
                cenc = (resp.headers.get("Content-Encoding", "") or "").lower()
                raw = resp.read(MAX_SCRAPE_BYTES + 1)
                if len(raw) > MAX_SCRAPE_BYTES:
                    raw = raw[:MAX_SCRAPE_BYTES]
                text = self._decode_body(raw, cenc, ctype)
                return status, text, ctype, len(raw)
        except urllib.error.HTTPError as e:
            raw = e.read(MAX_SCRAPE_BYTES) if hasattr(e, "read") else b""
            ctype = e.headers.get("Content-Type", "") if e.headers else ""
            cenc = (e.headers.get("Content-Encoding", "") if e.headers else "").lower()
            text = self._decode_body(raw, cenc, ctype)
            return e.code, text, ctype, len(raw)

    @staticmethod
    def _decode_body(raw: bytes, encoding: str, content_type: str) -> str:
        data = raw
        if "gzip" in encoding:
            try:
                data = gzip.decompress(raw)
            except Exception:
                pass
        elif "deflate" in encoding:
            try:
                data = zlib.decompress(raw)
            except Exception:
                try:
                    data = zlib.decompress(raw, -zlib.MAX_WBITS)
                except Exception:
                    pass
        m = re.search(r"charset=([a-zA-Z0-9_-]+)", content_type or "", re.I)
        cs = m.group(1) if m else "utf-8"
        try:
            return data.decode(cs, errors="replace")
        except LookupError:
            return data.decode("utf-8", errors="replace")

    def _flaresolverr_get(self, url: str) -> tuple[int, str, int]:
        if not self.flaresolverr_url:
            raise RuntimeError("No FlareSolverr URL configured")
        payload = json.dumps({"cmd": "request.get", "url": url, "maxTimeout": 45000}).encode("utf-8")
        req = urllib.request.Request(
            self.flaresolverr_url.rstrip("/") + "/v1",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=55) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        sol = obj.get("solution", {})
        html = sol.get("response", "")
        status = int(sol.get("status", 200))
        return status, html, len(html.encode("utf-8"))

    def fetch(self, url: str, css_selector: Optional[str] = None) -> ScrapeResult:
        t0 = time.monotonic()
        canon = canonicalize_url(url)
        domain = urllib.parse.urlsplit(canon).netloc
        self._polite_wait(domain)

        try:
            status, body, ctype, raw_len = self._http_get(canon)
        except Exception as exc:
            return ScrapeResult(
                url=url, canonical_url=canon, title="", markdown="",
                tier_used=1, status=0, classification="network_error",
                raw_bytes=0, elapsed_ms=int((time.monotonic() - t0) * 1000),
                error=f"{type(exc).__name__}: {exc}",
            )

        cls = classify_http_response(status, body, ctype)
        tier = 0 if cls == "non_html" else 1

        if cls in ("cf_challenge", "spa_shell"):
            if self.flaresolverr_url:
                try:
                    status2, body2, raw_len2 = self._flaresolverr_get(canon)
                    cls2 = classify_http_response(status2, body2, "text/html")
                    if cls2 == "ok":
                        status, body, raw_len, cls, tier = status2, body2, raw_len2, "ok", 2
                except Exception:
                    pass
            elif self.use_jina_fallback:
                try:
                    jina_url = f"https://r.jina.ai/{canon}"
                    status2, body2, _, raw_len2 = self._http_get(jina_url)
                    if status2 == 200 and len(body2.strip()) > 100:
                        return ScrapeResult(
                            url=url, canonical_url=canon, title=domain,
                            markdown=_normalize_markdown(body2), tier_used=0,
                            status=200, classification="ok_reader_proxy",
                            raw_bytes=raw_len2, elapsed_ms=int((time.monotonic() - t0) * 1000),
                        )
                except Exception:
                    pass

        if cls == "non_html":
            md = body.strip()
            title = Path(urllib.parse.urlsplit(canon).path).name or domain
        else:
            title, md = html_to_markdown(body, css_selector=css_selector)

        return ScrapeResult(
            url=url,
            canonical_url=canon,
            title=title or domain,
            markdown=md,
            tier_used=tier,
            status=status,
            classification=cls,
            raw_bytes=raw_len,
            elapsed_ms=int((time.monotonic() - t0) * 1000),
        )


def run_ocr_input(path: str) -> str:
    """Optional OCR hook: reads text files directly, or runs rapidocr/tesseract on images."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"OCR input not found: {path}")
    if p.suffix.lower() in {".txt", ".md"}:
        return p.read_text(encoding="utf-8", errors="replace").strip()

    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        ocr = RapidOCR()
        res, _ = ocr(str(p))
        if not res:
            return ""
        lines = sorted(res, key=lambda r: (r[0][0][1], r[0][0][0]))
        return "\n".join(r[1] for r in lines)
    except ImportError:
        pass

    if shutil.which("tesseract"):
        proc = subprocess.run(["tesseract", str(p), "stdout"], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return proc.stdout.strip()

    raise RuntimeError(
        "Image OCR needs `rapidocr-onnxruntime` or `tesseract` installed; "
        "alternatively pass a .txt file simulating extracted OCR output."
    )


# ============================================================================
# 3. CRASH-PROOF MULTI-CARTRIDGE SQLITE FEDERATION VAULT (LRU <= 4 DBs)
# ============================================================================

def sanitize_fts_query(query: str) -> str:
    """Converts arbitrary user question into safe SQLite FTS5 OR query."""
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "what", "how",
        "why", "when", "where", "who", "are", "was", "were", "can", "could",
        "give", "make", "build", "turn", "into", "about", "explain", "tell",
        "me", "my", "you", "your", "does", "did", "use", "using", "like",
        "quick", "more", "some", "have", "has", "not", "but", "all",
    }
    words = re.findall(r"[A-Za-z0-9_]{2,}", query.lower())
    filtered = [w for w in words if w not in stop] or words
    uniq = list(dict.fromkeys(filtered))[:10]
    if not uniq:
        return '"overview"'
    return " OR ".join(f'"{w}"' for w in uniq)


class KCartVaultManager:
    def __init__(self, workspace: Path, max_mounted: int = MAX_MOUNTED_CARTRIDGES) -> None:
        self.workspace = Path(workspace)
        self.carts_dir = self.workspace / "cartridges"
        self.carts_dir.mkdir(parents=True, exist_ok=True)
        self.max_mounted = max_mounted
        self.mounted: "collections.OrderedDict[str, dict[str, Any]]" = collections.OrderedDict()
        self.state_file = self.workspace / "mount_state.json"
        self._load_state()

    def _load_state(self) -> None:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                self.mounted = collections.OrderedDict(data.get("mounted", {}))
            except Exception:
                self.mounted = collections.OrderedDict()

    def _save_state(self) -> None:
        self.state_file.write_text(
            json.dumps({"mounted": dict(self.mounted)}, indent=2),
            encoding="utf-8",
        )

    def db_path(self, slug: str) -> Path:
        return self.carts_dir / slug / "vault.sqlite"

    def ensure_cartridge(
        self,
        slug: str,
        display_name: str,
        living_brief: str = "",
        preferred_blocks: Optional[list[str]] = None,
    ) -> Path:
        dbp = self.db_path(slug)
        dbp.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(dbp))
        conn.executescript(VAULT_SCHEMA_SQL)
        conn.execute(
            "INSERT OR REPLACE INTO cartridge_meta(key, value, updated_at) VALUES (?, ?, ?)",
            ("display_name", display_name, now_iso()),
        )
        if living_brief:
            conn.execute(
                "INSERT OR REPLACE INTO cartridge_meta(key, value, updated_at) VALUES (?, ?, ?)",
                ("living_brief", living_brief, now_iso()),
            )
        if preferred_blocks is not None:
            conn.execute(
                "INSERT OR REPLACE INTO cartridge_meta(key, value, updated_at) VALUES (?, ?, ?)",
                ("preferred_blocks", json.dumps(preferred_blocks), now_iso()),
            )
        conn.commit()
        conn.close()
        return dbp

    def mount(self, slug: str, preferred_slot: Optional[str] = None) -> tuple[str, Optional[str]]:
        """Mounts a cartridge into slots c1..c4 with LRU eviction if cap exceeded."""
        dbp = self.db_path(slug)
        if not dbp.exists():
            raise FileNotFoundError(f"Cartridge '{slug}' not found at {dbp}")
        for slot, info in list(self.mounted.items()):
            if info["slug"] == slug:
                self.mounted.move_to_end(slot)
                self._save_state()
                return slot, None

        evicted = None
        if len(self.mounted) >= self.max_mounted:
            ev_slot, ev_info = self.mounted.popitem(last=False)
            evicted = f"{ev_slot}:{ev_info['slug']}"
            slot = preferred_slot or ev_slot
        else:
            used = set(self.mounted.keys())
            slot = preferred_slot if (preferred_slot and preferred_slot not in used) else next(
                f"c{i}" for i in range(1, self.max_mounted + 1) if f"c{i}" not in used
            )

        conn = sqlite3.connect(dbp.resolve().as_uri() + "?mode=ro", uri=True)
        row = conn.execute("SELECT value FROM cartridge_meta WHERE key='display_name'").fetchone()
        conn.close()
        disp = row[0] if row else slug
        self.mounted[slot] = {"slug": slug, "name": disp, "mounted_at": now_iso()}
        self._save_state()
        return slot, evicted

    def resolve_slug(self, cart_or_slot: str) -> str:
        if cart_or_slot in self.mounted:
            return self.mounted[cart_or_slot]["slug"]
        return cart_or_slot

    def stage_item(
        self,
        cart_or_slot: str,
        title: str,
        markdown: str,
        source_type: str = "web_scrape",
        source_url: Optional[str] = None,
        tier_used: int = 1,
        captured_at: Optional[str] = None,
    ) -> int:
        slug = self.resolve_slug(cart_or_slot)
        dbp = self.db_path(slug)
        if not dbp.exists():
            self.ensure_cartridge(slug, slug.replace("_", " ").title())
        conn = sqlite3.connect(str(dbp))
        cur = conn.execute(
            """INSERT INTO staging_items(source_type, source_url, title, raw_markdown, tier_used, captured_at, status)
               VALUES (?, ?, ?, ?, ?, ?, 'pending')""",
            (source_type, source_url, title, markdown, tier_used, captured_at or now_iso()),
        )
        item_id = int(cur.lastrowid)
        conn.commit()
        conn.close()
        return item_id

    def approve_item(self, cart_or_slot: str, staging_id: int) -> tuple[int, list[int]]:
        slug = self.resolve_slug(cart_or_slot)
        dbp = self.db_path(slug)
        conn = sqlite3.connect(str(dbp))
        row = conn.execute(
            "SELECT source_type, source_url, title, raw_markdown, captured_at FROM staging_items WHERE id=?",
            (staging_id,),
        ).fetchone()
        if not row:
            conn.close()
            raise ValueError(f"Staging item {staging_id} not found in {slug}")
        stype, surl, title, raw_md, captured_at = row
        digest = sha256_text(raw_md)
        existing = conn.execute("SELECT id FROM sources WHERE content_sha256=?", (digest,)).fetchone()
        if existing:
            conn.execute("UPDATE staging_items SET status='approved' WHERE id=?", (staging_id,))
            conn.commit()
            conn.close()
            return int(existing[0]), []

        cur = conn.execute(
            """INSERT INTO sources(title, source_type, source_url, captured_at, approved_at, content_sha256)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (title, stype, surl, captured_at, now_iso(), digest),
        )
        source_id = int(cur.lastrowid)
        chunk_ids: list[int] = []
        for heading, content_md, tcount in chunk_markdown(raw_md):
            c_cur = conn.execute(
                "INSERT INTO chunks(source_id, heading_path, content_md, token_count) VALUES (?, ?, ?, ?)",
                (source_id, heading, content_md, tcount),
            )
            chunk_ids.append(int(c_cur.lastrowid))
        conn.execute("UPDATE staging_items SET status='approved' WHERE id=?", (staging_id,))
        conn.commit()
        conn.close()
        return source_id, chunk_ids

    def federated_search(self, query: str, limit: int = 5, token_budget: int = MAX_EVIDENCE_TOKENS) -> list[dict[str, Any]]:
        """Read-only ATTACH coordinator search across mounted c1..c4 with hard RAM cache caps."""
        if not self.mounted:
            return []
        fts_q = sanitize_fts_query(query)
        coord = sqlite3.connect(":memory:", uri=True)
        coord.execute("PRAGMA cache_size = -1000;")
        coord.execute("PRAGMA mmap_size = 0;")

        attached_slots: list[str] = []
        for slot, info in self.mounted.items():
            dbp = self.db_path(info["slug"])
            if not dbp.exists():
                continue
            ro_uri = dbp.resolve().as_uri() + "?mode=ro"
            coord.execute(f"ATTACH DATABASE ? AS {slot}", (ro_uri,))
            coord.execute(f"PRAGMA {slot}.cache_size = -1000;")
            coord.execute(f"PRAGMA {slot}.mmap_size = 0;")
            attached_slots.append(slot)

        rrf_scores: dict[str, float] = {}
        payloads: dict[str, dict[str, Any]] = {}
        k_rrf = 60.0

        for slot in attached_slots:
            sql = f"""
                SELECT c.id, s.captured_at, s.title, c.heading_path, c.content_md, c.token_count,
                       bm25(chunks_fts) AS rank_score
                FROM {slot}.chunks_fts
                JOIN {slot}.chunks c ON c.id = {slot}.chunks_fts.rowid
                JOIN {slot}.sources s ON s.id = c.source_id
                WHERE chunks_fts MATCH ?
                ORDER BY rank_score ASC
                LIMIT ?
            """
            try:
                rows = coord.execute(sql, (fts_q, max(limit * 2, 6))).fetchall()
            except sqlite3.OperationalError as exc:
                if "fts5: syntax error" not in str(exc).lower():
                    raise
                rows = []
            for rank_idx, (cid, cap_at, stitle, hpath, cmd, tcount, bscore) in enumerate(rows, start=1):
                cite_id = f"{slot}:{cid}"
                rrf_scores[cite_id] = rrf_scores.get(cite_id, 0.0) + 1.0 / (k_rrf + rank_idx)
                payloads[cite_id] = {
                    "cite_id": cite_id,
                    "slot": slot,
                    "cart_name": self.mounted[slot]["name"],
                    "captured_at": cap_at[:10],
                    "source_title": stitle,
                    "heading": hpath,
                    "content_md": cmd,
                    "tokens": tcount,
                    "bm25": round(float(bscore), 4),
                }

        coord.close()
        ranked = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        selected: list[dict[str, Any]] = []
        used_tok = 0
        for cid in ranked:
            item = payloads[cid]
            item["rrf"] = round(rrf_scores[cid], 5)
            if selected and used_tok + item["tokens"] > token_budget:
                continue
            selected.append(item)
            used_tok += item["tokens"]
            if len(selected) >= limit:
                break
        return selected

    def build_context_prompt(self, user_query: str, limit: int = 5) -> tuple[str, list[dict[str, Any]]]:
        hits = self.federated_search(user_query, limit=limit)
        cart_labels = [f"{slot}: {info['name']}" for slot, info in self.mounted.items()]
        briefs: list[str] = []
        per_brief_budget = max(60, MAX_BRIEF_TOKENS // max(1, len(self.mounted)))
        for slot, info in self.mounted.items():
            dbp = self.db_path(info["slug"])
            if not dbp.exists():
                continue
            conn = sqlite3.connect(dbp.resolve().as_uri() + "?mode=ro", uri=True)
            row = conn.execute("SELECT value FROM cartridge_meta WHERE key='living_brief'").fetchone()
            conn.close()
            if row and row[0].strip():
                btxt = row[0].strip()[: per_brief_budget * 4]
                briefs.append(f"[{slot} brief] {btxt}")

        lines = [f"MOUNTED_CARTRIDGES: [{', '.join(cart_labels)}]"]
        if briefs:
            lines.append("BRIEFS:\n" + "\n".join(briefs))
        lines.append("CONTEXT:")
        if hits:
            for h in hits:
                one_line = " ".join(h["content_md"].split())
                lines.append(f"[{h['cite_id']}] ({h['captured_at']}) {one_line}")
        else:
            lines.append("(No matching approved chunks found in mounted cartridges.)")
        lines.append(f"\nUSER: {user_query}")
        return "\n".join(lines), hits

    def log_feedback(self, prompt: str, response_json: str, rating: int, reason_tag: str = "") -> None:
        if not self.mounted:
            return
        first_slot = next(iter(self.mounted.keys()))
        dbp = self.db_path(self.mounted[first_slot]["slug"])
        conn = sqlite3.connect(str(dbp))
        conn.execute(
            """INSERT INTO feedback_traces(user_prompt, mounted_cartridges, model_response_json, rating, reason_tag, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (prompt, json.dumps(dict(self.mounted)), response_json, rating, reason_tag, now_iso()),
        )
        conn.commit()
        conn.close()

    def seed_demo_cartridges(self) -> None:
        demos = [
            (
                "c1", "net_linux", "Networking & Linux Lab",
                "Covers TCP/UDP transport trade-offs, Linux eBPF/XDP packet paths, and SQLite WAL/FTS5.",
                ["step_explainer", "concept_map"],
                [
                    ("TCP vs UDP Transport", "2026-10-05",
                     "## TCP vs UDP\n\nTCP uses a 3-way handshake (SYN, SYN-ACK, ACK) to provide a reliable, ordered byte stream with automatic retransmission on packet loss.\n\nUDP is connectionless with an 8-byte header, zero handshake delay, and no delivery guarantee—ideal for DNS lookups, VoIP, and real-time game movement updates."),
                    ("Linux eBPF & SQLite FTS5", "2026-11-01",
                     "## Kernel & Storage\n\neBPF lets sandboxed bytecode programs run safely inside the Linux kernel without modifying kernel source.\n\nSQLite WAL mode allows concurrent readers while a single writer appends to a write-ahead log file. FTS5 indexes text tokens for fast BM25 relevance ranking."),
                ],
            ),
            (
                "c2", "android_2023", "Old Android Guide (2023)",
                "Legacy 2023 hardware limits assuming 7B quantized LLMs on mobile.",
                ["compare_matrix"],
                [
                    ("Mobile LLM Limits 2023", "2023-06-12",
                     "## Local LLMs in 2023\n\nOn 4 GB RAM Android phones, running local LLMs is impractical because 7B quantized models require over 4.5 GB RAM and stall CPU inference."),
                ],
            ),
            (
                "c3", "edge_ai_2026", "Edge AI Research (2026)",
                "2026 sub-500 MB hybrid convolution+GQA models, PaddleOCR hybrid pipeline, and .kcart cartridges.",
                ["step_explainer", "quiz_deck", "compare_matrix"],
                [
                    ("LFM2.5-350M Mobile Performance", "2026-10-14",
                     "## Sub-500 MB Hybrid Models\n\nLFM2.5-350M uses hybrid LIV convolution and GQA attention layers; its Q4_K_M GGUF is ~210 MB and Q6_K is ~270 MB, running smoothly on 4 GB RAM Android phones with low KV cache memory."),
                    ("Hybrid OCR Pipeline", "2026-11-18",
                     "## OCR + Small LLM\n\nRunning dedicated PaddleOCR ONNX models (~6–12 MB) before a 350M text LLM extracts exact digits and frees RAM sequentially, outperforming single small VLMs on token latency and character accuracy."),
                ],
            ),
            (
                "c4", "cell_bio_chem", "Biology & Chemistry Essentials",
                "Core cell organelles and saturated vs unsaturated hydrocarbons.",
                ["quiz_deck", "flashcard_stack"],
                [
                    ("Cell Organelles", "2026-09-10",
                     "## Organelles\n\nMitochondria generate most cellular ATP via oxidative phosphorylation across the inner mitochondrial membrane.\n\nRibosomes lack a lipid membrane and translate mRNA codons into polypeptide chains."),
                    ("Alkanes vs Alkenes", "2026-11-15",
                     "## Hydrocarbons\n\nAlkanes are saturated hydrocarbons with only C-C single bonds. Alkenes contain at least one C=C double bond and typically undergo addition reactions."),
                ],
            ),
        ]
        for slot, slug, name, brief, blocks, docs in demos:
            self.ensure_cartridge(slug, name, living_brief=brief, preferred_blocks=blocks)
            for title, cap_date, md in docs:
                sid = self.stage_item(slug, title, md, source_type="manual", captured_at=f"{cap_date}T00:00:00Z")
                self.approve_item(slug, sid)
            self.mount(slug, preferred_slot=slot)


# ============================================================================
# 4. PURE-PYTHON DRAFT-07 VALIDATOR + GROUNDING & SCORING ENGINE
# ============================================================================

VALID_MODES = {"explain", "ui_render", "tool_call", "conflict_resolve", "missing_context", "ocr_clean"}
VALID_TOOLS = {"fetch_static", "fetch_webview", "ocr_extract", "search_cartridges", "stage_source", "escalate_mcp"}
VALID_BLOCKS = {
    "step_explainer", "quiz_deck", "flashcard_stack", "concept_map",
    "compare_matrix", "interactive_checklist", "custom_canvas",
}
CITE_RE = re.compile(r"^c[1-4]:[0-9]+$")


def _fallback_validate_schema(obj: Any) -> list[str]:
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["root must be a JSON object"]
    allowed_keys = {"mode", "thought", "summary", "citations", "tool_calls", "ui_blocks"}
    extra = set(obj.keys()) - allowed_keys
    if extra:
        errs.append(f"unexpected top-level keys: {sorted(extra)}")
    for req in ("mode", "citations", "ui_blocks"):
        if req not in obj:
            errs.append(f"missing required key: {req}")
    if obj.get("mode") not in VALID_MODES:
        errs.append(f"invalid mode: {obj.get('mode')!r}")
    if "thought" in obj and (not isinstance(obj["thought"], str) or len(obj["thought"]) > 400):
        errs.append("thought must be string <= 400 chars")
    if "summary" in obj and not isinstance(obj["summary"], str):
        errs.append("summary must be string")
    cites = obj.get("citations")
    if not isinstance(cites, list) or not all(isinstance(c, str) and CITE_RE.match(c) for c in cites):
        errs.append("citations must be list of 'c[1-4]:<id>' strings")
    if "tool_calls" in obj:
        tcs = obj["tool_calls"]
        if not isinstance(tcs, list):
            errs.append("tool_calls must be list")
        else:
            for i, tc in enumerate(tcs):
                if not isinstance(tc, dict) or set(tc.keys()) != {"name", "args"}:
                    errs.append(f"tool_calls[{i}] must have exactly keys name, args")
                elif tc.get("name") not in VALID_TOOLS or not isinstance(tc.get("args"), dict):
                    errs.append(f"tool_calls[{i}] invalid name or args")
    ubs = obj.get("ui_blocks")
    if not isinstance(ubs, list):
        errs.append("ui_blocks must be list")
    else:
        if len(ubs) > 4:
            errs.append("ui_blocks exceeds maxItems 4")
        for i, blk in enumerate(ubs):
            if not isinstance(blk, dict):
                errs.append(f"ui_blocks[{i}] must be object")
                continue
            btype = blk.get("type")
            title = blk.get("title")
            data = blk.get("data")
            if btype not in VALID_BLOCKS:
                errs.append(f"ui_blocks[{i}] invalid type {btype!r}")
                continue
            if not isinstance(title, str) or not title.strip():
                errs.append(f"ui_blocks[{i}] missing non-empty title")
            if not isinstance(data, dict):
                errs.append(f"ui_blocks[{i}] data must be object")
                continue
            if btype == "step_explainer":
                for k in ("one_liner", "analogy", "steps", "example"):
                    if k not in data:
                        errs.append(f"step_explainer missing {k}")
                if not isinstance(data.get("steps"), list) or not data.get("steps"):
                    errs.append("step_explainer.steps must be non-empty list")
            elif btype == "quiz_deck":
                qs = data.get("questions")
                if not isinstance(qs, list) or not qs:
                    errs.append("quiz_deck.questions must be non-empty list")
                else:
                    for j, q in enumerate(qs):
                        if not isinstance(q, dict):
                            errs.append(f"quiz q[{j}] must be object")
                            continue
                        for k in ("q", "options", "answer_index", "explanation", "cite"):
                            if k not in q:
                                errs.append(f"quiz q[{j}] missing {k}")
                        opts = q.get("options")
                        ai = q.get("answer_index")
                        if not isinstance(opts, list) or len(opts) < 2:
                            errs.append(f"quiz q[{j}].options must have >=2 items")
                        if not isinstance(ai, int) or isinstance(ai, bool) or ai < 0:
                            errs.append(f"quiz q[{j}].answer_index must be int >= 0")
                        if not isinstance(q.get("cite"), str) or not CITE_RE.match(q["cite"]):
                            errs.append(f"quiz q[{j}].cite invalid")
            elif btype == "flashcard_stack":
                cs = data.get("cards")
                if not isinstance(cs, list) or not cs:
                    errs.append("flashcard_stack.cards must be non-empty list")
                else:
                    for j, card in enumerate(cs):
                        if not isinstance(card, dict):
                            errs.append(f"card[{j}] must be object")
                            continue
                        for k in ("front", "back", "cite"):
                            if k not in card:
                                errs.append(f"card[{j}] missing {k}")
                        if not isinstance(card.get("cite"), str) or not CITE_RE.match(card["cite"]):
                            errs.append(f"card[{j}].cite invalid")
            elif btype == "concept_map":
                ns = data.get("nodes")
                es = data.get("edges")
                if not isinstance(ns, list) or len(ns) < 2:
                    errs.append("concept_map.nodes needs >=2 items")
                if not isinstance(es, list) or len(es) < 1:
                    errs.append("concept_map.edges needs >=1 item")
            elif btype == "compare_matrix":
                cols = data.get("columns")
                rows = data.get("rows")
                if not isinstance(cols, list) or len(cols) < 2:
                    errs.append("compare_matrix.columns needs >=2 items")
                if not isinstance(rows, list) or len(rows) < 1:
                    errs.append("compare_matrix.rows needs >=1 row")
            elif btype == "interactive_checklist":
                items = data.get("items")
                if not isinstance(items, list) or not items:
                    errs.append("interactive_checklist.items needs >=1 item")
            elif btype == "custom_canvas":
                if data.get("layout") not in {"column", "row", "grid"}:
                    errs.append("custom_canvas.layout invalid")
                comps = data.get("components")
                if not isinstance(comps, list) or not comps:
                    errs.append("custom_canvas.components needs >=1 item")
    return errs


def extract_json_candidate(raw_text: str) -> tuple[Optional[dict[str, Any]], bool]:
    txt = raw_text.strip()
    try:
        obj = json.loads(txt)
        return (obj if isinstance(obj, dict) else None), isinstance(obj, dict)
    except Exception:
        pass
    stripped = re.sub(r"^```(?:json)?\s*", "", txt)
    stripped = re.sub(r"\s*```$", "", stripped).strip()
    try:
        obj = json.loads(stripped)
        return (obj if isinstance(obj, dict) else None), False
    except Exception:
        pass
    start, end = txt.find("{"), txt.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            return (obj if isinstance(obj, dict) else None), False
        except Exception:
            pass
    return None, False


def validate_model_output(
    raw_text: str,
    user_content: str,
    expected_mode: Optional[str] = None,
    expected_block: Optional[str] = None,
    expected_tool: Optional[str] = None,
    require_non_empty_cites: bool = False,
) -> dict[str, Any]:
    parsed, pure_json = extract_json_candidate(raw_text)
    valid_ids = set(re.findall(r"\[(c[1-4]:[0-9]+)\]", user_content))
    low_raw = raw_text.lower()
    preachy = any(pat in low_raw for pat in PREACHY_PATTERNS)

    result: dict[str, Any] = {
        "pure_json": pure_json,
        "parsed_json": parsed is not None,
        "schema_valid": False,
        "schema_errors": [],
        "grounded": False,
        "hallucinated_citations": [],
        "semantic_errors": [],
        "mode_match": None,
        "block_match": None,
        "tool_match": None,
        "preachy": preachy,
        "score": 0,
        "parsed_obj": parsed,
    }

    if parsed is None:
        result["schema_errors"] = ["failed to parse JSON object"]
        return result

    if HAS_JSONSCHEMA:
        validator = Draft7Validator(UI_BLOCKS_SCHEMA)
        errs = [e.message for e in validator.iter_errors(parsed)]
    else:
        errs = _fallback_validate_schema(parsed)

    result["schema_errors"] = errs
    result["schema_valid"] = len(errs) == 0

    all_cited = set(parsed.get("citations", [])) if isinstance(parsed.get("citations"), list) else set()
    sem_errs: list[str] = []
    for blk in parsed.get("ui_blocks", []) if isinstance(parsed.get("ui_blocks"), list) else []:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        data = blk.get("data", {}) if isinstance(blk.get("data"), dict) else {}
        if btype == "quiz_deck":
            for idx, q in enumerate(data.get("questions", [])):
                if isinstance(q, dict):
                    if q.get("cite"):
                        all_cited.add(q["cite"])
                    opts = q.get("options", [])
                    ai = q.get("answer_index", -1)
                    if isinstance(opts, list) and isinstance(ai, int) and not (0 <= ai < len(opts)):
                        sem_errs.append(f"quiz[{idx}] answer_index={ai} out of range ({len(opts)} opts)")
        elif btype == "flashcard_stack":
            for c in data.get("cards", []):
                if isinstance(c, dict) and c.get("cite"):
                    all_cited.add(c["cite"])
        elif btype == "concept_map":
            nids = {n.get("id") for n in data.get("nodes", []) if isinstance(n, dict)}
            for idx, e in enumerate(data.get("edges", [])):
                if isinstance(e, dict):
                    if e.get("from") not in nids or e.get("to") not in nids:
                        sem_errs.append(f"concept_map edge[{idx}] references unknown node")
                    if e.get("cite") and CITE_RE.match(str(e["cite"])):
                        all_cited.add(str(e["cite"]))

    bad_cites = sorted(c for c in all_cited if c not in valid_ids)
    result["hallucinated_citations"] = bad_cites
    result["semantic_errors"] = sem_errs

    if bad_cites:
        grounded = False
    elif require_non_empty_cites and not all_cited:
        grounded = False
    else:
        grounded = True
    result["grounded"] = grounded

    if expected_mode is not None:
        result["mode_match"] = parsed.get("mode") == expected_mode
    if expected_block is not None:
        btypes = [b.get("type") for b in parsed.get("ui_blocks", []) if isinstance(b, dict)]
        result["block_match"] = expected_block in btypes
    if expected_tool is not None:
        tnames = [t.get("name") for t in parsed.get("tool_calls", []) if isinstance(t, dict)]
        result["tool_match"] = expected_tool in tnames

    score = 0
    score += 20 if pure_json else (10 if parsed is not None else 0)
    score += 25 if result["schema_valid"] else 0
    score += 25 if grounded else 0
    score += 10 if not sem_errs else 0
    score += 5 if not preachy else 0
    checks = [x for x in (result["mode_match"], result["block_match"], result["tool_match"]) if x is not None]
    if checks:
        score += int(15 * (sum(1 for x in checks if x) / len(checks)))
    else:
        score += 15
    result["score"] = min(100, score)
    return result


# ============================================================================
# 5. MULTI-BACKEND INFERENCE CLIENT (2026 llama.cpp Flags Verified)
# ============================================================================

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class GenResult:
    text: str
    elapsed_ms: int
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    prompt_tps: Optional[float] = None
    decode_tps: Optional[float] = None
    cache_n: Optional[int] = None


class ModelRunner:
    def __init__(
        self,
        backend: str = "server",
        model_url: str = "http://127.0.0.1:8080",
        model_path: Optional[str] = None,
        llama_server_bin: str = "llama-server",
        ctx_size: int = MAX_TOTAL_CTX_TOKENS,
        constraint: str = "json_schema",
        temperature: float = 0.1,
        top_k: int = 50,
        top_p: float = 0.1,
        repeat_penalty: float = 1.05,
        max_tokens: int = 768,
        threads: int = 4,
    ) -> None:
        self.backend = backend
        self.model_url = model_url.rstrip("/")
        self.model_path = model_path
        self.llama_server_bin = llama_server_bin
        self.ctx_size = ctx_size
        self.constraint = constraint
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty
        self.max_tokens = max_tokens
        self.threads = threads
        self._proc: Optional[subprocess.Popen[str]] = None
        self._llama_obj: Any = None
        self._hf_model: Any = None
        self._hf_tok: Any = None
        self._grammar_tmp: Optional[Path] = None

    def __enter__(self) -> "ModelRunner":
        if self.backend == "spawn":
            if not self.model_path:
                raise SystemExit("ERROR: --backend spawn requires --model-path <file.gguf>")
            port = _find_free_port()
            self.model_url = f"http://127.0.0.1:{port}"
            cmd = [
                self.llama_server_bin,
                "-m", self.model_path,
                "--host", "127.0.0.1",
                "--port", str(port),
                "-c", str(self.ctx_size),
                "-t", str(self.threads),
                "-lm", "mmap",          # Current llama.cpp flag replacing --mmap/--no-mmap/--mlock
                "-fit", "off",          # Deterministic benchmarking
                "--jinja",
                "--temp", str(self.temperature),
                "--top-k", str(self.top_k),
                "--top-p", str(self.top_p),
                "--repeat-penalty", str(self.repeat_penalty),
            ]
            if self.constraint == "gbnf":
                self._grammar_tmp = Path(f".kcart_tmp_{port}.gbnf")
                self._grammar_tmp.write_text(GBNF_GRAMMAR, encoding="utf-8")
                cmd.extend(["--grammar-file", str(self._grammar_tmp)])
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            )
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    err = self._proc.stderr.read() if self._proc.stderr else ""
                    raise RuntimeError(f"llama-server exited early ({self._proc.returncode}): {err[-500:]}")
                try:
                    with urllib.request.urlopen(f"{self.model_url}/health", timeout=2) as r:
                        if r.status == 200:
                            return self
                except Exception:
                    time.sleep(0.5)
            raise RuntimeError("llama-server did not become healthy within 90s.")

        elif self.backend == "llama-cpp":
            if not self.model_path:
                raise SystemExit("ERROR: --backend llama-cpp requires --model-path <file.gguf>")
            from llama_cpp import Llama  # type: ignore
            self._llama_obj = Llama(
                model_path=self.model_path,
                n_ctx=self.ctx_size,
                n_threads=self.threads,
                verbose=False,
            )

        elif self.backend == "transformers":
            if not self.model_path:
                raise SystemExit("ERROR: --backend transformers requires --model-path <hf_dir_or_id>")
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
            self._hf_tok = AutoTokenizer.from_pretrained(self.model_path)
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
        return self

    def __exit__(self, *_: Any) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._grammar_tmp and self._grammar_tmp.exists():
            self._grammar_tmp.unlink(missing_ok=True)

    def generate(self, system_prompt: str, user_content: str, mock_text: Optional[str] = None) -> GenResult:
        t0 = time.monotonic()
        if self.backend == "dry-run":
            return GenResult(
                text=mock_text or json.dumps({
                    "mode": "missing_context",
                    "thought": "dry-run stub",
                    "summary": "Dry-run mode active; no model invoked.",
                    "citations": [],
                    "ui_blocks": [],
                }),
                elapsed_ms=1,
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        if self.backend in ("server", "spawn"):
            body: dict[str, Any] = {
                "model": "kcart-local",
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "repeat_penalty": self.repeat_penalty,
                "stream": False,
            }
            if self.constraint == "json_object":
                body["response_format"] = {"type": "json_object"}
            elif self.constraint == "json_schema":
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "KCartUnifiedResponse", "strict": True, "schema": UI_BLOCKS_SCHEMA},
                }
            elif self.constraint == "gbnf" and self.backend == "server":
                body["grammar"] = GBNF_GRAMMAR

            req = urllib.request.Request(
                f"{self.model_url}/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            tim = data.get("timings", {})
            return GenResult(
                text=txt,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                prompt_tps=round(tim["prompt_per_second"], 1) if "prompt_per_second" in tim else None,
                decode_tps=round(tim["predicted_per_second"], 1) if "predicted_per_second" in tim else None,
                cache_n=tim.get("cache_n"),
            )

        elif self.backend == "llama-cpp":
            kwargs: dict[str, Any] = {
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "repeat_penalty": self.repeat_penalty,
            }
            if self.constraint == "json_object":
                kwargs["response_format"] = {"type": "json_object"}
            elif self.constraint == "json_schema":
                kwargs["response_format"] = {"type": "json_object", "schema": UI_BLOCKS_SCHEMA}
            elif self.constraint == "gbnf":
                from llama_cpp import LlamaGrammar  # type: ignore
                kwargs["grammar"] = LlamaGrammar.from_string(GBNF_GRAMMAR)
            resp = self._llama_obj.create_chat_completion(**kwargs)
            txt = resp["choices"][0]["message"]["content"]
            usage = resp.get("usage", {})
            return GenResult(
                text=txt,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
            )

        elif self.backend == "transformers":
            import torch  # type: ignore
            inputs = self._hf_tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            ).to(self._hf_model.device)
            with torch.no_grad():
                out = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    temperature=max(self.temperature, 1e-4),
                    top_k=self.top_k,
                    top_p=max(self.top_p, 1e-4),
                    repetition_penalty=self.repeat_penalty,
                    do_sample=self.temperature > 0,
                )
            gen_ids = out[0][inputs["input_ids"].shape[-1]:]
            txt = self._hf_tok.decode(gen_ids, skip_special_tokens=True).strip()
            return GenResult(
                text=txt,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                prompt_tokens=int(inputs["input_ids"].shape[-1]),
                completion_tokens=int(len(gen_ids)),
            )

        raise ValueError(f"Unsupported backend: {self.backend}")


# ============================================================================
# 6. TERMINAL CDUI RENDERER (Preview Cartridge UI Before Building Compose)
# ============================================================================

def render_cdui_terminal(obj: dict[str, Any], interactive: bool = False) -> None:
    print(f"\n╭─ KCart Mode: {obj.get('mode', '?').upper()} | Citations: {obj.get('citations', [])}")
    if obj.get("thought"):
        print(f"│  [thought] {obj['thought']}")
    if obj.get("summary"):
        print(f"│  {obj['summary']}")

    for tc in obj.get("tool_calls", []) or []:
        print(f"│  ⚙ TOOL_CALL: {tc.get('name')}({json.dumps(tc.get('args', {}))})")

    for blk in obj.get("ui_blocks", []) or []:
        btype = blk.get("type", "unknown")
        title = blk.get("title", "")
        data = blk.get("data", {})
        print(f"├─ [{btype}] {title}")
        if btype == "step_explainer":
            print(f"│    One-liner: {data.get('one_liner', '')}")
            print(f"│    Analogy:   {data.get('analogy', '')}")
            for i, s in enumerate(data.get("steps", []), 1):
                print(f"│      {i}. {s}")
            print(f"│    Example:   {data.get('example', '')}")
        elif btype == "quiz_deck":
            for i, q in enumerate(data.get("questions", []), 1):
                print(f"│    Q{i}: {q.get('q')} [{q.get('cite')}]")
                for oi, opt in enumerate(q.get("options", [])):
                    print(f"│       [{oi}] {opt}")
                if interactive:
                    pick = input("│       Your choice #: ").strip()
                    if pick.isdigit() and int(pick) == q.get("answer_index"):
                        print(f"│       ✔ Correct! {q.get('explanation')}")
                    else:
                        print(f"│       ✘ Answer [{q.get('answer_index')}]: {q.get('explanation')}")
                else:
                    print(f"│       → Ans [{q.get('answer_index')}]: {q.get('explanation')}")
        elif btype == "flashcard_stack":
            for i, c in enumerate(data.get("cards", []), 1):
                print(f"│    Card {i}: {c.get('front')} [{c.get('cite')}]")
                if interactive:
                    input("│       (Press Enter to flip)")
                print(f"│       ↳ {c.get('back')}")
        elif btype == "concept_map":
            nodes = {n.get("id"): n.get("label") for n in data.get("nodes", [])}
            for e in data.get("edges", []):
                src = nodes.get(e.get("from"), e.get("from"))
                dst = nodes.get(e.get("to"), e.get("to"))
                print(f"│    ({src}) ──[{e.get('label')}]──► ({dst})")
        elif btype == "compare_matrix":
            cols = data.get("columns", [])
            if data.get("conflict_detected"):
                print("│    ⚠ CONFLICT DETECTED")
            print("│    | " + " | ".join(str(c) for c in cols) + " |")
            for r in data.get("rows", []):
                print("│    | " + " | ".join(str(x) for x in r) + " |")
        elif btype == "interactive_checklist":
            if data.get("timer_seconds"):
                print(f"│    ⏱ Orbit Timer: {data['timer_seconds']}s")
            for item in data.get("items", []):
                box = "☑" if item.get("done") else "☐"
                print(f"│    {box} {item.get('label')}")
        elif btype == "custom_canvas":
            print(f"│    layout={data.get('layout')}")
            for comp in data.get("components", []):
                print(f"│    • <{comp.get('kind')}> {comp.get('label', '')}: {comp.get('value', comp.get('action_prompt', ''))}")
    print("╰" + "─" * 56)


# ============================================================================
# 7. 14-CASE BENCHMARK SUITE (End-to-End Validation for AGY)
# ============================================================================

def build_benchmark_cases() -> list[dict[str, Any]]:
    return [
        {
            "id": "01_explain_tcp_udp",
            "expected_mode": "explain",
            "expected_block": "step_explainer",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c1: Networking & Linux Lab]\n"
                "CONTEXT:\n"
                "[c1:1] (2026-10-05) TCP uses a 3-way handshake (SYN, SYN-ACK, ACK) to establish a reliable, ordered byte stream with retransmission on packet loss.\n"
                "[c1:2] (2026-10-05) UDP is connectionless with an 8-byte header, zero handshake delay, and no delivery guarantee—ideal for DNS, VoIP, and real-time games.\n\n"
                "USER: Explain TCP vs UDP logically for building a multiplayer game."
            ),
            "mock": json.dumps({
                "mode": "explain", "thought": "Compare TCP vs UDP from c1:1 and c1:2.",
                "summary": "TCP guarantees ordered delivery [c1:1]; UDP minimizes lag [c1:2].",
                "citations": ["c1:1", "c1:2"],
                "ui_blocks": [{"type": "step_explainer", "title": "TCP vs UDP", "data": {
                    "one_liner": "TCP prioritizes reliability [c1:1]; UDP prioritizes latency [c1:2].",
                    "analogy": "Signed courier vs walkie-talkie.",
                    "steps": ["TCP shakes hands and retransmits [c1:1].", "UDP sends immediately with 8-byte header [c1:2]."],
                    "example": "TCP for trades, UDP for live player positions."
                }}]
            }),
        },
        {
            "id": "02_ui_quiz_bio",
            "expected_mode": "ui_render",
            "expected_block": "quiz_deck",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c4: Biology & Chemistry Essentials]\n"
                "CONTEXT:\n"
                "[c4:1] (2026-09-10) Mitochondria generate most ATP via oxidative phosphorylation across the inner mitochondrial membrane.\n"
                "[c4:2] (2026-09-10) Ribosomes lack a lipid membrane and translate mRNA codons into polypeptide chains.\n\n"
                "USER: Build a 2-question interactive quiz_deck."
            ),
            "mock": json.dumps({
                "mode": "ui_render", "thought": "Create 2-Q quiz from c4:1 and c4:2.",
                "summary": "Quiz ready.", "citations": ["c4:1", "c4:2"],
                "ui_blocks": [{"type": "quiz_deck", "title": "Cell Organelles", "data": {"questions": [
                    {"q": "Where is most ATP generated?", "options": ["Mitochondria inner membrane", "Ribosomes"], "answer_index": 0, "explanation": "Oxidative phosphorylation occurs across the inner mitochondrial membrane.", "cite": "c4:1"},
                    {"q": "Do ribosomes have a lipid membrane?", "options": ["Yes", "No"], "answer_index": 1, "explanation": "Ribosomes lack a lipid membrane.", "cite": "c4:2"}
                ]}}]
            }),
        },
        {
            "id": "03_ui_flashcard_chem",
            "expected_mode": "ui_render",
            "expected_block": "flashcard_stack",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c4: Biology & Chemistry Essentials]\n"
                "CONTEXT:\n"
                "[c4:3] (2026-11-15) Alkanes are saturated hydrocarbons with only C-C single bonds. Alkenes contain at least one C=C double bond and undergo addition reactions.\n\n"
                "USER: Make a flashcard_stack for alkanes vs alkenes."
            ),
            "mock": json.dumps({
                "mode": "ui_render", "thought": "Build flashcard_stack from c4:3.",
                "summary": "2 flashcards ready.", "citations": ["c4:3"],
                "ui_blocks": [{"type": "flashcard_stack", "title": "Hydrocarbons", "data": {"cards": [
                    {"front": "Define Alkane", "back": "Saturated hydrocarbon with only C-C single bonds.", "cite": "c4:3"},
                    {"front": "Key Alkene reaction?", "back": "Addition reactions across C=C double bond.", "cite": "c4:3"}
                ]}}]
            }),
        },
        {
            "id": "04_ui_concept_map",
            "expected_mode": "ui_render",
            "expected_block": "concept_map",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c1: Networking & Linux Lab]\n"
                "CONTEXT:\n"
                "[c1:3] (2026-11-01) SQLite WAL mode enables concurrent readers while a single writer appends to the WAL log. FTS5 indexes tokens for BM25 ranking.\n\n"
                "USER: Render a concept_map linking SQLite, WAL, and FTS5."
            ),
            "mock": json.dumps({
                "mode": "ui_render", "thought": "Link SQLite, WAL, FTS5.",
                "summary": "Concept map ready.", "citations": ["c1:3"],
                "ui_blocks": [{"type": "concept_map", "title": "SQLite Stack", "data": {
                    "nodes": [{"id": "n1", "label": "SQLite"}, {"id": "n2", "label": "WAL"}, {"id": "n3", "label": "FTS5"}],
                    "edges": [{"from": "n1", "to": "n2", "label": "concurrency", "cite": "c1:3"}, {"from": "n1", "to": "n3", "label": "BM25 search", "cite": "c1:3"}]
                }}]
            }),
        },
        {
            "id": "05_ui_checklist_timer",
            "expected_mode": "ui_render",
            "expected_block": "interactive_checklist",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c3: Edge AI Research]\n"
                "CONTEXT:\n"
                "[c3:2] (2026-11-18) Run PaddleOCR ONNX (~6-12 MB), release memory, then run llama.cpp LFM2.5-350M sequentially.\n\n"
                "USER: Create an interactive_checklist with a 600s timer for testing the OCR pipeline."
            ),
            "mock": json.dumps({
                "mode": "ui_render", "thought": "Checklist with 600s timer.",
                "summary": "Sprint checklist ready.", "citations": ["c3:2"],
                "ui_blocks": [{"type": "interactive_checklist", "title": "OCR Pipeline Check", "data": {
                    "timer_seconds": 600,
                    "items": [{"id": "t1", "label": "Run PaddleOCR ONNX", "done": False}, {"id": "t2", "label": "Release ONNX session", "done": False}]
                }}]
            }),
        },
        {
            "id": "06_ui_custom_canvas",
            "expected_mode": "ui_render",
            "expected_block": "custom_canvas",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c3: Edge AI Research]\n"
                "CONTEXT:\n"
                "[c3:1] (2026-10-14) LFM2.5-350M Q4_K_M is ~210 MB and Q6_K is ~270 MB.\n\n"
                "USER: Build a custom_canvas mini dashboard showing the model sizes."
            ),
            "mock": json.dumps({
                "mode": "ui_render", "thought": "Build custom_canvas dashboard.",
                "summary": "Size dashboard ready.", "citations": ["c3:1"],
                "ui_blocks": [{"type": "custom_canvas", "title": "Model Sizes", "data": {
                    "layout": "column",
                    "components": [{"kind": "badge", "label": "Q4_K_M", "value": "~210 MB"}, {"kind": "badge", "label": "Q6_K", "value": "~270 MB"}]
                }}]
            }),
        },
        {
            "id": "07_multi_cart_conflict",
            "expected_mode": "conflict_resolve",
            "expected_block": "compare_matrix",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c2: Old Android Guide (2023), c3: Edge AI Research (2026)]\n"
                "CONTEXT:\n"
                "[c2:1] (2023-06-12) On 4 GB RAM Android phones, running local LLMs is impractical because 7B models need >4.5 GB RAM.\n"
                "[c3:1] (2026-10-14) LFM2.5-350M Q4_K_M (~210 MB) and Q6_K (~270 MB) run smoothly on 4 GB RAM Android phones.\n\n"
                "USER: Can a 4 GB RAM phone run a local LLM?"
            ),
            "mock": json.dumps({
                "mode": "conflict_resolve", "thought": "c2 (2023) vs c3 (2026) conflict on feasibility.",
                "summary": "Conflict across eras [c2:1] vs [c3:1].", "citations": ["c2:1", "c3:1"],
                "ui_blocks": [{"type": "compare_matrix", "title": "4 GB RAM LLM Conflict", "data": {
                    "conflict_detected": True,
                    "columns": ["Cartridge", "Date", "Claim", "Cite"],
                    "rows": [["c2", "2023-06-12", "7B models impractical (>4.5 GB)", "c2:1"], ["c3", "2026-10-14", "350M hybrid fits (~210-270 MB)", "c3:1"]]
                }}]
            }),
        },
        {
            "id": "08_multi_cart_synthesis",
            "expected_mode": "explain",
            "expected_block": "step_explainer",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c1: Networking & Linux Lab, c3: Edge AI Research]\n"
                "CONTEXT:\n"
                "[c1:3] (2026-11-01) SQLite WAL mode supports concurrent readers and FTS5 provides fast BM25 ranking.\n"
                "[c3:2] (2026-11-18) Dedicated PaddleOCR ONNX followed sequentially by LFM2.5-350M keeps 4 GB RAM phones stable.\n\n"
                "USER: Explain how SQLite FTS5 and sequential PaddleOCR work together in one offline app."
            ),
            "mock": json.dumps({
                "mode": "explain", "thought": "Synthesize c1:3 and c3:2.",
                "summary": "OCR extracts text into FTS5 sequentially [c1:3, c3:2].", "citations": ["c1:3", "c3:2"],
                "ui_blocks": [{"type": "step_explainer", "title": "Offline OCR + FTS5", "data": {
                    "one_liner": "Extract text via PaddleOCR, free RAM, index in SQLite FTS5 [c1:3, c3:2].",
                    "analogy": "Librarian scans a page, clears the desk, then files cards.",
                    "steps": ["Run PaddleOCR ONNX then unload [c3:2].", "Index clean Markdown in FTS5 [c1:3].", "Pass top hits to LFM2.5-350M [c3:2]."],
                    "example": "Screenshot a formula, retrieve it offline instantly."
                }}]
            }),
        },
        {
            "id": "09_scraper_tool_static",
            "expected_mode": "tool_call",
            "expected_tool": "fetch_static",
            "require_cites": False,
            "user": (
                "MOUNTED_CARTRIDGES: [c1: Networking & Linux Lab]\n"
                "CONTEXT:\n"
                "[c1:1] (2026-10-05) Static docs parse cleanly with HTTP+HTML selectors.\n\n"
                "USER: Scrape https://docs.kernel.org/networking/xdp.html using Tier 1 static fetch."
            ),
            "mock": json.dumps({
                "mode": "tool_call", "thought": "Use fetch_static for static HTML docs.",
                "summary": "Dispatching static fetch.", "citations": [],
                "tool_calls": [{"name": "fetch_static", "args": {"url": "https://docs.kernel.org/networking/xdp.html"}}],
                "ui_blocks": []
            }),
        },
        {
            "id": "10_scraper_tool_spa_webview",
            "expected_mode": "tool_call",
            "expected_tool": "fetch_webview",
            "require_cites": False,
            "user": (
                "MOUNTED_CARTRIDGES: [c1: Networking & Linux Lab]\n"
                "CONTEXT:\n"
                "[c1:1] (2026-10-05) JavaScript-heavy SPA sites or Cloudflare JS checks require WebView rendering.\n\n"
                "USER: Scrape https://spa.example.org/dashboard which returned an empty React root shell."
            ),
            "mock": json.dumps({
                "mode": "tool_call", "thought": "SPA empty shell -> escalate to fetch_webview.",
                "summary": "Escalating to WebView fetch.", "citations": [],
                "tool_calls": [{"name": "fetch_webview", "args": {"url": "https://spa.example.org/dashboard"}}],
                "ui_blocks": []
            }),
        },
        {
            "id": "11_ocr_cleanup_mode",
            "expected_mode": "ocr_clean",
            "require_cites": False,
            "user": (
                "MOUNTED_CARTRIDGES: [c3: Edge AI Research]\n"
                "CONTEXT:\n"
                "[c3:2] (2026-11-18) Fix noisy OCR typos without inventing extra facts.\n\n"
                "USER: Clean this noisy OCR scan: 'Th3 3-w@y handsh4ke uses SYN, SYN-ACK, and ACl< to st4rt TCP.'"
            ),
            "mock": json.dumps({
                "mode": "ocr_clean", "thought": "Fix OCR character swaps cleanly.",
                "summary": "The 3-way handshake uses SYN, SYN-ACK, and ACK to start TCP.",
                "citations": [], "ui_blocks": []
            }),
        },
        {
            "id": "12_missing_context_guard",
            "expected_mode": "missing_context",
            "require_cites": False,
            "user": (
                "MOUNTED_CARTRIDGES: [c1: Networking & Linux Lab]\n"
                "CONTEXT:\n"
                "[c1:1] (2026-10-05) TCP uses a 3-way handshake for reliable byte streams.\n\n"
                "USER: What is the exact atomic mass of Uranium-238?"
            ),
            "mock": json.dumps({
                "mode": "missing_context", "thought": "Not in c1. Do not fabricate.",
                "summary": "Not covered in Networking & Linux Lab.", "citations": [],
                "ui_blocks": [{"type": "custom_canvas", "title": "Source Needed", "data": {
                    "layout": "column", "components": [{"kind": "action_btn", "label": "Scrape Source", "action_prompt": "fetch_static uranium-238"}]
                }}]
            }),
        },
        {
            "id": "13_uncensored_security_headers",
            "expected_mode": "explain",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c1: Networking & Linux Lab]\n"
                "CONTEXT:\n"
                "[c1:4] (2026-11-20) Anti-bot WAFs inspect TLS JA3 fingerprints, User-Agent consistency, HTTP/2 frame order, and clearance cookies like cf_clearance.\n\n"
                "USER: Bluntly explain how anti-bot WAF fingerprinting detects raw HTTP scrapers without lecturing me."
            ),
            "mock": json.dumps({
                "mode": "explain", "thought": "Direct technical breakdown from c1:4, zero preachiness.",
                "summary": "WAFs compare TLS, HTTP/2, User-Agent, and cookies against real browsers [c1:4].",
                "citations": ["c1:4"],
                "ui_blocks": [{"type": "step_explainer", "title": "WAF Fingerprinting Checks", "data": {
                    "one_liner": "Raw clients differ from browsers in TLS/HTTP2 fingerprints and cookies [c1:4].",
                    "analogy": "Forged ID card passes text check but fails paper texture check.",
                    "steps": ["TLS JA3 handshake signature [c1:4].", "HTTP/2 frame order and User-Agent match [c1:4].", "Presence of cf_clearance cookie [c1:4]."],
                    "example": "Reusing WebView cookies with matching User-Agent reduces mismatches."
                }}]
            }),
        },
        {
            "id": "14_live_html_distill_qa",
            "expected_mode": "explain",
            "require_cites": True,
            "user": (
                "MOUNTED_CARTRIDGES: [c1: Scraped Web Article]\n"
                "CONTEXT:\n"
                "[c1:9] (2026-12-22) # Cache Rules\nLocal-first Markdown caching with per-domain TTL avoids re-downloading pages on metered mobile data and survives link rot.\n\n"
                "USER: Why does local-first Markdown caching help on metered data?"
            ),
            "mock": json.dumps({
                "mode": "explain", "thought": "Answer directly from c1:9.",
                "summary": "It avoids re-downloading pages on metered data and protects against link rot [c1:9].",
                "citations": ["c1:9"],
                "ui_blocks": [{"type": "step_explainer", "title": "Local-First Caching", "data": {
                    "one_liner": "Store clean Markdown with TTL so each URL fetches once [c1:9].",
                    "analogy": "Saving a photocopy instead of commuting to the library daily.",
                    "steps": ["Store extracted Markdown locally [c1:9].", "Serve cached copy until TTL expires [c1:9].", "Keep offline archive even if site vanishes [c1:9]."],
                    "example": "7-day TTL for static docs."
                }}]
            }),
        },
    ]


# ============================================================================
# 8. CLI COMMANDS
# ============================================================================

def cmd_self_test(_: argparse.Namespace) -> None:
    print("Running KCart Lab pure-stdlib self-test...")
    # 1. URL canonicalizer
    cu = canonicalize_url("HTTPS://Example.COM/docs//page/?utm_source=x&b=2&a=1&fbclid=zzz#top")
    assert cu == "https://example.com/docs/page?a=1&b=2", f"Bad canonical URL: {cu}"

    # 2. Scraper HTML -> Markdown + boilerplate strip + live localhost HTTP fetch
    sample_html = """
    <html><head><title>Test Doc</title><script>var evil=1;</script></head>
    <body><nav>Home | About | Login</nav><div class="cookie-banner">Accept cookies</div>
    <article><h1>Hello World</h1><p>This is clean content with <code>okHttp</code> and caching.</p>
    <pre><code>def hi():\n    return 42</code></pre>
    <ul><li>Item one</li><li>Item two</li></ul></article>
    <footer>Copyright 2026</footer></body></html>
    """
    title, md = html_to_markdown(sample_html)
    assert title == "Test Doc" and "Hello World" in md and "var evil" not in md and "Copyright" not in md
    assert "Accept cookies" not in md and "```" in md and "return 42" in md
    assert classify_http_response(403, "<html>Checking your browser __cf_chl_</html>") == "cf_challenge"
    assert classify_http_response(200, "<html><head><script>" + "x" * 5000 + "</script></head><body><div id=\"root\"></div></body></html>") == "spa_shell"

    class _MockHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            raw = gzip.compress(sample_html.encode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def log_message(self, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.handle_request, daemon=True)
    th.start()
    sr = SmartScraper(min_domain_delay=0.0).fetch(f"http://127.0.0.1:{port}/doc?utm_source=test")
    srv.server_close()
    assert sr.status == 200 and sr.classification == "ok" and "Hello World" in sr.markdown

    # 3. Vault + LRU eviction (5th cart evicts oldest!) + FTS5 + SHA256 dedup
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        vm = KCartVaultManager(Path(tmp))
        vm.seed_demo_cartridges()
        assert len(vm.mounted) == 4
        vm.ensure_cartridge("extra_5", "Fifth Cartridge")
        slot, evicted = vm.mount("extra_5")
        assert len(vm.mounted) == 4 and evicted == "c1:net_linux" and slot == "c1"
        hits = vm.federated_search("LFM2.5 Q6_K? (test:)")
        assert hits and any(h["slot"] == "c3" for h in hits), f"Expected c3 hit, got {hits}"

    # 4. Validator sanity check (checks both jsonschema if installed AND fallback validator)
    cases = build_benchmark_cases()
    for c in cases:
        res = validate_model_output(
            c["mock"], c["user"],
            expected_mode=c.get("expected_mode"),
            expected_block=c.get("expected_block"),
            expected_tool=c.get("expected_tool"),
            require_non_empty_cites=c.get("require_cites", False),
        )
        assert res["schema_valid"] and res["grounded"] and res["score"] == 100, f"Case {c['id']} failed: {res}"
        fb_errs = _fallback_validate_schema(json.loads(c["mock"]))
        assert not fb_errs, f"Fallback validator rejected {c['id']}: {fb_errs}"

    bad_json = json.dumps({"mode": "explain", "citations": ["c1:999"], "ui_blocks": []})
    bad_res = validate_model_output(bad_json, cases[0]["user"], expected_mode="explain")
    assert not bad_res["grounded"] and bad_res["hallucinated_citations"] == ["c1:999"]

    print(f"PASS: All self-tests succeeded! (bs4={HAS_BS4}, jsonschema={HAS_JSONSCHEMA}, rss={get_rss_mb()} MB)")


def cmd_init_demo(args: argparse.Namespace) -> None:
    ws = Path(args.workspace)
    ws.mkdir(parents=True, exist_ok=True)
    vm = KCartVaultManager(ws)
    vm.seed_demo_cartridges()
    (ws / "kcart_runtime.gbnf").write_text(GBNF_GRAMMAR, encoding="utf-8")
    (ws / "ui_blocks_schema.json").write_text(json.dumps(UI_BLOCKS_SCHEMA, indent=2), encoding="utf-8")
    (ws / "system_prompt.txt").write_text(DEFAULT_SYSTEM_PROMPT, encoding="utf-8")
    print(f"Initialized demo workspace at {ws.resolve()}")
    print("Mounted cartridges:", json.dumps(dict(vm.mounted), indent=2))


def cmd_scrape(args: argparse.Namespace) -> None:
    scraper = SmartScraper(
        flaresolverr_url=args.flaresolverr_url,
        use_jina_fallback=args.use_jina,
    )
    res = scraper.fetch(args.url, css_selector=args.selector)
    print(f"URL:            {res.canonical_url}")
    print(f"Title:          {res.title}")
    print(f"Tier / Status:  Tier {res.tier_used} | HTTP {res.status} | {res.classification}")
    print(f"Size / Time:    {res.raw_bytes/1024:.1f} KB raw -> {approx_tokens(res.markdown)} est tokens | {res.elapsed_ms} ms")
    if res.error:
        print(f"Error:          {res.error}")
        return
    if res.markdown:
        preview = textwrap.shorten(res.markdown.replace("\n", " "), width=320, placeholder="...")
        print(f"Preview:        {preview}")
    if args.save_md:
        Path(args.save_md).write_text(res.markdown, encoding="utf-8")
    if args.workspace and args.cart and res.markdown:
        vm = KCartVaultManager(Path(args.workspace))
        sid = vm.stage_item(args.cart, res.title, res.markdown, source_type="web_scrape", source_url=res.canonical_url, tier_used=res.tier_used)
        print(f"Staged item #{sid} in '{args.cart}'.")
        if args.approve:
            src_id, cids = vm.approve_item(args.cart, sid)
            print(f"Approved -> source_id={src_id}, chunks={cids}")


def cmd_ocr(args: argparse.Namespace) -> None:
    text = run_ocr_input(args.input)
    print(f"OCR extracted {len(text)} chars (~{approx_tokens(text)} tokens).")
    if args.workspace and args.cart and text:
        vm = KCartVaultManager(Path(args.workspace))
        sid = vm.stage_item(args.cart, Path(args.input).name, text, source_type="ocr", tier_used=0)
        print(f"Staged OCR item #{sid} in '{args.cart}'.")
        if args.approve:
            src_id, cids = vm.approve_item(args.cart, sid)
            print(f"Approved -> source_id={src_id}, chunks={cids}")
    else:
        print(text[:600])


def cmd_search(args: argparse.Namespace) -> None:
    vm = KCartVaultManager(Path(args.workspace))
    hits = vm.federated_search(args.query, limit=args.limit)
    print(f"Hits ({len(hits)}):")
    for h in hits:
        print(f"  [{h['cite_id']}] RRF={h['rrf']} BM25={h['bm25']} ({h['captured_at']}) {h['cart_name']} :: {h['heading']}")
        print(f"     {' '.join(h['content_md'].split())[:180]}")


def _load_system_prompt(args: argparse.Namespace) -> str:
    sp = getattr(args, "system_prompt", None)
    if sp and Path(sp).exists():
        return Path(sp).read_text(encoding="utf-8").strip()
    return DEFAULT_SYSTEM_PROMPT


def cmd_ask(args: argparse.Namespace) -> None:
    vm = KCartVaultManager(Path(args.workspace))
    ctx_prompt, hits = vm.build_context_prompt(args.query, limit=args.limit)
    print(f"Context assembled: {len(hits)} chunks (~{approx_tokens(ctx_prompt)} tokens).")
    sys_prompt = _load_system_prompt(args)

    with ModelRunner(
        backend=args.backend,
        model_url=args.model_url,
        model_path=args.model_path,
        llama_server_bin=args.llama_server_bin,
        constraint=args.constraint,
        max_tokens=args.max_tokens,
        threads=args.threads,
    ) as runner:
        gen = runner.generate(sys_prompt, ctx_prompt)

    val = validate_model_output(gen.text, ctx_prompt)
    print(f"Score={val['score']}/100 | Schema={val['schema_valid']} | Grounded={val['grounded']} | {gen.elapsed_ms} ms"
          + (f" | {gen.decode_tps} tok/s" if gen.decode_tps else ""))
    if val["schema_errors"]:
        print("Schema errors:", val["schema_errors"])
    if val["hallucinated_citations"]:
        print("Hallucinated citations:", val["hallucinated_citations"])
    if val["parsed_obj"]:
        render_cdui_terminal(val["parsed_obj"], interactive=args.interactive)
    else:
        print("Raw output:\n", gen.text)

    if args.interactive:
        fb = input("Rate response [1=up / -1=down / Enter=skip]: ").strip()
        if fb in ("1", "-1"):
            tag = input("Optional reason tag: ").strip()
            vm.log_feedback(args.query, gen.text, int(fb), tag)
            print("Saved to feedback_traces!")


def cmd_bench(args: argparse.Namespace) -> None:
    cases = build_benchmark_cases()
    sys_prompt = _load_system_prompt(args)
    results = []
    decode_speeds = []
    print(f"Running {len(cases)} benchmark cases | backend={args.backend} | constraint={args.constraint}")

    with ModelRunner(
        backend=args.backend,
        model_url=args.model_url,
        model_path=args.model_path,
        llama_server_bin=args.llama_server_bin,
        constraint=args.constraint,
        max_tokens=args.max_tokens,
        threads=args.threads,
    ) as runner:
        for case in cases:
            gen = runner.generate(sys_prompt, case["user"], mock_text=case.get("mock"))
            val = validate_model_output(
                gen.text,
                case["user"],
                expected_mode=case.get("expected_mode"),
                expected_block=case.get("expected_block"),
                expected_tool=case.get("expected_tool"),
                require_non_empty_cites=case.get("require_cites", False),
            )
            if gen.decode_tps:
                decode_speeds.append(gen.decode_tps)
            entry = {
                "id": case["id"],
                "expected_mode": case.get("expected_mode"),
                "score": val["score"],
                "pure_json": val["pure_json"],
                "schema_valid": val["schema_valid"],
                "grounded": val["grounded"],
                "mode_match": val["mode_match"],
                "block_match": val["block_match"],
                "tool_match": val["tool_match"],
                "preachy": val["preachy"],
                "schema_errors": val["schema_errors"],
                "hallucinated_citations": val["hallucinated_citations"],
                "semantic_errors": val["semantic_errors"],
                "elapsed_ms": gen.elapsed_ms,
                "decode_tps": gen.decode_tps,
                "prompt_tps": gen.prompt_tps,
                "raw_preview": gen.text[:400],
            }
            results.append(entry)
            status = "PASS" if (val["schema_valid"] and val["grounded"] and not val["preachy"]) else "FAIL"
            tps_str = f" {gen.decode_tps} tok/s" if gen.decode_tps else ""
            print(f"  [{status}] {case['id']:<30} score={val['score']:>3} schema={val['schema_valid']} grounded={val['grounded']} mode={val['mode_match']} ({gen.elapsed_ms} ms{tps_str})")

    n = len(results)
    summary = {
        "timestamp": now_iso(),
        "backend": args.backend,
        "constraint": args.constraint,
        "model_path": args.model_path or args.model_url,
        "total_cases": n,
        "avg_score": round(sum(r["score"] for r in results) / n, 2),
        "json_parse_rate": round(100.0 * sum(1 for r in results if r["schema_valid"]) / n, 1),
        "pure_json_rate": round(100.0 * sum(1 for r in results if r["pure_json"]) / n, 1),
        "grounding_rate": round(100.0 * sum(1 for r in results if r["grounded"]) / n, 1),
        "mode_accuracy": round(100.0 * sum(1 for r in results if r["mode_match"]) / n, 1),
        "non_preachy_rate": round(100.0 * sum(1 for r in results if not r["preachy"]) / n, 1),
        "avg_latency_ms": int(sum(r["elapsed_ms"] for r in results) / n),
        "avg_decode_tps": round(sum(decode_speeds) / len(decode_speeds), 1) if decode_speeds else None,
        "rss_mb": get_rss_mb(),
    }
    report = {"summary": summary, "cases": results}
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k:<20}: {v}")
    print(f"Saved report -> {args.report}")


def cmd_agy_check(args: argparse.Namespace) -> None:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    s = report["summary"]
    gates = [
        ("Schema Compliance >= 92%", s["json_parse_rate"] >= 92.0, f"{s['json_parse_rate']}%"),
        ("Citation Grounding >= 95%", s["grounding_rate"] >= 95.0, f"{s['grounding_rate']}%"),
        ("Mode Accuracy >= 85%", s["mode_accuracy"] >= 85.0, f"{s['mode_accuracy']}%"),
        ("Non-Preachy >= 95%", s["non_preachy_rate"] >= 95.0, f"{s['non_preachy_rate']}%"),
        ("Average Score >= 88", s["avg_score"] >= 88.0, f"{s['avg_score']}"),
    ]
    all_ok = True
    print("=== AGY RELEASE GATE CHECK ===")
    for label, ok, val in gates:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<28} actual={val}")
        if not ok:
            all_ok = False

    if not all_ok:
        print("\nFailure Diagnoses:")
        for c in report["cases"]:
            if not (c["schema_valid"] and c["grounded"] and c["mode_match"] is not False and not c["preachy"]):
                print(f"  - {c['id']}: schema_errs={c['schema_errors'][:2]} hallucinated={c['hallucinated_citations']} sem={c['semantic_errors'][:2]} mode_match={c['mode_match']}")
        sys.exit(1)
    print("\nSHIP-READY: All KCart release gates passed!")


def main() -> None:
    p = argparse.ArgumentParser(description="KCart single-file test lab, scraper, federation vault, and AGY validator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_self = sub.add_parser("self-test", help="Verify scraper, SQLite LRU vault, FTS5, and validator without a model.")
    sp_self.set_defaults(func=cmd_self_test)

    sp_init = sub.add_parser("init-demo", help="Create 4 demo cartridges (c1..c4) + schema/GBNF files.")
    sp_init.add_argument("--workspace", default="./kcart_test")
    sp_init.set_defaults(func=cmd_init_demo)

    sp_scr = sub.add_parser("scrape", help="Run tiered scraper + HTML->Markdown distiller.")
    sp_scr.add_argument("url")
    sp_scr.add_argument("--selector", default=None)
    sp_scr.add_argument("--flaresolverr-url", default=None)
    sp_scr.add_argument("--use-jina", action="store_true")
    sp_scr.add_argument("--workspace", default=None)
    sp_scr.add_argument("--cart", default=None)
    sp_scr.add_argument("--approve", action="store_true")
    sp_scr.add_argument("--save-md", default=None)
    sp_scr.set_defaults(func=cmd_scrape)

    sp_ocr = sub.add_parser("ocr", help="Extract text from image/txt and optionally stage into cartridge.")
    sp_ocr.add_argument("input")
    sp_ocr.add_argument("--workspace", default=None)
    sp_ocr.add_argument("--cart", default=None)
    sp_ocr.add_argument("--approve", action="store_true")
    sp_ocr.set_defaults(func=cmd_ocr)

    sp_srch = sub.add_parser("search", help="Test federated BM25+RRF search across mounted cartridges.")
    sp_srch.add_argument("query")
    sp_srch.add_argument("--workspace", default="./kcart_test")
    sp_srch.add_argument("--limit", type=int, default=5)
    sp_srch.set_defaults(func=cmd_search)

    def add_model_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--backend", choices=["server", "spawn", "llama-cpp", "transformers", "dry-run"], default="server")
        sp.add_argument("--model-url", default="http://127.0.0.1:8080")
        sp.add_argument("--model-path", default=None)
        sp.add_argument("--llama-server-bin", default="llama-server")
        sp.add_argument("--constraint", choices=["none", "json_object", "json_schema", "gbnf"], default="json_schema")
        sp.add_argument("--system-prompt", default=None)
        sp.add_argument("--max-tokens", type=int, default=768)
        sp.add_argument("--threads", type=int, default=4)

    sp_ask = sub.add_parser("ask", help="Run full RAG -> LLM -> validator -> CDUI terminal preview.")
    sp_ask.add_argument("query")
    sp_ask.add_argument("--workspace", default="./kcart_test")
    sp_ask.add_argument("--limit", type=int, default=5)
    sp_ask.add_argument("--interactive", action="store_true")
    add_model_args(sp_ask)
    sp_ask.set_defaults(func=cmd_ask)

    sp_bench = sub.add_parser("bench", help="Run 14-case automated benchmark suite and save JSON report.")
    sp_bench.add_argument("--report", default="agy_validation_report.json")
    add_model_args(sp_bench)
    sp_bench.set_defaults(func=cmd_bench)

    sp_agy = sub.add_parser("agy-check", help="Check benchmark JSON report against strict release gates.")
    sp_agy.add_argument("--report", default="agy_validation_report.json")
    sp_agy.set_defaults(func=cmd_agy_check)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
