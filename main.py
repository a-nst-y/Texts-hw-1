import json
import os
import re
from typing import List, Optional, Dict, Tuple, Set

from fastapi import FastAPI, HTTPException
from fastapi.responses import ORJSONResponse
from pydantic import BaseModel


# ---------- Модели ----------
class DetectRequest(BaseModel):
    text: str


class LawLink(BaseModel):
    law_id: int
    article: str
    point_article: Optional[str] = None
    subpoint_article: Optional[str] = None


class DetectResponse(BaseModel):
    links: List[LawLink]


# ---------- Утилиты загрузки и нормализации ----------
def load_law_aliases(path: str) -> Dict[int, List[str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл с алиасами законов: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    result: Dict[int, List[str]] = {}
    for k, v in raw.items():
        try:
            ik = int(k)
        except Exception:
            continue
        # чистим пустые/дубль-строки; порядок по длине (длинные сначала)
        uniq = sorted(
            set(a.strip() for a in v if isinstance(a, str) and a.strip()),
            key=len, reverse=True,
        )
        if uniq:
            result[ik] = uniq
    return result


def _collapse_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def _norm_key(s: str) -> str:
    # нормализация для сопоставления алиасов
    return _collapse_ws(s).casefold()


# ---------- Расширитель вариантов (без чрезмерной генерализации) ----------
def expand_alias_variants(alias: str) -> List[str]:
    """
    Аккуратно создаём формы:
    - родительный падеж для головных слов (кодекс/закон/указ/распоряжение/постановление/приказ/положение)
    - родительный падеж простых прилагательных: ...ый/ий/ой → ...ого (перед головным словом)
    ВАЖНО: не удаляем «Российской Федерации» и не усечаем последнее слово — это давало коллизии.
    """
    varset: Set[str] = set()
    base = alias.strip()
    if not base:
        return []
    varset.add(base)

    HEAD_GEN_MAP = [
        (r"\bкодекс\b", "кодекса"),
        (r"\bзакон\b", "закона"),
        (r"\bуказ\b", "указа"),
        (r"\bраспоряжение\b", "распоряжения"),
        (r"\bпостановление\b", "постановления"),
        (r"\bприказ\b", "приказа"),
        (r"\bположение\b", "положения"),
    ]

    # генитив для головных слов
    for v in list(varset):
        for pat, repl in HEAD_GEN_MAP:
            if re.search(pat, v, re.IGNORECASE):
                varset.add(re.sub(pat, repl, v, flags=re.IGNORECASE))

    # генитив для прилагательных (очень умеренно)
    def adj2gen(s: str) -> str:
        words = s.split()
        out = []
        for w in words:
            out.append(re.sub(r"(ый|ий|ой)$", "ого", w, flags=re.IGNORECASE))
        return " ".join(out)

    for v in list(varset):
        if re.search(r"(кодекс|закон|указ|распоряжение|постановление|приказ|положение)", v, re.IGNORECASE):
            varset.add(adj2gen(v))

    # итог
    return sorted((_collapse_ws(x) for x in varset if x.strip()), key=len, reverse=True)


# ---------- Построение батчевых regex + индексы для дизамбигуации ----------
NUM_TOKEN_RE = re.compile(r"№\s*([0-9][0-9.\-]*)")

def build_law_catalog(aliases: Dict[int, List[str]], batch_size: int = 200) -> Tuple[List[re.Pattern], Dict[str, Set[int]], Dict[int, Set[str]]]:
    """
    Возвращает:
      - список батчевых regex'ов (для поиска упоминаний закона),
      - multi-map alias_norm -> set(law_id),
      - NUMBER_INDEX: law_id -> set("123", "145-1", "474", ...)
    """
    alias_to_ids: Dict[str, Set[int]] = {}
    all_variants: List[str] = []
    number_index: Dict[int, Set[str]] = {}

    def add_alias_map(norm: str, lid: int):
        alias_to_ids.setdefault(norm, set()).add(lid)

    def esc(a: str) -> str:
        return re.escape(a).replace(r"\ ", r"\s+")

    for law_id, names in aliases.items():
        # собрать номера из алиасов (если они там есть)
        nums: Set[str] = set()
        for name in names:
            for m in NUM_TOKEN_RE.finditer(name):
                nums.add(m.group(1))
        if nums:
            number_index[law_id] = nums

        # варианты записи
        for name in names:
            for var in expand_alias_variants(name):
                add_alias_map(_norm_key(var), law_id)
                all_variants.append(esc(var))

    # батчевый список регэкспов
    patterns: List[re.Pattern] = []
    boundary = r"[A-Za-zА-Яа-яЁё0-9]"
    for i in range(0, len(all_variants), batch_size):
        chunk = all_variants[i:i + batch_size]
        pat_str = rf"(?<!{boundary})(?:{'|'.join(chunk)})(?!{boundary})"
        patterns.append(re.compile(pat_str, flags=re.IGNORECASE | re.UNICODE))

    return patterns, alias_to_ids, number_index


# ---------- Основные токены ----------
SUBPOINT_TOKENS = r"(?:подпункт(?:ы|а|ов)?|подпп?\.?|пп\.?)"
POINT_TOKENS = r"(?:пункт(?:ы|а)?|п\.\s*|п\.|часть|ч\.)"
# поддержка: статья/ст., статей (мн.ч.), падежи
ARTICLE_TOKENS = r"(?:стат(?:ья|ьи|ье|ью|ьей|ьях|ей)|ст\.?|ст)"

# мостик между подпунктами/пунктом/статьёй
BRIDGE = r"(?:[,;]?\s*(?:и\s+(?:в|во)|а\s+также(?:\s+в)?)|[,;]?\s*и|[,;])?\s*"

# значения (цифры и кириллица), включая сложные вида 1048.15-8
VALUE = r"[0-9А-Яа-яЁё]+(?:[.\-][0-9А-Яа-яЁё]+)*"
LIST_VALUE = rf"{VALUE}(?:\s*(?:,|и/или|и|или)\s*{VALUE})*"

_MAIN_TEMPLATE = rf"""
(?P<full>
    (?:
        (?P<subpref>{SUBPOINT_TOKENS})\s*(?P<subval>{LIST_VALUE})\s*
    )?
    (?:{BRIDGE})?
    (?:
        (?P<pointpref>{POINT_TOKENS})\s*(?P<pointval>{LIST_VALUE})\s*
    )?
    (?:
        (?:{ARTICLE_TOKENS})\s*(?P<article>{LIST_VALUE})
    )
    \s*
    (?P<law>__LAW_PLACEHOLDER__)
)
"""

_ALT_TEMPLATE = rf"""
(?P<full>
    (?:
        (?P<subpref>{SUBPOINT_TOKENS})\s*(?P<subval>{LIST_VALUE})\s*
    )?
    (?:{BRIDGE})?
    (?:
        (?P<pointpref>{POINT_TOKENS})\s*(?P<pointval>{LIST_VALUE})\s*
    )?
    (?:[,;]?\s*)?
    (?:
        (?:{ARTICLE_TOKENS})\s*(?P<article>{LIST_VALUE})
    )
    \s*
    (?P<law>__LAW_PLACEHOLDER__)
)
"""


def compile_detection_patterns(law_regexes: List[re.Pattern]) -> List[re.Pattern]:
    compiled: List[re.Pattern] = []
    for law_re in law_regexes:
        for tmpl in (_MAIN_TEMPLATE, _ALT_TEMPLATE):
            s = tmpl.replace("__LAW_PLACEHOLDER__", f"(?:{law_re.pattern})")
            compiled.append(re.compile(s, flags=re.IGNORECASE | re.UNICODE | re.VERBOSE))
    return compiled


def smart_split_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    text = re.sub(r"\s+", " ", raw.strip())
    text = re.sub(r"\s*(?:и/или|или|и)\s*", ",", text, flags=re.IGNORECASE)
    return [p.strip(" ,.;") for p in text.split(",") if p.strip(" ,.;")]


def pick_list_to_expand(subs: List[str], points: List[str], arts: List[str]) -> List[Tuple[str, Optional[str], Optional[str]]]:
    if len(subs) > 1:
        return [(arts[0], points[0] if points else None, s) for s in subs]
    if len(points) > 1:
        return [(arts[0], p, subs[0] if subs else None) for p in points]
    if len(arts) > 1:
        return [(a, points[0] if points else None, subs[0] if subs else None) for a in arts]
    return [(arts[0], points[0] if points else None, subs[0] if subs else None)]


# ---------- Дизамбигуация law_id ----------
def disambiguate_law_id(
    law_raw: str,
    full_text: str,
    match_end: int,
    alias_to_ids: Dict[str, Set[int]],
    number_index: Dict[int, Set[str]],
    law_aliases: Dict[int, List[str]],
) -> Optional[int]:
    """
    law_raw — фактическая совпавшая подстрока (алиас);
    match_end — позиция конца совпадения (для поиска "№..." рядом).
    Возвращает однозначный law_id либо None.
    """
    candidates = alias_to_ids.get(_norm_key(law_raw), set())
    if not candidates:
        return None
    if len(candidates) == 1:
        return next(iter(candidates))

    # 1) Смотрим номер акта сразу после совпадения (в окне ~120 символов)
    ctx = full_text[match_end: match_end + 200]
    mnum = NUM_TOKEN_RE.search(ctx)
    if mnum:
        num = mnum.group(1)
        scored = [lid for lid in candidates if num in number_index.get(lid, set())]
        if len(scored) == 1:
            return scored[0]
        if len(scored) > 1:
            # если несколько — выберем тот, у кого есть алиас, реально встречающийся далее в тексте
            subctx = full_text[match_end: match_end + 400].casefold()
            best_lid = None
            best_len = -1
            for lid in scored:
                for alias in law_aliases.get(lid, []):
                    a = _collapse_ws(alias).casefold()
                    if a in subctx and len(a) > best_len:
                        best_len, best_lid = len(a), lid
            if best_lid is not None:
                return best_lid

    # 2) Без номера — попытаемся выбрать по самой длинной строке-алиасу,
    # которая реально встречается в ближайшем контексте
    subctx = full_text[max(0, match_end-100): match_end + 300].casefold()
    best_lid = None
    best_len = -1
    for lid in candidates:
        for alias in law_aliases.get(lid, []):
            a = _collapse_ws(alias).casefold()
            if a in subctx and len(a) > best_len:
                best_len, best_lid = len(a), lid
    if best_lid is not None:
        return best_lid

    # 3) Последний шанс — стабильный выбор (минимальный id), чтобы не было дрожания
    return min(candidates)


# ---------- Глобальная инициализация ----------
ALIASES_PATH = os.environ.get("LAW_ALIASES_PATH", "law_aliases.json")
LAW_ALIASES = load_law_aliases(ALIASES_PATH)
LAW_REGEXES, ALIAS_TO_IDS, NUMBER_INDEX = build_law_catalog(LAW_ALIASES, batch_size=200)
DETECT_PATTERNS = compile_detection_patterns(LAW_REGEXES)

# ---------- FastAPI ----------
app = FastAPI(
    title="Law Links Detector",
    description="Сервис выделяет юридические ссылки из текста и возвращает их структуру.",
    version="3.1.0",
    default_response_class=ORJSONResponse,
)


@app.get("/health")
def health():
    return {"status": "ok"}


def extract_links(text: str) -> List[LawLink]:
    links: List[LawLink] = []
    seen: Set[Tuple[int, str, Optional[str], Optional[str]]] = set()

    for pat in DETECT_PATTERNS:
        for m in pat.finditer(text):
            article_raw = m.group("article")
            point_raw = m.group("pointval")
            sub_raw = m.group("subval")
            law_raw = m.group("law")

            if not article_raw or not law_raw:
                continue

            # дизамбигуация law_id
            law_id = disambiguate_law_id(law_raw, text, m.end("law"), ALIAS_TO_IDS, NUMBER_INDEX, LAW_ALIASES)
            if law_id is None:
                continue

            arts = smart_split_list(article_raw)
            points = smart_split_list(point_raw)
            subs = smart_split_list(sub_raw)

            combos = pick_list_to_expand(subs, points, arts)
            for art, pt, sub in combos:
                key = (law_id, art, pt, sub)
                if key in seen:
                    continue
                seen.add(key)
                links.append(
                    LawLink(
                        law_id=law_id,
                        article=str(art),
                        point_article=str(pt) if pt else None,
                        subpoint_article=str(sub) if sub else None,
                    )
                )
    return links


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest) -> DetectResponse:
    try:
        return DetectResponse(links=extract_links(req.text or ""))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
