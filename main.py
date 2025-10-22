import json
import os
import re
from typing import List, Optional, Dict, Tuple, Set

from fastapi import FastAPI, HTTPException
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


# ---------- Утилиты ----------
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
        uniq = sorted(set(v), key=len, reverse=True)
        result[ik] = uniq
    return result


def build_law_regex(aliases: Dict[int, List[str]]) -> Tuple[re.Pattern, Dict[str, int]]:
    """
    Строит гибкий regex:
    - добавляет варианты без «Российской Федерации» / без «Федерации»,
    - подменяет «кодекс»→«кодекса» и «закон»→«закона»,
    - добавляет форму родительного падежа прилагательных перед «кодекс/закон»
      (напр. «Гражданский кодекс» → «Гражданского кодекса»),
    - добавляет усечённые варианты без последнего слова.
    """
    alias_to_id: Dict[str, int] = {}
    parts: List[str] = []

    def esc_alias(a: str) -> str:
        a = re.escape(a.strip())
        a = a.replace(r"\ ", r"\s+")
        return a

    # Грубая, но практичная эвристика: м.р., ед.ч., полные прилагательные ...ый/ий/ой -> ...ого
    def to_genitive_adjs(phrase: str) -> str:
        words = phrase.split()
        out = []
        for w in words:
            out.append(re.sub(r"(ый|ий|ой)$", "ого", w, flags=re.IGNORECASE))
        return " ".join(out)

    for law_id, names in aliases.items():
        for idx, alias in enumerate(names):
            base_alias = alias.strip()
            variants = {base_alias}

            # 1) Убрать «Российской Федерации» целиком
            if re.search(r"Российской Федерации", base_alias, re.IGNORECASE):
                short = re.sub(r"\s*Российской Федерации", "", base_alias, flags=re.IGNORECASE).strip()
                variants.add(short)

            # 2) Убрать «Федерации» (если встречается отдельно)
            if re.search(r"\bФедерации\b", base_alias, re.IGNORECASE):
                shorter = re.sub(r"\s*Федерации", "", base_alias, flags=re.IGNORECASE).strip()
                variants.add(shorter)

            # 3) Родительный падеж для «кодекс/закон»
            for v in list(variants):
                if re.search(r"кодекс", v, re.IGNORECASE):
                    variants.add(re.sub(r"кодекс", "кодекса", v, flags=re.IGNORECASE))
                if re.search(r"\bзакон\b", v, re.IGNORECASE):
                    variants.add(re.sub(r"\bзакон\b", "закона", v, flags=re.IGNORECASE))

            # 4) Родительный падеж прилагательных перед «кодекс/закон»
            gen_variants = set()
            for v in list(variants):
                if re.search(r"(кодекс|закон)", v, re.IGNORECASE):
                    gen_variants.add(to_genitive_adjs(v))
            variants |= gen_variants

            # 5) Сокращённая форма без последнего слова
            for v in list(variants):
                words = v.split()
                if len(words) > 1:
                    variants.add(" ".join(words[:-1]))

            # Добавляем варианты в общий шаблон с уникальными именованными группами
            for vidx, var in enumerate(sorted(variants, key=len, reverse=True)):
                key = f"__L{law_id}_{idx}_{vidx}__"
                alias_to_id[key] = law_id
                parts.append(f"(?P<{key}>{esc_alias(var)})")

    law_pattern_str = (
        r"(?<![A-Za-zА-Яа-яЁё0-9])(?:%s)(?![A-Za-zА-Яа-яЁё0-9])" % "|".join(parts)
    )
    law_pattern = re.compile(law_pattern_str, flags=re.IGNORECASE | re.UNICODE)
    return law_pattern, alias_to_id


# Разрешённые токены для уровней ссылки
SUBPOINT_TOKENS = r"(?:подпункт(?:ы|а|ов)?|подпп?\.?|пп\.?)"
POINT_TOKENS = r"(?:пункт(?:ы|а)?|п\.\s*|п\.|часть|ч\.)"

# Расширили «статья» на частые падежные формы и мн.число + «ст.»
# статья, статьи, статье, статью, статьей, в статьях; а также «ст.»/«ст»
ARTICLE_TOKENS = r"(?:стать(?:я|и|е|ю|ей|ях)|ст\.?|ст)"

VALUE = r"[0-9А-Яа-яЁё]+(?:[.\-][0-9А-Яа-яЁё]+)*"
LIST_VALUE = rf"{VALUE}(?:\s*(?:,|и/или|и|или)\s*{VALUE})*"

MAIN_PATTERN = re.compile(
    rf"""
    (?P<full>
        (?:
            (?P<subpref>{SUBPOINT_TOKENS})\s*(?P<subval>{LIST_VALUE})\s*[,;]?\s*
        )?
        (?:
            (?P<pointpref>{POINT_TOKENS})\s*(?P<pointval>{LIST_VALUE})\s*[,;]?\s*
        )?
        (?:
            (?:{ARTICLE_TOKENS})\s*(?P<article>{LIST_VALUE})
        )
        \s*
        (?P<law>__LAW_PLACEHOLDER__)
    )
    """,
    flags=re.IGNORECASE | re.UNICODE | re.VERBOSE,
)

ALT_PATTERN = re.compile(
    rf"""
    (?P<full>
        (?:
            (?P<subpref>{SUBPOINT_TOKENS})\s*(?P<subval>{LIST_VALUE})\s*[,;]?\s*
        )?
        (?:
            (?P<pointpref>{POINT_TOKENS})\s*(?P<pointval>{LIST_VALUE})\s*[,;]?\s*
        )?
        (?:[,;]?\s*)?
        (?:
            (?:{ARTICLE_TOKENS})\s*(?P<article>{LIST_VALUE})
        )
        \s*
        (?P<law>__LAW_PLACEHOLDER__)
    )
    """,
    flags=re.IGNORECASE | re.UNICODE | re.VERBOSE,
)


def smart_split_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    text = re.sub(r"\s+", " ", raw.strip())
    text = re.sub(r"\s*(?:и/или|или|и)\s*", ",", text, flags=re.IGNORECASE)
    parts = [p.strip(" ,.;") for p in text.split(",") if p.strip(" ,.;")]
    return parts


def pick_list_to_expand(subs: List[str], points: List[str], arts: List[str]) -> List[Tuple[str, Optional[str], Optional[str]]]:
    if len(subs) > 1:
        return [(arts[0], points[0] if points else None, s) for s in subs]
    if len(points) > 1:
        return [(arts[0], p, subs[0] if subs else None) for p in points]
    if len(arts) > 1:
        return [(a, points[0] if points else None, subs[0] if subs else None) for a in arts]
    return [(arts[0], points[0] if points else None, subs[0] if subs else None)]


def compile_main_patterns(law_regex: re.Pattern) -> List[re.Pattern]:
    def inject(p: re.Pattern) -> re.Pattern:
        s = p.pattern.replace("__LAW_PLACEHOLDER__", f"(?:{law_regex.pattern})")
        return re.compile(s, flags=p.flags)
    return [inject(MAIN_PATTERN), inject(ALT_PATTERN)]


def extract_links(text: str, law_regex: re.Pattern, alias_to_id: Dict[str, int]) -> List[LawLink]:
    patterns = compile_main_patterns(law_regex)

    links: List[LawLink] = []
    seen: Set[Tuple[int, str, Optional[str], Optional[str]]] = set()

    for pat in patterns:
        for m in pat.finditer(text):
            law_id = None
            gd = m.groupdict()
            for alias_key in alias_to_id.keys():
                if alias_key in gd and m.group(alias_key):
                    law_id = alias_to_id[alias_key]
                    break
            if law_id is None:
                continue

            article_raw = gd.get("article")
            point_raw = gd.get("pointval")
            sub_raw = gd.get("subval")

            if not article_raw:
                continue

            arts = smart_split_list(article_raw)
            points = smart_split_list(point_raw) if point_raw else []
            subs = smart_split_list(sub_raw) if sub_raw else []

            if not arts:
                continue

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


# ---------- Инициализация приложения ----------
app = FastAPI(
    title="Law Links Detector",
    description="Сервис выделяет юридические ссылки из текста и возвращает их структуру.",
    version="1.3.0",
)

ALIASES_PATH = os.environ.get("LAW_ALIASES_PATH", "law_aliases.json")
LAW_ALIASES = load_law_aliases(ALIASES_PATH)
LAW_REGEX, ALIAS_TO_ID = build_law_regex(LAW_ALIASES)


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest) -> DetectResponse:
    try:
        text = req.text or ""
        links = extract_links(text, LAW_REGEX, ALIAS_TO_ID)
        return DetectResponse(links=links)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------- Локальный запуск ----------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8978, reload=True)


