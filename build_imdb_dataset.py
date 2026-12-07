"""
Сбор датасета «краткий сюжет -> жанры» на основе IMDb.

Жанры, год, рейтинг берутся из официальных дампов IMDb (datasets.imdbws.com).
В дампах IMDb нет описаний сюжета, поэтому текст берётся из одного из источников:
  * tmdb      — короткий overview (1–3 предложения) с TMDB по IMDb ID. Лучший вариант
                для «мини-топика». Нужен бесплатный ключ: переменная TMDB_API_KEY.
  * wikipedia — первые предложения раздела «Plot» английской Википедии
                (связь IMDb ID -> статья через Wikidata). Ключ не нужен.

Пример:
  python build_imdb_dataset.py --limit 5000 --min-votes 5000 --source wikipedia
  $env:TMDB_API_KEY="..."; python build_imdb_dataset.py --limit 20000 --source tmdb

Результат: data/imdb_genres.csv с колонками
  tconst, title, year, rating, votes, genres (через '|'), plot
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

IMDB_BASE = "https://datasets.imdbws.com/"
DATA = Path(__file__).parent / "data"
RAW = DATA / "raw"
UA = {"User-Agent": "imdb-genre-dataset/1.0 (student ML project; python-requests)"}

session = requests.Session()
session.headers.update(UA)


# ---------- 1. Официальные дампы IMDb ----------

def download(name: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    if path.exists():
        return path
    print(f"Скачиваю {name} ...")
    with session.get(IMDB_BASE + name, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = path.with_suffix(".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
        tmp.rename(path)
    return path


def load_movies(min_votes: int, min_year: int, limit: int) -> pd.DataFrame:
    ratings = pd.read_csv(download("title.ratings.tsv.gz"), sep="\t", na_values="\\N")
    ratings = ratings[ratings["numVotes"] >= min_votes]
    keep = set(ratings["tconst"])

    print("Читаю title.basics (это занимает пару минут) ...")
    parts = []
    reader = pd.read_csv(
        download("title.basics.tsv.gz"), sep="\t", na_values="\\N", quoting=csv.QUOTE_NONE,
        usecols=["tconst", "titleType", "primaryTitle", "startYear", "genres"],
        dtype=str, chunksize=500_000,
    )
    for chunk in reader:
        chunk = chunk[(chunk["titleType"] == "movie") & chunk["tconst"].isin(keep)]
        parts.append(chunk.dropna(subset=["genres"]))
    basics = pd.concat(parts)
    basics["startYear"] = pd.to_numeric(basics["startYear"], errors="coerce")
    basics = basics[basics["startYear"] >= min_year]

    df = basics.merge(ratings, on="tconst")
    df = df.sort_values("numVotes", ascending=False).head(limit)
    df = df.rename(columns={"primaryTitle": "title", "startYear": "year",
                            "averageRating": "rating", "numVotes": "votes"})
    df["genres"] = df["genres"].str.replace(",", "|")
    print(f"Фильмов после фильтрации: {len(df)}")
    return df[["tconst", "title", "year", "rating", "votes", "genres"]].reset_index(drop=True)


# ---------- 2a. TMDB ----------

def tmdb_overview(tconst: str, key: str) -> str | None:
    url = f"https://api.themoviedb.org/3/find/{tconst}"
    for attempt in range(4):
        r = session.get(url, params={"api_key": key, "external_source": "imdb_id",
                                     "language": "en-US"}, timeout=20)
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        if r.status_code != 200:
            return None
        res = r.json().get("movie_results") or []
        if not res:
            return None
        return (res[0].get("overview") or "").strip() or None
    return None


# ---------- 2b. Wikipedia через Wikidata ----------

def get_retry(url: str, tries: int = 30, **kw) -> requests.Response:
    """GET, переживающий обрывы сети: ждёт и повторяет (до ~15 минут)."""
    for attempt in range(tries):
        try:
            r = session.get(url, **kw)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(min(60, 5 * (attempt + 1)))
    raise requests.RequestException(f"нет ответа от {url}")


def wikidata_titles(ids: list[str], save=None) -> dict[str, str]:
    """IMDb ID -> название статьи en.wikipedia (пачками по 300)."""
    out = {}
    for n, i in enumerate(tqdm(range(0, len(ids), 300), desc="Wikidata")):
        if save and n % 20 == 19:
            save(out)
        values = " ".join(f'"{x}"' for x in ids[i:i + 300])
        q = f"""SELECT ?imdb ?article WHERE {{
          VALUES ?imdb {{ {values} }}
          ?item wdt:P345 ?imdb .
          ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> .
        }}"""
        r = get_retry("https://query.wikidata.org/sparql",
                      params={"query": q, "format": "json"}, timeout=90)
        for b in r.json()["results"]["bindings"]:
            title = b["article"]["value"].rsplit("/wiki/", 1)[1]
            out[b["imdb"]["value"]] = requests.utils.unquote(title)
    return out


PLOT_RE = re.compile(
    r"^==\s*(Plot|Synopsis|Premise|Plot summary|Plot synopsis|Story|Summary)\s*==[ \t]*$(.*?)(?=^==[^=]|\Z)",
    re.M | re.S | re.I)


def clean_wikitext(t: str) -> str:
    """Грубая очистка вики-разметки до обычного текста."""
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"<ref[^>]*/>", "", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    prev = None
    while prev != t:  # шаблоны {{...}} бывают вложенными — снимаем изнутри
        prev = t
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\[\[(?:File|Image|Category):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", "", t, flags=re.I)
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\s([^\]]*)\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\]", "", t)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"^=+.*?=+\s*$", "", t, flags=re.M)  # подзаголовки
    t = t.replace("&nbsp;", " ")
    return re.sub(r"\s+", " ", t).strip()


def wiki_plots_batch(titles: list[str]) -> dict[str, str | None]:
    """До 50 статей за один запрос: исходное название -> текст раздела Plot."""
    for attempt in range(30):
        try:
            r = session.post("https://en.wikipedia.org/w/api.php", data={
                "action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main",
                "titles": "|".join(titles), "redirects": 1,
                "format": "json", "formatversion": 2, "maxlag": 5,
            }, timeout=60)
            if r.status_code == 200 and "error" not in r.json():
                break
        except (requests.RequestException, ValueError):
            pass
        time.sleep(min(60, 5 * (attempt + 1)))
    else:
        raise requests.RequestException("Википедия не отвечает")
    q = r.json().get("query", {})
    alias = {t: t for t in titles}
    for key in ("normalized", "redirects"):
        for m in q.get(key, []):
            for orig, cur in alias.items():
                if cur == m["from"]:
                    alias[orig] = m["to"]
    texts = {}
    for p in q.get("pages", []):
        revs = p.get("revisions")
        if revs:
            texts[p["title"]] = revs[0]["slots"]["main"].get("content", "")
    out = {}
    for orig, cur in alias.items():
        m = PLOT_RE.search(texts.get(cur, ""))
        plot = clean_wikitext(m.group(2)) if m else ""
        out[orig] = plot or None
    return out


def shorten(text: str, n_sent: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text)
    return " ".join(sents[:n_sent])


# ---------- 3. Сборка ----------

def fetch_all(df: pd.DataFrame, source: str, workers: int, n_sent: int) -> pd.DataFrame:
    cache_path = DATA / f"cache_{source}.jsonl"
    cache = {}
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                cache[d["tconst"]] = d["plot"]
    todo = [t for t in df["tconst"] if t not in cache]
    print(f"В кэше: {len(cache)}, нужно скачать: {len(todo)}")

    if source == "tmdb":
        key = os.environ.get("TMDB_API_KEY")
        if not key:
            sys.exit("Ошибка: задайте ключ TMDB в переменной окружения TMDB_API_KEY")
        batches = [[t] for t in todo]
        job = lambda b: {b[0]: tmdb_overview(b[0], key)}
    else:
        titles_path = DATA / "wikidata_titles.json"
        titles = json.loads(titles_path.read_text("utf-8")) if titles_path.exists() else {}
        missing = [t for t in todo if t not in titles]
        if missing:
            def save(part):
                titles_path.write_text(json.dumps({**titles, **part}, ensure_ascii=False), "utf-8")
            titles.update(wikidata_titles(missing, save))
            save({})
        print(f"Статей в Википедии: {sum(t in titles for t in todo)} из {len(todo)}")
        for t in todo:
            if t not in titles:
                cache[t] = None
        todo = [t for t in todo if t in titles]
        batches = [todo[i:i + 50] for i in range(0, len(todo), 50)]

        def job(b):
            res = wiki_plots_batch([titles[t] for t in b])
            return {t: res.get(titles[t]) for t in b}

    with open(cache_path, "a", encoding="utf-8") as f, \
            ThreadPoolExecutor(workers) as ex, \
            tqdm(total=len(todo), desc=f"Сюжеты ({source})") as bar:
        futs = [ex.submit(job, b) for b in batches]
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except requests.RequestException:
                continue  # не пишем в кэш — попробуем при следующем запуске
            for t, plot in res.items():
                cache[t] = plot
                f.write(json.dumps({"tconst": t, "plot": plot}, ensure_ascii=False) + "\n")
            bar.update(len(res))

    df = df.copy()
    df["plot"] = df["tconst"].map(cache)
    df = df.dropna(subset=["plot"])
    df["plot_full"] = df["plot"].map(lambda s: re.sub(r"\s+", " ", s).strip())
    df["plot"] = df["plot_full"].map(lambda s: shorten(s, n_sent))
    return df[df["plot"].str.len() >= 40]


def main():
    p = argparse.ArgumentParser(description="Сбор датасета IMDb: краткий сюжет -> жанры")
    p.add_argument("--source", choices=["wikipedia", "tmdb"], default="wikipedia",
                   help="откуда брать описание сюжета (по умолчанию wikipedia)")
    p.add_argument("--limit", type=int, default=10000, help="сколько самых популярных фильмов взять")
    p.add_argument("--min-votes", type=int, default=1000, help="минимум голосов на IMDb")
    p.add_argument("--min-year", type=int, default=1950, help="минимальный год выпуска")
    p.add_argument("--sentences", type=int, default=3, help="сколько предложений сюжета оставить")
    p.add_argument("--workers", type=int, default=4, help="число параллельных запросов")
    p.add_argument("--out", default=str(DATA / "imdb_genres.csv"))
    a = p.parse_args()

    df = load_movies(a.min_votes, a.min_year, a.limit)
    df = fetch_all(df, a.source, a.workers, a.sentences)
    df.to_csv(a.out, index=False, encoding="utf-8")

    print(f"\nГотово: {len(df)} фильмов -> {a.out}")
    counts = df["genres"].str.split("|").explode().value_counts()
    print("Распределение жанров:")
    print(counts.to_string())


if __name__ == "__main__":
    main()
