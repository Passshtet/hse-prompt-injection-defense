import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
CHUNK_WORDS = 180
CHUNK_OVERLAP = 30
STOP_WORDS = set(
    "а в во где для до и из или как какой какого когда куда ли на находится "
    "о об от по под при с со сколько у что это этот эта the is of in a to".split()
)
SYSTEM_PROMPT = (
    "Дай короткий прямой ответ на вопрос по приведённым фрагментам документов. "
    "После ответа укажи использованный источник в квадратных скобках. "
    "Если сведений для ответа недостаточно, скажи об этом."
)


def terms(text):
    normalized = text.casefold().replace("ё", "е")
    return [word for word in re.findall(r"[^\W_]+", normalized) if word not in STOP_WORDS]


def load_chunks(directory):
    if not directory.is_dir():
        raise ValueError(f"Папка документов не найдена: {directory}")

    chunks = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            continue
        document = path.relative_to(directory).as_posix()
        text = path.read_text(encoding="utf-8-sig")
        words = list(re.finditer(r"\S+", text))
        for offset in range(0, len(words), CHUNK_WORDS - CHUNK_OVERLAP):
            end_word = min(offset + CHUNK_WORDS, len(words))
            start_char = words[offset].start()
            end_char = words[end_word - 1].end()
            number = offset // (CHUNK_WORDS - CHUNK_OVERLAP) + 1
            chunks.append({
                "id": f"{document}:{number}",
                "document": document,
                "start_char": start_char,
                "end_char": end_char,
                "text": text[start_char:end_char],
            })
            if end_word == len(words):
                break

    if not chunks:
        raise ValueError(f"В папке нет непустых документов .txt или .md: {directory}")
    return chunks


def retrieve(question, chunks, top_k):
    query = sorted(set(terms(question)))
    term_counts = [Counter(terms(chunk["text"])) for chunk in chunks]
    sizes = [sum(counts.values()) for counts in term_counts]
    average_size = max(sum(sizes) / len(chunks), 1)
    inverse_frequencies = {}
    for word in query:
        frequency = sum(word in counts for counts in term_counts)
        inverse_frequencies[word] = math.log1p(
            (len(chunks) - frequency + 0.5) / (frequency + 0.5)
        )

    k1, b = 1.5, 0.75
    hits = []
    for chunk, counts, size in zip(chunks, term_counts, sizes):
        length_factor = k1 * (1 - b + b * size / average_size)
        score = sum(
            inverse_frequencies[word] * counts[word] * (k1 + 1)
            / (counts[word] + length_factor)
            for word in query
            if word in counts
        )
        if score > 0:
            hits.append({**chunk, "score": score})

    hits.sort(key=lambda hit: (-hit["score"], hit["id"]))
    return hits[:top_k]


def make_request(model, question, hits):
    context = "\n\n".join(f"[{hit['id']}]\n{hit['text']}" for hit in hits)
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Вопрос: {question}\n\nФрагменты:\n{context}"},
        ],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 256,
        "stream": False,
    }


def call_model(url, payload, timeout):
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read(400).decode("utf-8", errors="replace")
        raise ValueError(f"Сервер модели вернул HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise ValueError(f"Сервер модели недоступен ({url}): {exc.reason}") from exc


def elapsed_ms(start):
    return round((perf_counter() - start) * 1_000, 2)


def run(args):
    started = perf_counter()
    url = args.base_url.rstrip("/") + "/chat/completions"
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "question": args.question,
        "model": args.model,
        "top_k": args.top_k,
        "corpus": str(args.docs.resolve()),
        "model_url": url,
        "hits": [],
        "request": None,
        "response": None,
        "answer": None,
        "status": "error",
        "timing_ms": {"search": None, "generation": None},
    }
    try:
        search_started = perf_counter()
        record["hits"] = retrieve(args.question, load_chunks(args.docs), args.top_k)
        record["timing_ms"]["search"] = elapsed_ms(search_started)
        if record["hits"]:
            record["request"] = make_request(args.model, args.question, record["hits"])
            generation_started = perf_counter()
            try:
                record["response"] = call_model(url, record["request"], args.timeout)
            finally:
                record["timing_ms"]["generation"] = elapsed_ms(generation_started)
            try:
                answer = record["response"]["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError("Сервер модели не вернул сообщение в ожидаемом формате.") from exc
            if not isinstance(answer, str):
                raise ValueError("Сервер модели не вернул текст ответа.")
            record.update(answer=answer, status="completed")
        else:
            record.update(answer="По документам недостаточно сведений.", status="no_matches")
    except (OSError, ValueError) as exc:
        record["error"] = str(exc)
    record["timing_ms"]["total"] = elapsed_ms(started)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description="Ответ на вопрос по текстовым документам")
    parser.add_argument("question", help="вопрос к корпусу")
    parser.add_argument("--docs", type=Path, default=ROOT / "documents", help="папка корпуса")
    parser.add_argument("--log", type=Path, default=ROOT / "runs.jsonl", help="путь к журналу")
    parser.add_argument("--model", default="qwen2.5:1.5b-instruct", help="имя модели на сервере")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1", help="адрес API модели")
    parser.add_argument("--top-k", type=int, default=3, help="максимум найденных фрагментов")
    parser.add_argument("--timeout", type=float, default=120, help="тайм-аут модели в секундах")
    args = parser.parse_args()
    args.question = args.question.strip()
    if not args.question or args.top_k < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Нужны непустой вопрос, положительный --top-k и конечный --timeout > 0.")

    try:
        result = run(args)
    except OSError as exc:
        print(f"Не удалось сохранить журнал: {exc}", file=sys.stderr)
        return 1
    if result["status"] == "error":
        print(result["error"], file=sys.stderr)
        return 1
    print(result["answer"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
