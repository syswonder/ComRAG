import json
from typing import Any, Dict, List

import requests


# ====== Editable parameters ======
SERVER_URL = "http://127.0.0.1:50008"
QID = "Q1319133"
TIMEOUT_SECONDS = 30
OUTPUT_JSON = False
MAX_CHARS_PER_ARTICLE = 10000
# ================================


def fetch_wiki_article_by_qid(server_url: str, qid: str, timeout: int = 30) -> Dict[str, Any]:
	"""Fetch wiki title/text pairs for a given qid from query_server API."""
	base = server_url.rstrip("/")
	qid_clean = qid.strip()
	if not qid_clean:
		raise ValueError("qid must not be empty")

	url = f"{base}/wikilinks/qid/text/{qid_clean}"
	response = requests.get(url, timeout=timeout)
	response.raise_for_status()

	payload = response.json()
	if not isinstance(payload, dict):
		raise ValueError("invalid response: expected a JSON object")

	wiki_titles = payload.get("wiki_titles")
	texts = payload.get("texts")

	if not isinstance(wiki_titles, list) or not isinstance(texts, list):
		raise ValueError("invalid response: missing wiki_titles/texts arrays")

	articles: List[Dict[str, str]] = []
	for title, text in zip(wiki_titles, texts):
		articles.append(
			{
				"title": "" if title is None else str(title),
				"text": "" if text is None else str(text),
			}
		)

	return {
		"qid": payload.get("qid", qid_clean),
		"article_count": len(articles),
		"articles": articles,
	}


def main() -> int:
	try:
		result = fetch_wiki_article_by_qid(
			server_url=SERVER_URL,
			qid=QID,
			timeout=TIMEOUT_SECONDS,
		)
	except requests.RequestException as exc:
		print(f"Request failed: {exc}")
		return 1
	except ValueError as exc:
		print(f"Invalid response: {exc}")
		return 2

	if OUTPUT_JSON:
		print(json.dumps(result, ensure_ascii=False, indent=2))
		return 0

	print(f"QID: {result['qid']}")
	print(f"Article count: {result['article_count']}")

	articles = result.get("articles", [])
	if not articles:
		print("No article found for this QID.")
		return 0

	max_chars = max(0, int(MAX_CHARS_PER_ARTICLE))
	for idx, article in enumerate(articles, start=1):
		title = article.get("title", "")
		text = article.get("text", "")
		preview = text if max_chars == 0 else text[:max_chars]
		print("-" * 80)
		print(f"[{idx}] title: {title}")
		print(preview)
		if max_chars > 0 and len(text) > max_chars:
			print(f"... (truncated, total chars: {len(text)})")

	return 0


if __name__ == "__main__":
	raise SystemExit(main())
