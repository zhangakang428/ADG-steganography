import argparse
import html
import io
import os
import random
import re
import requests
import pyarrow.parquet as pq
import nltk


PARQUET_SOURCES = {
	"movie": [
		"https://huggingface.co/api/datasets/stanfordnlp/imdb/parquet/plain_text/train/0.parquet",
		"https://huggingface.co/api/datasets/stanfordnlp/imdb/parquet/plain_text/test/0.parquet",
	],
	"news": [
		"https://huggingface.co/api/datasets/fancyzhx/ag_news/parquet/default/train/0.parquet",
	],
	"tweet": [
		"https://huggingface.co/api/datasets/adilbekovich/Sentiment140Twitter/parquet/default/train/0.parquet",
	],
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
CLEAN_RE = re.compile(r"[^a-z0-9'\s\.,!\?]")
MULTI_SPACE_RE = re.compile(r"\s+")


def ensure_nltk_punkt():
	for pkg in ("punkt_tab", "punkt"):
		try:
			nltk.data.find(f"tokenizers/{pkg}")
			return True
		except LookupError:
			try:
				nltk.download(pkg, quiet=True)
				nltk.data.find(f"tokenizers/{pkg}")
				return True
			except Exception:
				continue
	return False


def preprocess_document(raw_text, use_nltk=True):
	"""Preprocess raw corpus text following Section 5.1 of the ADG paper."""
	text = html.unescape(str(raw_text))
	text = HTML_TAG_RE.sub(" ", text)
	text = URL_RE.sub(" ", text)
	text = MENTION_RE.sub(" ", text)
	text = text.lower()
	text = CLEAN_RE.sub(" ", text)
	text = MULTI_SPACE_RE.sub(" ", text).strip()
	if not text:
		return []

	if use_nltk:
		raw_sents = nltk.sent_tokenize(text)
	else:
		raw_sents = re.split(r"[.!?]+", text)

	sentences = []
	for s in raw_sents:
		if use_nltk:
			tokens = [tok for tok in nltk.word_tokenize(s) if re.search(r"[a-z0-9]", tok)]
		else:
			tokens = [tok for tok in re.findall(r"[a-z0-9']+", s) if re.search(r"[a-z0-9]", tok)]
		if 5 <= len(tokens) <= 200:
			sentences.append(" ".join(tokens))
	return sentences


def fetch_texts_from_parquet(urls, target_docs=None, seed=42):
	texts = []
	for url in urls:
		print(f"Downloading {url} ...")
		resp = requests.get(url, timeout=120)
		resp.raise_for_status()
		table = pq.read_table(io.BytesIO(resp.content))
		text_col = "text" if "text" in table.column_names else table.column_names[0]
		col_values = table[text_col].to_pylist()
		texts.extend(col_values)
		if target_docs and len(texts) >= target_docs * 2:
			break
	rng = random.Random(seed)
	rng.shuffle(texts)
	return texts


def build_dataset(dataset, out_dir="data", max_sentences=10000, seed=42, use_nltk=True):
	os.makedirs(out_dir, exist_ok=True)
	out_path = os.path.join(out_dir, f"{dataset}2020.txt")
	urls = PARQUET_SOURCES[dataset]
	target_docs = max_sentences if max_sentences > 0 else None
	docs = fetch_texts_from_parquet(urls, target_docs=target_docs, seed=seed)

	collected = []
	for doc in docs:
		for sent in preprocess_document(doc, use_nltk=use_nltk):
			collected.append(sent)
			if 0 < max_sentences <= len(collected):
				break
		if 0 < max_sentences <= len(collected):
			break

	with open(out_path, "w", encoding="utf8") as f:
		for sent in collected:
			f.write(sent + "\n")
	print(f"[{dataset}] Saved {len(collected)} preprocessed sentences -> {out_path}")


def main():
	parser = argparse.ArgumentParser(
		description="Download and preprocess Movie (IMDb), News (AG News), and Tweet (Sentiment140) corpora"
	)
	parser.add_argument("--dataset", type=str, default="all", choices=["movie", "news", "tweet", "all"])
	parser.add_argument(
		"--max-sentences",
		type=int,
		default=10000,
		help="Max sentences per dataset (set 0 for full dataset on GPU; default 10000 for fast CPU training)",
	)
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	use_nltk = ensure_nltk_punkt()
	print("Using NLTK tokenizer:" if use_nltk else "Using regex tokenizer fallback:", use_nltk)

	datasets = ["movie", "news", "tweet"] if args.dataset == "all" else [args.dataset]
	for ds in datasets:
		build_dataset(ds, max_sentences=args.max_sentences, seed=args.seed, use_nltk=use_nltk)


if __name__ == "__main__":
	main()
