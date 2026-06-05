import argparse
import logging
import re
from collections import Counter
from pathlib import Path

import pandas as pd


def tokenize(text: str, pattern: str = r"\s") -> list[str]:
    return [token for token in re.split(pattern, text) if token]


class CorpusCounter:
    def __init__(self, case_insensitive: bool = False, tokenization_pattern: str = r"\s"):
        self.doc_counter = 0
        self.case_insensitive = case_insensitive
        self.tokenization_pattern = tokenization_pattern
        self.token_counter = Counter()

    def add_tokenized_doc(self, tokens: list[str]):
        self.token_counter.update(tokens)

    def add_doc(self, document: str):
        self.doc_counter += 1
        tokens = tokenize(document, pattern=self.tokenization_pattern)

        if self.case_insensitive:
            tokens = [token.lower() for token in tokens]

        self.add_tokenized_doc(tokens)

    def get_token_count(self, token: str) -> int:
        return self.token_counter[token]

    def get_token_counts_as_dataframe(self):
        return pd.DataFrame(
            sorted(self.token_counter.items()),
            columns=["token", "count"]
        )

    def save_token_counts(self, output_path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.get_token_counts_as_dataframe().to_csv(output_path, index=False)


def get_top_n_words(word_counts: dict[str, int], n: int) -> list[tuple[str, int]]:
    if n <= 0:
        return []

    return sorted(word_counts.items(), key=lambda item: item[1], reverse=True)[:n]


def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file")
    parser.add_argument("output_file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    counter = CorpusCounter(case_insensitive=True)
    input_text = Path(args.input_file).read_text()
    counter.add_doc(input_text)
    counter.save_token_counts(args.output_file)
