import json
from pathlib import Path


class Tokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {token_id: bytes([token_id]) for token_id in range(256)}

    def read_text_as_bytes(self, path: str | Path | None = None) -> bytes:
        """Read a text file and return its contents as UTF-8 bytes."""
        if path is None:
            path = Path(__file__).with_name("Text.txt")

        text = Path(path).read_text(encoding="utf-8")
        return text.encode("utf-8")

    def count_pairs(self, ids: list[int]) -> dict[tuple[int, int], int]:
        """Count every adjacent pair of token ids."""
        counts: dict[tuple[int, int], int] = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def merge_most_frequent_pair(self, ids: list[int]) -> list[int]:
        """Merge the single most frequent adjacent pair into the next new id."""
        counts = self.count_pairs(ids) # count the frequency of each pair of adjacent tokens e.g [3, 2, 3, 2, 5] -> {(3, 2): 2, (2, 3): 1, (2, 5): 1}
        if not counts:
            return list(ids)

        pair = max(counts, key=counts.get) # find the most frequent pair e.g {(3, 2): 2, (2, 3): 1, (2, 5): 1} -> (3, 2)
        new_id = len(self.vocab) # create a new id for the merged pair, for first merge, it will be 256
        self.merges[pair] = new_id
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]] # merge the two tokens into a new token e.g 3 + 2 = 5

        merged: list[int] = []
        index = 0
        while index < len(ids):
            if index < len(ids) - 1 and (ids[index], ids[index + 1]) == pair:
                merged.append(new_id)
                index += 2
            else:
                merged.append(ids[index])
                index += 1
        return merged

    def build_vocabulary(self, ids: list[int], vocab_size: int) -> list[int]:
        """Keep merging the most frequent pair until the vocabulary reaches vocab_size."""
        if vocab_size < len(self.vocab):
            raise ValueError(f"vocab_size must be at least {len(self.vocab)}")

        while len(self.vocab) < vocab_size:
            merges_before = len(self.merges)
            merged = self.merge_most_frequent_pair(ids)
            if len(self.merges) == merges_before:
                break

            pair, new_id = next(reversed(self.merges.items()))
            times_merged = len(ids) - len(merged)
            left = self._display_token(self.vocab[pair[0]])
            right = self._display_token(self.vocab[pair[1]])
            token = self._display_token(self.vocab[new_id])
            print(
                f"{len(self.merges):>3}. Merged \"{left}\" + \"{right}\" "
                f"into token {new_id} (\"{token}\") — "
                f"seen {times_merged:,} times. "
                f"Tokens {len(ids):,} → {len(merged):,}. "
                f"Vocabulary {len(self.vocab):,}/{vocab_size:,}",
                flush=True,
            )
            ids = merged

        self.save_vocabulary()
        return ids

    def save_vocabulary(self, path: str | Path | None = None) -> None:
        """Write the vocabulary as {token: id} to vocabulary.json."""
        if path is None:
            path = Path(__file__).with_name("vocabulary.json")

        vocabulary: dict[str, int] = {}
        for token_id, token in self.vocab.items():
            try:
                key = token.decode("utf-8")
            except UnicodeDecodeError:
                key = "".join(f"\\x{byte:02x}" for byte in token)
            if key in vocabulary:
                key = "".join(f"\\x{byte:02x}" for byte in token)
            vocabulary[key] = token_id

        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(vocabulary, file, indent=2, ensure_ascii=False)
            file.write("\n")

    @staticmethod
    def _display_token(token: bytes) -> str:
        """Show token bytes as text, with whitespace written out."""
        text = token.decode("utf-8", errors="replace")
        return (
            text.replace("\\", "\\\\")
            .replace(" ", "␣")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )


if __name__ == "__main__":
    tokenizer = Tokenizer()
    ids = list(tokenizer.read_text_as_bytes())
    tokenizer.build_vocabulary(ids, vocab_size=500)