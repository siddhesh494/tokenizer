# Shakespeare tokenizer

A small byte-pair tokenizer trained on the complete works of William Shakespeare. It turns text into token ids before that text would be passed to a Transformer, and it turns those ids back into text.

The vocabulary has 500 tokens. Ids 0–255 are the raw UTF-8 bytes. Ids 256–499 are chunks learned from Shakespeare, such as `the `, `ough`, and ` that `.

## Files

| File | Role |
|---|---|
| `Text.txt` | Training text. One Shakespeare work per line, from *The Sonnets* through *Venus and Adonis*. The source is Project Gutenberg ebook 100. |
| `tokenizer.py` | Trains the vocabulary. |
| `vocabulary.json` | Saved vocabulary: each token string maps to its id. |
| `trained_tokenizer.py` | Loads the saved vocabulary and encodes or decodes text. |

Python 3.10 or newer is enough. The project uses only the standard library.

## Train

`tokenizer.py` trains with byte-pair encoding.

1. Read `Text.txt` and encode it as UTF-8 bytes. Those byte values, 0 through 255, are the starting token ids.
2. Count every pair of neighboring ids.
3. Merge the single most frequent pair into the next free id. The first merge is 256.
4. Repeat until the vocabulary reaches `vocab_size`.

The training run at the bottom of `tokenizer.py` uses `vocab_size=500`, which means 244 merges on top of the 256 bytes. Each merge walks the whole corpus, so a full run takes a few minutes.

```bash
python3 tokenizer.py
```

When training finishes, `save_vocabulary` writes `vocabulary.json`:

```json
{
  "the ": 298,
  "ough": 470,
  " this ": 499
}
```

A byte that is not valid text on its own is stored as `\xNN`, so every id still has one key.

## Encode and decode

`trained_tokenizer.py` loads `vocabulary.json` in `TrainedTokenizer.__init__` and keeps it on `self.vocable`.

`tokenize` walks the text from left to right and, at each position, takes the longest saved token that matches. `detokenize` flips the map and joins the token strings for those ids.

```bash
python3 trained_tokenizer.py
```

```python
from trained_tokenizer import TrainedTokenizer

tokenizer = TrainedTokenizer()
ids = tokenizer.tokenize("To be, or not to be")
print(ids)
print(tokenizer.detokenize(ids))
```

With the current vocabulary, that sentence becomes 7 ids:

```text
To be, or not to be
[420, 359, 258, 372, 334, 287, 359]
To␣  be  ,␣  or␣  not␣  to␣  be
```

`unforgettable` was not one learned token, so it splits into smaller pieces:

```text
[342, 305, 103, 101, 116, 403, 386, 101]
un   for  g    e    t    ta   bl   e
```

## Training and encoding use different rules

Training merges pairs in the order they were learned. Encoding does not replay that merge list. It only has `vocabulary.json`, so it picks the longest matching string. The two usually agree on common chunks. They can differ when a longer saved string was not the pair the trainer would have merged at that step.

A production tokenizer also stores the merges in order and applies them from first to last. GPT vocabularies are much larger than 500: GPT-2 uses 50,257 tokens, GPT-3.5 and GPT-4 use 100,256, and GPT-4o uses 200,019.
