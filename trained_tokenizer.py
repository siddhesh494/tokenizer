import json
from pathlib import Path


class TrainedTokenizer:
    def __init__(self) -> None:
        path = Path(__file__).with_name("vocabulary.json")
        with path.open(encoding="utf-8") as file:
            self.vocable = json.load(file)

    def tokenize(self, text: str) -> list[int]:
        """Convert text into token ids using the loaded vocabulary."""
        tokens: list[int] = []
        index = 0
        while index < len(text):
            match = ""
            for token in self.vocable:
                if text.startswith(token, index) and len(token) > len(match):
                    match = token
            tokens.append(self.vocable[match])
            index += len(match)
        return tokens


    def detokenize(self, tokens: list[int]) -> str:
        """Convert token ids into text using the loaded vocabulary."""
        id_to_token = {token_id: token for token, token_id in self.vocable.items()}
        text = ""
        for token in tokens:
            text += id_to_token[token]
        return text
    
    

if __name__ == "__main__":
    tokenizer = TrainedTokenizer()
    text = "unforgettable"
    tokens = tokenizer.tokenize(text)
    print(tokens)
    print(tokenizer.detokenize(tokens))