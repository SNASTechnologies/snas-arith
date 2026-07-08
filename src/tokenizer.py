from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArithmeticTokenizer:
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]

    @classmethod
    def create(cls) -> "ArithmeticTokenizer":
        tokens = [
            "<PAD>",
            "<BOS>",
            "<EOS>",
            "ADD",
            "SUB",
            "MUL",
            " ",
            "=",
            "0",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
        ]

        token_to_id = {tok: i for i, tok in enumerate(tokens)}
        id_to_token = {i: tok for tok, i in token_to_id.items()}

        return cls(token_to_id=token_to_id, id_to_token=id_to_token)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<PAD>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<BOS>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<EOS>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        tokens: list[str] = []

        i = 0
        while i < len(text):
            if text.startswith("<EOS>", i):
                tokens.append("<EOS>")
                i += len("<EOS>")
            elif text.startswith("ADD", i):
                tokens.append("ADD")
                i += len("ADD")
            elif text.startswith("SUB", i):
                tokens.append("SUB")
                i += len("SUB")
            elif text.startswith("MUL", i):
                tokens.append("MUL")
                i += len("MUL")
            else:
                char = text[i]
                if char not in self.token_to_id:
                    raise ValueError(f"Unknown character/token in text: {char!r}")
                tokens.append(char)
                i += 1

        ids = [self.token_to_id[tok] for tok in tokens]

        if add_bos:
            ids = [self.bos_id] + ids

        return ids

    def decode(self, ids: list[int], skip_pad: bool = True) -> str:
        tokens: list[str] = []

        for idx in ids:
            if skip_pad and idx == self.pad_id:
                continue

            if idx not in self.id_to_token:
                raise ValueError(f"Unknown token id: {idx}")

            tok = self.id_to_token[idx]

            if tok == "<BOS>":
                continue

            tokens.append(tok)

        return "".join(tokens)
