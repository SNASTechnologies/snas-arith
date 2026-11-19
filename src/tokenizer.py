from __future__ import annotations

from dataclasses import dataclass


padToken = "<PAD>"
bosToken = "<BOS>"
eosToken = "<EOS>"

operationTokens = ["ADD", "SUB", "MUL"]
symbolTokens = [" ", "="]
digitTokens = [str(digit) for digit in range(10)]

vocabulary = [
    padToken,
    bosToken,
    eosToken,
    *operationTokens,
    *symbolTokens,
    *digitTokens,
]

wordTokens = [padToken, bosToken, eosToken, *operationTokens]


@dataclass(frozen=True)
class ArithmeticTokenizer:
    tokenToId: dict[str, int]
    idToToken: dict[int, str]

    @classmethod
    def create(cls) -> "ArithmeticTokenizer":
        tokenToId = {token: index for index, token in enumerate(vocabulary)}
        idToToken = {index: token for token, index in tokenToId.items()}

        return cls(tokenToId=tokenToId, idToToken=idToToken)

    @property
    def padId(self) -> int:
        return self.tokenToId[padToken]

    @property
    def bosId(self) -> int:
        return self.tokenToId[bosToken]

    @property
    def eosId(self) -> int:
        return self.tokenToId[eosToken]

    @property
    def vocabSize(self) -> int:
        return len(self.tokenToId)

    def encode(self, text: str, addBos: bool = True) -> list[int]:
        tokens: list[str] = []

        position = 0
        while position < len(text):
            token = self.readToken(text, position)
            tokens.append(token)
            position += len(token)

        ids = [self.tokenToId[token] for token in tokens]

        if addBos:
            ids = [self.bosId] + ids

        return ids

    def readToken(self, text: str, position: int) -> str:
        for word in wordTokens:
            if text.startswith(word, position):
                return word

        char = text[position]
        if char not in self.tokenToId:
            raise ValueError(f"Unknown character/token in text: {char!r}")

        return char

    def decode(self, ids: list[int], skipPad: bool = True) -> str:
        tokens: list[str] = []

        for tokenId in ids:
            if skipPad and tokenId == self.padId:
                continue

            if tokenId not in self.idToToken:
                raise ValueError(f"Unknown token id: {tokenId}")

            token = self.idToToken[tokenId]

            if token == bosToken:
                continue

            tokens.append(token)

        return "".join(tokens)
