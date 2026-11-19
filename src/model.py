from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


initStd = 0.02


@dataclass
class TransformerConfig:
    vocabSize: int
    maxSeqLen: int = 32
    nLayers: int = 2
    dModel: int = 128
    nHeads: int = 4
    dMlp: int = 512
    dropout: float = 0.0

    def toDict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocabSize,
            "max_seq_len": self.maxSeqLen,
            "n_layers": self.nLayers,
            "d_model": self.dModel,
            "n_heads": self.nHeads,
            "d_mlp": self.dMlp,
            "dropout": self.dropout,
        }

    @classmethod
    def fromDict(cls, data: dict[str, Any]) -> "TransformerConfig":
        return cls(
            vocabSize=data["vocab_size"],
            maxSeqLen=data["max_seq_len"],
            nLayers=data["n_layers"],
            dModel=data["d_model"],
            nHeads=data["n_heads"],
            dMlp=data["d_mlp"],
            dropout=data["dropout"],
        )


class CausalSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()

        if config.dModel % config.nHeads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.nHeads = config.nHeads
        self.dModel = config.dModel
        self.headDim = config.dModel // config.nHeads

        self.qkv = nn.Linear(config.dModel, 3 * config.dModel)
        self.out_proj = nn.Linear(config.dModel, config.dModel)
        self.dropout = nn.Dropout(config.dropout)

    def splitHeads(self, x: torch.Tensor) -> torch.Tensor:
        batchSize, seqLen, _ = x.shape

        return x.view(batchSize, seqLen, self.nHeads, self.headDim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        attentionMask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batchSize, seqLen, _ = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = self.splitHeads(q)
        k = self.splitHeads(k)
        v = self.splitHeads(v)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.headDim)

        causalMask = torch.tril(
            torch.ones(seqLen, seqLen, device=x.device, dtype=torch.bool)
        )

        scores = scores.masked_fill(~causalMask, float("-inf"))

        if attentionMask is not None:
            keyMask = attentionMask[:, None, None, :]
            scores = scores.masked_fill(~keyMask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batchSize, seqLen, self.dModel)

        return self.out_proj(out)


class MLP(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(config.dModel, config.dMlp),
            nn.GELU(),
            nn.Linear(config.dMlp, config.dModel),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()

        self.ln_1 = nn.LayerNorm(config.dModel)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.dModel)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        attentionMask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), attentionMask=attentionMask)
        x = x + self.mlp(self.ln_2(x))

        return x


class TinyDecoderOnlyTransformer(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(config.vocabSize, config.dModel)
        self.position_embedding = nn.Embedding(config.maxSeqLen, config.dModel)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.nLayers)]
        )

        self.ln_f = nn.LayerNorm(config.dModel)
        self.lm_head = nn.Linear(config.dModel, config.vocabSize, bias=False)

        self.apply(self.initWeights)

    def initWeights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=initStd)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=initStd)

    def forward(
        self,
        inputIds: torch.Tensor,
        attentionMask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batchSize, seqLen = inputIds.shape

        if seqLen > self.config.maxSeqLen:
            raise ValueError(
                f"Sequence length {seqLen} exceeds max_seq_len "
                f"{self.config.maxSeqLen}."
            )

        positions = torch.arange(seqLen, device=inputIds.device)
        positions = positions.unsqueeze(0).expand(batchSize, seqLen)

        x = self.token_embedding(inputIds) + self.position_embedding(positions)

        for block in self.blocks:
            x = block(x, attentionMask=attentionMask)

        x = self.ln_f(x)

        return self.lm_head(x)
