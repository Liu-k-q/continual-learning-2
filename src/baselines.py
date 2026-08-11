"""Additional continual learning baselines for FACADE experiments."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PromptedVisionTransformer(nn.Module):
    """A lightweight L2P-style prompt wrapper for torchvision ViT.

    The frozen ViT patch embedding and encoder are reused. A learnable prompt
    pool is selected with cosine top-k matching between a frozen image query and
    learnable prompt keys, then prepended after the class token.
    """

    def __init__(
        self,
        vit: nn.Module,
        num_classes: int,
        pool_size: int = 10,
        prompt_length: int = 10,
        top_k: int = 4,
        pull_constraint_coeff: float = 1.0,
    ) -> None:
        super().__init__()
        self.vit = vit
        for parameter in self.vit.parameters():
            parameter.requires_grad_(False)

        self.hidden_dim = vit.hidden_dim
        self.pool_size = int(pool_size)
        self.prompt_length = int(prompt_length)
        self.top_k = int(top_k)
        self.pull_constraint_coeff = float(pull_constraint_coeff)
        self.prompt = nn.Parameter(
            torch.empty(self.pool_size, self.prompt_length, self.hidden_dim)
        )
        self.prompt_key = nn.Parameter(torch.empty(self.pool_size, self.hidden_dim))
        self.head = nn.Linear(self.hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.prompt, -0.5, 0.5)
        nn.init.uniform_(self.prompt_key, -0.5, 0.5)
        nn.init.kaiming_uniform_(self.head.weight, a=math.sqrt(5))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor, return_prompt_loss: bool = False):
        embeddings = self.vit._process_input(x)
        batch_size = embeddings.shape[0]
        cls_token = self.vit.class_token.expand(batch_size, -1, -1)
        tokens_without_prompt = torch.cat([cls_token, embeddings], dim=1)
        tokens_without_prompt = tokens_without_prompt + self.vit.encoder.pos_embedding

        with torch.no_grad():
            query_tokens = self._encode_tokens(tokens_without_prompt)
            query = query_tokens[:, 0]

        query_norm = F.normalize(query, p=2, dim=1)
        key_norm = F.normalize(self.prompt_key, p=2, dim=1)
        similarity = query_norm @ key_norm.t()
        top_scores, top_indices = similarity.topk(self.top_k, dim=1)
        selected_prompt = self.prompt[top_indices].reshape(
            batch_size, self.top_k * self.prompt_length, self.hidden_dim
        )

        prompted_original = torch.cat([cls_token, embeddings], dim=1)
        prompted_original = prompted_original + self.vit.encoder.pos_embedding
        prompted_tokens = torch.cat(
            [
                prompted_original[:, :1],
                selected_prompt,
                prompted_original[:, 1:],
            ],
            dim=1,
        )
        encoded = self._encode_tokens(prompted_tokens)
        logits = self.head(encoded[:, 0])

        if not return_prompt_loss:
            return logits

        pull_loss = (1.0 - top_scores).mean() * self.pull_constraint_coeff
        return logits, pull_loss

    def _encode_tokens(self, tokens: Tensor) -> Tensor:
        x = self.vit.encoder.dropout(tokens)
        x = self.vit.encoder.layers(x)
        return self.vit.encoder.ln(x)


class DualPromptVisionTransformer(nn.Module):
    """DualPrompt-style baseline with global and expert prompts."""

    def __init__(
        self,
        vit: nn.Module,
        num_classes: int,
        num_tasks: int,
        global_prompt_length: int = 5,
        expert_prompt_length: int = 5,
        pull_constraint_coeff: float = 1.0,
    ) -> None:
        super().__init__()
        self.vit = vit
        for parameter in self.vit.parameters():
            parameter.requires_grad_(False)
        self.hidden_dim = vit.hidden_dim
        self.num_tasks = int(num_tasks)
        self.pull_constraint_coeff = float(pull_constraint_coeff)
        self.global_prompt = nn.Parameter(
            torch.empty(global_prompt_length, self.hidden_dim)
        )
        self.expert_prompt = nn.Parameter(
            torch.empty(self.num_tasks, expert_prompt_length, self.hidden_dim)
        )
        self.expert_key = nn.Parameter(torch.empty(self.num_tasks, self.hidden_dim))
        self.head = nn.Linear(self.hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.global_prompt, -0.5, 0.5)
        nn.init.uniform_(self.expert_prompt, -0.5, 0.5)
        nn.init.uniform_(self.expert_key, -0.5, 0.5)
        nn.init.kaiming_uniform_(self.head.weight, a=math.sqrt(5))
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        x: Tensor,
        task_id: int | None = None,
        return_prompt_loss: bool = False,
    ):
        embeddings = self.vit._process_input(x)
        batch_size = embeddings.shape[0]
        cls_token = self.vit.class_token.expand(batch_size, -1, -1)
        original_tokens = torch.cat([cls_token, embeddings], dim=1)
        original_tokens = original_tokens + self.vit.encoder.pos_embedding

        with torch.no_grad():
            query = self._encode_tokens(original_tokens)[:, 0]

        if task_id is None:
            query_norm = F.normalize(query, p=2, dim=1)
            key_norm = F.normalize(self.expert_key, p=2, dim=1)
            scores = query_norm @ key_norm.t()
            expert_indices = scores.argmax(dim=1)
            selected_scores = scores.gather(1, expert_indices[:, None]).squeeze(1)
        else:
            expert_indices = torch.full(
                (batch_size,), int(task_id), dtype=torch.long, device=x.device
            )
            query_norm = F.normalize(query, p=2, dim=1)
            key_norm = F.normalize(self.expert_key[expert_indices], p=2, dim=1)
            selected_scores = (query_norm * key_norm).sum(dim=1)

        g_prompt = self.global_prompt.unsqueeze(0).expand(batch_size, -1, -1)
        e_prompt = self.expert_prompt[expert_indices]
        prompted_tokens = torch.cat(
            [original_tokens[:, :1], g_prompt, e_prompt, original_tokens[:, 1:]],
            dim=1,
        )
        encoded = self._encode_tokens(prompted_tokens)
        logits = self.head(encoded[:, 0])
        if not return_prompt_loss:
            return logits
        pull_loss = (1.0 - selected_scores).mean() * self.pull_constraint_coeff
        return logits, pull_loss

    def _encode_tokens(self, tokens: Tensor) -> Tensor:
        x = self.vit.encoder.dropout(tokens)
        x = self.vit.encoder.layers(x)
        return self.vit.encoder.ln(x)


def freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def lora_component_count(lora_layers: Iterable[nn.Module]) -> int:
    return sum(layer.component_count() for layer in lora_layers)
