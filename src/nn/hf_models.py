"""Load pretrained Hugging Face models and tokenizers at a pinned revision.

Training-side only; `transformers` is imported when a loader is called.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

from nn.device import SEED, seed_everything

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def load_model(
    auto_class: type, checkpoint: str, revision: str, **kwargs: object
) -> nn.Module:
    """Load `checkpoint` at `revision` with `auto_class.from_pretrained`.

    The seed is set first, so a freshly initialised head is reproducible.
    `use_kernels=False`: the default fetches unpinned kernel code from the Hub.

    Args:
        auto_class: A `transformers` auto class, e.g. `AutoModelForCausalLM`.
        checkpoint: Hub model id.
        revision: Commit sha of the model repository.
        **kwargs: Passed to `from_pretrained`.

    Returns:
        The loaded model.
    """
    seed_everything(SEED)
    return auto_class.from_pretrained(
        checkpoint, revision=revision, use_kernels=False, **kwargs
    )


def load_tokenizer(checkpoint: str, revision: str) -> PreTrainedTokenizerBase:
    """Load the tokenizer of `checkpoint` at `revision`."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(checkpoint, revision=revision)
