"""PHOTON-Adapter: ICAE / OpenPHOTON-style encoder training on a frozen GGUF LLM.

See PHOTON-ADAPTER.md. Soft Prompt is the default injector; Cross-Attention and
decoder LoRA remain optional / unwired in the C++ HierGen runtime.
"""

from .curriculum import default_curriculum, recommend_soft_tokens
from .encoder import HierarchicalEncoder
from .injector import ConditionInjector, SoftPromptInjector

__all__ = [
    "HierarchicalEncoder",
    "ConditionInjector",
    "SoftPromptInjector",
    "default_curriculum",
    "recommend_soft_tokens",
]
