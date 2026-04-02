# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from transformers import Qwen2VLConfig


class Tarsier2Config(Qwen2VLConfig):
    """
    Tarsier2's config.json is written such that AutoConfig.from_pretrained will create
    a deeply nested config consisting of:

    - LlavaConfig
      - Qwen2VLConfig
        - Qwen2VLTextConfig
        - Qwen2VLVisionConfig
      - Qwen2VLConfig
        - Qwen2VLTextConfig
        - Qwen2VLVisionConfig

    When it should really just be a single Qwen2VLConfig.

    This class unwraps the nested config structure so that the text_config
    and vision_config are properly extracted from the inner Qwen2VLConfig,
    preventing issues with Transformers v5 strict config validation.
    """

    model_type = "tarsier2"

    def __init__(self, **kwargs):
        # Tarsier2's malformed config.json has a text_config field that is
        # actually a full Qwen2VLConfig dict (containing its own text_config
        # and vision_config) rather than a simple Qwen2VLTextConfig dict.
        # We need to unwrap this nested structure before passing it to
        # Qwen2VLConfig.__init__.
        text_config = kwargs.get("text_config")
        if isinstance(text_config, dict) and "text_config" in text_config:
            # The text_config is a full Qwen2VLConfig dict; extract the
            # actual text sub-config and vision sub-config from within it.
            inner_text_config = text_config.get("text_config", {})
            inner_vision_config = text_config.get("vision_config", {})

            kwargs["text_config"] = inner_text_config

            # Use the inner vision_config if the top-level one is missing
            # or is itself a nested Qwen2VLConfig dict
            top_vision = kwargs.get("vision_config")
            if isinstance(top_vision, dict) and "vision_config" in top_vision:
                kwargs["vision_config"] = top_vision.get("vision_config", {})
            elif top_vision is None:
                kwargs["vision_config"] = inner_vision_config

        super().__init__(**kwargs)
