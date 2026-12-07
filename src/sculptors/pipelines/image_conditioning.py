"""Shared by image-conditioned pipelines: background remover -> processor -> image encoder."""

from __future__ import annotations

import torch


class ImageConditionMixin:
    """For pipelines with ``processor``, ``image_encoder`` and an optional ``background_remover`` component."""

    def remove_background(self, images: list) -> list:
        """Foreground masks from the ``background_remover`` component, one per image.

        Images that carry their own alpha channel keep it (their entry is None),
        as does everything when the component is absent. A fully opaque alpha
        channel says nothing about the object, so those images get a mask too.
        """
        masks = [None] * len(images)
        if self.background_remover is None or self.processor.config.get("background") == "none":
            return masks
        tensors = [self.processor.to_tensor(im) for im in images]
        todo = [i for i, (_, alpha) in enumerate(tensors) if alpha is None or bool((alpha > 0.99).all())]
        if todo:
            with self.on_device(self.background_remover) as remover:
                predicted = remover.predict_masks([tensors[i][0] for i in todo])
            for i, mask in zip(todo, predicted):
                masks[i] = mask
        return masks

    def encode_image(self, image) -> torch.Tensor:
        """Raw image(s) -> conditioning tokens (B, L, D): background remover, processor, image encoder.

        The image encoder may be a sculptors model returning tokens or a
        transformers vision model (its ``last_hidden_state`` is used).
        """
        images = self.processor.as_list(image)
        inputs = self.processor(images=images, masks=self.remove_background(images), return_tensors="pt")
        with self.on_device(self.image_encoder) as enc:
            out = enc(inputs.pixel_values.to(self.device, enc.dtype))
        return getattr(out, "last_hidden_state", out)
