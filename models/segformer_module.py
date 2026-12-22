import torch
import torch.nn.functional as F
from PIL import Image

MODEL_H = 256
MODEL_W = 512


class SegFormerModule:
    """
    Wraps nvidia/segformer-b2-finetuned-cityscapes-1024-1024.

    SegFormer uses a hierarchical Mix Transformer (MiT-B2) encoder.
    Unlike ViT, it uses overlapping patch merging at multiple scales,
    which makes it better at dense prediction tasks (pixel-level labels)
    and more robust to input resolution changes.

    The model is used frozen — zero training from us. We just run inference.
    This is the same pattern as using MiDaS for depth: use the best pretrained
    model available, build your custom components around it.

    Output: softmax probabilities over 19 Cityscapes classes, at 256x512.
    Same format as our trained model so everything downstream is unchanged.
    """

    MODEL_NAME = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"

    def __init__(self, device):
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

        print("Loading SegFormer-B2 (first run downloads ~200 MB)...")
        self.processor = SegformerImageProcessor.from_pretrained(self.MODEL_NAME)
        self.model     = SegformerForSemanticSegmentation.from_pretrained(self.MODEL_NAME)
        self.model.eval()
        self.model.to(device)
        self.device = device
        print("SegFormer-B2 ready.")

    @torch.no_grad()
    def predict(self, resized_rgb_np):
        """
        resized_rgb_np : (256, 512, 3) uint8 numpy — the already-preprocessed frame
                         from _preprocess() in engine.py

        Returns        : (19, 256, 512) float32 softmax probabilities, on CPU
                         Same format as our trained model's F.softmax(out['seg'])
        """
        pil_img = Image.fromarray(resized_rgb_np)

        # We process at our model's resolution (256x512) rather than the
        # model's native 1024x1024 training size. SegFormer is fully
        # convolutional so it handles any resolution — smaller = faster,
        # and at 256x512 quality is still dramatically better than our baseline.
        inputs = self.processor(
            images=pil_img,
            return_tensors="pt",
            size={"height": MODEL_H, "width": MODEL_W},
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)

        # SegFormer outputs logits at 1/4 input resolution: (1, 19, 64, 128)
        # Upsample back to full model resolution: (1, 19, 256, 512)
        logits = outputs.logits
        upsampled = F.interpolate(
            logits,
            size=(MODEL_H, MODEL_W),
            mode='bilinear',
            align_corners=False,
        )

        # Return softmax probabilities — same format our EMA expects
        probs = F.softmax(upsampled.squeeze(0), dim=0)   # (19, 256, 512)
        return probs.cpu()

    @torch.no_grad()
    def labels(self, resized_rgb_np):
        """The most likely class of each pixel, (256, 512) uint8. The same as
        predict(...).argmax(0), without bringing all 19 maps back from the GPU."""
        x = torch.from_numpy(resized_rgb_np).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        mean, std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1)
                     for v in (self.processor.image_mean, self.processor.image_std))
        logits = self.model(pixel_values=(x - mean) / std).logits
        up = F.interpolate(logits, size=(MODEL_H, MODEL_W), mode='bilinear', align_corners=False)
        return up[0].argmax(dim=0).to(torch.uint8).cpu().numpy()
