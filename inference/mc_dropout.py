import torch
import torch.nn.functional as F


class MCDropout:
    """
    Computes per-pixel uncertainty by running T stochastic forward passes
    with dropout kept active.

    Two types of uncertainty are measured:

    Epistemic uncertainty: how much do the T predictions disagree with each
    other? High when the model has not seen this type of scene before.
    Mathematically: variance of the softmax probabilities across T runs.

    Aleatoric uncertainty: how confused is the model even when you average
    out the dropout noise? High at class boundaries and ambiguous regions.
    Mathematically: entropy of the mean probability distribution.

    The combined uncertainty map is what we display in the demo as a heatmap.
    """

    def __init__(self, model, T=20):
        """
        model : NeuralDrive instance (already on the right device)
        T     : number of stochastic forward passes
        """
        self.model = model
        self.T     = T

    @torch.no_grad()
    def compute(self, img_tensor):
        """
        img_tensor : [1, 3, H, W] float32 on the model's device

        Returns
        -------
        uncertainty : [H, W] float32 tensor on CPU
            Combined epistemic + aleatoric uncertainty per pixel.
            Higher value = model is less certain.

        mean_seg : [H, W] int64 tensor on CPU
            The predicted class at each pixel (from the mean softmax,
            which is slightly smoother than a single forward pass).
        """
        # Switch to train mode to activate dropout.
        # We call _freeze_batchnorm() immediately after so the backbone's
        # BatchNorm layers keep using their stored running statistics
        # instead of computing noisy batch statistics.
        self.model.train()
        self.model.backbone._freeze_batchnorm()

        all_probs = []

        for _ in range(self.T):
            out   = self.model(img_tensor)
            probs = F.softmax(out['seg'], dim=1)   # [1, 19, H, W]
            all_probs.append(probs)

        # Stack into [T, 1, 19, H, W]
        stacked = torch.stack(all_probs, dim=0)

        # Mean prediction across T runs: [1, 19, H, W]
        mean_probs = stacked.mean(dim=0)

        # --- Epistemic uncertainty ---
        # Variance of softmax probabilities across T runs.
        # Mean variance over the 19 class channels: [1, H, W]
        epistemic = stacked.var(dim=0).mean(dim=1)

        # --- Aleatoric uncertainty ---
        # Entropy of the mean prediction. High when even the averaged
        # prediction is spread across many classes.
        # -sum(p * log(p)) over classes: [1, H, W]
        aleatoric = -(mean_probs * torch.clamp(mean_probs, min=1e-8).log()).sum(dim=1)

        # Combine: epistemic dominates, aleatoric is a smaller contribution
        combined = epistemic + 0.15 * aleatoric    # [1, H, W]

        # Normalise to [0, 1] so it's easier to threshold later
        c_min = combined.min()
        c_max = combined.max()
        if c_max > c_min:
            combined = (combined - c_min) / (c_max - c_min)

        uncertainty = combined.squeeze(0).squeeze(0).cpu()   # [H, W]
        mean_seg    = mean_probs.squeeze(0).argmax(dim=0).cpu()  # [H, W]

        # Switch back to eval mode
        self.model.eval()

        return uncertainty, mean_seg