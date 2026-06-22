import torch.nn as nn

from models.backbone          import Backbone
from models.heads.segmentation import SegmentationHead
from models.heads.detection    import FCOSHead
from data.class_info           import NUM_DET_CLASSES


class NeuralDrive(nn.Module):

    def __init__(self, num_seg_classes=19, num_det_classes=NUM_DET_CLASSES, dropout_p=0.1):
        super().__init__()

        self.backbone = Backbone(dropout_p=dropout_p)
        self.seg_head = SegmentationHead(in_channels=256, num_classes=num_seg_classes)
        self.det_head = FCOSHead(in_channels=256, num_classes=num_det_classes)

    def forward(self, x):
        input_h, input_w = x.shape[-2:]

        p3, p4, p5 = self.backbone(x)

        seg_logits = self.seg_head(p3, p4, p5, output_size=(input_h, input_w))

        cls_outs, reg_outs, ctr_outs = self.det_head(p3, p4, p5)

        return {
            'seg':     seg_logits,   # [B, 19, H, W]
            'det_cls': cls_outs,     # list of [B, 8, H_i, W_i] x 3 levels
            'det_reg': reg_outs,     # list of [B, 4, H_i, W_i] x 3 levels
            'det_ctr': ctr_outs,     # list of [B, 1, H_i, W_i] x 3 levels
        }