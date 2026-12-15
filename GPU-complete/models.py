"""Four FTVTs, seven comparators and the FTVT-L/16 ablation configurations."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision import models

VITS = ("vit_b_16", "vit_b_32", "vit_l_16", "vit_l_32")
CNN = ("resnet50", "efficientnet_b0", "mobilenet_v2", "densenet121")
CV = VITS + CNN + ("swin_t",)
ALL = CV + ("convnext_base", "hybrid")
ABLATIONS = ("linear", "no_bn", "no_dropout", "last3", "full")
DISPLAY = dict(zip(ALL, ("FTVT-B/16", "FTVT-B/32", "FTVT-L/16", "FTVT-L/32",
                         "ResNet-50", "EfficientNet-b0", "MobileNet-v2", "DenseNet-121",
                         "Swin-T", "ConvNeXtBase", "EffNetV2-ViT Hybrid")))


def make_head(width, variant="custom"):
    if variant == "linear":
        return nn.Linear(width, 4)
    layers = []
    if variant != "no_bn":
        layers.append(nn.BatchNorm1d(width))
    for incoming, outgoing in [(width, 512), (512, 256)]:
        layers.extend([nn.Linear(incoming, outgoing), nn.ReLU()])
        if variant != "no_dropout":
            layers.append(nn.Dropout(0.5))
    return nn.Sequential(*layers, nn.Linear(256, 4))


class HybridEncoder(nn.Module):
    """Notebook hybrid. Its four encoder blocks receive one pooled CNN token."""
    def __init__(self, pretrained):
        super().__init__()
        self.cnn = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None)
        width = self.cnn.classifier[-1].in_features
        self.cnn.classifier = nn.Identity()
        self.projection = nn.Linear(width, 768)
        layer = nn.TransformerEncoderLayer(768, 8, 2048, activation="gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, 4)

    def forward(self, images):
        token = self.projection(self.cnn(images)).unsqueeze(1)
        return self.transformer(token)[:, 0]


def encoder(name, pretrained=True, *, weights=None):
    if name == "hybrid":
        return HybridEncoder(pretrained), 768
    if weights is None and pretrained:
        weights = models.get_model_weights(name).DEFAULT
    net = models.get_model(name, weights=weights)
    if name in VITS:
        width = net.hidden_dim
        net.heads = nn.Identity()
    elif name in ("resnet50", "swin_t"):
        attr = "fc" if name == "resnet50" else "head"
        width = getattr(net, attr).in_features
        setattr(net, attr, nn.Identity())
    elif name == "convnext_base":
        width = net.classifier[-1].in_features
        net.classifier[-1] = nn.Identity()  # preserve norm and flatten
    elif name == "densenet121":
        width = net.classifier.in_features
        net.classifier = nn.Identity()
    else:
        width = net.classifier[-1].in_features
        net.classifier = nn.Identity()
    return net, width


def build(name, variant, pretrained, holdout=False):
    net, width = encoder(name, pretrained)
    net.requires_grad_(False)
    if variant == "full" or (holdout and name == "hybrid"):
        net.requires_grad_(True)
    elif variant == "last3":
        for block in list(net.encoder.layers.children())[-3:]:
            block.requires_grad_(True)
    return net, make_head(width, variant)


def checkpoint_vit_blocks(model):
    """Recompute trainable ViT blocks during backward, with the same state dict."""
    def wrap(block, forward):
        def run(inputs):
            if block.training and torch.is_grad_enabled():
                return checkpoint(forward, inputs, use_reentrant=False)
            return forward(inputs)
        return run

    for block in model.encoder.layers:
        if any(parameter.requires_grad for parameter in block.parameters()):
            block.forward = wrap(block, block.forward)

