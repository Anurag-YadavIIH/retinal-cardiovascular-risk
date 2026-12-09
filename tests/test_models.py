import torch

from retinavasc.models.classifier import FusionClassifier, ImageClassifier


def test_image_classifier_forward():
    m = ImageClassifier("resnet18", pretrained=False)
    assert m(torch.randn(2, 3, 224, 224)).shape == (2,)


def test_fusion_classifier_forward():
    m = FusionClassifier("resnet18", n_tabular=6, pretrained=False)
    assert m(torch.randn(2, 3, 224, 224), torch.randn(2, 6)).shape == (2,)
