import cv2
import numpy as np
import torch
from torch import nn

from .dataset import windows

PATCH = 192


def block(n_in, n_out):
    return nn.Sequential(
        nn.Conv2d(n_in, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(),
        nn.Conv2d(n_out, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(),
    )


class WireNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(1, 8)
        self.second = block(8, 16)
        self.center = block(16, 24)
        self.up_one = nn.ConvTranspose2d(24, 16, 2, stride=2)
        self.decode_one = block(32, 16)
        self.up_two = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.decode_two = block(16, 8)
        self.pool = nn.MaxPool2d(2)
        self.result = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        first = self.first(x)
        second = self.second(self.pool(first))
        center = self.center(self.pool(second))
        up = self.decode_one(torch.cat((self.up_one(center), second), dim=1))
        return self.result(self.decode_two(torch.cat((self.up_two(up), first), dim=1)))


def inputs(images):
    return 1 - torch.from_numpy(np.stack(images)).unsqueeze(1).float() / 255


def load_weights(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["architecture"] != "WireNet" or data["patch"] != PATCH:
        raise ValueError("Unsupported conductor segmentation weights")
    model = WireNet()
    model.load_state_dict(data["state_dict"])
    return model.eval()


@torch.inference_mode()
def predict_page(model, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    probability = np.zeros((h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    coords = list(windows(w, h, PATCH, PATCH//3))
    ramp = np.minimum(np.arange(1, PATCH+1), np.arange(PATCH, 0, -1)).clip(1, 32) / 32
    blend = (ramp[:, None] * ramp[None, :]).astype(np.float32)
    for offset in range(0, len(coords), 8):
        batch = coords[offset:offset+8]
        patches = []
        for x0, y0, x1, y1 in batch:
            patches.append(cv2.copyMakeBorder(gray[y0:y1, x0:x1], 0, PATCH-(y1-y0),
                                             0, PATCH-(x1-x0), cv2.BORDER_CONSTANT, value=255))
        scores = model(inputs(patches)).sigmoid().numpy()[:, 0]
        for (x0, y0, x1, y1), score in zip(batch, scores, strict=True):
            dh, dw = y1-y0, x1-x0
            region = blend[:dh, :dw]
            probability[y0:y1, x0:x1] += score[:dh, :dw] * region
            weight[y0:y1, x0:x1] += region
    return probability / weight
