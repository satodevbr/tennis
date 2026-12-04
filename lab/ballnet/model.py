"""BallNet: small TrackNet-style heatmap detector, sized for phones.

Input: 3 consecutive RGB frames stacked (9 x H x W; frame-difference channels are added inside), H x W = 400 x 960 by default
(crop of the court region). Output: 1 x H x W logits of a Gaussian heatmap
centered on the ball (empty when no ball). ~0.46 M params, depthwise-separable
blocks so it runs on mobile NPUs (CoreML / NNAPI / TFLite) after ONNX export.
"""
import torch
import torch.nn as nn


def dw(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.a = dw(cin, cout, stride)
        self.b = dw(cout, cout)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.b(self.a(x))
        return y + (x if self.skip is None else self.skip(x))


class BallNet(nn.Module):
    def __init__(self, in_frames=3, w=(32, 48, 96, 160, 224)):
        super().__init__()
        # input: RGB of each frame + (in_frames - 1) absolute grayscale differences
        self.in_ch = 3 * in_frames + (in_frames - 1)
        self.stem = nn.Sequential(nn.Conv2d(self.in_ch, w[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True))
        self.e1 = Block(w[0], w[1], 2)    # 1/2
        self.e2 = Block(w[1], w[2], 2)    # 1/4
        self.e3 = Block(w[2], w[3], 2)    # 1/8
        self.e4 = Block(w[3], w[4], 2)    # 1/16
        self.d3 = Block(w[4] + w[3], w[3])
        self.d2 = Block(w[3] + w[2], w[2])
        self.d1 = Block(w[2] + w[1], w[1])
        self.d0 = Block(w[1] + w[0], w[0])
        self.head = nn.Conv2d(w[0], 1, 1)
        nn.init.constant_(self.head.bias, -4.6)   # start near p=0.01: few false peaks
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    @staticmethod
    def motion(x):
        """x: (B, 3*F, H, W) RGB frames -> append |gray_t - gray_{t-1}| channels."""
        B, C, H, W = x.shape
        f = x.view(B, C // 3, 3, H, W)
        g = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
        d = (g[:, 1:] - g[:, :-1]).abs() * 4
        return torch.cat([x, d], 1)

    def forward(self, x):
        s = self.stem(self.motion(x))
        e1 = self.e1(s); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        d = self.d3(torch.cat([self.up(e4), e3], 1))
        d = self.d2(torch.cat([self.up(d), e2], 1))
        d = self.d1(torch.cat([self.up(d), e1], 1))
        d = self.d0(torch.cat([self.up(d), s], 1))
        return self.head(d)


if __name__ == "__main__":
    m = BallNet()
    print(sum(p.numel() for p in m.parameters()) / 1e6, "M params")
    print(m(torch.zeros(1, 9, 400, 960)).shape)
