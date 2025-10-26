import torch
import torch.nn as nn

class ECALayer(nn.Module):
    def __init__(self, in_channels, k_size=3):
        """
        ECA模块，基于一维卷积的高效通道注意力机制。
        
        参数:
        in_channels (int): 输入特征图的通道数。
        k_size (int): 一维卷积的核大小，默认值为3。
        """
        super(ECALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c, 1)
        y = self.conv(y.transpose(1, 2)).transpose(1, 2)
        y = self.sigmoid(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

if __name__ == "__main__":
    x = torch.randn(4, 64, 32, 32)
    eca = ECALayer(in_channels=64, k_size=3)
    y = eca(x)
    print(y.shape)  # 输出: torch.Size([4, 64, 32, 32])