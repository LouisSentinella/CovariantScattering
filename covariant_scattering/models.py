import torch
import torch.nn as nn
import torch.nn.functional as F
from kymatio.torch import Scattering2D
from kymatio.scattering2d.filter_bank import filter_bank as kymatio_filter_bank

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True, dropout=0.0):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.dropout(self.conv(x))


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=True, dropout=0.0):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear, dropout=dropout)
        self.up2 = Up(512, 256 // factor, bilinear, dropout=dropout * 0.66)
        self.up3 = Up(256, 128 // factor, bilinear, dropout=dropout * 0.33)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


class ScatteringUNet(nn.Module):
    """U-Net with scattering transform frontend instead of early conv layers."""

    def __init__(self, n_channels, n_classes, bilinear=True, img_size=(256, 256), dropout=0.0, J=2):
        super(ScatteringUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.img_size = img_size
        self.dropout = dropout

        # J=1: 2× downsample, 9 channels  |  J=2: 4× downsample, 81 channels
        self.J = J
        self.L = 8
        self.scattering = Scattering2D(J=self.J, shape=img_size, L=self.L)

        dummy_out = self.scattering(torch.zeros(1, n_channels, *img_size))
        self.scattering_channels = dummy_out.shape[2] * n_channels

        self.scatter_adapter = nn.Sequential(
            nn.Conv2d(self.scattering_channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.inc = DoubleConv(64, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear, dropout=dropout)
        self.up2 = Up(512, 256 // factor, bilinear, dropout=dropout * 0.66)
        self.up3 = Up(256, 128 // factor, bilinear, dropout=dropout * 0.33)
        self.up4 = Up(128, 64, bilinear)

        self.outc = OutConv(64, n_classes)

        # Upsample back to input resolution. J=1 → 2×, J=2 → 4× (two learnable stages).
        if J == 1:
            self.final_upsample = nn.Sequential(
                nn.ConvTranspose2d(n_classes, n_classes, kernel_size=4, stride=2, padding=1),
            )
        else:  # J == 2
            self.final_upsample = nn.Sequential(
                nn.ConvTranspose2d(n_classes, 8, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(8),
                nn.ReLU(inplace=True),
                nn.Conv2d(8, 8, kernel_size=3, padding=1),
                nn.ConvTranspose2d(8, n_classes, kernel_size=4, stride=2, padding=1),
            )

    def forward(self, x):
        s_coeffs = self.scattering(x)
        B, C, K, H_s, W_s = s_coeffs.shape
        s_features = self.scatter_adapter(s_coeffs.view(B, C * K, H_s, W_s))

        x1 = self.inc(s_features)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.final_upsample(self.outc(x))


class CovariantScattering2D(nn.Module):
    """Covariant scattering: wavelet modulus at full resolution (no phi, no subsampling).

    For J=2, L=8: 1 (S0) + 16 (U1) + 64 (U2) = 81 channels at 256x256.
    """

    def __init__(self, J: int, L: int, shape: tuple):
        super().__init__()
        self.J = J
        self.L = L
        self.shape = shape
        H, W = shape

        # Build kymatio filter bank — returns dict with 'phi' and 'psi'
        # Filters are real-valued Fourier-domain arrays at full resolution
        fb = kymatio_filter_bank(H, W, J, L)

        # phi: lowpass filter, levels[0] = full resolution (H, W)
        phi_f = torch.tensor(fb['phi']['levels'][0], dtype=torch.cfloat).unsqueeze(0)  # (1, H, W)
        self.register_buffer('phi_f', phi_f)

        # psi: J*L bandpass filters with their scale index j
        # Store filters and build order-2 pair indices (j2 > j1)
        psi_filters = []
        psi_j = []  # scale index for each filter
        for p in fb['psi']:
            psi_f = torch.tensor(p['levels'][0], dtype=torch.cfloat)  # (H, W)
            psi_filters.append(psi_f)
            psi_j.append(p['j'])
        psi_filters = torch.stack(psi_filters, dim=0)  # (J*L, H, W)
        self.register_buffer('psi_f', psi_filters)

        # Order-2 pairs: (i1, i2) where j[i2] > j[i1]
        self.order2_pairs = []
        for i1 in range(len(psi_j)):
            for i2 in range(len(psi_j)):
                if psi_j[i2] > psi_j[i1]:
                    self.order2_pairs.append((i1, i2))

        n_order1 = len(fb['psi'])
        n_order2 = len(self.order2_pairs)
        self.n_channels = 1 + n_order1 + n_order2  # S0 + U1 + U2

    def forward(self, x):
        # x: (B, 1, H, W)
        x = x.float()  # AMP safety — FFT needs float32

        X_f = torch.fft.fft2(x)  # (B, 1, H, W) complex

        # Order-0: lowpass
        S0 = torch.fft.ifft2(X_f * self.phi_f).real  # (B, 1, H, W)

        # Order-1: wavelet moduli |x * psi|
        # X_f is (B, 1, H, W), psi_f is (J*L, H, W) → broadcasts to (B, J*L, H, W)
        U1 = torch.fft.ifft2(X_f * self.psi_f).abs()  # (B, J*L, H, W)

        # Order-2: ||x * psi_1| * psi_2| for j2 > j1
        if self.order2_pairs:
            U1_f = torch.fft.fft2(U1)  # (B, J*L, H, W) — FFT of each order-1 channel
            U2_list = []
            for i1, i2 in self.order2_pairs:
                # U1_f[:, i1] is (B, H, W), psi_f[i2] is (H, W)
                U2_coeff = torch.fft.ifft2(U1_f[:, i1] * self.psi_f[i2]).abs()  # (B, H, W)
                U2_list.append(U2_coeff.unsqueeze(1))
            U2 = torch.cat(U2_list, dim=1)  # (B, n_order2, H, W)
            return torch.cat([S0, U1, U2], dim=1)

        return torch.cat([S0, U1], dim=1)


class CovariantScatteringUNet(nn.Module):
    """U-Net with covariant scattering frontend — full resolution, no downsampling.

    Tests whether scattering's multi-scale edge features help segmentation
    when spatial information is preserved (unlike standard Scattering2D which
    discards it via 2^J downsampling).
    """

    def __init__(self, n_channels, n_classes, bilinear=True, img_size=(256, 256), dropout=0.0):
        super(CovariantScatteringUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.J = 2
        self.L = 8
        self.scattering = CovariantScattering2D(J=self.J, L=self.L, shape=img_size)

        scatter_channels = self.scattering.n_channels * n_channels

        self.scatter_adapter = nn.Sequential(
            nn.Conv2d(scatter_channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.inc = DoubleConv(64, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear, dropout=dropout)
        self.up2 = Up(512, 256 // factor, bilinear, dropout=dropout * 0.66)
        self.up3 = Up(256, 128 // factor, bilinear, dropout=dropout * 0.33)
        self.up4 = Up(128, 64, bilinear)

        self.outc = OutConv(64, n_classes)
        # No final_upsample — already at full resolution

    def forward(self, x):
        s_features = self.scatter_adapter(self.scattering(x))

        x1 = self.inc(s_features)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.outc(x)
