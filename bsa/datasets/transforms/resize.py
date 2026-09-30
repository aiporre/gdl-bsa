import torch
import torch.nn as nn
import torch.nn.functional as F


def to_5d(x):
    if x.ndim == 4:  # (C, D, H, W) -> (1, C, D, H, W)
        return x.unsqueeze(0)
    if x.ndim == 5:
        return x
    raise ValueError("Input must be 4D or 5D tensor")


class SpatialTransformer3D(nn.Module):
    def __init__(self, mode='nearest', padding_mode='border', align_corners=True, new_size=None):
        super().__init__()
        # mode: 'bilinear' (trilinear in 3D) or 'nearest'
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners
        self.new_size = new_size

    def forward(self, vol, new_size=None, new_spacing=None, orig_spacing=None):
        """
        vol: Tensor (N,C,D,H,W) or (C,D,H,W) or (D,H,W) [will error for last]
        new_size: tuple (D2, H2, W2) target voxel counts
        new_spacing: tuple (sz, sy, sx) desired voxel spacing in same units as orig_spacing
        orig_spacing: tuple (sz, sy, sx) current spacing. Required if new_spacing is provided.
        mode: 'trilinear' or 'nearest'
        align_corners: bool passed to interpolate
        """
        x = to_5d(vol)
        N, C, D, H, W = x.shape
        new_size = self.new_size

        if new_spacing is not None:
            if orig_spacing is None:
                raise ValueError("orig_spacing required when new_spacing is provided")
            # compute new voxel counts: new_n = round(old_n * orig_spacing / new_spacing)
            new_D = int(round(D * (orig_spacing[0] / new_spacing[0])))
            new_H = int(round(H * (orig_spacing[1] / new_spacing[1])))
            new_W = int(round(W * (orig_spacing[2] / new_spacing[2])))
            new_size = (new_D, new_H, new_W)

        if new_size is None:
            raise ValueError("Either new_size or new_spacing must be provided")

        out = F.interpolate(x, size=new_size, mode=self.mode, align_corners=self.align_corners) \
            if self.mode != 'nearest' else F.interpolate(x, size=new_size, mode='nearest')
        # remove batch dim if input had none
        if vol.ndim == 4:
            return out[0]
        return out

if __name__ == '__main__':
    # test the SpatialTransformer3D
    vol = torch.rand((2, 1, 256,256,256   ))  # (N,C,D,H,W)
    transformer = SpatialTransformer3D(mode='trilinear')
    new_size = (128, 128, 128)
    out = transformer(vol, new_size=new_size)
    print("Input shape:", vol.shape)
    print("Output shape:", out.shape)  # should be (2, 3, 20, 40, 60)

