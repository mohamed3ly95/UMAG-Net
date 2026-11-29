# Model provenance

Every comparison entry is trained from random initialisation under the same
protocol. Where the authors publish code, that code is what runs; where they do
not, the entry is a reimplementation from the paper and is labelled as such in
the manuscript.

| Registry name | Source | Notes |
|---|---|---|
| `U-Net` | canonical 5-level configuration | no drop-in 2-D PyTorch code from the authors |
| `UNet++` | canonical nested configuration | same |
| `nnU-Net` | official `PlainConvUNet` from MIC-DKFZ `dynamic-network-architectures` | 7 stages, deep supervision |
| `MISSFormer` | authors' repository | official modules loaded from the release |
| `VMUNet` | authors' repository (`JCruan519/VM-UNet`) | |
| `H-vmunet` | authors' repository (`wurenkai/H-vmunet`) | |
| `nnSAM` | official nnSAM decoder + official MobileSAM encoder and weights | SAM encoder frozen, as published |
| `SAM-Med2D` | authors' release | adapter only |
| `UniverSeg` | authors' release (v1) | support set sampled from the training split |
| `UM-Mamba` | reimplementation | no public implementation at the time |
| `BAM-UNet` | reimplementation | built on the released VM-UNet state-space blocks |
| `U-Net-w32` | capacity control | same topology, 7.83M parameters |
| `U-Net-w40` | capacity control | same topology, 12.23M parameters |
| `UMAG-Net` | this work | 10.546M parameters |
| `UMAG-Net-L` | this work, not evaluated in the paper | 1024→512 neck, 33.62M parameters; kept in the registry for completeness |

## Consequences stated in the manuscript

* The reimplemented entries may deviate from their authors' tuning.
* `nnU-Net` and `nnSAM` are designed for schedules far longer than the 20 epochs
  used here; under the uniform budget they are under-trained, which works against
  the baselines rather than in favour of the proposed model.
* The two capacity controls exist to show that the difference between UMAG-Net
  and U-Net is not explained by parameter count.
