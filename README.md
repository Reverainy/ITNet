# ITNet

Python inference code for **ITNet: Joint Image and Tensor-parameter Space Network for DTI Denoising**.

## Main Files

- `infer.py` saves the denoised images, fitted tensor, and diffusion maps.
- `requirements.txt` lists the GPU inference dependencies.
- `itnet/networks.pyc` is the network module compiled for Python 3.9.

The example data contain selected axial slices from the Human Connectome Project (HCP) [1].

- `data/example_slice1.npz` is the DWI example for Figure 6.
- `data/example_slice2.npz` is the DWI example for Figures 7-9.
- Download `weights.zip` from the [[[GitHub Release]([https://github.com/Reverainy/ITNet/releases/tag/main](https://github.com/Reverainy/ITNet/releases/tag/ITNet_1211)])](https://github.com/Reverainy/ITNet/releases/tag/ITNet_1211) and extract at `weights/`.

Use Python 3.9.18 and PyTorch 1.13.0 (CUDA 11.7). From the repository directory, run:

## Citation
If you find this code useful in your research, please cite:

ITNet: Joint Image and Tensor-parameter Space Network for DTI Denoising


Corresponding authors:
Xiaobo Qu (quxiaobo@xmu.edu.cn).

## Reference
[1] Van Essen, D.C., Ugurbil, K., et al., 2012. The human connectome project: A data acquisition perspective. Neuroimage 62, 2222–2231.
