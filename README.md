# ITNet

Python inference code for **ITNet: Joint Image and Tensor-parameter Space Regularization for DTI Denoising**.

## Main Files

- `infer.py` infers the denoised images, fitted tensor, and the FA, color FA, MD, AD, RD maps.
- `requirements.txt` lists the GPU inference dependencies.
- `itnet/networks.pyc` contains the encrypted network architecture.

The Human Connectome Project (HCP) [1] example data, and checkpoints are supplied separately.

- `example.npz` provides the prepared six-direction HCP input.
- `weights.zip` contains the checkpoints.

Python environment should be: python=3.9.18, pytorch=1.13.0 (CUDA 11.7).

## Citation
If you find this code useful in your research, please cite:
ITNet: Joint Image and Tensor-parameter Space Regularization for DTI Denoising

Corresponding authors:
E-mail addresses: quxiaobo@xmu.edu.cn (Xiaobo Qu).

[1] Van Essen, D.C., Ugurbil, K., et al., 2012. The human connectome project: A data acquisition perspective. Neuroimage 62, 2222–2231.
