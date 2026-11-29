# ITNet

Python inference code for **ITNet: Joint Image and Tensor-parameter Space Regularization for DTI Denoising**.

## Main Files

- `infer.py` saves the denoised images and fitted tensor and the FA, color FA, MD, AD, and RD maps.
- `requirements.txt` lists the GPU inference dependencies.
- `itnet/networks.pyc` contains the encrypted network architecture.

The example data, checkpoints, and key are supplied separately.

- `example.npz` provides the prepared six-direction HCP input.
- `weights.zip` contains the checkpoints.

## Citation
If you find this code useful in your research, please cite:

Corresponding authors:
E-mail addresses: quxiaobo@xmu.edu.cn (Xiaobo Qu), haitao880801@126.com (Tao Gong).
