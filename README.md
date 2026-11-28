# ITNet

Python inference code for **ITNet: Joint Image and Tensor-parameter Space Regularization for DTI Denoising**.

## Main Files

- `infer.py` saves the denoised images and fitted tensor in `prediction.npz` and the FA, color FA, MD, AD, and RD maps in `tensor_maps.npz`.
- `requirements.txt` lists the GPU inference dependencies.
- `itnet/networks.py.enc` contains the encrypted network architecture.

The example data, checkpoints, and key are supplied separately.

- `ITNet_HCP_example_private.zip` provides the prepared six-direction HCP input (`example.npz`).
- `ITNet_HCP_weights.zip` contains the `image.pth`, `b0.pth`, and `tensor.pth` checkpoints.
- `network.key` is the key used to load the encrypted network.

## Citation
If you find this code useful in your research, please cite:

Corresponding authors:
E-mail addresses: quxiaobo@xmu.edu.cn (Xiaobo Qu), haitao880801@126.com (Tao Gong).