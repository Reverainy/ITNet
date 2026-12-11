# -*- coding: utf-8 -*-
"""
Inference Code for ITNet: Joint Image and Tensor-parameter Space Network for DTI Denoising

Created on 2026/12/11

@author: Haoyu Zhang

If you want to use this code, please cite following paper:

Haoyu Zhang et al.,
ITNet: Joint Image and Tensor-parameter Space Network for DTI Denoising

Email: Haoyu Zhang (zhanghaoyu@stu.xmu.edu.cn) CC: Xiaobo Qu (quxiaobo@xmu.edu.cn)
Homepage: http://csrc.xmu.edu.cn

Affiliations: Computational Sensing Group (CSG), Departments of Electronic Science, Xiamen University, Xiamen 361005, China
All rights are reserved by CSG. The software is used for research. Commercial usage is prohibited.


Example Data and Pretrained Weights

Download the example input and pretrained weights from the [GitHub Release](https://github.com/Reverainy/ITNet/releases/tag/main).
1. Download [`example.npz`](https://github.com/Reverainy/ITNet/releases/download/main/example.npz) and save it as `data/example.npz`.
2. Download [`weights.zip`](https://github.com/Reverainy/ITNet/releases/download/main/weights.zip) and extract `image.pth`, `b0.pth`, and `tensor.pth` directly into `weights/`.
Place `data/` and `weights/` in the same directory as `infer.py`.
```text
ITNet/
├── infer.py
├── data/
│   └── example.npz
└── weights/
```

From the `ITNet/` directory, run `python infer.py`.
"""



import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from itnet.io import load_state, sha256, validate_input, write_json
from itnet.network_loader import load_networks
from itnet.numerics import fit, normalize, synth, tensor_maps

ROOT = Path(__file__).resolve().parent
CHANNELS = {'image': (7, 6), 'b0': (1, 1), 'tensor': (6, 6)}


def architectures(module):
    return {'image': module.srnet_ch6, 'b0': module.resDcnn, 'tensor': module.srnet_tensor}


def parse_slices(text, depth):
    if text == 'all':
        result = list(range(depth))
    elif ':' in text:
        first, stop = map(int, text.split(':'))
        if not 0 <= first < stop <= depth:
            raise ValueError(f'Invalid slice range {text} for a {depth}-slice volume')
        result = list(range(first, stop))
    else:
        result = list(map(int, text.split(',')))
    if not result or len(set(result)) != len(result) or min(result) < 0 or max(result) >= depth:
        raise ValueError(f'Invalid slice list {text} for a {depth}-slice volume')
    return result


def predict(model, data, slices, device, name, channels):
    prediction = np.empty((len(slices), channels, *data.shape[2:]), dtype=np.float64)
    with torch.no_grad():
        for i, z in enumerate(slices, start=1):
            plane = torch.from_numpy(np.ascontiguousarray(data[z:z+1]))
            prediction[i-1] = model(plane.to(device=device, dtype=torch.float32))[0].cpu().numpy()
            if i % 10 == 0 or i == len(slices):
                print(f'{name}: {i}/{len(slices)} slices', flush=True)
    return prediction.transpose(2, 3, 0, 1)


def run(input_path, weights_dir, out, device, slice_spec, threads):
    if threads < 1:
        raise ValueError('--threads must be positive')
    torch.set_num_threads(threads)
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Use --device cpu or --device cuda:N')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu or activate the GPU environment.')
    if out.exists():
        raise FileExistsError(f'Output directory already exists: {out}')
    # Preserve the settings used for the archived HCP prediction.
    torch.backends.cudnn.enabled = False
    with np.load(input_path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in ('image', 'mask', 'tensor', 'bval', 'bvec')}
    b, g = validate_input(data)
    slices = parse_slices(slice_spec, data['mask'].shape[2])
    network = load_networks()
    nets = architectures(network)

    start = perf_counter()
    mask_full = data['mask']
    image, mean, sd = normalize(data['image'] * mask_full[..., None], mask_full)
    tensor = (data['tensor'] * mask_full[..., None] * 1000).transpose(2, 3, 0, 1)
    mask = mask_full[:, :, slices]
    data = None
    predictions, checksums = {}, {}
    for name, array in (('image', image), ('b0', image[:, 6:7]), ('tensor', tensor)):
        checkpoint = weights_dir / f'{name}.pth'
        model = nets[name](*CHANNELS[name])
        model.load_state_dict(load_state(checkpoint), strict=True)
        # BatchNorm uses each slice's spatial statistics in the archived procedure.
        model.to(device).train()
        predictions[name] = predict(model, array, slices, device, name, CHANNELS[name][1])
        checksums[name] = sha256(checkpoint)
        del model
    del array, image, mask_full
    denoised_dwi = (predictions.pop('image') * sd[:6] + mean[:6]) * mask[..., None]
    denoised_b0 = (predictions.pop('b0')[..., 0] * sd[6] + mean[6]) * mask
    denoised_tensor = (predictions.pop('tensor') / 1000) * mask[..., None]
    signal = 0.7 * denoised_dwi + 0.3 * synth(denoised_tensor, denoised_b0, b[:6], g[:6], mask)
    tensor, invalid = fit(signal, denoised_b0, b[:6], g[:6])
    tensor *= mask[..., None]
    fused = np.concatenate((signal, denoised_b0[..., None]), axis=-1)
    if not np.isfinite(fused).all() or not np.isfinite(tensor).all():
        raise ValueError('Inference produced nonfinite values')
    seconds = perf_counter() - start
    maps = tensor_maps(tensor, mask)

    out.mkdir(parents=True, exist_ok=False)
    prediction = out / 'prediction.npz'
    slice_indices = np.asarray(slices)
    np.savez_compressed(prediction, image=fused, tensor=tensor, mask=mask,
                        slices=slice_indices, bval=b, bvec=g)
    maps_file = out / 'tensor_maps.npz'
    np.savez_compressed(maps_file, mask=mask, slices=slice_indices, **maps)
    write_json(out / 'inference.json', {
        'network': 'bytecode' if Path(network.__file__).suffix == '.pyc' else 'public',
        'device': str(device), 'torch': str(torch.__version__), 'numpy': np.__version__,
        'elapsed_seconds': seconds, 'batch_size': 1, 'tensor_weight': 0.3,
        'input_sha256': sha256(input_path), 'weights_sha256': checksums,
        'nonfinite_log_ratios_set_to_zero_including_background': invalid,
        'tensor_order': ['Dxx', 'Dxy', 'Dxz', 'Dyy', 'Dyz', 'Dzz'],
        'tensor_units': 'mm^2/s',
        'diffusivity_units': 'mm^2/s',
        'color_fa_channels': ['x', 'y', 'z'],
    })
    print(f'PREDICTION: {prediction}', flush=True)
    print(f'TENSOR MAPS: {maps_file}', flush=True)
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/example.npz')
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/demo')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--slices', default='40:110',
                        help='Native zero-based half-open range, comma-separated list, or all')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    run(args.input, args.weights, args.output, args.device, args.slices, args.threads)


if __name__ == '__main__':
    main()
