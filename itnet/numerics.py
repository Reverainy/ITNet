"""Tensor order: Dxx,Dxy,Dxz,Dyy,Dyz,Dzz; units mm^2/s."""
import numpy as np

def gradients(bval, bvec):
    b = np.asarray(bval, dtype=float).reshape(-1)
    g = np.asarray(bvec, dtype=float)
    if g.shape == (3, len(b)) and g.shape != (len(b), 3):
        g = g.T
    if g.shape != (len(b), 3) or not np.isfinite(b).all() or not np.isfinite(g).all():
        raise ValueError('Bad bval/bvec dimensions or nonfinite gradients')
    if np.any(b < 0):
        raise ValueError('Negative b-values')
    return b, g

def design(g):
    x, y, z = np.asarray(g).T
    return np.column_stack((x*x, 2*x*y, 2*x*z, y*y, 2*y*z, z*z))

def fit(dwi, b0, b, g):
    """Original log-linear fit extended from 6 to N rows, retaining b scaling."""
    b, g = gradients(b, g)
    if np.any(b <= 0) or dwi.shape != b0.shape+(len(b),):
        raise ValueError('Expected N DWI channels and one separate common b0')
    a = design(g)
    if np.linalg.matrix_rank(a) != 6:
        raise ValueError('Rank-deficient tensor design')
    with np.errstate(divide='ignore', invalid='ignore'):
        adc = np.log(dwi/b0[..., None])
    invalid = ~np.isfinite(adc)
    adc = np.array(adc, copy=True)
    adc[invalid] = 0
    # Same ordering as fit_legacy for exact six-channel compatibility.
    for q in range(len(b)):
        adc[..., q] /= -b[q]
    d = np.linalg.lstsq(a, adc.reshape(-1, len(b)).T, rcond=None)[0].T
    d = d.reshape(b0.shape+(6,))
    d[~np.isfinite(d)] = 0
    return d, int(invalid.sum())

def synth(d, b0, b, g, mask):
    b, g = gradients(b, g)
    attenuation = np.einsum('...c,qc->...q', d, design(g))*b
    out = np.zeros(mask.shape+(len(b),), dtype=np.float32)
    with np.errstate(over='raise', invalid='raise'):
        out[mask == 1] = np.exp(-attenuation[mask == 1])*b0[mask == 1, None]
    if not np.isfinite(out).all():
        raise ValueError('Synthesis overflow; values were not clipped')
    return out

def normalize(image, mask, statistics=None):
    """Per-channel normalization over the whole inference volume, original code."""
    x = image.transpose(2, 3, 0, 1)
    m = mask.transpose(2, 0, 1)
    out = np.zeros(x.shape)
    means, stds = [], []
    for q in range(x.shape[1]):
        v = x[:, q]
        if statistics is None:
            roi = v[np.nonzero(m)]
            mean, std = roi.mean(), roi.std()
        else:
            mean, std = statistics[:, q]
        if not np.isfinite(std) or std <= 0:
            raise ValueError('Empty/constant/nonfinite channel in normalization')
        out[:, q] = (v-mean)/std*m
        means.append(mean)
        stds.append(std)
    return out, np.asarray(means), np.asarray(stds)


def tensor_maps(tensor, mask):
    """Return FA, principal eigenvectors, Color FA, and diffusivity maps."""
    foreground = mask == 1
    components = tensor[foreground]
    matrix = np.empty((len(components), 3, 3), dtype=tensor.dtype)
    for c, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        matrix[:, i, j] = matrix[:, j, i] = components[:, c]

    eigvals, eigvecs = np.linalg.eig(matrix)
    if np.iscomplexobj(eigvals):
        affected = np.any(eigvals.imag != 0, axis=-1) | np.any(eigvecs.imag != 0, axis=(-2, -1))
        eigvals, eigvecs = eigvals.real.copy(), eigvecs.real.copy()
        eigvals[affected], eigvecs[affected] = np.linalg.eigh(matrix[affected])

    order = np.argsort(eigvals, axis=-1)
    values = np.take_along_axis(eigvals, order, axis=-1)
    v1 = eigvecs[np.arange(len(components)), :, order[:, -1]]
    md = values.mean(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        fa = np.sqrt(1.5) * np.sqrt(np.sum((values - md[:, None])**2, axis=-1)
                                     / np.sum(values**2, axis=-1))
    fa[~np.isfinite(fa)] = 0
    fa = np.clip(fa, 0, 1)

    direction_rgb = np.abs(v1)
    foreground_maps = {
        'fa': fa,
        'principal_eigenvector': v1,
        'pseudocolor': direction_rgb,
        'color_fa': direction_rgb * fa[:, None],
        'md': md,
        'ad': values[:, -1],
        'rd': values[:, :2].mean(axis=-1),
    }
    maps = {}
    for name, values in foreground_maps.items():
        volume = np.zeros(mask.shape + values.shape[1:], dtype=values.dtype)
        volume[foreground] = values
        maps[name] = volume
    return maps


def paper_angular_error(v1, reference_v1):
    """Compute the paper's voxelwise PDD angle in degrees."""
    cosine = np.sum(np.abs(v1) * np.abs(reference_v1), axis=-1)
    return np.degrees(np.arccos(np.clip(np.where(cosine == 0, 1, cosine), 0, 1)))
