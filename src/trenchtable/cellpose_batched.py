"""Cellpose 3.1 CellposeModel.eval applied to each image of a stack, computed for the whole stack at once.

eval on a list of images segments them one at a time: per image one network pass and one mask
reconstruction (flow following, seed finding, flow quality control), each a few hundred small GPU steps,
so a 190 x 13 crop costs about 10 ms of launch overhead whatever the GPU. Here every step runs on the stack:
the network on batches of tiles, the flow following as one batched grid_sample, seed finding and seed growth
on all images' histograms together, and the quality control diffusion on all images' masks together, each
image keeping its own iteration count. Every step mirrors cellpose's own code for one image (the functions
named in each docstring), so `segment` returns what [model.eval(img, channels=[0, 0], ...)[0] for img in
imgs] returns.

Checked image by image against eval on real crops (tests/cpbatch/test_cp_batched.py, test_fast_net.py): the
normalised input, the tiles and the tile average are bit identical; from the same network output the masks
are identical (876 of 876 frames, diameters 0 and 15); end to end 97 to 98% of frames are identical and the
rest differ by a few boundary pixels, the rounding of cuDNN's TF32 convolutions, which also differs between
one image and a batch (largest cell probability difference 0.02). Re-running eval itself on another GPU
reproduces 98.4% of frames.

Only the 2D, single channel, no augment path is mirrored (channels=[0, 0], resample=True, interp=True, tile
size 224, tile overlap 0.1), with the settings stage 2a passes: diameter, flow_threshold, cellprob_threshold,
min_size, max_size_fraction.
"""
from __future__ import annotations

import numpy as np
import torch
import fastremap
import fill_voids
import cv2
from scipy.ndimage import find_objects
from cellpose import core, transforms, dynamics

RPAD = 20                                             # dynamics.get_masks_torch histogram padding


def normalize(imgs):
    """transforms.convert_image (channels=[0, 0]: the image plus a zero channel) and transforms.normalize_img
    (normalize99 per image and channel, percentiles 1 and 99), for a stack (n, Ly, Lx) -> (n, Ly, Lx, 2)."""
    n, Ly, Lx = imgs.shape
    x = np.zeros((n, Ly, Lx, 2), np.float32)
    x[..., 0] = imgs                                  # normalize_img: astype(float32)
    c0 = x[..., 0].reshape(n, -1)
    ok = np.ptp(c0, axis=1) > 0
    x01 = np.percentile(c0, 1, axis=1)
    x99 = np.percentile(c0, 99, axis=1)
    good = ok & (x99 - x01 > 1e-3)
    zero = ok & ~good
    sl = x[good, ..., 0]
    sl -= x01[good][:, None, None]
    sl /= (x99 - x01)[good][:, None, None]
    x[good, ..., 0] = sl
    x[zero, ..., 0] = 0
    return x


def run_net(model, x, rescale, batch_size):
    """CellposeModel._run_net (2D, resample=True) for a stack: flows dP (2, n, Ly, Lx) and cellprob (n, Ly, Lx)."""
    yf, _ = core.run_net(model.net, x, bsize=224, augment=False, batch_size=batch_size, tile_overlap=0.1,
                         rsz=rescale if rescale != 1.0 else None)
    if rescale != 1.0:
        yf = transforms.resize_image(yf, x.shape[1], x.shape[2])
    return yf[..., :2].transpose((3, 0, 1, 2)), yf[..., 2]


def resize_stack(x, Ly, Lx):
    """transforms.resize_image of a stack (n, Ly0, Lx0, c) to (n, Ly, Lx, c): cv2.resize, linear, per image."""
    out = np.zeros((len(x), Ly, Lx, x.shape[-1]), np.float32)
    for i in range(len(x)):
        r = cv2.resize(x[i], (Lx, Ly), interpolation=cv2.INTER_LINEAR)
        out[i] = r if r.ndim == 3 else r[..., None]
    return out


def tile_geometry(Lyr, Lxr, bsize=224, tile_overlap=0.1):
    """core.run_net's padding (transforms.get_pad_yx) and transforms.make_tiles' tile starts (no augment)."""
    yp1, yp2, xp1, xp2 = transforms.get_pad_yx(Lyr, Lxr)
    Ly, Lx = Lyr + yp1 + yp2, Lxr + xp1 + xp2
    tile_overlap = min(0.5, max(0.05, tile_overlap))
    ly, lx = min(bsize, Ly), min(bsize, Lx)
    ny = 1 if Ly <= bsize else int(np.ceil((1. + 2 * tile_overlap) * Ly / bsize))
    nx = 1 if Lx <= bsize else int(np.ceil((1. + 2 * tile_overlap) * Lx / bsize))
    ys = np.linspace(0, Ly - ly, ny).astype(int)
    xs = np.linspace(0, Lx - lx, nx).astype(int)
    tiles = [(int(a), int(b)) for a in ys for b in xs]          # make_tiles order: rows outer, columns inner
    return (yp1, yp2, xp1, xp2), (Ly, Lx), (ly, lx), tiles


def run_net_fast(model, x, rescale, batch_tiles=768):
    """CellposeModel._run_net (2D, resample=True, augment=False, bsize=224, tile_overlap=0.1) for a stack of
    same sized images, with the per image steps of core.run_net done for the whole stack: resize up (cv2, per
    image), zero padding and tiles (copies, on the GPU), the network on batches of tiles, the tapered tile
    average (in float64, as numpy does it in transforms.average_tiles), the crop of the padding, and the resize
    back (cv2, per image). Returns dP (2, n, Ly, Lx) and cellprob (n, Ly, Lx)."""
    T, geo = make_tiles(model, x, rescale)
    Y = torch.empty((len(T), 3) + tuple(T.shape[-2:]), dtype=torch.float32, device=T.device)
    model.net.eval()
    with torch.no_grad():
        for j in range(0, len(T), batch_tiles):
            Y[j:j + batch_tiles] = model.net(T[j:j + batch_tiles])[0]
    del T
    return assemble(Y, geo)


def make_tiles(model, x, rescale):
    """core.run_net's input side for a stack: each image resized by rescale, zero padded, cut into tiles.
    Returns the tiles (n * tiles per image, nchan, ly, lx) on the GPU, image after image, and the geometry."""
    n, Ly0, Lx0, nchan = x.shape
    if rescale != 1.0:
        Lyr, Lxr = int(Ly0 * rescale), int(Lx0 * rescale)
        xr = resize_stack(x, Lyr, Lxr)
    else:
        Lyr, Lxr, xr = Ly0, Lx0, x
    pads, (Ly, Lx), (ly, lx), tiles = tile_geometry(Lyr, Lxr)
    yp1, yp2, xp1, xp2 = pads
    X = torch.zeros((n, nchan, Ly, Lx), dtype=torch.float32, device=model.device)
    X[:, :, yp1:yp1 + Lyr, xp1:xp1 + Lxr] = torch.from_numpy(np.ascontiguousarray(xr)).to(model.device).permute(0, 3, 1, 2)
    T = torch.stack([X[:, :, a:a + ly, b:b + lx] for a, b in tiles], dim=1).reshape(n * len(tiles), nchan, ly, lx)
    return T, dict(n=n, shape0=(Ly0, Lx0), rescale=rescale, pads=pads, shape=(Ly, Lx), tile=(ly, lx), tiles=tiles)


def assemble(Y, geo):
    """core.run_net's output side and _run_net's resample for a stack: tile outputs Y (n * tiles, 3, ly, lx, on
    the GPU) averaged with the taper mask, padding cropped, resized back to the input size."""
    n, tiles, (ly, lx), (Ly, Lx) = geo["n"], geo["tiles"], geo["tile"], geo["shape"]
    yp1, yp2, xp1, xp2 = geo["pads"]
    dev = Y.device
    Y = Y.reshape(n, len(tiles), 3, ly, lx)
    mask = torch.from_numpy(transforms._taper_mask(ly=ly, lx=lx)).to(dev)
    yf = torch.zeros((n, 3, Ly, Lx), dtype=torch.float32, device=dev)
    navg = torch.zeros((Ly, Lx), dtype=torch.float64, device=dev)
    for k, (a, b) in enumerate(tiles):
        yf[:, :, a:a + ly, b:b + lx] = (yf[:, :, a:a + ly, b:b + lx].double() + Y[:, k].double() * mask).float()
        navg[a:a + ly, b:b + lx] += mask
    yf = (yf.double() / navg).float()[:, :, yp1:Ly - yp2, xp1:Lx - xp2]
    yf = yf.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    if geo["rescale"] != 1.0:
        yf = resize_stack(yf, *geo["shape0"])
    return yf[..., :2].transpose((3, 0, 1, 2)), yf[..., 2]


def follow_flows(dP, keep, niter, device):
    """dynamics.steps_interp (GPU path) on every image: Euler steps of the masked flow dP * keep / 5 from each
    kept pixel, sampled with grid_sample in coordinates normalised to [-1, 1] by the image size, clamped to
    the image. Returns (img, y, x) of each kept pixel (raster order per image) and its final position, truncated
    to int as compute_masks does."""
    n, Ly, Lx = keep.shape
    img, yy, xx = np.nonzero(keep)
    counts = np.bincount(img, minlength=n)
    P = int(counts.max()) if len(img) else 0
    slot = np.arange(len(img)) - np.repeat(np.cumsum(counts) - counts, counts)
    dPm = dP * keep / 5.                              # compute_masks: dP * (cellprob > threshold) / 5.
    pt = torch.zeros((n, 1, max(P, 1), 2), dtype=torch.float32, device=device)
    im = torch.zeros((n, 2, Ly, Lx), dtype=torch.float32, device=device)
    it, st = torch.from_numpy(img).to(device), torch.from_numpy(slot).to(device)
    pt[it, 0, st, 1] = torch.from_numpy(yy).to(device, dtype=torch.float32)
    pt[it, 0, st, 0] = torch.from_numpy(xx).to(device, dtype=torch.float32)
    im[:, 1] = torch.from_numpy(np.ascontiguousarray(dPm[0])).to(device, dtype=torch.float32)
    im[:, 0] = torch.from_numpy(np.ascontiguousarray(dPm[1])).to(device, dtype=torch.float32)
    shape = np.array((Ly, Lx))[::-1].astype("float") - 1
    for k in range(2):
        im[:, k] *= 2. / shape[k]
        pt[..., k] /= shape[k]
    pt *= 2
    pt -= 1
    for _ in range(int(np.uint32(niter))):
        dPt = torch.nn.functional.grid_sample(im, pt, align_corners=False)
        for k in range(2):
            pt[..., k] = torch.clamp(pt[..., k] + dPt[:, k], -1., 1.)
    pt += 1
    pt *= 0.5
    for k in range(2):
        pt[..., k] *= shape[k]
    fy = pt[it, 0, st, 1].int()
    fx = pt[it, 0, st, 0].int()
    return img, yy, xx, fy, fx


def get_masks(img, yy, xx, fy, fx, n, shape0, max_size_fraction, device):
    """dynamics.get_masks_torch on every image: histogram of final positions, seeds at its 5 x 5 local maxima
    holding more than 10 pixels, each seed grown 5 times by 3 x 3 within its 11 x 11 window over bins holding
    more than 2, seeds written in order of increasing size (a later seed overwrites), each pixel labelled by its
    final bin; then labels larger than max_size_fraction of the image removed and labels renumbered.
    Returns labels (n, Ly, Lx) int32 numbered per image in order of first appearance (fastremap.renumber)."""
    Ly, Lx = shape0
    H, W = Ly + 2 * RPAD, Lx + 2 * RPAD
    it = torch.from_numpy(img).to(device)
    py = torch.clamp(torch.clamp(fy + RPAD, min=0), max=Ly + RPAD - 1).long()
    px = torch.clamp(torch.clamp(fx + RPAD, min=0), max=Lx + RPAD - 1).long()
    h1 = torch.zeros((n, H, W), dtype=torch.int32, device=device)
    h1.index_put_((it, py, px), torch.ones(len(img), dtype=torch.int32, device=device), accumulate=True)
    hmax1 = dynamics.max_pool_nd(h1, kernel_size=5)
    seeds = torch.nonzero((h1 - hmax1 > -1e-6) * (h1 > 10))          # (S, 3) img, y, x; raster order per image
    del hmax1
    lab = np.zeros((n, Ly, Lx), np.int32)
    if len(seeds) == 0:
        return lab
    npts = h1[seeds[:, 0], seeds[:, 1], seeds[:, 2]]
    # order within each image as get_masks_torch's npts.argsort() on that image's seeds
    simg = seeds[:, 0].cpu().numpy()
    bounds = np.flatnonzero(np.diff(simg)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(simg)]))
    order = torch.empty(len(simg), dtype=torch.long, device=device)
    rank = torch.empty(len(simg), dtype=torch.long, device=device)
    for s, e in zip(starts, ends):
        o = npts[s:e].argsort()
        order[s:e] = o + s
        rank[s + o] = torch.arange(e - s, device=device)
    d = torch.arange(-5, 6, device=device)
    sy, sx = seeds[:, 1], seeds[:, 2]
    h_slc = h1[seeds[:, 0][:, None, None], (sy[:, None] + d)[:, :, None], (sx[:, None] + d)[:, None, :]].float()
    del h1
    sm = torch.zeros(h_slc.shape, device=device)
    sm[:, 5, 5] = 1
    for _ in range(5):
        sm = dynamics.max_pool_nd(sm, kernel_size=3)
        sm *= h_slc > 2
    del h_slc
    k, wy, wx = torch.nonzero(sm, as_tuple=True)
    del sm
    M1 = torch.zeros((n, H, W), dtype=torch.int32, device=device)
    M1.view(-1).scatter_reduce_(0, (seeds[k, 0] * H + sy[k] + wy - 5) * W + sx[k] + wx - 5,
                                (rank[k] + 1).int(), reduce="amax")
    lab_pt = M1[it, py, px]
    del M1
    lab_t = torch.zeros((n, Ly, Lx), dtype=torch.int32, device=device)
    lab_t[it, torch.from_numpy(yy).to(device), torch.from_numpy(xx).to(device)] = lab_pt
    # labels with more pixels than max_size_fraction of the image are removed (0 is never a label)
    L = int(lab_t.max()) + 1
    cnt = torch.zeros(n * L, dtype=torch.int64, device=device)
    flat = (torch.arange(n, device=device)[:, None, None] * L + lab_t.long()).view(-1)
    cnt.scatter_add_(0, flat, torch.ones_like(flat))
    big = (cnt > np.prod(shape0) * max_size_fraction).view(n, L)
    big[:, 0] = False
    lab_t[big.view(-1)[flat].view(n, Ly, Lx)] = 0
    return renumber(lab_t)


def renumber(lab_t):
    """fastremap.renumber per image: labels 1.. in order of first appearance in a C order scan, 0 kept."""
    n, Ly, Lx = lab_t.shape
    L = int(lab_t.max()) + 1
    if L == 1:
        return lab_t.cpu().numpy()
    dev = lab_t.device
    flat = (torch.arange(n, device=dev)[:, None, None] * L + lab_t.long()).view(-1)
    pos = torch.arange(Ly * Lx, device=dev).repeat(n)
    first = torch.full((n * L,), Ly * Lx, dtype=torch.long, device=dev)
    first.scatter_reduce_(0, flat, pos, reduce="amin")
    first = first.view(n, L)
    first[:, 0] = -1                                  # 0 stays 0
    present = first < Ly * Lx
    o = torch.argsort(torch.where(present, first, Ly * Lx + 1), dim=1, stable=True)
    new = torch.zeros((n, L), dtype=torch.int32, device=dev)
    new.scatter_(1, o, torch.arange(L, device=dev, dtype=torch.int32).expand(n, L).contiguous())
    new[~present] = 0
    return new.view(-1)[flat].view(n, Ly, Lx).cpu().numpy()


def flow_qc(lab, dP, threshold, device):
    """dynamics.remove_bad_flow_masks on every image that has masks: masks whose flow error (flow_errors)
    exceeds threshold are removed."""
    glab, err = flow_errors(lab, dP, device)
    bad = np.flatnonzero(err > threshold)
    bad = bad[bad > 0]
    out = lab.copy()
    if len(bad):
        out[np.isin(glab, bad)] = 0
    return out


def flow_errors(lab, dP, device):
    """metrics.flow_error of every mask of every image: each mask's ideal flow from masks_to_flows_gpu
    (diffusion from the pixel nearest its centre, 2 x the image's largest mask extent iterations, neighbours
    only within the mask), its mean squared difference from the network's flow / 5. Images are stacked with
    their 1 pixel padding so no mask touches another image; each image stops diffusing at its own iteration
    count. Returns (glab, err): labels made unique across the stack (image i's label l is l + the number of
    labels in images before it) and err indexed by them (err[0] unused)."""
    n, Ly, Lx = lab.shape
    nl = lab.reshape(n, -1).max(axis=1).astype(np.int64)
    has = nl > 0
    if not has.any():
        return lab.astype(np.int64), np.zeros(1)
    off = np.concatenate(([0], np.cumsum(nl)[:-1]))
    glab = np.where(lab > 0, lab + off[:, None, None], 0).astype(np.int64)
    # masks_to_flows_gpu, per image: centres and extents from get_centers over find_objects of that image
    meds, cap_img = [], np.zeros(n, np.int64)
    for i in np.flatnonzero(has):
        sl = find_objects(lab[i])
        slices = np.array([np.array([j, s[0].start, s[0].stop, s[1].start, s[1].stop])
                           for j, s in enumerate(sl) if s is not None])
        centers, ext = dynamics.get_centers(lab[i], slices)
        cap_img[i] = 2 * ext.max()
        meds.append(np.column_stack([np.full(len(centers), i), centers]))
    meds = np.concatenate(meds)
    Hp, Wp = Ly + 2, Lx + 2
    canvas = np.zeros((n, Hp, Wp), np.int64)
    canvas[:, 1:-1, 1:-1] = glab
    canvas = canvas.reshape(n * Hp, Wp)
    cy, cx = np.nonzero(canvas)                       # raster order per image, as in each padded image
    ci = cy // Hp
    order = np.argsort(-cap_img[ci], kind="stable")   # pixels of images with more iterations first
    cy, cx, ci = cy[order], cx[order], ci[order]
    mi = meds[:, 0]
    morder = np.argsort(-cap_img[mi], kind="stable")
    meds = meds[morder]
    my = torch.from_numpy(meds[:, 0] * Hp + meds[:, 1] + 1).to(device)
    mx = torch.from_numpy(meds[:, 2] + 1).to(device)
    caps = cap_img[ci]
    mcaps = cap_img[meds[:, 0]]
    ncap = int(caps.max())
    act_px = len(caps) - np.searchsorted(caps[::-1], np.arange(ncap), side="right")
    act_md = len(mcaps) - np.searchsorted(mcaps[::-1], np.arange(ncap), side="right")
    y = torch.from_numpy(cy).to(device)
    x = torch.from_numpy(cx).to(device)
    yxi = [[0, -1, 1, 0, 0, -1, -1, 1, 1], [0, 0, 0, -1, 1, -1, 1, -1, 1]]
    nb = torch.zeros((2, 9, len(cy)), dtype=torch.long, device=device)
    for j in range(9):
        nb[0, j] = y + yxi[0][j]
        nb[1, j] = x + yxi[1][j]
    cv = torch.from_numpy(canvas).to(device)
    m0 = cv[nb[0, 0], nb[1, 0]]
    isn = torch.ones((9, len(cy)), dtype=torch.bool, device=device)
    for j in range(1, 9):
        isn[j] = cv[nb[0, j], nb[1, j]] == m0
    del cv, m0
    T = torch.zeros((n * Hp, Wp), dtype=torch.double, device=device)
    for t in range(ncap):
        a, b = int(act_px[t]), int(act_md[t])
        T[my[:b], mx[:b]] += 1
        Tn = T[nb[0, :, :a], nb[1, :, :a]]
        Tn *= isn[:, :a]
        T[nb[0, 0, :a], nb[1, 0, :a]] = Tn.mean(axis=0)
    g = T[nb[0, [2, 1, 4, 3]], nb[1, [2, 1, 4, 3]]]
    mu = np.stack(((g[0] - g[1]).cpu().numpy(), (g[2] - g[3]).cpu().numpy())).astype("float64")
    mu /= (1e-60 + (mu ** 2).sum(axis=0) ** 0.5)
    # back to raster order per image (metrics.flow_error sums each mask's pixels in raster order)
    back = np.argsort(order, kind="stable")
    mu = mu[:, back]
    cy, cx, ci = cy[back], cx[back], ci[back]
    yy, xx = cy - ci * Hp - 1, cx - 1
    gl = glab[ci, yy, xx]
    err = np.zeros(int(nl.sum()) + 1)
    for d in range(2):
        e = (mu[d] - dP[d][ci, yy, xx] / 5.) ** 2
        s = np.bincount(gl, weights=e, minlength=len(err))
        c = np.bincount(gl, minlength=len(err))
        err += s / np.maximum(c, 1)
    return glab, err


def fill_and_filter(lab, min_size):
    """utils.fill_holes_and_remove_small_masks on each image (cellpose's own function)."""
    from cellpose import utils
    out = np.empty(lab.shape, np.uint16)
    for i in range(len(lab)):
        m = lab[i].astype(np.uint16)
        out[i] = utils.fill_holes_and_remove_small_masks(m, min_size=min_size) if m.max() > 0 else m
    return out


def segment(model, imgs, diameter=0., flow_threshold=0.4, cellprob_threshold=0.0, min_size=15,
            max_size_fraction=0.4, batch_tiles=768):
    """[model.eval(img, channels=[0, 0], diameter=..., ...)[0] for img in imgs] for a stack imgs (n, Ly, Lx)."""
    device = model.device
    n, Ly, Lx = imgs.shape
    rescale = model.diam_mean / diameter if diameter and diameter > 0 else model.diam_mean / model.diam_labels
    x = normalize(imgs)
    dP, cellprob = run_net_fast(model, x, rescale, batch_tiles)
    niter = 200 * (1 / rescale)                       # eval: resample=True
    keep = cellprob > cellprob_threshold
    lab = np.zeros((n, Ly, Lx), np.int32)
    if keep.any():
        img, yy, xx, fy, fx = follow_flows(dP, keep, niter, device)
        lab = get_masks(img, yy, xx, fy, fx, n, (Ly, Lx), max_size_fraction, device)
        if flow_threshold is not None and flow_threshold > 0:
            lab = flow_qc(lab, dP, flow_threshold, device)
    return fill_and_filter(lab, min_size)
