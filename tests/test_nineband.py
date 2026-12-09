"""Nine-band build (notes/brief_nineband_build.md): the normalisation, the store's processing, the split, the thread shell, the eyes."""

import numpy as np
import pandas as pd
import torch

from agent.thread_compass import ThreadIndex
from data import s2l1c_store as S


def test_normalisation_constants_and_round_trip():
    assert S.NORM_PERCENTILES.shape == (9, 2)
    assert S.NORM_PERCENTILES[0, 0] == 1.7417268007636313 and S.NORM_PERCENTILES[8, 1] == 2.4140534947492487
    x = np.random.default_rng(0).uniform(0, 15000, (9, 1000))
    s = S.dw_normalise(x)
    assert ((s > 0) & (s < 1)).all()
    assert np.abs(S.dw_denormalise(s) - x).max() < 1.0  # Gate 1: the float round trip within 1 DN
    for b in range(9):
        assert np.allclose(S.dw_normalise(x[b], band=b), s[b])


def test_process_offset_upsampling_and_quirks():
    rng = np.random.default_rng(1)
    dn = {b: rng.integers(1100, 3000, (S.NATIVE_PX, S.NATIVE_PX) if b not in S.B20 else (534, 534)).astype(np.uint16) for b in S.BANDS}
    dn["B02"][:10, :10] = 0        # fill
    dn["B03"][20:30, 20:30] = 500  # below the offset
    a = S.process(dn, 4.0)
    b = S.process(dn, 2.07)
    assert a["eye"].shape == (256, 256, 9) and a["eye"].dtype == np.uint8 and a["full"].shape == (9, 1068, 1068)
    assert a["offset"] == 1000.0 and b["offset"] == 0.0
    assert (a["full"][0] < b["full"][0]).mean() > 0.99  # the offset darkens
    q = dict(zip(S.QUIRKS, a["q_tile"]))
    assert np.isclose(q["fill"], 100 / 1068**2) and np.isclose(q["neg"], 100 / 1068**2)
    assert a["q_crop"].shape == (16, len(S.QUIRKS)) and a["q_crop"][0, 0] > 0 and a["q_crop"][15, 0] == 0


def test_reserve_is_nested():
    idx = pd.DataFrame({"split": ["world"] * 1000})
    a = S.reserve(idx, 50, 80, 7)
    b = S.reserve(idx, 100, 200, 7)
    assert set(np.flatnonzero(a.split == "base")) <= set(np.flatnonzero(b.split == "base"))
    assert set(np.flatnonzero(a.split == "pool")) <= set(np.flatnonzero(b.split == "pool"))
    pa = np.flatnonzero(a.pool_rank.to_numpy() >= 0)
    assert (a.pool_rank.to_numpy()[pa] == b.pool_rank.to_numpy()[pa]).all()
    assert not set(np.flatnonzero(b.split == "base")) & set(np.flatnonzero(b.split == "pool"))


def test_thread_shell_and_offers():
    P = 1000
    ix = ThreadIndex(np.arange(P) + 5000, {"n_offers": 8, "shell_tol": 0.25, "normalise_latents": True}, "cpu")
    assert ix.shell(1) == (0, 8)  # the nearest eight
    lo, hi = ix.shell(400)
    assert lo == 299 and hi == 500
    ix.Z = torch.nn.functional.normalize(torch.randn(P, 16, 64), dim=-1).half()
    ix.built_at = 0
    q = ix.query_latent(5000, 3, None)
    offers, info = ix.offers(q, 5000, 1.0, np.random.default_rng(0))
    assert len(offers) == 8 and 5000 not in offers and list(info["rank"]) == list(range(1, 9))
    ids, d = ix.ranking(q, 5000)
    assert offers == list(ids[:8]) and (np.diff(d) >= 0).all()


def test_two_eye_nine_channels():
    import yaml

    from agent.eyes import TwoEye

    cfg = yaml.safe_load(open("configs/nineband/geo_curious.yaml"))
    te = TwoEye(cfg, "cpu")
    img = torch.randint(0, 255, (3, 256, 256, 9), dtype=torch.uint8)
    g = torch.Generator().manual_seed(0)
    sc = te.score(0, img, [1, 2, 3], set(), True)
    te.train(0, img[:1], sc["n_crop"][0], g, g)
    te.remember(1, img[:1])
    assert te.mem_crop.shape == (1, 16, 64) and te.buf.shape[1] == 9
