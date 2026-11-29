import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/test.db")
os.environ.setdefault("RATE_LIMIT_PER_MIN", "100000")

import time
from pathlib import Path
import numpy as np
import pytest
from types import SimpleNamespace

from app.security import RateLimiter, client_ip, is_secure
from app.core.session import SessionStore
from app.core.metrics import calibrate, fit_platt, apcer_bpcer


def conn(peer, headers=None, scheme="http"):
    return SimpleNamespace(client=SimpleNamespace(host=peer), headers=headers or {},
                           url=SimpleNamespace(scheme=scheme))


# ---- rate limiter ---------------------------------------------------------------------------
def test_limiter_blocks_after_burst():
    rl = RateLimiter(5)
    assert [rl.allow("a") for _ in range(7)] == [True] * 5 + [False] * 2


def test_limiter_flood_of_new_keys_does_not_reset_an_offender():
    rl = RateLimiter(5, max_keys=50)
    for _ in range(5):
        rl.allow("attacker")
    assert not rl.allow("attacker")
    for i in range(500):                       # old code cleared EVERYTHING once the table filled
        rl.allow(f"ip-{i}")
    assert not rl.allow("attacker")
    assert len(rl._b) <= 50 + 1


def test_limiter_memory_is_bounded():
    rl = RateLimiter(60, max_keys=100)
    for i in range(5000):
        rl.allow(str(i))
    assert len(rl._b) <= 101


# ---- client ip / scheme -----------------------------------------------------------------------
def test_ipv6_addresses_in_one_64_share_a_bucket():
    a = client_ip(conn("2001:db8:1:2::1"), trusted=[])
    b = client_ip(conn("2001:db8:1:2:ffff:ffff:ffff:ffff"), trusted=[])
    c = client_ip(conn("2001:db8:1:3::1"), trusted=[])
    assert a == b and a != c


def test_xff_ignored_without_trusted_proxy():
    c = conn("203.0.113.9", {"x-forwarded-for": "1.2.3.4"})
    assert client_ip(c, trusted=[]) == "203.0.113.9"


def test_xff_used_only_from_trusted_proxy():
    c = conn("10.0.0.2", {"x-forwarded-for": "6.6.6.6, 198.51.100.7"})
    assert client_ip(c, trusted=["10.0.0.0/8"]) == "198.51.100.7"          # right-most untrusted hop
    assert client_ip(conn("203.0.113.9", {"x-forwarded-for": "1.2.3.4"}), trusted=["10.0.0.0/8"]) == "203.0.113.9"


def test_bad_proxy_spec_is_ignored_not_trusted():
    assert client_ip(conn("8.8.8.8", {"x-forwarded-for": "1.1.1.1"}), trusted=["not-an-ip"]) == "8.8.8.8"


def test_is_secure():
    assert is_secure(conn("1.1.1.1", scheme="https"), trusted=[])
    assert not is_secure(conn("1.1.1.1", {"x-forwarded-proto": "https"}), trusted=[])          # spoofable -> ignored
    assert is_secure(conn("10.0.0.2", {"x-forwarded-proto": "https"}), trusted=["10.0.0.0/8"])


# ---- sessions ---------------------------------------------------------------------------------
def test_session_quota_only_evicts_own_sessions():
    st = SessionStore(60, 100, 5, False, 1, 30, max_per_owner=3, max_age_s=600)
    victim = st.create("victim")
    mine = [st.create("attacker") for _ in range(10)]
    assert st.get(victim.id) is not None                       # not evicted by the attacker's flood
    assert sum(1 for s in mine if st.get(s.id)) == 3


def test_session_absolute_max_age_cannot_be_extended_by_activity():
    st = SessionStore(60, 100, 5, False, 1, 30, max_per_owner=3, max_age_s=0.2)
    s = st.create("x")
    for _ in range(4):
        time.sleep(0.07)
        st.get(s.id)                                           # keeps last_seen fresh
    assert st.get(s.id) is None


# ---- calibration ------------------------------------------------------------------------------
def test_calibration_identity_and_monotone():
    assert calibrate(0.37) == 0.37
    xs = [calibrate(p, 0.6, -0.3) for p in np.linspace(0.01, 0.99, 50)]
    assert all(b >= a for a, b in zip(xs, xs[1:]))


def test_fit_platt_recovers_overconfident_scores():
    rng = np.random.default_rng(0)
    # overlapping classes in logit space; raw scores are pushed to be over-confident (x3)
    live = 1 / (1 + np.exp(-(3 * rng.normal(1.0, 1.0, 4000))))
    spoof = 1 / (1 + np.exp(-(3 * rng.normal(-1.0, 1.0, 4000))))
    a, b = fit_platt(live, spoof)
    # logit-space classes are N(+-3, 3^2): the exact log-likelihood-ratio slope is (6 / 9) = 0.667, intercept 0
    assert abs(a - 2 / 3) < 0.05 and abs(b) < 0.1
    allp = np.concatenate([live, spoof])
    truth = np.concatenate([np.ones(len(live)), np.zeros(len(spoof))])
    cal = np.array([calibrate(p, a, b) for p in allp])
    for lo, hi in ((0.2, 0.3), (0.45, 0.55), (0.65, 0.75), (0.85, 0.95)):          # reliability: score ~= observed rate
        sel = (cal >= lo) & (cal < hi)
        assert sel.sum() > 100 and abs(truth[sel].mean() - cal[sel].mean()) < 0.06, (lo, hi)
    sel = (allp >= 0.9) & (allp < 0.99)                                             # raw scores were over-confident
    assert truth[sel].mean() < allp[sel].mean() - 0.05


def test_fit_platt_separable_data_is_stable():
    a, b = fit_platt([0.999] * 20, [0.001] * 20)
    assert np.isfinite(a) and np.isfinite(b)


# ---- model loading (synthetic ONNX files) -----------------------------------------------------
onnx = pytest.importorskip("onnx")


def _model(path: Path, in_shape):
    """GlobalAveragePool -> Flatten gives a [batch, 3] 'classifier' output for a [batch, 3, H, W] input."""
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, in_shape)
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch_size", in_shape[1]])
    nodes = [helper.make_node("GlobalAveragePool", ["input"], ["p"]), helper.make_node("Flatten", ["p"], ["output"])]
    m = helper.make_model(helper.make_graph(nodes, "g", [x], [y]), opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_valid_model_loads(tmp_path):
    from app.core.liveness import AntiSpoofModel
    _model(tmp_path / "ok.onnx", ["batch_size", 3, 80, 80])
    m = AntiSpoofModel(tmp_path / "ok.onnx", 1)
    assert m.ready and m.n_classes == 3


def test_wrong_input_shape_is_rejected(tmp_path):
    from app.core.liveness import AntiSpoofModel
    _model(tmp_path / "bad.onnx", ["batch_size", 3, 112, 112])
    m = AntiSpoofModel(tmp_path / "bad.onnx", 1)
    assert not m.ready and "80,80" in m.load_error


def test_live_index_out_of_range_is_rejected(tmp_path):
    from app.core.liveness import AntiSpoofModel
    _model(tmp_path / "ok.onnx", ["batch_size", 3, 80, 80])
    m = AntiSpoofModel(tmp_path / "ok.onnx", 7)
    assert not m.ready and "outside" in m.load_error


def test_garbage_file_is_rejected_not_crashing(tmp_path):
    from app.core.liveness import AntiSpoofModel
    (tmp_path / "junk.onnx").write_bytes(b"not an onnx file")
    assert not AntiSpoofModel(tmp_path / "junk.onnx", 1).ready


def test_ensemble_calibration_and_disable(tmp_path):
    from app.core.liveness import PADEnsemble
    _model(tmp_path / "ok.onnx", ["batch_size", 3, 80, 80])
    ens = PADEnsemble.from_config(tmp_path, "ok.onnx:2.7:1", tmp_path / "x", 1, 0.5, 0.0)
    img = np.full((240, 320, 3), 128, np.uint8)
    out = ens.predict(img, (100, 60, 100, 100))
    assert out.raw_mean is not None and out.mean != out.raw_mean
    ens.disable("test")
    assert not ens.ready and ens.predict(img, (100, 60, 100, 100)) is None and "test" in ens.load_error


# ---- reference weights (skipped unless downloaded) -------------------------------------------------
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


@pytest.mark.skipif(not (WEIGHTS / "MiniFASNetV2.onnx").exists(), reason="PAD weights not installed")
def test_reference_samples_confirm_live_class_index():
    from app.core.detector import FaceDetector
    from app.core.liveness import PADEnsemble
    from app.core.selftest import run_selftest
    ens = PADEnsemble.from_config(WEIGHTS, "MiniFASNetV2.onnx:2.7:1,MiniFASNetV1SE.onnx:4.0:1", WEIGHTS / "x", 1)
    r = run_selftest(ens, FaceDetector(None))
    assert r.status in ("passed", "skipped"), r.detail
    if r.status == "passed":
        assert all(v["real_argmax"] == 1 for v in r.members.values())


@pytest.mark.skipif(not (WEIGHTS / "MiniFASNetV2.onnx").exists(), reason="PAD weights not installed")
def test_wrong_live_index_fails_selftest():
    from app.core.detector import FaceDetector
    from app.core.liveness import PADEnsemble
    from app.core.selftest import run_selftest, SAMPLE_DIR
    if not SAMPLE_DIR.exists():
        pytest.skip("reference samples missing")
    ens = PADEnsemble.from_config(WEIGHTS, "MiniFASNetV2.onnx:2.7:2", WEIGHTS / "x", 1)   # deliberately wrong
    assert run_selftest(ens, FaceDetector(None)).status == "failed"
