import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import FEATURE_NAMES, extract_features


def test_length_matches_names():
    assert len(extract_features("https://example.com")) == len(FEATURE_NAMES)


def test_ip_and_at_detected():
    f = dict(zip(FEATURE_NAMES, extract_features("http://192.168.0.1/login@x")))
    assert f["has_ip_host"] == 1 and f["has_at"] == 1


def test_https_flag():
    assert dict(zip(FEATURE_NAMES, extract_features("https://a.com")))["uses_https"] == 1
    assert dict(zip(FEATURE_NAMES, extract_features("http://a.com")))["uses_https"] == 0
