from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_is_a_proof_first_competition_case_study() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    required = [
        "UAV Object Detection",
        "18 / 236",
        "Owner-reported evidence",
        "Four-stage method",
        "Anchor analysis",
        "Historical environment",
        "Data and third-party boundaries",
        "Non-production limitations",
    ]
    for phrase in required:
        assert phrase in readme


def test_readme_has_no_unavailable_or_cross_project_claims() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    forbidden = [
        "drive." + "google.com",
        "tun" + "0000",
        "uav-traffic-" + "vision",
        "live demo",
        "download the competition dataset here",
    ]
    for phrase in forbidden:
        assert phrase not in readme


def test_governance_files_exist_and_name_the_public_license() -> None:
    assert "GNU GENERAL PUBLIC LICENSE" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GPL-3.0-only" in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "YOLOv7" in notices
    assert "VisDrone" in notices
    assert "T-Brain" in notices
    assert "Coverr" in notices
