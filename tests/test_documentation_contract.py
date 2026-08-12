from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_preserves_the_original_chinese_competition_story() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    required = [
        "參賽成績",
        "CV Task：物件偵測",
        "訓練流程",
        "YOLO 格式",
        "取得 Anchor box 尺寸",
        "比賽使用模型架構",
        "詳細訓練流程",
        "Inference on video",
        "18 / 236",
        "本人保存的競賽紀錄",
        "資料與第三方授權邊界",
    ]
    for phrase in required:
        assert phrase in readme


def test_readme_preserves_all_historical_visuals() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    images = [
        "figure/input_img.png",
        "figure/output_img.png",
        "figure/Yolo_format.png",
        "figure/001.png",
        "figure/anchor1.png",
        "figure/anchor2.jpg",
        "figure/w6_1.png",
        "figure/w6_2.png",
        "figure/step2_1.png",
        "figure/step2_2.png",
        "figure/step4_1.png",
        "figure/step4_2.png",
        "figure/step4_3.png",
        "releases/download/mydemo/demo.gif",
        "releases/download/mydemo/output.gif",
    ]
    for image in images:
        assert image in readme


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
