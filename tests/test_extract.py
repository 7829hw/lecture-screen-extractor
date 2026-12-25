import cv2
import numpy as np
import pytest
from PIL import Image

import extract_screen as E
from synth import make_photo


@pytest.mark.parametrize("aspect", [4 / 3, 16 / 10, 16 / 9])
@pytest.mark.parametrize("theme,yaw,pitch", [("light", 15, 8), ("blue", -28, 12), ("dark", 15, 8)])
def test_finds_screen_and_aspect(aspect, theme, yaw, pitch):
    img, truth = make_photo(aspect, theme, yaw=yaw, pitch=pitch)
    quad = E.find_screen(img)
    assert quad is not None
    # 어두운 슬라이드에 얇은 베젤이 남는 정도(긴 변의 2.5%)까지 허용
    assert np.linalg.norm(quad - truth, axis=1).max() < 0.025 * max(img.shape)
    assert E.snap_aspect(E.estimate_aspect(quad, img.shape, 26)) == pytest.approx(aspect)
    assert E.snap_aspect(E.estimate_aspect(quad, img.shape)) == pytest.approx(aspect)


def write(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(path)


def test_cli_formats_collisions_and_rerun(tmp_path):
    img, _ = make_photo(4 / 3)
    src = tmp_path / "아무 과목"
    for name in ("1주차/IMG_1.HEIC", "1주차/IMG_1.jpg", "2주차/a.png"):
        write(src / name, img)
    out = src / "output"
    args = [str(src), "-o", str(out), "--height", "600", "--debug", str(src / "debug"), "--jobs", "2"]
    for _ in range(2):      # 두 번째 실행에서 결과물을 다시 입력으로 읽지 않아야 한다
        assert E.main(args) == 0
        assert len(list(out.rglob("*.jpg"))) == 3
    with Image.open(out / "2주차" / "a.jpg") as im:
        assert im.size == (800, 600)


def test_cli_reports_failure(tmp_path):
    write(tmp_path / "in" / "blank.png", np.zeros((300, 400, 3), np.uint8))
    (tmp_path / "in" / "broken.jpg").write_bytes(b"not an image")
    assert E.main([str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--jobs", "1"]) == 1


def test_refuses_to_overwrite_source(tmp_path):
    src = tmp_path / "a.jpg"
    write(src, np.zeros((50, 50, 3), np.uint8))
    before = src.read_bytes()
    with pytest.raises(SystemExit):
        E.main([str(src), "-o", str(tmp_path)])
    assert src.read_bytes() == before


@pytest.mark.parametrize("bad", ["0:9", "abc", "16:0"])
def test_bad_aspect(bad):
    with pytest.raises(SystemExit):
        E.build_parser().parse_args(["x", "--aspect", bad])
