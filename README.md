# lecture-screen-extractor

강의실에서 찍은 사진에서 프로젝터/디스플레이 화면만 찾아 정면으로 펴서 저장합니다.
비스듬히 찍힌 사진도 반듯한 슬라이드 이미지가 됩니다. 과목이나 폴더 이름에 상관없이 쓸 수 있습니다.

- 입력: HEIC/HEIF, JPG, PNG, WebP, BMP, TIFF (폴더는 하위 폴더까지 검색)
- 화면 비율 자동 판별: 4:3, 16:10, 16:9, 21:9 (그 외 비율은 측정값 사용)
- 원본 사진은 수정하지 않고, 폴더 구조를 유지해 결과 폴더에 저장

## 설치

Python 3.10 이상이 필요합니다.

```
git clone https://github.com/7829hw/lecture-screen-extractor.git
cd lecture-screen-extractor
pip install .
```

## 사용법

```
# 폴더 하나 (결과는 ./output)
extract-screen 자료구조_사진

# 여러 폴더와 파일, 결과 폴더 지정
extract-screen 1주차 2주차 IMG_0001.jpg -o 슬라이드

# 검출된 테두리를 확인용 이미지로 함께 저장
extract-screen 1주차 --debug debug
```

설치하지 않고 `python extract_screen.py ...`로 실행해도 됩니다 (의존성 패키지는 필요).

| 옵션 | 설명 | 기본값 |
| --- | --- | --- |
| `-o`, `--out` | 결과 폴더 | `output` |
| `--debug 폴더` | 검출한 테두리를 그린 이미지 저장 | 저장 안 함 |
| `--aspect` | `auto`(표준 비율로 맞춤), `measured`(측정값 그대로), `16:9`처럼 직접 지정 | `auto` |
| `--height` | 결과 세로 픽셀 | `1080` |
| `--format` | `jpg`, `png`, `webp` | `jpg` |
| `--quality` | jpg/webp 품질 | `95` |
| `--shrink` | 가장자리를 안쪽으로 자르는 비율 | `0.004` |
| `--limit`, `--step` | 앞에서 N장만 / N장마다 1장만 처리 | 전부 |
| `--jobs` | 동시 처리 수 | 최대 4 |

화면을 찾지 못한 사진은 `FAIL`로 표시되고, 하나라도 있으면 종료 코드는 1입니다.

## 잘 되는 사진

- 사진 한 장에 화면이 하나이고, 화면이 사진 중앙부에 있으며 넓이의 10% 이상일 때
- 슬라이드 배경이 비교적 균일할 때. 화면 일부가 앞사람 머리에 가려진 정도는 괜찮습니다.

어두운 슬라이드는 검은 베젤이 얇게 남을 수 있습니다. 필요하면 `--shrink 0.02`처럼 값을 키우세요.

## 테스트

```
pip install -e ".[dev]"
pytest
```

테스트는 합성 이미지를 사용하며, 저장소에는 실제 강의 사진이 없습니다.
