"""실제 강의 사진 없이 테스트하기 위한 합성 강의실 사진 생성기."""
import cv2
import numpy as np

# (배경, 글자) BGR
THEMES = {
    "light": ((245, 245, 245), (30, 30, 30)),
    "dark": ((45, 30, 25), (235, 235, 235)),
    "blue": ((150, 70, 20), (255, 255, 255)),
}
WALLS = {"beige": (120, 150, 165), "gray": (110, 110, 110), "darkroom": (22, 22, 22)}


def make_slide(aspect, theme, rng, height=900):
    w = int(round(height * aspect))
    bg, fg = THEMES[theme]
    im = np.full((height, w, 3), bg, np.uint8)
    cv2.putText(im, "Lecture title", (w // 12, height // 7), cv2.FONT_HERSHEY_SIMPLEX, 2.2, fg, 5)
    for i in range(9):
        y = height // 4 + i * height // 13
        x1 = w // 12 + int(rng.integers(w // 3, 3 * w // 4))
        cv2.putText(im, "text " * 30, (w // 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, fg, 2)
        im[y - 30:y + 12, x1:] = bg
    return im


def make_photo(aspect=16 / 9, theme="light", wall="beige", yaw=15.0, pitch=8.0,
               size=(2016, 1512), f35=26.0, fill=0.62, seed=0):
    """핀홀 카메라로 스크린을 찍은 사진과 정답 꼭짓점(TL,TR,BR,BL)을 반환."""
    rng = np.random.default_rng(seed)
    w, h = size
    f = f35 / 43.2666 * np.hypot(w, h)
    slide = make_slide(aspect, theme, rng)
    sh, sw = slide.shape[:2]
    a, b = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    z = f * aspect / (fill * w)                       # 스크린 폭이 사진 폭의 fill 배

    def project(hw, hh):
        p = np.array([[-hw, -hh, 0], [hw, -hh, 0], [hw, hh, 0], [-hw, hh, 0]], float)
        p = p @ (rx @ ry).T + [0, 0, z]
        return (p[:, :2] / p[:, 2:] * f + [w / 2, h / 2]).astype(np.float32)

    photo = np.full((h, w, 3), WALLS[wall], np.uint8)
    for x in range(0, w, 60):                         # 벽면 세로 무늬
        photo[:, x:x + 3] = (photo[:, x:x + 3] * 0.8).astype(np.uint8)
    bezel = project(aspect / 2 + 0.02, 0.52)
    cv2.fillConvexPoly(photo, bezel.astype(np.int32), (12, 12, 12), cv2.LINE_AA)
    quad = project(aspect / 2, 0.5)
    src = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float32)
    H = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(slide, H, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), H, (w, h))
    photo[mask > 127] = warped[mask > 127]
    cv2.circle(photo, (int(w * 0.8), h), h // 9, (18, 20, 24), -1)   # 앞자리 머리
    noise = rng.normal(0, 4, photo.shape)
    photo = np.clip(cv2.GaussianBlur(photo, (0, 0), 1.0) + noise, 0, 255).astype(np.uint8)
    return photo, quad
