"""강의실 사진에서 프로젝터/디스플레이 화면만 찾아 정면으로 펴는 도구.

흐름
 1. 사진 로드(EXIF 회전 적용) → 긴 변 1600px 축소본으로 검출
 2. 슬라이드 배경색과 비슷한 가장 큰 영역의 볼록껍질로 대략적인 사각형 추정
 3. 사각형 근처의 선분(LSD ∪ Canny+HoughLinesP)에 변마다 RANSAC 직선을 맞춰 정밀화
    (배경색 영역을 못 찾으면 선분만으로 사각형을 탐색)
 4. 카메라 초점거리와 꼭짓점으로 화면의 실제 가로세로비를 추정해 표준 비율로 스냅
 5. 원본 해상도에서 호모그래피로 정면 화면으로 펴기
"""
import argparse
import itertools
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DET = 1600          # 검출용 긴 변 크기
K = 6               # 변당 후보 직선 수
COMMON_ASPECTS = (4 / 3, 16 / 10, 16 / 9, 21 / 9)


# ---------------------------------------------------------------- 로드
def load(path):
    """(BGR 이미지, 35mm 환산 초점거리 또는 None)"""
    with Image.open(path) as im:
        f35 = im.getexif().get_ifd(0x8769).get(0xA405)      # FocalLengthIn35mmFilm
        im = ImageOps.exif_transpose(im).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR), (float(f35) if f35 else None)


# ---------------------------------------------------------------- 선분 검출
def detect_segments(gray):
    h, w = gray.shape
    min_len = 0.04 * min(h, w)
    parts = []
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(cv2.GaussianBlur(gray, (3, 3), 0))[0]
    if lines is not None:
        parts.append(np.asarray(lines, np.float32).reshape(-1, 4))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    hl = cv2.HoughLinesP(edges, 1, np.pi / 360, 80,
                         minLineLength=int(min_len * 2), maxLineGap=12)
    if hl is not None:
        parts.append(np.asarray(hl, np.float32).reshape(-1, 4))
    if not parts:
        return np.zeros((0, 4), np.float32)
    segs = np.vstack(parts)
    ln = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[ln >= min_len]


# ---------------------------------------------------------------- 직선 유틸
def seg_angle(s):
    return np.degrees(np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0])) % 180


def line_from_points(p, wts):
    """가중 TLS 직선 (a,b,c): ax+by+c=0, (a,b) 단위벡터."""
    m = np.average(p, axis=0, weights=wts)
    q = (p - m) * np.sqrt(wts)[:, None]
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ m])


def dist_to_line(line, pts):
    return np.abs(pts @ line[:2] + line[2])


def ransac_lines(segs, rng, iters=400, tol=5.0, ang_tol=4.0, k=K):
    """segs: (N,4). 길이 가중 RANSAC으로 서로 다른 직선 후보 k개."""
    if len(segs) < 1:
        return []
    ln = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    ang = seg_angle(segs)
    p1, p2 = segs[:, :2], segs[:, 2:]
    prob = ln / ln.sum()
    alive = np.ones(len(segs), bool)
    found = []
    for _ in range(k):
        idx_pool = np.flatnonzero(alive)
        if len(idx_pool) == 0:
            break
        pr = prob[idx_pool] / prob[idx_pool].sum()
        best = (0, None)
        for i in rng.choice(idx_pool, size=min(iters, len(idx_pool) * 3), p=pr):
            # 가설: 선분 i 하나가 정의하는 직선
            d = p2[i] - p1[i]
            n = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
            hyp = np.array([n[0], n[1], -n @ p1[i]])
            da = np.abs((ang - ang[i] + 90) % 180 - 90)
            m = alive & (da < ang_tol) & \
                (dist_to_line(hyp, p1) < tol) & (dist_to_line(hyp, p2) < tol)
            sup = ln[m].sum()
            if sup > best[0]:
                best = (sup, m)
        if best[1] is None:
            break
        m = best[1]
        pts = np.vstack([p1[m], p2[m]])
        w = np.concatenate([ln[m], ln[m]])
        line = line_from_points(pts, w)
        # 재산출 inlier로 한 번 더 정련
        m2 = alive & (dist_to_line(line, p1) < tol) & (dist_to_line(line, p2) < tol)
        if m2.sum() >= 2:
            pts = np.vstack([p1[m2], p2[m2]])
            w = np.concatenate([ln[m2], ln[m2]])
            line = line_from_points(pts, w)
            m = m2
        found.append((best[0], line, segs[m]))
        alive &= ~(m | (dist_to_line(line, p1) < tol * 2) & (dist_to_line(line, p2) < tol * 2))
    return found


# ---------------------------------------------------------------- 후보 점수
def screen_reference_color(lab):
    """중앙부에서 가장 흔한 색(=슬라이드 배경) 근사."""
    h, w = lab.shape[:2]
    c = lab[h // 4: 3 * h // 4, w // 4: 3 * w // 4].reshape(-1, 3)
    return np.median(c, axis=0)


def line_contrast(line, extent, lab, ref, center, n=60, offsets=(6, 10, 16)):
    """직선 위 n개 샘플에서 안쪽/바깥쪽 띠의 기준색 거리 차.
    안쪽 = 이미지 중심 쪽. (바깥거리 - 안쪽거리) 평균이 클수록 '화면 경계'."""
    h, w = lab.shape[:2]
    a, b, c = line
    nvec = np.array([a, b])
    if nvec @ center + c < 0:          # 법선이 중심 쪽을 향하게
        nvec, c = -nvec, -c
    # 직선 위 점: extent(선분 inlier 끝점들)의 범위 내 샘플
    d = np.array([-nvec[1], nvec[0]])
    t = extent @ d
    ts = np.linspace(t.min(), t.max(), n)
    base = -c * nvec
    pts = base[None] + ts[:, None] * d[None]
    sc = []
    for off in offsets:
        pin = pts + nvec * off
        pout = pts - nvec * off
        ok = (pin[:, 0] >= 0) & (pin[:, 0] < w) & (pin[:, 1] >= 0) & (pin[:, 1] < h) & \
             (pout[:, 0] >= 0) & (pout[:, 0] < w) & (pout[:, 1] >= 0) & (pout[:, 1] < h)
        if ok.sum() < n // 3:
            return -1.0
        cin = lab[pin[ok, 1].astype(int), pin[ok, 0].astype(int)]
        cout = lab[pout[ok, 1].astype(int), pout[ok, 0].astype(int)]
        din = np.linalg.norm(cin - ref, axis=1)
        dout = np.linalg.norm(cout - ref, axis=1)
        # 슬라이드 글자/그림으로 인한 이상치에 강하도록 중앙값
        sc.append(np.median(dout) - np.median(din))
    return float(np.mean(sc))


# ---------------------------------------------------------------- 사각형 조합
def intersect(l1, l2):
    A = np.array([l1[:2], l2[:2]])
    bb = -np.array([l1[2], l2[2]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, bb)


def quad_from(top, bot, left, right):
    tl, tr = intersect(top, left), intersect(top, right)
    bl, br = intersect(bot, left), intersect(bot, right)
    if any(p is None for p in (tl, tr, bl, br)):
        return None
    return np.array([tl, tr, br, bl], np.float32)


def is_convex(q):
    s = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        u, v = b - a, c - b
        s.append(u[0] * v[1] - u[1] * v[0])
    return all(x > 0 for x in s) or all(x < 0 for x in s)


def quad_ok(q, w, h):
    if q is None or not is_convex(q):
        return False
    area = cv2.contourArea(q)
    if area < 0.10 * w * h or area > 1.5 * w * h:
        return False
    if (q < -0.25 * max(w, h)).any() or (q > 1.25 * max(w, h)).any():
        return False
    tw = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    th = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    asp = tw / max(th, 1)
    return 1.2 < asp < 2.6     # 16:9=1.78, 16:10=1.6, 4:3=1.33 포함


def find_screen_scored(small, rng):
    """배경색 마스크를 못 만들 때 쓰는 선분 기반 대체 경로."""
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = gray.shape
    center = np.array([w / 2, h / 2])
    ref = screen_reference_color(lab)

    segs = detect_segments(gray)
    if len(segs) < 8:
        return None
    ang = seg_angle(segs)
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    horiz = (ang < 25) | (ang > 155)
    vert = np.abs(ang - 90) < 25

    groups = {
        "top": segs[horiz & (mid[:, 1] < h / 2)],
        "bot": segs[horiz & (mid[:, 1] >= h / 2)],
        "left": segs[vert & (mid[:, 0] < w / 2)],
        "right": segs[vert & (mid[:, 0] >= w / 2)],
    }
    cands = {}
    for k, g in groups.items():
        cs = []
        for sup, line, inl in ransac_lines(g, rng):
            ext = np.vstack([inl[:, :2], inl[:, 2:]])
            con = line_contrast(line, ext, lab, ref, center)
            # 길이 지지(이미지 크기 대비) × 경계 대비. 대비<=0이면 탈락 수준.
            score = (sup / max(w, h)) * max(con, 0.0)
            cs.append((score, line, sup, con))
        cands[k] = cs
        if not cs:
            return None

    best, bq = -1, None
    for t, b, l, r in itertools.product(cands["top"], cands["bot"], cands["left"], cands["right"]):
        q = quad_from(t[1], b[1], l[1], r[1])
        if not quad_ok(q, w, h):
            continue
        sc = t[0] + b[0] + l[0] + r[0]
        if sc > best:
            best, bq = sc, q
    if bq is None:
        return None
    return order_quad(bq)


# ---------------------------------------------------------------- 마스크 사전정보 + 선분 RANSAC
def screen_mask(small, thr=14, within=None):
    """슬라이드 배경색(중앙부 중앙값)과 가까운 가장 큰 영역 → 구멍 메운 마스크.
    within: 이 영역 안에서만 검색(2차 완화 패스용)."""
    sc = max(small.shape[:2]) / 1000.0
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 3 * sc), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    ref = np.median(lab[h // 4: 3 * h // 4, w // 4: 3 * w // 4].reshape(-1, 3), axis=0)
    m = (np.linalg.norm(lab - ref, axis=2) < thr).astype(np.uint8)
    if within is not None:
        m &= within
    k1 = int(21 * sc) | 1
    k2 = int(9 * sc) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k1, k1), np.uint8))   # 글자 구멍 메우기
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k2, k2), np.uint8))    # 가는 돌기 제거
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = (lb == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    if m.sum() < 0.10 * h * w:
        return None
    return m


def hull_quad(mask):
    """마스크 볼록껍질의 변들을 상/하/좌/우로 묶어 길이 가중 직선 4개를 맞추고 교점을 꼭짓점으로.
    (approxPolyDP는 모서리가 깎인 껍질에서 엉뚱한 꼭짓점을 고르기 쉬움)"""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    poly = cv2.approxPolyDP(hull, 0.002 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32)
    c = poly.mean(0)
    groups = {"top": [], "bot": [], "left": [], "right": []}
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        d = b - a
        L = np.linalg.norm(d)
        if L < 1:
            continue
        ang = np.degrees(np.arctan2(d[1], d[0])) % 180
        mid = (a + b) / 2
        if ang < 30 or ang > 150:                 # 거의 수평
            groups["top" if mid[1] < c[1] else "bot"].append((a, b, L))
        elif abs(ang - 90) < 30:                  # 거의 수직
            groups["left" if mid[0] < c[0] else "right"].append((a, b, L))
    lines = {}
    for k, g in groups.items():
        if not g:
            return _approx_quad(hull), hull
        pts = np.array([[a, b] for a, b, _ in g]).reshape(-1, 2)
        w = np.repeat([L for _, _, L in g], 2).astype(np.float64)
        lines[k] = line_from_points(pts, w)
    q = quad_from(lines["top"], lines["bot"], lines["left"], lines["right"])
    if q is None or not is_convex(q):
        return _approx_quad(hull), hull
    return q, hull


def _approx_quad(hull):
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.005, 0.08, 40):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def quad_side_score(q, lab, ref, center, n=80):
    """4변 각각의 (바깥색-기준색 거리) - (안쪽색-기준색 거리) 중앙값을 구해 가장 약한 변의 값을 반환."""
    h, w = lab.shape[:2]
    scores = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 1:
            return -1.0
        t = d / L
        nvec = np.array([-t[1], t[0]])
        if nvec @ (center - (a + b) / 2) < 0:
            nvec = -nvec                           # 안쪽을 향하게
        pts = a[None] + np.linspace(0.1, 0.9, n)[:, None] * d[None]
        sc = []
        for oi, oo in ((6, 6), (10, 10), (14, 14)):
            pin, pout = pts + nvec * oi, pts - nvec * oo
            ok = ((pin >= 0) & (pin < [w, h]) & (pout >= 0) & (pout < [w, h])).all(1)
            if ok.sum() < n // 4:
                continue
            ci = lab[pin[ok, 1].astype(int), pin[ok, 0].astype(int)]
            co = lab[pout[ok, 1].astype(int), pout[ok, 0].astype(int)]
            sc.append(np.median(np.linalg.norm(co - ref, axis=1)) - np.median(np.linalg.norm(ci - ref, axis=1)))
        scores.append(np.mean(sc) if sc else -1.0)
    return float(min(scores))


def pick_inner_edge(cand, a, b, lab, ref, center, min_contrast=5.0):
    """베젤의 안/바깥 테두리가 모두 후보일 때 '화면색 → 다른 색'으로 바뀌는 가장 안쪽 직선을 고른다.
    (어두운 슬라이드는 검은 베젤과 색이 비슷해 바깥 테두리를 고르기 쉬움)"""
    ends = np.vstack([a + 0.1 * (b - a), a + 0.9 * (b - a)])
    mid = (a + b) / 2
    good = [c[1] for c in cand
            if line_contrast(c[1], ends, lab, ref, center, offsets=(4, 6, 8)) > min_contrast]
    if not good:
        return cand[0][1]

    def inward(line):
        side = np.sign(line[:2] @ center + line[2]) or 1.0
        return -side * (line[:2] @ mid + line[2])     # 클수록 중심에 가까움
    return max(good, key=inward)


def find_screen(img):
    """사진에서 스크린의 네 꼭짓점(TL,TR,BR,BL, 원본 좌표)을 찾는다. 실패하면 None."""
    h0, w0 = img.shape[:2]
    s = DET / max(h0, w0)
    small = cv2.resize(img, (int(w0 * s), int(h0 * s)),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    quad = _find_in_small(small, np.random.default_rng(0))   # 사진마다 같은 시드 → 재현 가능
    return None if quad is None else quad / s


def _find_in_small(small, rng):
    h, w = small.shape[:2]
    mask = screen_mask(small)
    if mask is None:
        return find_screen_scored(small, rng)
    q0, hull = hull_quad(mask)
    # 다단계 임계값: 1차 껍질을 키운 영역 안에서 임계값을 단계적으로 완화(비네팅·과노출로 빠진 모서리 복구)하고,
    # '안쪽=화면색 / 바깥=다른 색' 대비가 4변 모두에서 가장 뚜렷한 사각형을 채택
    lab_s = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = screen_reference_color(lab_s)
    center = np.array([w / 2, h / 2])
    grow = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(grow, hull.astype(np.int32), 1)
    gk = int(0.08 * max(h, w)) | 1
    grow = cv2.dilate(grow, np.ones((gk, gk), np.uint8))
    cands = [(quad_side_score(order_quad(q0), lab_s, ref, center), q0, hull)]
    for thr in (24, 34, 46):
        m2 = screen_mask(small, thr=thr, within=grow)
        if m2 is None:
            continue
        qq, hh = hull_quad(m2)
        cands.append((quad_side_score(order_quad(qq), lab_s, ref, center), qq, hh))
    # 점수가 최고점의 90% 이상인 후보 중 가장 '작은' 임계값 = 가장 보수적인 껍질
    best = max(c[0] for c in cands)
    q0, hull = next((c[1], c[2]) for c in cands if c[0] >= best - 0.1 * abs(best))
    q0 = order_quad(q0)
    diag = np.hypot(h, w)

    # 1) 마스크 경계(껍질) 근처 선분만 사용 — 베젤 바깥 테두리/글줄/머리 선분 배제
    band = np.zeros((h, w), np.uint8)
    cv2.polylines(band, [q0.astype(np.int32)], True, 255, 2)
    dist = cv2.distanceTransform(255 - band, cv2.DIST_L2, 3)
    BAND = 0.012 * diag
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    segs = detect_segments(gray)
    ang = seg_angle(segs) if len(segs) else np.zeros(0)

    def near(pt):
        x = np.clip(pt[:, 0].astype(int), 0, w - 1)
        y = np.clip(pt[:, 1].astype(int), 0, h - 1)
        return dist[y, x]

    keep = (near(segs[:, :2]) < BAND) & (near(segs[:, 2:]) < BAND) if len(segs) else np.zeros(0, bool)
    segs, ang = segs[keep], ang[keep]

    # 2) 변별 배정 후 RANSAC
    sides = [(q0[i], q0[(i + 1) % 4]) for i in range(4)]   # top, right, bottom, left (TL,TR,BR,BL 순)
    lines = []
    for (a, b) in sides:
        d = b - a
        sang = np.degrees(np.arctan2(d[1], d[0])) % 180
        nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        ln0 = np.array([nrm[0], nrm[1], -nrm @ a])
        da = np.abs((ang - sang + 90) % 180 - 90) if len(segs) else np.zeros(0)
        sel = (da < 8) & (dist_to_line(ln0, segs[:, :2]) < BAND) & (dist_to_line(ln0, segs[:, 2:]) < BAND) \
            if len(segs) else np.zeros(0, bool)
        cand = ransac_lines(segs[sel], rng, iters=300, tol=3.0, ang_tol=3.0, k=4) if sel.any() else []
        # 지지 길이가 변 길이의 25% 이상인 직선만 신뢰, 없으면 마스크 껍질 변 사용
        cand = [c for c in cand if c[0] > 0.25 * np.linalg.norm(d)]
        lines.append(pick_inner_edge(cand, a, b, lab_s, ref, center) if cand else ln0)
    q = quad_from(lines[0], lines[2], lines[3], lines[1])
    ok = q is not None and quad_ok(q, w, h)
    if ok:
        # 마스크 껍질 사각형에서 크게 벗어나면 신뢰하지 않음
        ok = np.linalg.norm(order_quad(q) - q0, axis=1).max() < 0.05 * diag
    return order_quad(q) if ok else q0


# ---------------------------------------------------------------- 펴기
def order_quad(q):
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    i = np.argmin(q.sum(1))      # TL: x+y 최소
    q = np.roll(q, -i, axis=0)
    # 시계 방향(TL,TR,BR,BL)이 되도록
    u, v = q[1] - q[0], q[3] - q[0]
    if u[0] * v[1] - u[1] * v[0] < 0:
        q = q[[0, 3, 2, 1]]
    return q.astype(np.float32)


def estimate_aspect(quad, shape, f35=None):
    """원근 왜곡을 고려한 화면의 실제 가로세로비.
    초점거리는 EXIF → 꼭짓점의 직교 조건 → 일반적인 값 순으로 얻는다."""
    h, w = shape[:2]
    q = (quad - [w / 2, h / 2]).astype(np.float32)          # 주점 = 사진 중심으로 가정
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H = cv2.getPerspectiveTransform(unit, q)
    h1, h2 = H[:, 0], H[:, 1]
    f = 1.2 * max(w, h)
    if f35:
        f = f35 / 43.2666 * np.hypot(w, h)
    elif abs(h1[2] * h2[2]) > 1e-3:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2])
        if (0.5 * max(w, h)) ** 2 < f2 < (4 * max(w, h)) ** 2:
            f = np.sqrt(f2)
    k = np.array([1 / f, 1 / f, 1])
    return float(np.linalg.norm(k * h1) / np.linalg.norm(k * h2))


def snap_aspect(asp, tol=0.07):
    """표준 비율과 tol 이내면 그 비율로, 아니면 측정값 그대로."""
    best = min(COMMON_ASPECTS, key=lambda r: abs(np.log(asp / r)))
    return best if abs(np.log(asp / best)) < tol else asp


def rectify(img, quad, aspect, height=1080, shrink=0.004):
    c = quad.mean(0)
    quad = (c + (quad - c) * (1 - shrink)).astype(np.float32)   # 베젤 잔여분 제거용 미세 안쪽 크롭
    W, H = int(round(height * aspect)), height
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC), quad


# ---------------------------------------------------------------- 파일 처리
def save(path, bgr, q=95):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(path, quality=q)


def collect(inputs, exclude=()):
    """입력(파일/폴더)들을 (원본, 확장자 없는 상대 출력 경로) 목록으로. 출력 폴더는 검색에서 제외."""
    exclude = [Path(e).resolve() for e in exclude]
    found, seen, used = [], set(), set()
    for root in map(Path, inputs):
        if root.is_dir():
            files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
            prefix = Path(root.resolve().name) if len(inputs) > 1 else Path()
            items = [(p, prefix / p.relative_to(root)) for p in files]
        elif root.is_file():
            items = [(root, Path(root.name))]
        else:
            raise FileNotFoundError(f"입력을 찾을 수 없습니다: {root}")
        for p, rel in items:
            full = p.resolve()
            if full in seen or any(full.is_relative_to(e) for e in exclude):
                continue
            seen.add(full)
            # IMG_1.HEIC / IMG_1.JPG 처럼 이름이 겹치면 서로 덮어쓰지 않게 구분
            base, n = rel.with_suffix(""), 2
            if str(base).lower() in used:
                base = rel.with_name(f"{rel.stem}_{rel.suffix[1:].lower()}")
            stem = base.name
            while str(base).lower() in used:
                base, n = base.with_name(f"{stem}_{n}"), n + 1
            used.add(str(base).lower())
            found.append((p, base))
    return found


def process(task):
    src, base, opt = task
    try:
        img, f35 = load(src)
        quad = find_screen(img)
        if quad is not None:
            asp = opt.aspect
            if asp in ("auto", "measured"):
                asp = estimate_aspect(quad, img.shape, f35)
                if opt.aspect == "auto":
                    asp = snap_aspect(asp)
            warped, quad = rectify(img, quad, asp, opt.height, opt.shrink)
            save(opt.out / f"{base}.{opt.format}", warped, opt.quality)
        if opt.debug:
            s = min(1.0, DET / max(img.shape[:2]))
            dbg = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if quad is None:
                cv2.putText(dbg, "FAIL", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            else:
                cv2.polylines(dbg, [(quad * s).astype(np.int32)], True, (0, 255, 0), 3)
            save(opt.debug / f"{base}.jpg", dbg, 80)
        return src, quad is not None, "" if quad is not None else "화면을 찾지 못함"
    except Exception as e:  # noqa: BLE001 - 한 장의 오류로 전체가 멈추지 않게
        return src, False, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- CLI
def parse_aspect(s):
    if s in ("auto", "measured"):
        return s
    try:
        a, _, b = s.partition(":")
        v = float(a) / float(b or 1)
    except (ValueError, ZeroDivisionError):
        v = 0
    if not 0.2 < v < 5:
        raise argparse.ArgumentTypeError("auto, measured, 또는 16:9 같은 비율이어야 합니다")
    return v


def positive_int(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("1 이상의 정수여야 합니다")
    return v


def build_parser():
    ap = argparse.ArgumentParser(
        prog="extract-screen", description="강의실 사진에서 스크린만 찾아 정면으로 펴서 저장합니다.")
    ap.add_argument("inputs", nargs="+", type=Path, metavar="입력", help="사진 파일 또는 폴더(하위 폴더 포함)")
    ap.add_argument("-o", "--out", type=Path, default=Path("output"), help="결과 폴더 (기본: output)")
    ap.add_argument("--debug", type=Path, metavar="폴더", help="검출한 테두리를 그린 확인용 이미지를 저장할 폴더")
    ap.add_argument("--aspect", type=parse_aspect, default="auto", metavar="비율",
                    help="auto: 표준 비율 자동 판별(기본), measured: 측정값 그대로, 또는 16:9처럼 직접 지정")
    ap.add_argument("--height", type=positive_int, default=1080, help="결과 세로 픽셀 (기본: 1080)")
    ap.add_argument("--format", choices=("jpg", "png", "webp"), default="jpg", help="결과 형식 (기본: jpg)")
    ap.add_argument("--quality", type=int, default=95, help="jpg/webp 품질 (기본: 95)")
    ap.add_argument("--shrink", type=float, default=0.004, help="가장자리를 안쪽으로 자르는 비율 (기본: 0.004)")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N장만 처리 (0=전부)")
    ap.add_argument("--step", type=positive_int, default=1, help="N장마다 1장만 처리")
    ap.add_argument("--jobs", type=positive_int, default=min(4, os.cpu_count() or 1), help="동시 처리 수")
    return ap


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):      # cp949 콘솔/파이프에서도 파일명 출력이 죽지 않게
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = build_parser()
    opt = ap.parse_args(argv)
    try:
        items = collect(opt.inputs, [d for d in (opt.out, opt.debug) if d and not any(
            Path(i).resolve().is_relative_to(d.resolve()) for i in opt.inputs)])
    except FileNotFoundError as e:
        ap.error(str(e))
    items = items[::opt.step]
    if opt.limit > 0:
        items = items[:opt.limit]
    if not items:
        ap.error("처리할 사진이 없습니다. 지원 형식: " + " ".join(sorted(EXTS)))

    # 결과가 원본 사진을 덮어쓰는 설정은 시작 전에 막는다
    sources = {p.resolve() for p, _ in items}
    targets = [opt.out / f"{b}.{opt.format}" for _, b in items]
    targets += [opt.debug / f"{b}.jpg" for _, b in items] if opt.debug else []
    if any(t.resolve() in sources for t in targets):
        ap.error("결과가 원본 사진을 덮어쓰게 됩니다. --out/--debug를 다른 폴더로 지정하세요.")
    if len(set(targets)) != len(targets):
        ap.error("--out과 --debug는 서로 다른 폴더여야 합니다.")

    failed = []
    with Pool(min(opt.jobs, len(items))) as pool:
        for i, (src, good, msg) in enumerate(pool.imap(process, [(p, b, opt) for p, b in items]), 1):
            print(f"[{i}/{len(items)}] {'OK  ' if good else 'FAIL'} {src}{' - ' + msg if msg else ''}", flush=True)
            if not good:
                failed.append(src)
    print(f"완료: {len(items) - len(failed)}/{len(items)} 성공 → {opt.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
