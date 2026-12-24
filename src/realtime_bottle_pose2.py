"""
Video Pose Estimation — Professional Edition
Detection + Proximity Ranking + 3D Localization
Large fonts, clean layout, inch-perfect spacing.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import os
import sys
import argparse
from collections import deque
from datetime import datetime

# =============================================================================
#  CONFIGURATION # Even bigger window
#  python src/realtime_bottle_pose2.py --video "path/to/video.mp4" --det_model "weights/best.pt" --max_w 1920 --max_h 1080
# =============================================================================

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT    = os.path.dirname(SCRIPT_DIR)
DET_MODEL_PATH  = os.path.join(PROJECT_ROOT, "weights", "best.pt")
OUTPUT_DIR      = os.path.join(PROJECT_ROOT, "outputs", "video_demo")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DISPLAY_MAX_W   = 1920
DISPLAY_MAX_H   = 1080

CONF_THRESHOLD  = 0.35
CONF_STEP       = 0.05
CONF_MIN        = 0.10
CONF_MAX        = 0.90

DEFAULT_FX      = 615.0
DEFAULT_FY      = 615.0

FONT            = cv2.FONT_HERSHEY_DUPLEX     # sharper than SIMPLEX
FONT_MONO       = cv2.FONT_HERSHEY_PLAIN

# ── Palette ──────────────────────────────────────────────────────────────────
BG              = (18,  20,  26)
PANEL           = (28,  32,  42)
BORDER          = (55,  60,  80)
TEXT_PRIMARY    = (235, 238, 248)
TEXT_DIM        = (130, 138, 165)
ACCENT          = (0,   210, 255)
ACCENT2         = (120, 80,  255)

# Proximity palette  (BGR)
P_VERY_CLOSE    = (50,  255, 110)   # vivid green
P_CLOSE         = (30,  240, 200)   # teal
P_MEDIUM        = (0,   200, 255)   # sky blue
P_FAR           = (0,   140, 255)   # orange-blue
P_VERY_FAR      = (0,   70,  255)   # red-orange

# ── Object physical props ────────────────────────────────────────────────────
CYLINDER_PROPS_BY_NAME = {
    '7up_can':       {'radius': 0.033, 'height': 0.122, 'color': (50,  220, 50)},
    'beer_can':      {'radius': 0.033, 'height': 0.122, 'color': (200, 150, 0)},
    'coke_bottle':   {'radius': 0.033, 'height': 0.240, 'color': (0,   0,   230)},
    'coke_can':      {'radius': 0.033, 'height': 0.122, 'color': (0,   0,   230)},
    'fanta_bottle':  {'radius': 0.033, 'height': 0.240, 'color': (0,   165, 255)},
    'fanta_can':     {'radius': 0.033, 'height': 0.122, 'color': (0,   165, 255)},
    'juice_can':     {'radius': 0.033, 'height': 0.122, 'color': (0,   200, 255)},
    'milk_can':      {'radius': 0.033, 'height': 0.122, 'color': (230, 230, 230)},
    'mirinda_can':   {'radius': 0.033, 'height': 0.122, 'color': (0,   100, 255)},
    'pepsi_bottle':  {'radius': 0.033, 'height': 0.240, 'color': (220, 50,  50)},
    'pepsi_can':     {'radius': 0.033, 'height': 0.122, 'color': (220, 50,  50)},
    'redbull_can':   {'radius': 0.027, 'height': 0.134, 'color': (200, 80,  0)},
    'sprite_bottle': {'radius': 0.033, 'height': 0.240, 'color': (50,  220, 50)},
    'sprite_can':    {'radius': 0.033, 'height': 0.122, 'color': (50,  220, 50)},
    'tea_bottle':    {'radius': 0.030, 'height': 0.200, 'color': (80,  140, 180)},
    'tea_can':       {'radius': 0.033, 'height': 0.122, 'color': (80,  140, 180)},
    'water_bottle':  {'radius': 0.033, 'height': 0.220, 'color': (255, 200, 100)},
    'bottle':        {'radius': 0.035, 'height': 0.220, 'color': (255, 150, 50)},
    'cup':           {'radius': 0.040, 'height': 0.100, 'color': (0,   220, 120)},
    'bowl':          {'radius': 0.060, 'height': 0.080, 'color': (0,   180, 255)},
}
DEFAULT_PROPS = {'radius': 0.033, 'height': 0.15, 'color': (180, 180, 180), 'name': 'object'}


# =============================================================================
#  HELPERS
# =============================================================================

def _norm(name):
    return name.strip().lower().replace(' ', '_').replace('-', '_')


def build_class_map_from_model(model):
    class_map = {}
    if not hasattr(model, 'names') or not model.names:
        return class_map
    print('\n   Detection classes:')
    for cid, cname in model.names.items():
        cn = _norm(cname)
        props = None
        if cn in CYLINDER_PROPS_BY_NAME:
            props = CYLINDER_PROPS_BY_NAME[cn]
        else:
            for key in CYLINDER_PROPS_BY_NAME:
                if cn in key or key in cn:
                    props = CYLINDER_PROPS_BY_NAME[key]; cn = key; break
        p = (props.copy() if props else DEFAULT_PROPS.copy())
        p['name'] = cn
        class_map[int(cid)] = p
        print(f'     ID {int(cid):>2d} → {cn}')
    return class_map


def estimate_depth(bbox_w, bbox_h, known_h, fy):
    d = max(bbox_w, bbox_h)
    if d <= 0: return 1.0
    return float(np.clip((known_h * fy) / d, 0.15, 5.0))


def estimate_3d(u, v, depth, K):
    X = (u - K[0,2]) * depth / K[0,0]
    Y = (v - K[1,2]) * depth / K[1,1]
    return np.array([X, Y, depth])


def prox_info(depth):
    if depth <= 0.30: return 'VERY CLOSE', P_VERY_CLOSE
    if depth <= 0.60: return 'CLOSE',      P_CLOSE
    if depth <= 1.00: return 'MEDIUM',     P_MEDIUM
    if depth <= 2.00: return 'FAR',        P_FAR
    return 'VERY FAR', P_VERY_FAR


def text_size(text, scale, thick):
    (w, h), bl = cv2.getTextSize(text, FONT, scale, thick)
    return w, h, bl


# =============================================================================
#  LOW-LEVEL DRAW UTILITIES
# =============================================================================

def filled_rect(img, pt1, pt2, color, alpha=0.82, radius=0):
    """
    Alpha-blended filled rectangle — ROI-only blend for speed.
    Copies only the tiny sub-region instead of the full frame,
    making it ~100x cheaper per call on large displays.
    """
    h_img, w_img = img.shape[:2]
    x1 = max(0, int(pt1[0]));  y1 = max(0, int(pt1[1]))
    x2 = min(w_img, int(pt2[0])); y2 = min(h_img, int(pt2[1]))
    if x2 <= x1 or y2 <= y1: return
    r = max(0, min(radius, (x2-x1)//3, (y2-y1)//3))
    if alpha >= 0.99:
        # Solid — no blending needed at all
        if r > 0:
            cv2.rectangle(img, (x1+r, y1), (x2-r, y2), color, -1)
            cv2.rectangle(img, (x1, y1+r), (x2, y2-r), color, -1)
            for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
                cv2.circle(img, (cx,cy), r, color, -1)
        else:
            cv2.rectangle(img, (x1,y1), (x2,y2), color, -1)
        return
    # ROI-only alpha blend
    roi = img[y1:y2, x1:x2]
    ov  = roi.copy()
    lw, lh = ov.shape[1], ov.shape[0]
    if r > 0:
        cv2.rectangle(ov, (r, 0),  (lw-r, lh), color, -1)
        cv2.rectangle(ov, (0, r),  (lw, lh-r), color, -1)
        for cx, cy in [(r,r),(lw-r,r),(r,lh-r),(lw-r,lh-r)]:
            cv2.circle(ov, (cx,cy), r, color, -1)
    else:
        ov[:] = color
    cv2.addWeighted(ov, alpha, roi, 1-alpha, 0, img[y1:y2, x1:x2])


def stroke_rect(img, pt1, pt2, color, thick=1, radius=8):
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    r = max(0, min(radius, (x2-x1)//4, (y2-y1)//4))
    cv2.line(img, (x1+r,y1),(x2-r,y1), color, thick, cv2.LINE_AA)
    cv2.line(img, (x1+r,y2),(x2-r,y2), color, thick, cv2.LINE_AA)
    cv2.line(img, (x1,y1+r),(x1,y2-r), color, thick, cv2.LINE_AA)
    cv2.line(img, (x2,y1+r),(x2,y2-r), color, thick, cv2.LINE_AA)
    if r > 0:
        cv2.ellipse(img,(x1+r,y1+r),(r,r),180,0,90,color,thick,cv2.LINE_AA)
        cv2.ellipse(img,(x2-r,y1+r),(r,r),270,0,90,color,thick,cv2.LINE_AA)
        cv2.ellipse(img,(x1+r,y2-r),(r,r), 90,0,90,color,thick,cv2.LINE_AA)
        cv2.ellipse(img,(x2-r,y2-r),(r,r),  0,0,90,color,thick,cv2.LINE_AA)


def shadow_text(img, text, org, scale, color, thick=2):
    """Draw text with drop shadow for max legibility."""
    x, y = int(org[0]), int(org[1])
    cv2.putText(img, text, (x+2, y+2), FONT, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y),     FONT, scale, color,   thick,   cv2.LINE_AA)


def label_box(img, lines, anchor_x, anchor_y, bg=PANEL, alpha=0.90, radius=10,
              border_color=None, pad_x=14, pad_y=10):
    """
    Draw a multi-line label box.
    lines = list of (text, scale, color, thickness)
    Returns (box_x1, box_y1, box_x2, box_y2).
    """
    line_metrics = [(text_size(t, s, k), t, s, c, k) for t, s, c, k in lines]
    box_w = max(m[0][0] for m in line_metrics) + pad_x*2
    total_h = sum(m[0][1] + pad_y//2 for m in line_metrics) + pad_y
    bx1, by1 = anchor_x, anchor_y
    bx2, by2 = bx1 + box_w, by1 + total_h
    filled_rect(img, (bx1,by1), (bx2,by2), bg, alpha, radius)
    if border_color:
        stroke_rect(img, (bx1,by1), (bx2,by2), border_color, 1, radius)
    cy = by1 + pad_y
    for (w, h, _), text, scale, color, thick in line_metrics:
        shadow_text(img, text, (bx1+pad_x, cy+h), scale, color, thick)
        cy += h + pad_y//2
    return bx1, by1, bx2, by2


# =============================================================================
#  DETECTION BOX DRAWING
# =============================================================================

def draw_detection_box(frame, bbox, color, thickness=3):
    """
    Corner-bracket style box — clean and tactical.
    Uses a thin rectangle backbone + thick L-corner accents.
    """
    x1, y1, x2, y2 = bbox
    w, h = x2-x1, y2-y1
    arm = max(24, min(52, w//4, h//4))

    # Thin backbone
    cv2.rectangle(frame, (x1,y1), (x2,y2), (*color[:3],), 1, cv2.LINE_AA)

    # Corner arms — thick
    pts = [
        # TL
        ((x1, y1), (x1+arm, y1)), ((x1, y1), (x1, y1+arm)),
        # TR
        ((x2, y1), (x2-arm, y1)), ((x2, y1), (x2, y1+arm)),
        # BL
        ((x1, y2), (x1+arm, y2)), ((x1, y2), (x1, y2-arm)),
        # BR
        ((x2, y2), (x2-arm, y2)), ((x2, y2), (x2, y2-arm)),
    ]
    for p1, p2 in pts:
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)

    # Glow corner dots
    for cx, cy in [(x1,y1),(x2,y1),(x1,y2),(x2,y2)]:
        cv2.circle(frame, (cx,cy), thickness+1, color, -1, cv2.LINE_AA)


def draw_center_crosshair(frame, cx, cy, color, size=26, inner=9):
    """Precise 3D anchor crosshair at object centre."""
    cv2.circle(frame, (cx,cy), inner+4, (0,0,0), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx,cy), inner+4, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (cx,cy), inner,   color, -1, cv2.LINE_AA)
    cv2.line(frame, (cx-size,cy), (cx-inner-2,cy), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx+inner+2,cy), (cx+size,cy), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx,cy-size), (cx,cy-inner-2), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx,cy+inner+2), (cx,cy+size), color, 2, cv2.LINE_AA)


def draw_rank_badge(frame, x, y, rank, fill_color, r=42):
    """Circular numbered badge — large and crisp."""
    # Shadow
    cv2.circle(frame, (x+3, y+3), r, (0,0,0), -1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), r, fill_color, -1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), r, (255,255,255), 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), r-7, fill_color, 2, cv2.LINE_AA)
    rn = str(rank)
    tw, th, _ = text_size(rn, 1.40, 3)
    cv2.putText(frame, rn, (x-tw//2, y+th//2), FONT, 1.40, (0,0,0), 5, cv2.LINE_AA)
    cv2.putText(frame, rn, (x-tw//2, y+th//2), FONT, 1.40, (255,255,255), 3, cv2.LINE_AA)


# =============================================================================
#  PER-OBJECT OVERLAY
# =============================================================================

def draw_object_overlay(frame, bbox, det, depth, pos, prox_label, prox_col, cyl, rank, n_total):
    x1, y1, x2, y2 = bbox
    name = det['class'].upper().replace('_', ' ')
    conf = det['det_conf']

    # ── label above box ──────────────────────────────────────────────────────
    line1 = f'{name}  {conf*100:.0f}%'
    line2 = f'{depth:.2f} m   {prox_label}'
    l1_scale, l1_thick = 1.40, 3
    l2_scale, l2_thick = 1.15, 2

    w1, h1, _ = text_size(line1, l1_scale, l1_thick)
    w2, h2, _ = text_size(line2, l2_scale, l2_thick)

    pad_x, pad_y = 26, 18
    lw = max(w1, w2) + pad_x*2
    lh = h1 + h2 + pad_y*3 + 10
    lx1 = x1
    ly2 = max(0, y1 - 10)
    ly1 = max(0, ly2 - lh)

    filled_rect(frame, (lx1, ly1), (lx1+lw, ly2), PANEL, 0.90, 12)
    stroke_rect(frame, (lx1, ly1), (lx1+lw, ly2), prox_col, 2, 12)
    shadow_text(frame, line1, (lx1+pad_x, ly1+pad_y+h1), l1_scale, TEXT_PRIMARY, l1_thick)
    shadow_text(frame, line2, (lx1+pad_x, ly1+pad_y+h1+pad_y+h2+6), l2_scale, prox_col, l2_thick)

    # Accent top stripe
    cv2.line(frame, (lx1+10, ly1+3), (lx1+lw-10, ly1+3), prox_col, 5, cv2.LINE_AA)

    # ── 3D coordinates below box ─────────────────────────────────────────────
    coords = f'X {pos[0]:+.3f}   Y {pos[1]:+.3f}   Z {pos[2]:.3f} m'
    cw, ch, _ = text_size(coords, 1.10, 2)
    pad = 20
    cx1, cy1 = x1, y2 + 14
    cx2, cy2 = cx1 + cw + pad*2, cy1 + ch + pad + 10
    filled_rect(frame, (cx1,cy1), (cx2,cy2), BG, 0.85, 10)
    stroke_rect(frame, (cx1,cy1), (cx2,cy2), BORDER, 2, 10)
    shadow_text(frame, coords, (cx1+pad, cy1+pad//2+ch+6), 1.10, ACCENT, 2)

    # ── centre crosshair ─────────────────────────────────────────────────────
    draw_center_crosshair(frame, det['center'][0], det['center'][1], prox_col)

    # ── rank badge (top-left corner of box) ──────────────────────────────────
    badge_r = 42
    badge_col = prox_col
    bx = x1 + badge_r + 6
    by = y1 + badge_r + 6
    draw_rank_badge(frame, bx, by, rank+1, badge_col, badge_r)

    # ── detection box ────────────────────────────────────────────────────────
    draw_detection_box(frame, bbox, cyl['color'], thickness=3)


# =============================================================================
#  SIDEBAR
# =============================================================================

SIDEBAR_W   = 560   # much wider
ROW_H       = 148   # tall rows for big text
HDR_H       = 90
SB_PAD      = 24

def draw_sidebar(frame, results):
    if not results: return
    h, w = frame.shape[:2]
    sorted_r = sorted(results, key=lambda r: r['pose']['depth'])
    n = len(sorted_r)

    max_rows    = max(1, (h - 140 - HDR_H) // ROW_H)
    n_show      = min(n, max_rows)
    panel_h     = HDR_H + n_show*ROW_H + SB_PAD

    px = w - SIDEBAR_W - 14
    py = 104

    # Panel background
    filled_rect(frame, (px, py), (px+SIDEBAR_W, py+panel_h), BG, 0.90, 14)
    stroke_rect(frame, (px, py), (px+SIDEBAR_W, py+panel_h), BORDER, 1, 14)

    # Accent top stripe
    cv2.line(frame, (px+14, py+3), (px+SIDEBAR_W-14, py+3), ACCENT, 3, cv2.LINE_AA)

    # ── Header ───────────────────────────────────────────────────────────────
    title  = 'PROXIMITY RANKING'
    count  = f'{n} object{"s" if n!=1 else ""}'
    tw, th, _ = text_size(title, 1.10, 3)
    shadow_text(frame, title, (px+SB_PAD, py+16+th), 1.10, ACCENT, 3)
    cw, ch, _ = text_size(count, 0.85, 2)
    shadow_text(frame, count, (px+SIDEBAR_W-cw-SB_PAD, py+16+ch), 0.85, TEXT_DIM, 2)
    cv2.line(frame, (px+10, py+HDR_H-6), (px+SIDEBAR_W-10, py+HDR_H-6), BORDER, 2)

    # ── Rows ─────────────────────────────────────────────────────────────────
    ry = py + HDR_H + 6
    for i, res in enumerate(sorted_r[:n_show]):
        det     = res['det']
        pose    = res['pose']
        cyl     = res['cyl_info']
        depth   = pose['depth']
        pos     = pose['position']
        plabel, pcol = prox_info(depth)

        # Row background (alternating shade)
        row_bg = (32, 38, 52) if i % 2 == 0 else BG
        filled_rect(frame, (px+6, ry), (px+SIDEBAR_W-6, ry+ROW_H-4), row_bg, 0.70, 8)

        # Rank badge
        badge_r = 38
        bx = px + SB_PAD + badge_r
        by = ry + ROW_H//2 - 4
        badge_col = (P_VERY_CLOSE if i == 0 else
                     (P_VERY_FAR  if i == n_show-1 and n_show > 1 else pcol))
        draw_rank_badge(frame, bx, by, i+1, badge_col, badge_r)

        # Color swatch strip
        sx = px + SB_PAD + badge_r*2 + 18
        cv2.rectangle(frame, (sx, ry+10), (sx+8, ry+ROW_H-14), cyl['color'], -1)

        # Text columns
        tx = sx + 18

        # Line 1 — class name + confidence
        name   = det['class'].upper().replace('_', ' ')
        conf_s = f"{det['det_conf']*100:.0f}%"
        shadow_text(frame, name,   (tx, ry+36),    1.00, cyl['color'], 3)
        cw2, _, _ = text_size(conf_s, 0.85, 2)
        shadow_text(frame, conf_s, (px+SIDEBAR_W-SB_PAD-cw2, ry+36), 0.85, TEXT_DIM, 2)

        # Line 2 — distance + prox label
        d_text = f'{depth:.2f} m  —  {plabel}'
        shadow_text(frame, d_text, (tx, ry+80), 0.90, pcol, 2)

        # Line 3 — 3D coordinates
        pos_text = f'X:{pos[0]:+.2f}  Y:{pos[1]:+.2f}  Z:{pos[2]:.2f} m'
        shadow_text(frame, pos_text, (tx, ry+118), 0.78, TEXT_DIM, 2)

        # Separator
        if i < n_show - 1:
            cv2.line(frame, (px+16, ry+ROW_H-2),
                     (px+SIDEBAR_W-16, ry+ROW_H-2), BORDER, 1)

        ry += ROW_H

    # Overflow hint
    if n > n_show:
        ot = f'+ {n-n_show} more below threshold'
        ow, oh, _ = text_size(ot, 0.72, 2)
        shadow_text(frame, ot, (px + (SIDEBAR_W-ow)//2, py+panel_h-8), 0.72, TEXT_DIM, 2)


# =============================================================================
#  TOP BAR
# =============================================================================

TOP_H = 82

def draw_top_bar(frame, fps, frame_count, total_frames, n_dets,
                 conf, recording, paused, speed, video_name):
    h, w = frame.shape[:2]
    filled_rect(frame, (10, 10), (w-10, 10+TOP_H), BG, 0.90, 14)
    stroke_rect(frame, (10, 10), (w-10, 10+TOP_H), BORDER, 1, 14)

    x = 32
    mid_y = 10 + TOP_H//2 + 14

    # Status pill
    if paused:
        pill_c = (0, 190, 255)
        status = 'PAUSED'
    elif recording:
        pulse  = int(abs(np.sin(time.time()*3)) * 80 + 175)
        pill_c = (0, 0, pulse)
        status = '* REC'
    else:
        pill_c = (40, 210, 100)
        status = '> PLAY'

    tw, th, _ = text_size(status, 1.05, 3)
    pill_pad = 14
    filled_rect(frame, (x-pill_pad, mid_y-th-pill_pad),
                (x+tw+pill_pad, mid_y+pill_pad), pill_c, 0.25, 8)
    stroke_rect(frame, (x-pill_pad, mid_y-th-pill_pad),
                (x+tw+pill_pad, mid_y+pill_pad), pill_c, 2, 8)
    shadow_text(frame, status, (x, mid_y), 1.05, pill_c, 3)
    x += tw + pill_pad*2 + 24

    def divider():
        nonlocal x
        cv2.line(frame, (x, 18), (x, 10+TOP_H-8), BORDER, 1)
        x += 24

    divider()

    # FPS
    fps_col = (P_VERY_CLOSE if fps >= 25 else
               (P_MEDIUM    if fps >= 15 else P_VERY_FAR))
    shadow_text(frame, f'{fps:.1f} FPS', (x, mid_y), 1.00, fps_col, 3)
    x += 170; divider()

    # Frame counter
    fc_text = f'{frame_count} / {total_frames}' if total_frames > 0 else str(frame_count)
    shadow_text(frame, fc_text, (x, mid_y), 0.95, TEXT_PRIMARY, 2)
    x += 240; divider()

    # Speed
    shadow_text(frame, f'{speed:.2f}x', (x, mid_y), 0.95, (200, 210, 255), 2)
    x += 120; divider()

    # Video name
    name_disp = video_name if len(video_name) < 42 else video_name[:39]+'...'
    shadow_text(frame, name_disp, (x, mid_y), 0.95, ACCENT, 2)

    # Right — objects + confidence
    right = f'Objects: {n_dets}     Conf: {conf:.2f}'
    rw, rh, _ = text_size(right, 0.95, 2)
    shadow_text(frame, right, (w - rw - 32, mid_y), 0.95, TEXT_PRIMARY, 2)

    # Progress bar
    if total_frames > 0:
        bar_y = 10 + TOP_H + 8
        bar_x1, bar_x2 = 12, w - 12
        cv2.line(frame, (bar_x1, bar_y), (bar_x2, bar_y), BORDER, 5)
        prog_w = int((bar_x2-bar_x1) * frame_count / total_frames)
        if prog_w > 0:
            cv2.line(frame, (bar_x1, bar_y), (bar_x1+prog_w, bar_y), ACCENT, 5)
        cv2.circle(frame, (bar_x1+prog_w, bar_y), 8, ACCENT, -1, cv2.LINE_AA)


# =============================================================================
#  BOTTOM BAR
# =============================================================================

BTM_H = 58

def draw_bottom_bar(frame):
    h, w = frame.shape[:2]
    by = h - BTM_H - 10
    filled_rect(frame, (10, by), (w-10, h-8), BG, 0.88, 12)
    stroke_rect(frame, (10, by), (w-10, h-8), BORDER, 1, 12)

    keys = [
        ('SPACE', 'Pause'),  ('<- ->', 'Seek 5s'),  (', .', 'Speed'),
        ('R', 'Record'),     ('S', 'Screenshot'),    ('+ -', 'Confidence'),
        ('Q', 'Quit'),
    ]
    parts = []
    for k, v in keys:
        parts.append((k, v))

    total_w = 0
    rendered = []
    for k, v in parts:
        kw, kh, _ = text_size(f'[{k}]', 0.80, 2)
        vw, vh, _ = text_size(v,        0.78, 1)
        rendered.append((k, v, kw, vw))
        total_w += kw + vw + 30

    cx = (w - total_w) // 2
    mid = by + BTM_H//2 + 12
    for k, v, kw, vw in rendered:
        shadow_text(frame, f'[{k}]', (cx, mid), 0.80, ACCENT, 2)
        cx += kw + 8
        shadow_text(frame, v, (cx, mid), 0.78, TEXT_DIM, 1)
        cx += vw + 22
        if k != 'Q':
            cv2.line(frame, (cx, by+12), (cx, h-16), BORDER, 1)
            cx += 8


# =============================================================================
#  NO-DETECTION OVERLAY
# =============================================================================

def draw_no_detection(frame):
    h, w = frame.shape[:2]
    msg  = 'No Objects Detected'
    hint = 'Press  [ - ]  to lower confidence threshold'
    mw, mh, _ = text_size(msg,  1.60, 4)
    hw, hh, _ = text_size(hint, 1.00, 2)
    bw = max(mw, hw) + 80
    bh = mh + hh + 70
    bx = w//2 - bw//2
    by = h//2 - bh//2
    filled_rect(frame, (bx,by), (bx+bw, by+bh), BG, 0.90, 22)
    stroke_rect(frame, (bx,by), (bx+bw, by+bh), ACCENT, 3, 22)
    shadow_text(frame, msg,  (bx+(bw-mw)//2, by+36+mh), 1.60, ACCENT,   4)
    shadow_text(frame, hint, (bx+(bw-hw)//2, by+bh-18), 1.00, TEXT_DIM, 2)


# =============================================================================
#  FRAME PROCESSING
# =============================================================================

def process_frame(frame, det_model, class_map, K, conf):
    results = []
    for r in det_model(frame, verbose=False, conf=conf):
        for box in r.boxes:
            cid = int(box.cls[0])
            if cid not in class_map: continue
            cyl = dict(class_map[cid])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            bw, bh = x2-x1, y2-y1
            cx, cy = (x1+x2)//2, (y1+y2)//2
            depth = estimate_depth(bw, bh, cyl['height'], K[1,1])
            pos   = estimate_3d(cx, cy, depth, K)
            results.append({
                'det':      {'class': cyl['name'], 'class_id': cid,
                             'bbox': [int(x1),int(y1),int(x2),int(y2)],
                             'center': (cx,cy), 'det_conf': float(box.conf[0])},
                'pose':     {'depth': depth, 'position': pos},
                'cyl_info': cyl,
            })
    results.sort(key=lambda r: r['pose']['depth'])
    return results


def render_frame(frame, results, fps, frame_count, total_frames,
                 conf, recording, paused, speed, video_name):
    out = frame.copy()
    n   = len(results)

    # Per-object overlays
    for rank, res in enumerate(results):
        det    = res['det']
        pose   = res['pose']
        cyl    = res['cyl_info']
        depth  = pose['depth']
        pl, pc = prox_info(depth)
        draw_object_overlay(out, det['bbox'], det, depth, pose['position'],
                            pl, pc, cyl, rank, n)

    # Sidebar
    draw_sidebar(out, results)

    # No-detection message
    if not results:
        draw_no_detection(out)

    # Top / bottom bars
    draw_top_bar(out, fps, frame_count, total_frames, n,
                 conf, recording, paused, speed, video_name)
    draw_bottom_bar(out)

    return out


def compute_display_size(fw, fh, max_w, max_h):
    scale = min(max_w/fw, max_h/fh)
    return int(fw*scale), int(fh*scale), scale


# =============================================================================
#  MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description='Video Pose Estimation — Pro')
    ap.add_argument('--video',       type=str, required=True)
    ap.add_argument('--det_model',   type=str, default=DET_MODEL_PATH)
    ap.add_argument('--no_record',   action='store_true', help='Disable auto-recording')
    ap.add_argument('--conf',        type=float, default=CONF_THRESHOLD)
    ap.add_argument('--max_w',       type=int,   default=DISPLAY_MAX_W)
    ap.add_argument('--max_h',       type=int,   default=DISPLAY_MAX_H)
    ap.add_argument('--skip',        type=int,   default=1,
                    help='Process every Nth frame (1=all, 2=half, 3=third...)')
    args = ap.parse_args()

    conf      = args.conf
    skip      = max(1, args.skip)
    auto_rec  = not args.no_record
    print('='*72)
    print('   VIDEO POSE ESTIMATION — Professional Edition')
    print('='*72)

    if not os.path.exists(args.video):
        print(f'   [ERROR] Video not found: {args.video}'); sys.exit(1)
    if not os.path.exists(args.det_model):
        print(f'   [ERROR] Model not found: {args.det_model}'); sys.exit(1)

    det_model = YOLO(args.det_model)
    class_map = build_class_map_from_model(det_model)
    if not class_map:
        print('   [ERROR] No classes found.'); sys.exit(1)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print('   [ERROR] Cannot open video.'); sys.exit(1)

    fw   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tot  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vn   = os.path.basename(args.video)

    fx = DEFAULT_FX * (fw/640.0)
    fy = DEFAULT_FY * (fh/480.0)
    K  = np.array([[fx,0,fw/2.0],[0,fy,fh/2.0],[0,0,1.0]], dtype=np.float64)

    dw, dh, dscale = compute_display_size(fw, fh, args.max_w, args.max_h)

    print(f'\n   Source  : {fw}×{fh} @ {sfps:.1f} FPS  ({tot} frames)')
    print(f'   Display : {dw}×{dh}  (scale {dscale:.2f}×)')
    print(f'   Skip    : every {skip} frame(s)')
    print(f'   Record  : {"AUTO ON" if auto_rec else "OFF (--no_record passed)"}')
    print(f'\n   [SPACE] Pause  [←→] Seek  [,.] Speed  [R] Toggle Rec  [S] Screenshot  [+-] Conf  [Q] Quit')
    print('='*72 + '\n')

    # ── Auto-start recording ─────────────────────────────────────────────────
    recording    = False
    writer       = None
    rec_path     = None

    def start_recording():
        nonlocal recording, writer, rec_path
        ts       = datetime.now().strftime('%Y%m%d_%H%M%S')
        rec_path = os.path.join(OUTPUT_DIR, f'{os.path.splitext(vn)[0]}_pose_{ts}.mp4')
        writer   = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*'mp4v'), sfps, (fw, fh))
        recording = True
        print(f'   REC START → {rec_path}')

    def stop_recording():
        nonlocal recording, writer
        if writer:
            writer.release(); writer = None
        recording = False
        print(f'   REC SAVED → {rec_path}')

    if auto_rec:
        start_recording()

    frame_count  = 0
    raw_count    = 0       # every cap.read() counter for skip logic
    fps          = 0.0
    fps_buf      = deque(maxlen=30)
    paused       = False
    speed        = 1.0
    last_frame   = None
    last_results = []

    win = 'Video Pose Estimation'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, dw, dh)

    while True:
        t0 = time.time()

        if not paused:
            ret, frame = cap.read()
            if not ret:
                print('\n   End of video.'); break
            raw_count += 1

            # Frame skipping — read but only process every Nth frame
            if skip > 1 and raw_count % skip != 0:
                # Still write to output if recording (keeps sync)
                if recording and writer and last_frame is not None:
                    writer.write(last_frame)
                continue

            frame_count += 1
            last_frame   = frame.copy()
            last_results = process_frame(frame, det_model, class_map, K, conf)
        else:
            frame = last_frame.copy() if last_frame is not None else None
            if frame is None: break

        out = render_frame(frame, last_results, fps, frame_count, tot,
                           conf, recording, paused, speed, vn)

        if recording and writer and not paused:
            writer.write(out)

        show = cv2.resize(out, (dw, dh), interpolation=cv2.INTER_LINEAR) if dscale != 1.0 else out
        cv2.imshow(win, show)

        dt = time.time() - t0
        fps_buf.append(dt)
        if len(fps_buf) >= 3:
            fps = 1.0 / (sum(fps_buf) / len(fps_buf))

        remain  = (1.0 / max(sfps * speed, 0.5)) - (time.time() - t0)
        wait_ms = max(1, int(remain*1000)) if not paused else 30
        key     = cv2.waitKey(wait_ms) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break
        elif key == ord(' '):
            paused = not paused
            print(f'   {"PAUSED" if paused else "PLAYING"}  (frame {frame_count})')
        elif key in (ord('r'), ord('R')):
            if recording: stop_recording()
            else:         start_recording()
        elif key in (ord('s'), ord('S')):
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            sp = os.path.join(OUTPUT_DIR, f'shot_{ts}.png')
            cv2.imwrite(sp, out)
            print(f'   Screenshot → {sp}')
        elif key in (ord('+'), ord('=')):
            conf = min(CONF_MAX, round(conf + CONF_STEP, 2))
            print(f'   Conf → {conf:.2f}')
        elif key in (ord('-'), ord('_')):
            conf = max(CONF_MIN, round(conf - CONF_STEP, 2))
            print(f'   Conf → {conf:.2f}')
        elif key == ord(','):
            speed = max(0.25, round(speed - 0.25, 2))
            print(f'   Speed → {speed:.2f}×')
        elif key == ord('.'):
            speed = min(4.00, round(speed + 0.25, 2))
            print(f'   Speed → {speed:.2f}×')
        elif key in (81, ord('a'), ord('A')):
            tgt = max(0, frame_count - int(sfps*5))
            cap.set(cv2.CAP_PROP_POS_FRAMES, tgt)
            frame_count = tgt; raw_count = tgt
            print(f'   ← Seek → frame {tgt}')
        elif key in (83, ord('e'), ord('E')):
            tgt = min(tot-1, frame_count + int(sfps*5))
            cap.set(cv2.CAP_PROP_POS_FRAMES, tgt)
            frame_count = tgt; raw_count = tgt
            print(f'   → Seek → frame {tgt}')

    # Auto-save recording on exit
    if recording:
        stop_recording()
    cap.release()
    cv2.destroyAllWindows()
    print(f'\n   Done — {frame_count}/{tot} frames   Avg FPS: {fps:.1f}')
    print('='*72)


if __name__ == '__main__':
    main()