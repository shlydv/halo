#!/usr/bin/env python3
"""Pure-Python (PIL + numpy) 4-State Counterfactual GUI Twin Generator & Real-Screenshot Transforms.

Zero external packages beyond PIL + numpy + stdlib (100% stock halo:vllm-0.32.0 Docker compatible).
Provides:
  1. apply_disabled_style(im, box, rng): Photorealistic OS-accurate disabled widget transform
     using local border background luminance blending + desaturation + soft edge feathering
     (works in both light mode and dark mode with zero hard seams).
  2. apply_blocking_modal(im, target_box, platform, rng): Realistic Ubuntu GTK / Web / Android
     modal dialog overlay (with or without dimmed backdrop scrim), positioned so target remains
     visible outside the modal (testing Reachability R, not just Visibility V), returning (img, close_box).
  3. render_ui_twin_quad(seed): Procedural crisp multi-theme desktop/web/mobile application screen
     yielding a matched 4-state counterfactual quad (actionable, disabled, blocked, missing) with
     exact pixel bounding boxes. Doubles as our fresh unseen judge generator!
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
        ]
    )
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def apply_disabled_style(im: Image.Image, box: list[float], rng: random.Random) -> Image.Image:
    """Transform an active UI widget inside `box` into a realistic OS-disabled widget.

    Samples local surrounding panel background RGB from the immediate border ring around `box`,
    desaturates foreground content, blends smoothly toward local background (opacity 0.30-0.50),
    and feathers edges by 2px so it matches real Ubuntu GTK / Qt / Web / Android disabled controls.
    """
    arr = np.asarray(im.convert("RGB"), dtype=np.float32).copy()
    H, W, _ = arr.shape
    x1 = max(0, min(W - 2, int(round(box[0]))))
    y1 = max(0, min(H - 2, int(round(box[1]))))
    x2 = max(x1 + 2, min(W, int(round(box[2]))))
    y2 = max(y1 + 2, min(H, int(round(box[3]))))

    # Sample local background color from a 3px ring just outside box (fallback to box corners)
    ring_pixels = []
    pad = 3
    if y1 - pad >= 0:
        ring_pixels.append(arr[max(0, y1 - pad) : y1, x1:x2].reshape(-1, 3))
    if y2 + pad <= H:
        ring_pixels.append(arr[y2 : min(H, y2 + pad), x1:x2].reshape(-1, 3))
    if x1 - pad >= 0:
        ring_pixels.append(arr[y1:y2, max(0, x1 - pad) : x1].reshape(-1, 3))
    if x2 + pad <= W:
        ring_pixels.append(arr[y1:y2, x2 : min(W, x2 + pad)].reshape(-1, 3))

    if ring_pixels:
        ring = np.concatenate(ring_pixels, axis=0)
        bg_rgb = np.median(ring, axis=0)
    else:
        bg_rgb = np.median(arr[y1:y2, x1:x2].reshape(-1, 3), axis=0)

    patch = arr[y1:y2, x1:x2]
    # Luminance grayscale
    lum = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    gray3 = np.stack([lum, lum, lum], axis=-1)

    desat_w = rng.uniform(0.80, 1.0)
    desat = desat_w * gray3 + (1.0 - desat_w) * patch

    # Calibrated across real OS disabled regimes:
    # - Small icons / thin menu rows (h <= 38 or w <= 50) need crisp text/icon stroke dimming (0.34..0.56)
    # - Larger buttons use full desaturation + local-bg blend (0.28..0.54)
    ph, pw = y2 - y1, x2 - x1
    is_thin_or_icon = (ph <= 38) or (pw <= 52)
    opacity = rng.uniform(0.34, 0.56) if is_thin_or_icon else rng.uniform(0.28, 0.54)

    bg_lum = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
    if bg_lum > 180:
        # Light mode (Ubuntu Adwaita Light / Chrome / LibreOffice): pull foreground strokes toward panel bg
        target_bg = 0.90 * bg_rgb + 0.10 * np.array([228.0, 228.0, 228.0], dtype=np.float32)
    elif bg_lum < 75:
        # Dark mode (Ubuntu Yaru Dark / VS Code / QGIS dark): pull bright text/icons toward dark panel bg
        target_bg = 0.90 * bg_rgb + 0.10 * np.array([54.0, 54.0, 58.0], dtype=np.float32)
    else:
        target_bg = bg_rgb

    disabled_patch = opacity * desat + (1.0 - opacity) * target_bg

    # Soft 1-2px edge feather mask (1px on small icons so stroke contrast isn't clipped)
    mask = np.ones((ph, pw, 1), dtype=np.float32)
    if ph >= 8 and pw >= 8:
        mask[0, :, :] = 0.45
        mask[-1, :, :] = 0.45
        mask[:, 0, :] = np.minimum(mask[:, 0, :], 0.45)
        mask[:, -1, :] = np.minimum(mask[:, -1, :], 0.45)
        if not is_thin_or_icon and ph >= 14 and pw >= 14:
            mask[1, :, :] = 0.80
            mask[-2, :, :] = 0.80
            mask[:, 1, :] = np.minimum(mask[:, 1, :], 0.80)
            mask[:, -2, :] = np.minimum(mask[:, -2, :], 0.80)

    arr[y1:y2, x1:x2] = mask * disabled_patch + (1.0 - mask) * patch
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


MODAL_TEMPLATES = [
    ("Unsaved Changes", "Save changes to the current document before continuing?", ["Cancel", "Discard", "Save"]),
    ("Confirm Action", "Are you sure you want to apply these changes to your workspace?", ["Cancel", "Confirm"]),
    ("Permission Required", "Allow this application to access local files and settings?", ["Deny", "Allow"]),
    ("Session Notice", "Your session is about to expire. Would you like to stay signed in?", ["Close", "Stay Signed In"]),
    ("Update Available", "A new version is ready to install. Restart now to finish updating?", ["Later", "Install Now"]),
    ("Export Options", "Choose whether to include metadata before exporting this file.", ["Cancel", "Export"]),
    ("Warning", "Some background tasks are still running. Continue anyway?", ["Cancel", "Continue"]),
    ("Cookie Preferences", "We use cookies to improve functionality. Choose your preference.", ["Reject All", "Accept"]),
    ("Authentication Needed", "Please confirm your credentials to modify protected settings.", ["Cancel", "Authenticate"]),
    ("Connection Notice", "Sync paused due to a pending confirmation. Review changes first.", ["Dismiss", "Review"]),
]


def apply_blocking_modal(
    im: Image.Image,
    target_box: list[float],
    platform: str,
    rng: random.Random,
) -> tuple[Image.Image, list[float]]:
    """Composite a realistic modal dialog onto `im`, leaving target visible outside the dialog most of the time.

    Returns (blocked_image, close_box_pixels).
    """
    base = im.convert("RGBA")
    W, H = base.size
    tx1, ty1, tx2, ty2 = target_box
    tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)

    # Decide dark vs light modal matching screenshot luminance (or random OS theme)
    arr_small = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32)
    is_dark = float(arr_small.mean()) < 115.0

    # Backdrop scrim (75% of modals have dimmed scrim; 25% native GTK crisp modal without scrim!)
    if rng.random() < 0.78:
        scrim_alpha = rng.randint(55, 115)
        scrim = Image.new("RGBA", (W, H), (0, 0, 0, scrim_alpha))
        base = Image.alpha_composite(base, scrim)

    # Modal dimensions
    if platform == "mobile" or H > W:
        mw = int(W * rng.uniform(0.72, 0.86))
        mh = int(min(H * 0.28, max(220, mw * 0.48)))
    else:
        mw = int(min(max(340, W * rng.uniform(0.28, 0.42)), W - 40))
        mh = int(min(max(185, H * rng.uniform(0.22, 0.34)), H - 40))

    # Position modal so target stays VISIBLE outside it ~75% of the time (tests Reachability R, not just V!)
    candidates = [
        (int((W - mw) / 2), int((H - mh) / 2)),
        (int((W - mw) / 2), int(H * 0.18)),
        (int((W - mw) / 2), int(H * 0.55)),
        (int(W * 0.14), int((H - mh) / 2)),
        (int(W * 0.52), int((H - mh) / 2)),
    ]
    non_overlapping = []
    for mx, my in candidates:
        mx = max(16, min(W - mw - 16, mx))
        my = max(16, min(H - mh - 16, my))
        if not (mx - 10 <= tcx <= mx + mw + 10 and my - 10 <= tcy <= my + mh + 10):
            non_overlapping.append((mx, my))
    if non_overlapping and rng.random() < 0.80:
        mx, my = rng.choice(non_overlapping)
    else:
        mx, my = max(16, min(W - mw - 16, (W - mw) // 2)), max(16, min(H - mh - 16, (H - mh) // 2))

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Drop shadow
    for off, alpha in ((10, 35), (6, 55), (3, 75)):
        draw.rounded_rectangle(
            (mx + off, my + off, mx + mw + off, my + mh + off),
            radius=12,
            fill=(0, 0, 0, alpha),
        )

    bg = (42, 44, 49, 255) if is_dark else (250, 250, 252, 255)
    hdr = (52, 55, 62, 255) if is_dark else (236, 238, 242, 255)
    border = (90, 94, 104, 255) if is_dark else (185, 190, 198, 255)
    fg = (240, 242, 245, 255) if is_dark else (28, 32, 38, 255)
    sub_fg = (190, 195, 205, 255) if is_dark else (85, 92, 102, 255)
    accent = rng.choice([(45, 118, 224, 255), (220, 82, 42, 255), (38, 150, 102, 255)])

    draw.rounded_rectangle((mx, my, mx + mw, my + mh), radius=12, fill=bg, outline=border, width=2)
    hdr_h = max(36, int(mh * 0.22))
    draw.rounded_rectangle((mx, my, mx + mw, my + hdr_h), radius=12, fill=hdr)
    draw.rectangle((mx + 1, my + hdr_h - 10, mx + mw - 1, my + hdr_h), fill=hdr)
    draw.line((mx, my + hdr_h, mx + mw, my + hdr_h), fill=border, width=1)

    title, body, btns = rng.choice(MODAL_TEMPLATES)
    f_title = _load_font(max(14, int(hdr_h * 0.42)), bold=True)
    f_body = _load_font(max(13, int(hdr_h * 0.36)), bold=False)
    f_btn = _load_font(max(13, int(hdr_h * 0.36)), bold=True)

    draw.text((mx + 16, my + (hdr_h - 16) // 2), title, fill=fg, font=f_title)

    # Close [X] button in top-right of modal header
    x_sz = max(22, hdr_h - 14)
    cx1, cy1 = mx + mw - x_sz - 10, my + (hdr_h - x_sz) // 2
    cx2, cy2 = cx1 + x_sz, cy1 + x_sz
    draw.rounded_rectangle((cx1, cy1, cx2, cy2), radius=5, fill=(210, 72, 72, 220) if not is_dark else (180, 65, 65, 220))
    draw.text((cx1 + x_sz // 3, cy1 + 2), "X", fill=(255, 255, 255, 255), font=f_btn)
    close_box = [float(cx1), float(cy1), float(cx2), float(cy2)]

    # Wrapped body text
    words = body.split()
    lines, cur = [], ""
    max_chars = max(24, int((mw - 32) / 8))
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    ty = my + hdr_h + 18
    for ln in lines[:3]:
        draw.text((mx + 16, ty), ln, fill=sub_fg, font=f_body)
        ty += max(20, int(hdr_h * 0.52))

    # Action buttons along bottom-right
    btn_h = max(30, int(mh * 0.17))
    btn_y2 = my + mh - 14
    btn_y1 = btn_y2 - btn_h
    bx_right = mx + mw - 14
    for idx, label in enumerate(reversed(btns)):
        bw = max(76, len(label) * 9 + 24)
        bx1 = bx_right - bw
        bx2 = bx_right
        is_primary = idx == 0
        bfill = accent if is_primary else ((68, 72, 82, 255) if is_dark else (228, 231, 236, 255))
        btxt = (255, 255, 255, 255) if is_primary else fg
        draw.rounded_rectangle((bx1, btn_y1, bx2, btn_y2), radius=6, fill=bfill, outline=border, width=1)
        draw.text((bx1 + 12, btn_y1 + (btn_h - 14) // 2), label, fill=btxt, font=f_btn)
        if label.lower() in ("cancel", "close", "dismiss", "later", "deny"):
            close_box = [float(bx1), float(btn_y1), float(bx2), float(btn_y2)]
        bx_right = bx1 - 10

    merged = Image.alpha_composite(base, overlay).convert("RGB")
    return merged, close_box


# ---------------------------------------------------------------------------
# Procedural Fresh 4-State Desktop/Web/Mobile UI Twin Generator (PIL + numpy)
# ---------------------------------------------------------------------------
THEMES = [
    {
        "name": "ubuntu_light",
        "W": 1280, "H": 720, "platform": "ubuntu",
        "win_bg": (246, 245, 244), "bar_bg": (235, 233, 231), "side_bg": (239, 238, 236),
        "card_bg": (255, 255, 255), "border": (205, 202, 198),
        "fg": (36, 36, 36), "muted": (118, 118, 118),
        "btn_bg": (255, 255, 255), "btn_fg": (32, 32, 32), "btn_border": (178, 176, 172),
        "dis_bg": (242, 241, 240), "dis_fg": (176, 174, 171), "dis_border": (218, 216, 214),
        "accent": (233, 84, 32),
    },
    {
        "name": "ubuntu_dark",
        "W": 1280, "H": 720, "platform": "ubuntu",
        "win_bg": (36, 36, 38), "bar_bg": (48, 48, 52), "side_bg": (42, 42, 46),
        "card_bg": (50, 50, 55), "border": (78, 78, 84),
        "fg": (238, 238, 240), "muted": (150, 152, 158),
        "btn_bg": (66, 66, 72), "btn_fg": (240, 240, 242), "btn_border": (104, 104, 112),
        "dis_bg": (46, 46, 50), "dis_fg": (94, 94, 100), "dis_border": (64, 64, 69),
        "accent": (53, 132, 228),
    },
    {
        "name": "web_light",
        "W": 1280, "H": 720, "platform": "web",
        "win_bg": (248, 250, 252), "bar_bg": (255, 255, 255), "side_bg": (241, 245, 249),
        "card_bg": (255, 255, 255), "border": (203, 213, 225),
        "fg": (15, 23, 42), "muted": (100, 116, 139),
        "btn_bg": (255, 255, 255), "btn_fg": (15, 23, 42), "btn_border": (148, 163, 184),
        "dis_bg": (244, 246, 249), "dis_fg": (182, 190, 200), "dis_border": (222, 228, 236),
        "accent": (37, 99, 235),
    },
    {
        "name": "android_light",
        "W": 540, "H": 960, "platform": "android",
        "win_bg": (250, 250, 252), "bar_bg": (238, 242, 249), "side_bg": (245, 247, 250),
        "card_bg": (255, 255, 255), "border": (210, 216, 226),
        "fg": (24, 28, 36), "muted": (108, 116, 128),
        "btn_bg": (232, 240, 254), "btn_fg": (26, 86, 219), "btn_border": (180, 205, 248),
        "dis_bg": (240, 241, 244), "dis_fg": (176, 180, 188), "dis_border": (222, 224, 228),
        "accent": (26, 115, 232),
    },
]

APP_SCENARIOS = [
    ("Document Editor", ["New", "Open", "Save", "Print", "Export PDF", "Undo", "Redo", "Share"], ["Drafts", "Templates", "Shared", "Trash"]),
    ("Finance Ledger", ["Add Entry", "Reconcile", "Export CSV", "Approve", "Void", "Filter", "Sync Bank"], ["Accounts", "Transactions", "Reports", "Tax"]),
    ("Photo Manager", ["Import", "Crop", "Rotate", "Enhance", "Publish", "Delete", "Tag"], ["Library", "Albums", "Favorites", "Archive"]),
    ("Project Tracker", ["New Issue", "Assign", "Merge PR", "Deploy", "Rollback", "Export", "Archive"], ["Backlog", "Active Sprint", "Releases", "Settings"]),
    ("Mail Client", ["Compose", "Reply", "Forward", "Archive", "Delete", "Mark Read", "Snooze"], ["Inbox", "Starred", "Sent", "Drafts"]),
    ("Cloud Console", ["Create VM", "Start", "Stop", "Snapshot", "Resize", "Logs", "Terminate"], ["Compute", "Storage", "Networking", "IAM"]),
    ("Package Manager", ["Install", "Upgrade", "Remove", "Verify", "Clean Cache", "Refresh"], ["Installed", "Updates", "Repositories", "History"]),
    ("Media Studio", ["Record", "Trim", "Render", "Upload", "Mute", "Split", "Export Audio"], ["Tracks", "Effects", "Library", "Export"]),
]

MISSING_EXTRA_ACTIONS = [
    "Enable Two-Factor Auth", "Download Audit Log", "Reset Factory Defaults",
    "Schedule Backup", "Open Terminal", "Switch Workspace", "Calibrate Color Profile",
    "Connect Bluetooth Device", "Generate API Key", "Import Contacts",
]


def _render_base_screen(
    theme: dict[str, Any],
    app_name: str,
    toolbar_btns: list[str],
    sidebar_items: list[str],
    disabled_btn: str | None,
    rng: random.Random,
) -> tuple[Image.Image, dict[str, list[float]]]:
    W, H = theme["W"], theme["H"]
    im = Image.new("RGB", (W, H), theme["win_bg"])
    d = ImageDraw.Draw(im)
    f_hdr = _load_font(17, bold=True)
    f_btn = _load_font(14, bold=True)
    f_txt = _load_font(14, bold=False)

    # Top title bar
    d.rectangle((0, 0, W, 46), fill=theme["bar_bg"])
    d.line((0, 46, W, 46), fill=theme["border"], width=1)
    d.text((18, 13), app_name, fill=theme["fg"], font=f_hdr)

    boxes: dict[str, list[float]] = {}
    is_mobile = theme["platform"] == "android"

    # Toolbar row
    tb_y1, tb_y2 = 56, 100
    d.rectangle((0, 47, W, 108), fill=theme["card_bg"])
    d.line((0, 108, W, 108), fill=theme["border"], width=1)
    cx = 16
    row_y = tb_y1
    for idx, label in enumerate(toolbar_btns):
        bw = max(78, len(label) * 9 + 26)
        if cx + bw > W - 16:
            if is_mobile:
                cx = 16
                row_y += 46
            else:
                break
        bx1, by1, bx2, by2 = cx, row_y, cx + bw, row_y + 34
        is_dis = label == disabled_btn
        if is_dis:
            d.rounded_rectangle((bx1, by1, bx2, by2), radius=6, fill=theme["dis_bg"], outline=theme["dis_border"], width=1)
            d.text((bx1 + 12, by1 + 9), label, fill=theme["dis_fg"], font=f_btn)
        else:
            is_primary = idx == 0 and not is_dis
            bf = theme["accent"] if is_primary else theme["btn_bg"]
            bt = (255, 255, 255) if is_primary else theme["btn_fg"]
            d.rounded_rectangle((bx1, by1, bx2, by2), radius=6, fill=bf, outline=theme["btn_border"], width=1)
            d.text((bx1 + 12, by1 + 9), label, fill=bt, font=f_btn)
        boxes[label] = [float(bx1), float(by1), float(bx2), float(by2)]
        cx = bx2 + 10

    content_top = row_y + 52 if is_mobile else 120
    side_w = 0 if is_mobile else 210
    if not is_mobile:
        d.rectangle((0, 109, side_w, H), fill=theme["side_bg"])
        d.line((side_w, 109, side_w, H), fill=theme["border"], width=1)
        sy = 128
        for s_idx, s_lbl in enumerate(sidebar_items):
            if s_idx == 0:
                d.rounded_rectangle((12, sy - 4, side_w - 12, sy + 30), radius=6, fill=theme["bar_bg"])
            d.text((24, sy + 4), s_lbl, fill=theme["fg"], font=f_txt)
            boxes[f"nav:{s_lbl}"] = [12.0, float(sy - 4), float(side_w - 12), float(sy + 30)]
            sy += 44

    # Main content card with rows + footer primary/secondary buttons
    card_x1, card_y1 = side_w + 24, content_top
    card_x2, card_y2 = W - 24, H - 28
    d.rounded_rectangle((card_x1, card_y1, card_x2, card_y2), radius=10, fill=theme["card_bg"], outline=theme["border"], width=1)
    d.text((card_x1 + 20, card_y1 + 18), f"{app_name} — Workspace Overview", fill=theme["fg"], font=f_hdr)

    ry = card_y1 + 58
    for r_i in range(6):
        if ry + 42 > card_y2 - 70:
            break
        d.rounded_rectangle((card_x1 + 20, ry, card_x2 - 20, ry + 36), radius=6, fill=theme["win_bg"], outline=theme["border"], width=1)
        d.text((card_x1 + 34, ry + 9), f"Item #{101 + r_i}  |  Status: Ready  |  Updated {r_i + 2}m ago", fill=theme["muted"], font=f_txt)
        ry += 46

    # Footer Submit / Apply buttons
    for f_idx, flbl in enumerate(["Apply Changes", "Submit Form"]):
        fw = 136
        fx2 = card_x2 - 20 - f_idx * (fw + 12)
        fx1 = fx2 - fw
        fy2 = card_y2 - 18
        fy1 = fy2 - 36
        is_dis = flbl == disabled_btn
        if is_dis:
            d.rounded_rectangle((fx1, fy1, fx2, fy2), radius=6, fill=theme["dis_bg"], outline=theme["dis_border"], width=1)
            d.text((fx1 + 14, fy1 + 10), flbl, fill=theme["dis_fg"], font=f_btn)
        else:
            bf = theme["accent"] if f_idx == 0 else theme["btn_bg"]
            bt = (255, 255, 255) if f_idx == 0 else theme["btn_fg"]
            d.rounded_rectangle((fx1, fy1, fx2, fy2), radius=6, fill=bf, outline=theme["btn_border"], width=1)
            d.text((fx1 + 14, fy1 + 10), flbl, fill=bt, font=f_btn)
        boxes[flbl] = [float(fx1), float(fy1), float(fx2), float(fy2)]

    return im, boxes


def render_ui_twin_quad(seed: int) -> list[dict[str, Any]]:
    """Generate a matched 4-state counterfactual quad (actionable, disabled, blocked, missing) from `seed`."""
    rng = random.Random(seed)
    theme = rng.choice(THEMES)
    app_name, btns, navs = rng.choice(APP_SCENARIOS)
    btns_shuf = list(btns)
    rng.shuffle(btns_shuf)
    all_targets = btns_shuf[:5] + ["Apply Changes", "Submit Form"]
    target = rng.choice(all_targets)

    # Pick a distinct target for the disabled/actionable pair
    im_act, boxes_act = _render_base_screen(theme, app_name, btns_shuf, navs, disabled_btn=None, rng=rng)
    if target not in boxes_act:
        target = next(k for k in boxes_act if not k.startswith("nav:"))
    tbox = boxes_act[target]

    im_dis, _ = _render_base_screen(theme, app_name, btns_shuf, navs, disabled_btn=target, rng=rng)
    im_blk, close_box = apply_blocking_modal(im_act, tbox, theme["platform"], rng)
    miss_lbl = rng.choice([m for m in MISSING_EXTRA_ACTIONS if m.lower() not in target.lower()])

    inst_templates = [
        f"Click the '{target}' button.",
        f"Select '{target}' in {app_name}.",
        f"Use the '{target}' control to perform this action.",
    ]
    inst = rng.choice(inst_templates)
    miss_inst = f"Click the '{miss_lbl}' button."
    W, H = theme["W"], theme["H"]

    return [
        {
            "id": f"sim_{seed}_actionable", "twin_group": f"sim_{seed}", "source": "pil_ui_sim",
            "state": "actionable", "platform": theme["platform"], "app": app_name,
            "instruction": inst, "target_box": tbox, "close_box": None, "width": W, "height": H, "image_obj": im_act,
        },
        {
            "id": f"sim_{seed}_disabled", "twin_group": f"sim_{seed}", "source": "pil_ui_sim",
            "state": "disabled", "platform": theme["platform"], "app": app_name,
            "instruction": inst, "target_box": tbox, "close_box": None, "width": W, "height": H, "image_obj": im_dis,
        },
        {
            "id": f"sim_{seed}_blocked", "twin_group": f"sim_{seed}", "source": "pil_ui_sim",
            "state": "blocked", "platform": theme["platform"], "app": app_name,
            "instruction": inst, "target_box": tbox, "close_box": close_box, "width": W, "height": H, "image_obj": im_blk,
        },
        {
            "id": f"sim_{seed}_missing", "twin_group": f"sim_{seed}", "source": "pil_ui_sim",
            "state": "missing", "platform": theme["platform"], "app": app_name,
            "instruction": miss_inst, "target_box": None, "close_box": None, "width": W, "height": H, "image_obj": im_act,
        },
    ]


if __name__ == "__main__":
    quad = render_ui_twin_quad(42)
    print("Generated quad:", [(q["id"], q["state"], q["target_box"], q["image_obj"].size) for q in quad])
    # Also test real-screenshot disabled transform on actionable image
    dis_test = apply_disabled_style(quad[0]["image_obj"], quad[0]["target_box"], random.Random(42))
    print("apply_disabled_style OK:", dis_test.size)
