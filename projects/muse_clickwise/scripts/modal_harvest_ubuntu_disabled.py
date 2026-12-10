#!/usr/bin/env python3
"""
Zero-GPU (~$0.05 CPU) Native Ubuntu GTK3/Yaru/Adwaita Real Disabled-Control Harvester.

Spins up real Ubuntu 24.04 + Xvfb (1920x1080) + real GTK3 with real Ubuntu desktop themes
(Yaru, Yaru-dark, Adwaita, Adwaita-dark) and real Ubuntu system icon themes (Yaru, Adwaita,
Papirus) to capture 100% natively rendered, pixel-authentic Ubuntu desktop screenshots with
EXACT ground-truth bounding boxes from GTK allocation + widget.set_sensitive(True/False).

Outputs paired native Ubuntu Actionable <-> Disabled counterfactual twins to:
  /vol/muse_clickwise/data_ubuntu_gtk/
    - gtk_pairs.jsonl
    - imgs/*.jpg
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("muse-clickwise-gtk-harvest")
vol = modal.Volume.from_name("muse-autoresearch-vol", create_if_missing=True)

gtk_image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
    .env({"DEBIAN_FRONTEND": "noninteractive"})
    .apt_install(
        "xvfb",
        "x11-utils",
        "scrot",
        "python3-gi",
        "python3-gi-cairo",
        "python3-pil",
        "gir1.2-gtk-3.0",
        "libgtk-3-0",
        "yaru-theme-gtk",
        "yaru-theme-icon",
        "adwaita-icon-theme",
        "adwaita-icon-theme-full",
        "gnome-themes-extra",
        "papirus-icon-theme",
        "fonts-ubuntu",
        "fonts-dejavu-core",
        "fonts-liberation",
        "libglib2.0-bin",
        "dbus-x11",
    )
    .pip_install("pillow")
)

# Standalone Python script executed under system /usr/bin/python3 (which has python3-gi) inside Xvfb :99
HARVEST_SCRIPT = r'''
import json
import os
import random
import sys
import time
from pathlib import Path

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gtk, Gdk, GLib, Pango
from PIL import Image

OUT_DIR = Path("/vol/muse_clickwise/data_ubuntu_gtk")
IMG_DIR = OUT_DIR / "imgs"
IMG_DIR.mkdir(parents=True, exist_ok=True)

THEMES = [
    ("Yaru", "Yaru", False),
    ("Yaru-dark", "Yaru", True),
    ("Adwaita", "Adwaita", False),
    ("Adwaita-dark", "Adwaita", True),
    ("Yaru", "Papirus", False),
    ("Yaru-dark", "Papirus-Dark", True),
]

APP_PROFILES = [
    {
        "app": "LibreOffice Writer",
        "title": "Q4_Report_Draft.odt — LibreOffice Writer",
        "menus": ["File", "Edit", "View", "Insert", "Format", "Styles", "Table", "Tools", "Help"],
        "toolbar": [
            ("document-new", "New document"),
            ("document-open", "Open file"),
            ("document-save", "Save document"),
            ("document-print", "Print document"),
            ("edit-cut", "Cut selection"),
            ("edit-copy", "Copy selection"),
            ("edit-paste", "Paste clipboard"),
            ("edit-undo", "Undo last action"),
            ("edit-redo", "Redo last action"),
            ("format-text-bold", "Bold text"),
            ("format-text-italic", "Italic text"),
            ("format-text-underline", "Underline text"),
            ("format-justify-left", "Align left"),
            ("format-justify-center", "Align center"),
            ("format-justify-right", "Align right"),
            ("edit-find", "Find and replace"),
            ("zoom-in", "Zoom in"),
            ("zoom-out", "Zoom out"),
        ],
        "menu_items": [
            ("Undo Typing", "Undo typing"),
            ("Redo", "Redo last edit"),
            ("Cut", "Cut selected text"),
            ("Copy", "Copy selected text"),
            ("Paste Special...", "Open Paste Special"),
            ("Select All", "Select all content"),
            ("Find & Replace...", "Open Find and Replace"),
            ("Track Changes", "Toggle Track Changes"),
            ("Export as PDF...", "Export document as PDF"),
            ("Revert to Saved", "Revert document to last saved version"),
        ],
        "sidebar_rows": [
            ("Auto-Save every 5 min", "Toggle Auto-Save"),
            ("Spell Check as you type", "Toggle Spell Check"),
            ("Show Formatting Marks", "Toggle Formatting Marks"),
            ("Protect Document", "Toggle Protect Document"),
            ("Embed Fonts in File", "Toggle Embed Fonts"),
        ],
        "action_buttons": ["Apply Style", "Insert Table", "Export PDF", "Publish", "Compare Versions"],
        "body_lines": [
            "1. Executive Summary",
            "Revenue grew 18.4% YoY across EMEA and APAC enterprise cohorts.",
            "Operating margin stabilized at 24.1% following infrastructure consolidation.",
            "",
            "2. Key Milestones",
            "- Completed regional database failover drills with < 120ms p99 latency.",
            "- Rolled out zero-downtime schema migration hooks across 14 microservices.",
            "- Finalized SOC-2 Type II evidence collection for Q4 external review.",
        ],
    },
    {
        "app": "GIMP",
        "title": "banner_hero_v3.xcf — GNU Image Manipulation Program",
        "menus": ["File", "Edit", "Select", "View", "Image", "Layer", "Colors", "Tools", "Filters"],
        "toolbar": [
            ("document-open", "Open image"),
            ("document-save", "Save project"),
            ("edit-undo", "Undo brush stroke"),
            ("edit-redo", "Redo edit"),
            ("edit-cut", "Cut selection"),
            ("edit-copy", "Copy layer"),
            ("edit-paste", "Paste as new layer"),
            ("object-flip-horizontal", "Flip horizontally"),
            ("object-flip-vertical", "Flip vertically"),
            ("object-rotate-left", "Rotate 90 degrees left"),
            ("object-rotate-right", "Rotate 90 degrees right"),
            ("zoom-in", "Zoom in canvas"),
            ("zoom-out", "Zoom out canvas"),
            ("zoom-fit-best", "Fit image in window"),
            ("list-add", "Add new layer"),
            ("list-remove", "Delete active layer"),
        ],
        "menu_items": [
            ("Flatten Image", "Flatten image layers"),
            ("Merge Down", "Merge active layer down"),
            ("Anchor Layer", "Anchor floating selection"),
            ("Crop to Selection", "Crop image to selection"),
            ("Invert Selection", "Invert active selection"),
            ("Feather...", "Feather selection edges"),
            ("Desaturate...", "Desaturate active layer"),
            ("Auto White Balance", "Apply Auto White Balance"),
            ("Export As...", "Export image"),
            ("Revert", "Revert image to disk version"),
        ],
        "sidebar_rows": [
            ("Lock Pixels", "Toggle Lock Pixels"),
            ("Lock Alpha Channel", "Toggle Lock Alpha Channel"),
            ("Show Layer Mask", "Toggle Show Layer Mask"),
            ("Snap to Guides", "Toggle Snap to Guides"),
            ("Color Management", "Toggle Color Management"),
        ],
        "action_buttons": ["Merge Visible", "Apply Mask", "Flatten", "Export PNG", "Reset Filters"],
        "body_lines": [
            "Active Layer: Foreground_Logo (1920x1080 RGBA)",
            "Selection: None  |  Opacity: 100.0%  |  Mode: Normal",
            "Color Profile: sRGB IEC61966-2.1 (8-bit integer)",
            "History: 14 undo steps available, 0 redo steps.",
        ],
    },
    {
        "app": "Files",
        "title": "Documents — Files",
        "menus": ["File", "Edit", "View", "Go", "Bookmarks", "Help"],
        "toolbar": [
            ("go-previous", "Go back"),
            ("go-next", "Go forward"),
            ("go-up", "Open parent folder"),
            ("go-home", "Go to Home folder"),
            ("view-refresh", "Reload folder"),
            ("edit-find", "Search files"),
            ("folder-new", "Create new folder"),
            ("edit-cut", "Cut selected files"),
            ("edit-copy", "Copy selected files"),
            ("edit-paste", "Paste files"),
            ("edit-delete", "Move to Trash"),
            ("view-list-symbolic", "Switch to list view"),
            ("view-grid-symbolic", "Switch to grid view"),
            ("document-properties", "Show file properties"),
        ],
        "menu_items": [
            ("Open With...", "Open selected file with application"),
            ("Extract Here", "Extract archive here"),
            ("Compress...", "Compress selected items"),
            ("Rename...", "Rename selected file"),
            ("Move to Trash", "Move item to Trash"),
            ("Restore from Trash", "Restore item from Trash"),
            ("Empty Trash", "Empty the Trash"),
            ("Paste Into Folder", "Paste clipboard into folder"),
            ("Copy Location", "Copy path to clipboard"),
            ("Properties", "Open file properties"),
        ],
        "sidebar_rows": [
            ("Show Hidden Files", "Toggle Show Hidden Files"),
            ("Sort Folders Before Files", "Toggle Sort Folders Before Files"),
            ("Show Thumbnails", "Toggle Show Thumbnails"),
            ("Allow Executing as Program", "Toggle Allow Executing as Program"),
            ("Index Folder Contents", "Toggle Index Folder Contents"),
        ],
        "action_buttons": ["Mount Drive", "Eject USB", "Extract Archive", "Share Folder", "Empty Trash"],
        "body_lines": [
            "Name                           Size       Modified",
            "architecture_notes.pdf         4.2 MB     Today 14:22",
            "dataset_checksums.sha256       18.4 KB    Today 11:05",
            "release_bundle_v2.tar.gz       142.8 MB   Yesterday",
            "quarterly_metrics.csv          812 KB     Dec 08",
        ],
    },
    {
        "app": "Settings",
        "title": "Settings — Network & System",
        "menus": ["System", "Network", "Privacy", "Sharing", "Users", "Updates"],
        "toolbar": [
            ("go-previous", "Previous settings page"),
            ("go-next", "Next settings page"),
            ("edit-find", "Search settings"),
            ("view-refresh", "Refresh network devices"),
            ("list-add", "Add VPN profile"),
            ("list-remove", "Remove selected profile"),
            ("emblem-system", "Configure adapter"),
            ("security-high", "Manage certificates"),
            ("network-wireless", "Wi-Fi settings"),
            ("bluetooth", "Bluetooth devices"),
        ],
        "menu_items": [
            ("Unlock Administrator Settings", "Unlock settings"),
            ("Forget Wi-Fi Network", "Forget selected Wi-Fi network"),
            ("Connect to Hidden Network...", "Connect to hidden Wi-Fi"),
            ("Turn On Wi-Fi Hotspot...", "Enable Wi-Fi Hotspot"),
            ("Reset Network Configuration", "Reset network configuration"),
            ("Check for Firmware Updates", "Check firmware updates"),
            ("Export Diagnostic Logs", "Export diagnostic logs"),
            ("Restore Defaults", "Restore default settings"),
        ],
        "sidebar_rows": [
            ("Automatic Time Zone", "Toggle Automatic Time Zone"),
            ("Wired 802.1X Security", "Toggle Wired 802.1X Security"),
            ("Remote Desktop Sharing", "Toggle Remote Desktop Sharing"),
            ("Firewall Packet Logging", "Toggle Firewall Packet Logging"),
            ("Automatic Security Updates", "Toggle Automatic Security Updates"),
            ("USB Device Protection", "Toggle USB Device Protection"),
        ],
        "action_buttons": ["Apply Changes", "Disconnect VPN", "Forget Network", "Install Updates", "Restart Service"],
        "body_lines": [
            "Interface: enp0s31f6 (Connected — 1000 Mb/s)",
            "IPv4 Address: 10.42.18.94/24   |   DNS: 10.42.0.1",
            "Note: Some settings are locked by system administrator policy.",
        ],
    },
    {
        "app": "Xournal++",
        "title": "lecture_09_notes.xopp — Xournal++",
        "menus": ["File", "Edit", "View", "Navigation", "Journal", "Tools", "Plugin", "Help"],
        "toolbar": [
            ("document-new", "New journal"),
            ("document-open", "Open notebook"),
            ("document-save", "Save notebook"),
            ("edit-cut", "Cut stroke"),
            ("edit-copy", "Copy stroke"),
            ("edit-paste", "Paste stroke"),
            ("edit-undo", "Undo stroke"),
            ("edit-redo", "Redo stroke"),
            ("go-first", "First page"),
            ("go-previous", "Previous page"),
            ("go-next", "Next page"),
            ("go-last", "Last page"),
            ("zoom-in", "Zoom in page"),
            ("zoom-out", "Zoom out page"),
            ("zoom-original", "Reset zoom to 100%"),
            ("audio-input-microphone", "Record audio annotation"),
            ("media-playback-start", "Play audio annotation"),
            ("media-playback-stop", "Stop audio playback"),
        ],
        "menu_items": [
            ("Delete Page", "Delete current page"),
            ("Duplicate Page", "Duplicate current page"),
            ("Append Page After", "Append new page"),
            ("Annotate PDF...", "Annotate PDF file"),
            ("Export as PDF", "Export notes as PDF"),
            ("Arrange Layer Up", "Move layer up"),
            ("Arrange Layer Down", "Move layer down"),
            ("Merge Layer Down", "Merge layer down"),
            ("Stop Recording", "Stop audio recording"),
            ("Clear Page", "Clear current page"),
        ],
        "sidebar_rows": [
            ("Pressure Sensitivity", "Toggle Pressure Sensitivity"),
            ("Snap to Grid", "Toggle Snap to Grid"),
            ("Show Layer Background", "Toggle Show Layer Background"),
            ("Draw Shape Recognizer", "Toggle Shape Recognizer"),
            ("Auto-Backup Journal", "Toggle Auto-Backup Journal"),
        ],
        "action_buttons": ["Insert LaTeX", "Merge Layer", "Delete Page", "Export PDF", "Start Recording"],
        "body_lines": [
            "Page 1 of 1  |  Layer 1 (Active)  |  Zoom: 100%",
            "Theorem 4.2: Every compact Hausdorff space is normal.",
            "Proof sketch: Separate point from closed set via open cover refinement.",
        ],
    },
    {
        "app": "Audacity / Media",
        "title": "podcast_ep14_master.aup3 — Audio Editor",
        "menus": ["File", "Edit", "Select", "View", "Transport", "Tracks", "Generate", "Effect", "Analyze"],
        "toolbar": [
            ("media-playback-pause", "Pause playback"),
            ("media-playback-start", "Play audio"),
            ("media-playback-stop", "Stop playback"),
            ("media-skip-backward", "Skip to start"),
            ("media-skip-forward", "Skip to end"),
            ("media-record", "Record track"),
            ("edit-cut", "Cut audio clip"),
            ("edit-copy", "Copy audio clip"),
            ("edit-paste", "Paste audio clip"),
            ("edit-undo", "Undo edit"),
            ("edit-redo", "Redo edit"),
            ("zoom-in", "Zoom in waveform"),
            ("zoom-out", "Zoom out waveform"),
            ("audio-volume-muted", "Mute selected track"),
        ],
        "menu_items": [
            ("Trim Audio", "Trim audio outside selection"),
            ("Silence Audio", "Silence selected audio"),
            ("Split Cut", "Split cut selection"),
            ("Join Clips", "Join selected audio clips"),
            ("Normalize Loudness...", "Normalize track loudness"),
            ("Noise Reduction...", "Apply noise reduction"),
            ("Mix and Render", "Mix and render tracks"),
            ("Export Selected Audio...", "Export selected audio"),
            ("Resample Track...", "Resample audio track"),
        ],
        "sidebar_rows": [
            ("Snap-To Samples", "Toggle Snap-To Samples"),
            ("Sync-Lock Tracks", "Toggle Sync-Lock Tracks"),
            ("Overdub Recording", "Toggle Overdub Recording"),
            ("Software Playthrough", "Toggle Software Playthrough"),
            ("Auto-Scroll During Playback", "Toggle Auto-Scroll"),
        ],
        "action_buttons": ["Apply Effect", "Mix & Render", "Normalize", "Export WAV", "Split Stereo"],
        "body_lines": [
            "Track 1: Host_Mic (Stereo, 48000 Hz, 32-bit float) — 00:14:32.400",
            "Selection: None  |  Project Rate: 48000 Hz  |  Status: Stopped",
        ],
    },
]

def flush_gtk(n=10, sleep_s=0.02):
    for _ in range(n):
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        time.sleep(sleep_s)

def grab_root_png(path: str):
    subprocess.run(["scrot", "-o", path], check=True)

def get_abs_bbox(win: Gtk.Window, widget: Gtk.Widget):
    alloc = widget.get_allocation()
    if alloc.width <= 4 or alloc.height <= 4:
        return None
    wx, wy = win.get_position()
    res = widget.translate_coordinates(win, 0, 0)
    if res is None:
        return None
    rx, ry = res
    # Account for client-side decoration / window origin via GdkWindow root coords
    gdk_win = widget.get_window()
    if gdk_win is not None:
        ox, oy = gdk_win.get_origin()[1], gdk_win.get_origin()[2]
        if widget.get_has_window():
            x1, y1 = ox, oy
        else:
            x1, y1 = ox + alloc.x, oy + alloc.y
    else:
        x1, y1 = wx + rx, wy + ry
    x2, y2 = x1 + alloc.width, y1 + alloc.height
    x1 = max(0, min(1919, int(x1)))
    y1 = max(0, min(1079, int(y1)))
    x2 = max(0, min(1919, int(x2)))
    y2 = max(0, min(1079, int(y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return [x1, y1, x2, y2]

import subprocess

def build_scene(profile, theme_name, icon_theme, dark_mode, rng, show_dropdown=False):
    settings = Gtk.Settings.get_default()
    settings.set_property("gtk-theme-name", theme_name)
    settings.set_property("gtk-icon-theme-name", icon_theme)
    settings.set_property("gtk-application-prefer-dark-theme", dark_mode)

    # Fullscreen desktop backdrop window (mimics Ubuntu top bar + wallpaper + maximized app)
    win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
    win.set_decorated(False)
    win.set_default_size(1920, 1080)
    win.move(0, 0)

    root_vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
    win.add(root_vbox)

    # Ubuntu top bar (28px dark panel)
    topbar = Gtk.HeaderBar()
    topbar.set_title(profile["title"])
    topbar.set_subtitle(profile["app"])
    topbar.set_show_close_button(True)
    root_vbox.pack_start(topbar, False, False, 0)

    # Menu bar
    menubar = Gtk.MenuBar()
    for m_txt in profile["menus"]:
        mi = Gtk.MenuItem(label=m_txt)
        menubar.append(mi)
    root_vbox.pack_start(menubar, False, False, 0)

    # Main toolbar with real system icons!
    tb = Gtk.Toolbar()
    tb.set_style(Gtk.ToolbarStyle.ICONS if rng.random() < 0.7 else Gtk.ToolbarStyle.BOTH_HORIZ)
    tb.set_icon_size(Gtk.IconSize.LARGE_TOOLBAR if rng.random() < 0.6 else Gtk.IconSize.SMALL_TOOLBAR)

    candidates = []  # (widget, bucket, instruction, raw_label)

    # Pick random subset of background controls to also be naturally disabled (realistic clutter!)
    tb_items = list(profile["toolbar"])
    for icon_name, desc in tb_items:
        img = Gtk.Image.new_from_icon_name(icon_name, Gtk.IconSize.LARGE_TOOLBAR)
        btn = Gtk.ToolButton(icon_widget=img, label=desc.split()[0])
        btn.set_tooltip_text(desc)
        tb.insert(btn, -1)
        candidates.append((btn, "small_icon", f"Click the '{desc}' button in the toolbar", desc))
    root_vbox.pack_start(tb, False, False, 0)

    # Main content area: Left sidebar (menus/properties/toggles) + Center workspace + Right panel (open menu or action buttons)
    main_hbox = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    main_hbox.set_margin_start(12)
    main_hbox.set_margin_end(12)
    main_hbox.set_margin_top(10)
    main_hbox.set_margin_bottom(10)
    root_vbox.pack_start(main_hbox, True, True, 0)

    # Left panel: realistic Ubuntu dropdown menu list OR tool options
    left_frame = Gtk.Frame(label="Edit / Actions Menu" if show_dropdown else "Quick Actions")
    left_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
    left_box.set_margin_start(8)
    left_box.set_margin_end(8)
    left_box.set_margin_top(8)
    left_box.set_margin_bottom(8)
    left_box.set_size_request(310, -1)
    left_frame.add(left_box)
    main_hbox.pack_start(left_frame, False, False, 0)

    for mlabel, mdesc in profile["menu_items"]:
        mb = Gtk.Button(label=mlabel)
        mb.set_relief(Gtk.ReliefStyle.NONE)
        mb.get_child().set_xalign(0.0)
        left_box.pack_start(mb, False, False, 1)
        candidates.append((mb, "menu_item", f"Click the '{mlabel}' menu item", mlabel))

    # Center panel: realistic document / workspace + bottom button bar
    center_vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
    main_hbox.pack_start(center_vbox, True, True, 0)

    doc_frame = Gtk.Frame(label=profile["title"])
    tv = Gtk.TextView()
    tv.set_editable(False)
    tv.set_left_margin(18)
    tv.set_top_margin(16)
    tv.set_wrap_mode(Gtk.WrapMode.WORD)
    tv.get_buffer().set_text("\n".join(profile["body_lines"]))
    doc_frame.add(tv)
    center_vbox.pack_start(doc_frame, True, True, 0)

    # Action button bar below workspace
    btn_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
    for btxt in profile["action_buttons"]:
        b = Gtk.Button(label=btxt)
        btn_bar.pack_start(b, False, False, 0)
        candidates.append((b, "button", f"Click the '{btxt}' button", btxt))
    center_vbox.pack_start(btn_bar, False, False, 0)

    # Right panel: Ubuntu Settings / Inspector rows (wide rows with Switches & CheckButtons!)
    right_frame = Gtk.Frame(label="Inspector & Preferences")
    right_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    right_box.set_margin_start(10)
    right_box.set_margin_end(10)
    right_box.set_margin_top(10)
    right_box.set_margin_bottom(10)
    right_box.set_size_request(380, -1)
    right_frame.add(right_box)
    main_hbox.pack_start(right_frame, False, False, 0)

    for rlabel, rdesc in profile["sidebar_rows"]:
        row_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        cb = Gtk.CheckButton(label=rlabel)
        cb.set_active(rng.random() < 0.5)
        row_box.pack_start(cb, True, True, 0)
        sw = Gtk.Switch()
        sw.set_active(rng.random() < 0.5)
        row_box.pack_end(sw, False, False, 0)
        right_box.pack_start(row_box, False, False, 2)
        candidates.append((cb, "wide_row", f"Click the '{rlabel}' checkbox", rlabel))
        candidates.append((sw, "switch", f"Toggle the '{rlabel}' switch", rlabel))

    # Status bar at bottom
    sb = Gtk.Statusbar()
    sb.push(0, f"{profile['app']}  |  Theme: {theme_name}  |  1920x1080  |  Ready")
    root_vbox.pack_end(sb, False, False, 0)

    # Set random realistic background sensitivity on non-target widgets (~25% disabled in background)
    for w, _, _, _ in candidates:
        w.set_sensitive(rng.random() > 0.22)

    win.show_all()
    flush_gtk(12, 0.025)
    return win, candidates

def main():
    rng = random.Random(20261213)
    records = []
    num_scenes = 84  # 84 diverse scenes x 3 paired targets = 252 Actionable + 252 Disabled = 504 native GTK3 items!
    t0 = time.time()

    for s_idx in range(num_scenes):
        profile = APP_PROFILES[s_idx % len(APP_PROFILES)]
        theme_name, icon_theme, dark_mode = THEMES[s_idx % len(THEMES)]
        win, candidates = build_scene(profile, theme_name, icon_theme, dark_mode, rng, show_dropdown=(s_idx % 2 == 0))

        # Pick 3 diverse buckets per scene (e.g. 1 small_icon, 1 menu_item, 1 button/wide_row/switch)
        by_b = {}
        for c in candidates:
            by_b.setdefault(c[1], []).append(c)
        chosen = []
        for bname in ("small_icon", "menu_item", "button", "wide_row", "switch"):
            if bname in by_b:
                chosen.append(rng.choice(by_b[bname]))
        rng.shuffle(chosen)
        chosen = chosen[:3]

        for t_idx, (widget, bucket, instr, raw_label) in enumerate(chosen):
            gid = f"gtk_{s_idx:03d}_{t_idx}_{bucket}"
            # 1. Native ACTIONABLE capture (sensitive=True)
            widget.set_sensitive(True)
            flush_gtk(6, 0.015)
            bbox = get_abs_bbox(win, widget)
            if bbox is None:
                continue
            tmp_act = "/tmp/shot_act.png"
            grab_root_png(tmp_act)
            act_name = f"{gid}_act.jpg"
            Image.open(tmp_act).convert("RGB").save(IMG_DIR / act_name, format="JPEG", quality=93)

            # 2. Native DISABLED capture (sensitive=False — 100% real GTK3/Yaru/Adwaita disabled render!)
            widget.set_sensitive(False)
            flush_gtk(6, 0.015)
            tmp_dis = "/tmp/shot_dis.png"
            grab_root_png(tmp_dis)
            dis_name = f"{gid}_dis.jpg"
            Image.open(tmp_dis).convert("RGB").save(IMG_DIR / dis_name, format="JPEG", quality=93)

            # Verify the disabled render actually changed pixels inside bbox (no invisible/unrendered bugs)
            im_a = Image.open(IMG_DIR / act_name).crop(tuple(bbox))
            im_d = Image.open(IMG_DIR / dis_name).crop(tuple(bbox))
            diff_px = sum(
                1 for pa, pd in zip(im_a.getdata(), im_d.getdata())
                if abs(pa[0] - pd[0]) + abs(pa[1] - pd[1]) + abs(pa[2] - pd[2]) > 8
            )
            if diff_px < 10:
                (IMG_DIR / act_name).unlink(missing_ok=True)
                (IMG_DIR / dis_name).unlink(missing_ok=True)
                continue

            base_meta = {
                "twin_group": gid,
                "source": f"native_ubuntu_gtk3_{theme_name.lower()}",
                "platform": "ubuntu",
                "bucket": bucket,
                "app": profile["app"],
                "theme": theme_name,
                "icon_theme": icon_theme,
                "dark_mode": dark_mode,
                "instruction": instr,
                "raw_label": raw_label,
                "target_box": bbox,
                "close_box": None,
                "width": 1920,
                "height": 1080,
                "diff_px": diff_px,
            }
            records.append({**base_meta, "id": f"{gid}_act", "state": "actionable", "image": act_name})
            records.append({**base_meta, "id": f"{gid}_dis", "state": "disabled", "image": dis_name})

        win.destroy()
        flush_gtk(5, 0.01)
        if (s_idx + 1) % 12 == 0 or s_idx == num_scenes - 1:
            print(f"[GTK3 Harvest] scene {s_idx + 1}/{num_scenes} | records={len(records)} | {time.time() - t0:.1f}s", flush=True)

    out_jsonl = OUT_DIR / "gtk_pairs.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    summary = {
        "total_records": len(records),
        "by_state": dict(Counter(r["state"] for r in records)),
        "by_bucket": dict(Counter(r["bucket"] for r in records)),
        "by_theme": dict(Counter(r["theme"] for r in records)),
        "wall_s": round(time.time() - t0, 1),
        "saved_to": str(out_jsonl),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("GTK3 HARVEST DONE:", json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


@app.function(image=gtk_image, cpu=4.0, memory=4096, timeout=1800, volumes={"/vol": vol})
def harvest_native_gtk3() -> dict[str, Any]:
    vol.reload()
    script_path = Path("/tmp/run_gtk_harvest.py")
    script_path.write_text(HARVEST_SCRIPT, encoding="utf-8")

    cmd = [
        "xvfb-run",
        "-a",
        "-s",
        "-screen 0 1920x1080x24 -ac +extension GLX +render -noreset",
        "dbus-run-session",
        "--",
        "/usr/bin/python3",
        str(script_path),
    ]
    print("EXEC:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"GTK3 harvest failed with exit code {proc.returncode}")
    summary_p = Path("/vol/muse_clickwise/data_ubuntu_gtk/summary.json")
    return json.loads(summary_p.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main() -> None:
    res = harvest_native_gtk3.remote()
    print("HARVEST SUMMARY:", json.dumps(res, indent=2), flush=True)
