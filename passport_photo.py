#!/usr/bin/env python3
"""
passport_photo.py — Crop a HEIC (or any Pillow-supported) photo to a
standard 45 × 35 mm passport photo with the face centred and background
removed (replaced with plain white, or any colour you choose).

Usage:
    python passport_photo.py input.heic [output.jpg]

Options:
    --no-bg-removal       Keep the original background
    --transparent         Save as PNG with transparent background
    --bg-color R,G,B      Background fill colour (default: 255,255,255)
    --dpi N               Output DPI (default: 300)

Dependencies:
    pip install pillow pillow-heif opencv-python
"""

import sys
import os
import argparse

import cv2
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

# ── Register HEIC/HEIF support with Pillow ─────────────────────────────────
register_heif_opener()


# ── Passport dimensions ────────────────────────────────────────────────────
PASSPORT_W_MM = 35
PASSPORT_H_MM = 45

OUTPUT_DPI   = 300
MM_PER_INCH  = 25.4

PASSPORT_W_PX = round(PASSPORT_W_MM / MM_PER_INCH * OUTPUT_DPI)   # 413 px
PASSPORT_H_PX = round(PASSPORT_H_MM / MM_PER_INCH * OUTPUT_DPI)   # 531 px

# ── Face positioning (ICAO Doc 9303) ──────────────────────────────────────
FACE_HEIGHT_RATIO   = 0.75   # face occupies 75 % of photo height
FACE_CENTRE_Y_RATIO = 0.50   # face centre sits 50 % down from top


# ─────────────────────────────────────────────────────────────────────────────
def load_image(path: str) -> Image.Image:
    """Load any Pillow-supported image (including HEIC) and fix EXIF rotation."""
    img = Image.open(path)
    try:
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    return img.convert("RGB")


# ─────────────────────────────────────────────────────────────────────────────
def detect_face(pil_img: Image.Image):
    """
    Detect the largest face using OpenCV's Haar cascade.
    Returns (x, y, w, h) or raises RuntimeError.
    """
    gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    for scale_factor, min_neighbours in [(1.1, 5), (1.05, 3), (1.03, 2)]:
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbours,
            minSize=(60, 60),
        )
        if len(faces):
            break

    if not len(faces):
        raise RuntimeError(
            "No face detected.\n"
            "Tips: make sure the face is well-lit, front-facing, and not obscured."
        )

    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    return faces[0]


# ─────────────────────────────────────────────────────────────────────────────
def crop_passport(pil_img: Image.Image, face_rect) -> Image.Image:
    """
    Crop pil_img to a 35×45 mm passport photo centred on face_rect,
    then resample to PASSPORT_W_PX × PASSPORT_H_PX at 300 DPI.
    """
    img_w, img_h = pil_img.size
    fx, fy, fw, fh = face_rect

    head_top_offset    = int(fh * 0.20)
    head_bottom_offset = int(fh * 0.05)
    head_h = fh + head_top_offset + head_bottom_offset

    crop_h = head_h / FACE_HEIGHT_RATIO
    crop_w = crop_h * (PASSPORT_W_MM / PASSPORT_H_MM)

    face_cx = fx + fw / 2
    crop_left  = face_cx - crop_w / 2
    crop_right = face_cx + crop_w / 2

    face_cy  = (fy - head_top_offset) + head_h * 0.5
    crop_top    = face_cy - crop_h * FACE_CENTRE_Y_RATIO
    crop_bottom = face_cy + crop_h * (1 - FACE_CENTRE_Y_RATIO)

    pad_left   = max(0, -crop_left)
    pad_top    = max(0, -crop_top)
    pad_right  = max(0, crop_right - img_w)
    pad_bottom = max(0, crop_bottom - img_h)

    box = (
        int(max(0, crop_left)),
        int(max(0, crop_top)),
        int(min(img_w, crop_right)),
        int(min(img_h, crop_bottom)),
    )
    cropped = pil_img.crop(box)

    if any(p > 0 for p in (pad_left, pad_top, pad_right, pad_bottom)):
        canvas = Image.new("RGB", (int(round(crop_w)), int(round(crop_h))), (255, 255, 255))
        canvas.paste(cropped, (int(pad_left), int(pad_top)))
        cropped = canvas

    return cropped.resize((PASSPORT_W_PX, PASSPORT_H_PX), Image.LANCZOS)


# ─────────────────────────────────────────────────────────────────────────────
def remove_background(pil_img: Image.Image,
                      face_rect_scaled,
                      bg_color=(255, 255, 255),
                      transparent: bool = False) -> Image.Image:
    """
    Remove the background from *pil_img* (already cropped to passport size)
    using OpenCV GrabCut seeded from the face bounding box.

    Returns an RGBA image if *transparent* is True, otherwise RGB with the
    background filled with *bg_color*.
    """
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w   = cv_img.shape[:2]

    # ── Seed rectangle: shrink inward slightly so GrabCut treats outer
    #    region as definite background ──────────────────────────────────────
    margin = int(min(w, h) * 0.04)
    rect   = (margin, margin, w - 2 * margin, h - 2 * margin)

    mask      = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    # Hint: face area is definitely foreground
    fx, fy, fw, fh = face_rect_scaled
    # Clamp to image
    fx1, fy1 = max(0, fx), max(0, fy)
    fx2, fy2 = min(w, fx + fw), min(h, fy + fh)
    mask[fy1:fy2, fx1:fx2] = cv2.GC_FGD   # probable foreground seed

    cv2.grabCut(cv_img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

    # Re-run with the face hint for better results
    cv2.grabCut(cv_img, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)

    # Build binary foreground mask
    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # ── Light morphological clean-up ──────────────────────────────────────
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask  = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_mask  = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    # ── Optional: feather the mask edges for a softer result ──────────────
    fg_mask_f = cv2.GaussianBlur(fg_mask, (7, 7), 0)

    # Combine into RGBA
    rgb   = np.array(pil_img)
    alpha = fg_mask_f
    rgba  = np.dstack([rgb, alpha])
    result_rgba = Image.fromarray(rgba, "RGBA")

    if transparent:
        return result_rgba

    # Composite over the chosen background colour
    bg = Image.new("RGBA", result_rgba.size, bg_color + (255,))
    composite = Image.alpha_composite(bg, result_rgba)
    return composite.convert("RGB")


# ─────────────────────────────────────────────────────────────────────────────
def scale_face_to_crop(face_rect, original_img_size, crop_box, target_size):
    """
    Map face_rect from original image coordinates into the final passport
    pixel coordinates so GrabCut can use it as a seed.
    """
    orig_w, orig_h = original_img_size
    tgt_w,  tgt_h  = target_size
    left, top, right, bottom = crop_box

    crop_w = right  - left
    crop_h = bottom - top

    fx, fy, fw, fh = face_rect
    # Shift to crop-relative coords
    fx_rel = fx - left
    fy_rel = fy - top
    # Scale to passport pixel size
    sx = tgt_w / crop_w
    sy = tgt_h / crop_h
    return (
        int(fx_rel * sx),
        int(fy_rel * sy),
        int(fw     * sx),
        int(fh     * sy),
    )


# ─────────────────────────────────────────────────────────────────────────────
def build_output_path(input_path: str, transparent: bool = False) -> str:
    base, _ = os.path.splitext(input_path)
    ext = ".png" if transparent else ".jpg"
    return base + "_passport" + ext


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Crop a HEIC photo to a 45×35 mm passport photo with background removal."
    )
    parser.add_argument("input",  help="Input HEIC (or JPG/PNG) file.")
    parser.add_argument("output", nargs="?", default=None,
                        help="Output path (default: <input>_passport.jpg/.png).")
    parser.add_argument("--dpi", type=int, default=OUTPUT_DPI,
                        help=f"Output DPI (default: {OUTPUT_DPI}).")
    parser.add_argument("--no-bg-removal", action="store_true",
                        help="Skip background removal.")
    parser.add_argument("--transparent", action="store_true",
                        help="Save with transparent background (PNG).")
    parser.add_argument("--bg-color", default="255,255,255",
                        help="Background R,G,B (default: 255,255,255 — white).")
    args = parser.parse_args()

    try:
        bg_color = tuple(int(c) for c in args.bg_color.split(","))
        assert len(bg_color) == 3
    except Exception:
        parser.error("--bg-color must be three comma-separated integers, e.g. 200,220,255")

    use_png = args.transparent or (args.output or "").lower().endswith(".png")
    output_path = args.output or build_output_path(args.input, use_png)

    print(f"Loading  : {args.input}")
    img = load_image(args.input)
    print(f"Image    : {img.size[0]} × {img.size[1]} px")

    print("Detecting face …")
    face = detect_face(img)
    print(f"Face     : x={face[0]}, y={face[1]}, w={face[2]}, h={face[3]}")

    print("Cropping passport photo …")
    passport = crop_passport(img, face)

    if not args.no_bg_removal:
        print("Removing background …")
        # Compute what crop_box was used (reproduce the logic to get the box)
        img_w, img_h = img.size
        fx, fy, fw, fh = face
        head_top_offset = int(fh * 0.20)
        head_bottom_offset = int(fh * 0.05)
        head_h = fh + head_top_offset + head_bottom_offset
        crop_h = head_h / FACE_HEIGHT_RATIO
        crop_w = crop_h * (PASSPORT_W_MM / PASSPORT_H_MM)
        face_cx = fx + fw / 2
        crop_left  = face_cx - crop_w / 2
        crop_top_  = (fy - head_top_offset) + head_h * 0.5 - crop_h * FACE_CENTRE_Y_RATIO
        crop_right = crop_left + crop_w
        crop_bottom = crop_top_ + crop_h
        crop_box = (
            int(max(0, crop_left)), int(max(0, crop_top_)),
            int(min(img_w, crop_right)), int(min(img_h, crop_bottom)),
        )
        face_in_passport = scale_face_to_crop(
            face, img.size, crop_box, (PASSPORT_W_PX, PASSPORT_H_PX)
        )
        passport = remove_background(
            passport, face_in_passport,
            bg_color=bg_color,
            transparent=args.transparent,
        )

    print(f"Output   : {passport.size[0]} × {passport.size[1]} px  "
          f"({PASSPORT_W_MM} × {PASSPORT_H_MM} mm @ {args.dpi} DPI)")

    save_kwargs = {"dpi": (args.dpi, args.dpi)}
    if use_png:
        passport.save(output_path, "PNG", **save_kwargs)
    else:
        passport.save(output_path, "JPEG", quality=95, **save_kwargs)

    print(f"Saved    : {output_path}")
    print("Done ✓")


if __name__ == "__main__":
    main()
