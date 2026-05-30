"""
Video Generator — creates a short explainer slideshow MP4 from meeting/document content.
Each slide covers one key point from the actual content with voice narration.
Uses moviepy + gTTS (Google Text-to-Speech) + Pillow for slide rendering.
"""

import os
import re
import textwrap
import tempfile
from PIL import Image, ImageDraw, ImageFont

# ── Slide colour themes (one per slide, cycles) ───────────────────────────────
THEMES = [
    {"bg": (30, 30, 60),    "accent": (99, 102, 241),  "text": (255, 255, 255), "sub": (180, 180, 220)},
    {"bg": (10, 60, 40),    "accent": (16, 185, 129),  "text": (255, 255, 255), "sub": (160, 220, 190)},
    {"bg": (60, 20, 20),    "accent": (239, 68, 68),   "text": (255, 255, 255), "sub": (220, 160, 160)},
    {"bg": (20, 40, 70),    "accent": (59, 130, 246),  "text": (255, 255, 255), "sub": (160, 190, 230)},
    {"bg": (50, 30, 10),    "accent": (245, 158, 11),  "text": (255, 255, 255), "sub": (230, 200, 140)},
    {"bg": (40, 10, 60),    "accent": (168, 85, 247),  "text": (255, 255, 255), "sub": (200, 160, 230)},
    {"bg": (10, 50, 60),    "accent": (6, 182, 212),   "text": (255, 255, 255), "sub": (140, 210, 220)},
]

W, H = 1280, 720  # 720p


def _get_font(size: int, bold: bool = False):
    """Load a system font, fall back to default if not found."""
    local_path = "fonts/DejaVuSans.ttf"
    if os.path.exists(local_path):
        return ImageFont.truetype(local_path, size)
    font_paths = [
        "fonts/DejaVuSans.ttf",  # Sabse upar ye rakhein
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int = 42) -> list:
    """Wrap text to fit slide width."""
    return textwrap.wrap(text, width=max_chars)


def _draw_rounded_rect(draw, xy, radius, fill):
    """Draw a rounded rectangle."""
    x1, y1, x2, y2 = xy
    draw.rectangle([x1 + radius, y1, x2 - radius, y2], fill=fill)
    draw.rectangle([x1, y1 + radius, x2, y2 - radius], fill=fill)
    draw.ellipse([x1, y1, x1 + 2*radius, y1 + 2*radius], fill=fill)
    draw.ellipse([x2 - 2*radius, y1, x2, y1 + 2*radius], fill=fill)
    draw.ellipse([x1, y2 - 2*radius, x1 + 2*radius, y2], fill=fill)
    draw.ellipse([x2 - 2*radius, y2 - 2*radius, x2, y2], fill=fill)


def _make_title_slide(title: str, subtitle: str, topics: list) -> Image.Image:
    """Create the opening title slide."""
    theme = THEMES[0]
    img = Image.new("RGB", (W, H), theme["bg"])
    draw = ImageDraw.Draw(img)

    # Background gradient effect (horizontal bands)
    for y in range(H):
        ratio = y / H
        r = int(theme["bg"][0] + (theme["accent"][0] - theme["bg"][0]) * ratio * 0.3)
        g = int(theme["bg"][1] + (theme["accent"][1] - theme["bg"][1]) * ratio * 0.3)
        b = int(theme["bg"][2] + (theme["accent"][2] - theme["bg"][2]) * ratio * 0.3)
        draw.line([(0, y), (W, y)], fill=(r, g, b))

    # Accent bar at top
    draw.rectangle([0, 0, W, 8], fill=theme["accent"])

    # Topic badges
    if topics:
        badge_x = 80
        for topic in topics[:4]:
            badge_w = len(topic) * 11 + 24
            _draw_rounded_rect(draw, [badge_x, 40, badge_x + badge_w, 72], 14,
                               (*theme["accent"], 180))
            font = _get_font(18)
            draw.text((badge_x + 12, 48), topic, font=font, fill=(255, 255, 255))
            badge_x += badge_w + 12

    # Main title
    font_title = _get_font(64, bold=True)
    lines = _wrap_text(title, max_chars=28)
    y = 160
    for line in lines[:3]:
        draw.text((80, y), line, font=font_title, fill=theme["text"])
        y += 78

    # Subtitle
    font_sub = _get_font(30)
    sub_lines = _wrap_text(subtitle, max_chars=55)
    y += 20
    for line in sub_lines[:2]:
        draw.text((80, y), line, font=font_sub, fill=theme["sub"])
        y += 42

    # Bottom bar
    draw.rectangle([0, H - 60, W, H], fill=(*theme["accent"][:3], 40))
    font_small = _get_font(22)
    draw.text((80, H - 42), "AI Meeting Summariser  ·  Auto-generated Summary Video",
              font=font_small, fill=(*theme["sub"][:3],))

    return img


def _make_keypoint_slide(number: int, point: str, total: int, theme: dict) -> Image.Image:
    """Create a key point slide."""
    img = Image.new("RGB", (W, H), theme["bg"])
    draw = ImageDraw.Draw(img)

    # Subtle gradient
    for y in range(H):
        ratio = y / H
        r = min(255, int(theme["bg"][0] * (1 + ratio * 0.15)))
        g = min(255, int(theme["bg"][1] * (1 + ratio * 0.15)))
        b = min(255, int(theme["bg"][2] * (1 + ratio * 0.15)))
        draw.line([(0, y), (W, y)], fill=(r, g, b))

    # Top accent bar
    draw.rectangle([0, 0, W, 8], fill=theme["accent"])

    # Section label
    font_label = _get_font(22)
    draw.text((80, 30), f"KEY POINT  {number} / {total}", font=font_label, fill=theme["accent"])

    # Large number badge
    _draw_rounded_rect(draw, [80, 80, 160, 160], 20, theme["accent"])
    font_num = _get_font(52, bold=True)
    draw.text((103, 88), str(number), font=font_num, fill=(255, 255, 255))

    # Key point text
    font_point = _get_font(46, bold=True)
    lines = _wrap_text(point, max_chars=36)
    y = 200
    for line in lines[:4]:
        draw.text((80, y), line, font=font_point, fill=theme["text"])
        y += 62

    # Decorative accent line
    draw.rectangle([80, y + 20, 80 + min(len(point) * 8, 600), y + 26], fill=theme["accent"])

    # Progress bar at bottom
    draw.rectangle([0, H - 12, W, H], fill=(50, 50, 50))
    progress = int(W * number / total)
    draw.rectangle([0, H - 12, progress, H], fill=theme["accent"])

    return img


def _make_action_slide(items: list, theme: dict) -> Image.Image:
    """Create an action items slide."""
    img = Image.new("RGB", (W, H), theme["bg"])
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, 8], fill=theme["accent"])

    font_title = _get_font(44, bold=True)
    draw.text((80, 40), "✅  Action Items", font=font_title, fill=theme["text"])
    draw.rectangle([80, 105, 500, 111], fill=theme["accent"])

    font_item = _get_font(28)
    font_badge = _get_font(20)
    y = 140
    for i, item in enumerate(items[:6], 1):
        text = item.get("text", "")
        assignee = item.get("assignee", "")

        # Bullet circle
        _draw_rounded_rect(draw, [80, y + 4, 110, y + 34], 15, theme["accent"])
        draw.text((90, y + 6), str(i), font=_get_font(18), fill=(255, 255, 255))

        # Item text
        short = text[:65] + "..." if len(text) > 65 else text
        draw.text((125, y + 4), short, font=font_item, fill=theme["text"])

        # Assignee badge
        if assignee:
            badge_text = f"👤 {assignee}"
            draw.text((125, y + 36), badge_text, font=font_badge, fill=theme["sub"])

        y += 80 if assignee else 60
        if y > H - 80:
            break

    return img


def _make_summary_slide(summary: str, theme: dict) -> Image.Image:
    """Create the summary slide."""
    img = Image.new("RGB", (W, H), theme["bg"])
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, 8], fill=theme["accent"])

    font_title = _get_font(44, bold=True)
    draw.text((80, 40), "📋  Summary", font=font_title, fill=theme["text"])
    draw.rectangle([80, 105, 380, 111], fill=theme["accent"])

    font_body = _get_font(30)
    # Take first 3 sentences of summary
    sentences = re.split(r'(?<=[.!?])\s+', summary)[:3]
    y = 140
    for sentence in sentences:
        lines = _wrap_text(sentence, max_chars=52)
        for line in lines:
            draw.text((80, y), line, font=font_body, fill=theme["text"])
            y += 44
        y += 10
        if y > H - 100:
            break

    return img


def _make_end_slide() -> Image.Image:
    """Create the closing slide."""
    theme = THEMES[0]
    img = Image.new("RGB", (W, H), theme["bg"])
    draw = ImageDraw.Draw(img)

    for y in range(H):
        ratio = y / H
        r = int(theme["bg"][0] + (theme["accent"][0] - theme["bg"][0]) * ratio * 0.4)
        g = int(theme["bg"][1] + (theme["accent"][1] - theme["bg"][1]) * ratio * 0.4)
        b = int(theme["bg"][2] + (theme["accent"][2] - theme["bg"][2]) * ratio * 0.4)
        draw.line([(0, y), (W, y)], fill=(r, g, b))

    draw.rectangle([0, 0, W, 8], fill=theme["accent"])

    font_big = _get_font(72, bold=True)
    draw.text((80, 220), "That's a wrap! 🎬", font=font_big, fill=theme["text"])

    font_sub = _get_font(32)
    draw.text((80, 340), "Generated by AI Meeting Summariser", font=font_sub, fill=theme["sub"])
    draw.text((80, 390), "Download the full PDF report for details.", font=font_sub, fill=theme["sub"])

    return img


def _tts_audio(text: str, lang: str, path: str) -> bool:
    """Generate TTS audio for a slide. Returns True if successful."""
    try:
        from gtts import gTTS
        # Map language codes
        lang_map = {
            "zh-CN": "zh", "zh-TW": "zh-TW",
            "pa": "pa", "ur": "ur",
        }
        tts_lang = lang_map.get(lang, lang[:2] if len(lang) > 2 else lang)
        tts = gTTS(text=text[:500], lang=tts_lang, slow=False)
        tts.save(path)
        return True
    except Exception as e:
        print(f"[VideoGen] TTS failed for lang={lang}: {e}")
        return False


def generate_summary_video(
    output_path: str,
    title: str,
    summary: str,
    key_points: list,
    action_items: list,
    topics: list = None,
    language: str = "en",
) -> str:
    """
    Generate a short explainer MP4 video from content.

    Args:
        output_path: Where to save the .mp4 file
        title: Title of the content (filename or topic)
        summary: Full summary text
        key_points: List of key point strings
        action_items: List of action item dicts
        topics: List of topic tags
        language: Output language code (e.g. 'en', 'hi')

    Returns:
        output_path if successful
    """
    from moviepy import ImageClip, AudioFileClip, concatenate_videoclips, CompositeAudioClip

    tmp_dir = tempfile.mkdtemp()
    clips = []

    def _make_clip(img: Image.Image, narration: str, duration_fallback: float = 4.0) -> object:
        """Convert a PIL image + narration text into a video clip."""
        # Save image
        img_path = os.path.join(tmp_dir, f"slide_{len(clips)}.png")
        img.save(img_path)

        # Generate TTS audio
        audio_path = os.path.join(tmp_dir, f"audio_{len(clips)}.mp3")
        has_audio = _tts_audio(narration, language, audio_path)

        if has_audio and os.path.exists(audio_path):
            audio_clip = AudioFileClip(audio_path)
            duration = audio_clip.duration + 0.5  # small pause after speech
            video_clip = ImageClip(img_path, duration=duration)
            video_clip = video_clip.with_audio(audio_clip)
        else:
            # No audio — use fixed duration
            duration = max(duration_fallback, len(narration.split()) * 0.4)
            video_clip = ImageClip(img_path, duration=duration)

        return video_clip

    # ── Slide 1: Title ────────────────────────────────────────────────────────
    clean_title = re.sub(r'\.\w+$', '', title).replace('_', ' ').replace('-', ' ').strip()
    if not clean_title or len(clean_title) < 3:
        clean_title = "Meeting Summary"

    # Try to make title more readable — title case
    if clean_title.islower() or clean_title.isupper():
        clean_title = clean_title.title()

    subtitle = f"Topics: {', '.join((topics or [])[:3])}" if topics else "AI-generated summary"
    title_img = _make_title_slide(clean_title, subtitle, topics or [])
    title_narration = f"Welcome. Here is a summary of {clean_title}. {subtitle}."
    clips.append(_make_clip(title_img, title_narration, duration_fallback=4.0))

    # ── Slides 2–N: Key Points ────────────────────────────────────────────────
    points = [kp for kp in key_points if kp and len(kp.strip()) > 10][:6]
    for i, point in enumerate(points, 1):
        theme = THEMES[i % len(THEMES)]
        slide_img = _make_keypoint_slide(i, point, len(points), theme)
        narration = f"Key point {i}. {point}"
        clips.append(_make_clip(slide_img, narration, duration_fallback=3.5))

    # ── Action Items slide ────────────────────────────────────────────────────
    if action_items:
        theme = THEMES[len(points) % len(THEMES)]
        action_img = _make_action_slide(action_items, theme)
        action_texts = [item.get("text", "") for item in action_items[:4]]
        narration = "Action items. " + ". ".join(action_texts[:3])
        clips.append(_make_clip(action_img, narration, duration_fallback=5.0))

    # ── Summary slide ─────────────────────────────────────────────────────────
    theme = THEMES[(len(points) + 1) % len(THEMES)]
    summary_img = _make_summary_slide(summary, theme)
    # Use first sentence of summary for narration
    first_sentence = re.split(r'(?<=[.!?])\s+', summary)[0] if summary else "End of summary."
    clips.append(_make_clip(summary_img, first_sentence, duration_fallback=5.0))

    # ── End slide ─────────────────────────────────────────────────────────────
    end_img = _make_end_slide()
    clips.append(_make_clip(end_img, "That is all. Download the full PDF report for more details.", duration_fallback=3.0))

    # ── Concatenate and export ────────────────────────────────────────────────
    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(
        output_path,
        fps=24,
        codec="libx264",
        audio_codec="aac",
        logger="bar",
    )
    final.close()

    # Cleanup temp files
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    return output_path
