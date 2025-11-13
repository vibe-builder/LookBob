# SF Pro Font Assets

This directory is for embedding Apple's SF Pro fonts to achieve authentic macOS typography in LookBob.

## Required Fonts

Download SF Pro fonts from Apple's developer resources:
- https://developer.apple.com/fonts/

Required font files (place in this directory):
- `SF-Pro-Display-Regular.ttf`
- `SF-Pro-Text-Regular.ttf` (optional, for additional weights)

## Licensing Note

SF Pro fonts are proprietary Apple fonts. Ensure you have proper licensing before distribution.

## Fallback

If SF Pro fonts are not available, the application will automatically fall back to:
- Windows: Segoe UI Variable
- Cross-platform: System default sans-serif fonts

## Usage

Fonts are loaded automatically in `ui.py` MainWindow initialization:

```python
font_path = "assets/fonts/SF-Pro-Display-Regular.ttf"
font_id = QFontDatabase.addApplicationFont(font_path)
if font_id != -1:
    font_family = QFontDatabase.applicationFontFamilies(font_id)[0]
else:
    font_family = "Segoe UI Variable"  # Windows fallback
```
