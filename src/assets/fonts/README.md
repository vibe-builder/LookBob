# SF Pro Typeface Resource Repository

This designated directory serves as the repository for Apple's SF Pro typeface collection, enabling the implementation of authentic macOS typographical aesthetics within the LookBob application framework.

## Essential Typeface Specifications

Procure SF Pro typeface resources from Apple's official developer repository:
- https://developer.apple.com/fonts/

Mandatory typeface artifacts (to be positioned within this directory):
- `SF-Pro-Display-Regular.ttf`
- `SF-Pro-Text-Regular.ttf` (optional supplementary weight specification)

## Intellectual Property Considerations

SF Pro typefaces constitute proprietary Apple intellectual property. Ensure appropriate licensing compliance prior to distribution or deployment scenarios.

## Degradation Strategy

In circumstances where SF Pro typefaces remain unavailable, the application will systematically transition to platform-appropriate alternatives:
- Microsoft Windows environment: Segoe UI Variable specification
- Cross-platform implementations: System default sans-serif typeface classification

## Implementation Protocol

Typeface resources are automatically assimilated during `ui.py` MainWindow initialization sequence:

```python
font_path = "assets/fonts/SF-Pro-Display-Regular.ttf"
font_id = QFontDatabase.addApplicationFont(font_path)
if font_id != -1:
    font_family = QFontDatabase.applicationFontFamilies(font_id)[0]
else:
    font_family = "Segoe UI Variable"  # Microsoft Windows alternative specification
```
