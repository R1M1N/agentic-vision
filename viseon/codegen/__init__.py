"""
Screenshot-to-Code Module

Generate HTML/CSS code from screenshots:
- Pixel-accurate HTML/CSS reconstruction
- UI component extraction and classification
- Design system token matching
- Multiple framework export (HTML, React, Vue, Tailwind)
- Responsive layout detection
- Color palette extraction
- Typography analysis

Uses the primary VLM (Qwen/Moondream) for intelligent code generation.
"""

import json
import logging
import re
import colorsys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class ExportFramework(Enum):
    """Supported export frameworks"""
    HTML_CSS = "html_css"
    HTML_TAILWIND = "html_tailwind"
    REACT = "react"
    REACT_TAILWIND = "react_tailwind"
    VUE = "vue"
    SVELTE = "svelte"


class ComponentType(Enum):
    """UI component types"""
    BUTTON = "button"
    INPUT = "input"
    TEXTAREA = "textarea"
    SELECT = "select"
    CHECKBOX = "checkbox"
    RADIO = "radio"
    TOGGLE = "toggle"
    CARD = "card"
    MODAL = "modal"
    NAVBAR = "navbar"
    SIDEBAR = "sidebar"
    FOOTER = "footer"
    HEADER = "header"
    LIST = "list"
    TABLE = "table"
    FORM = "form"
    IMAGE = "image"
    ICON = "icon"
    BADGE = "badge"
    AVATAR = "avatar"
    PROGRESS = "progress"
    SLIDER = "slider"
    TAB = "tab"
    DROPDOWN = "dropdown"
    TOOLTIP = "tooltip"
    ALERT = "alert"
    CONTAINER = "container"
    TEXT = "text"
    LINK = "link"
    DIVIDER = "divider"


@dataclass
class ExtractedColor:
    """Extracted color from screenshot"""
    hex: str
    rgb: Tuple[int, int, int]
    usage: str  # primary, secondary, background, text, accent
    frequency: float  # How often it appears (0-1)
    
    def to_css_var(self) -> str:
        return f"--color-{self.usage}: {self.hex};"


@dataclass
class ExtractedFont:
    """Extracted typography from screenshot"""
    family: str
    size_px: int
    weight: str  # normal, bold, light
    usage: str  # heading, body, caption
    color: str
    
    def to_css(self) -> str:
        return f"font-family: {self.family}; font-size: {self.size_px}px; font-weight: {self.weight};"


@dataclass
class UIComponent:
    """Extracted UI component"""
    component_type: ComponentType
    bounds: Tuple[int, int, int, int]  # x, y, width, height
    text_content: Optional[str] = None
    properties: Dict[str, Any] = field(default_factory=dict)
    children: List["UIComponent"] = field(default_factory=list)
    css_classes: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            "type": self.component_type.value,
            "bounds": self.bounds,
            "text": self.text_content,
            "properties": self.properties,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class DesignSystem:
    """Extracted design system tokens"""
    colors: List[ExtractedColor]
    fonts: List[ExtractedFont]
    spacing_scale: List[int]  # e.g., [4, 8, 16, 24, 32, 48]
    border_radius: List[int]  # e.g., [0, 4, 8, 16, 9999]
    shadows: List[str]
    
    def to_css_variables(self) -> str:
        lines = [":root {"]
        for color in self.colors:
            lines.append(f"  {color.to_css_var()}")
        for i, spacing in enumerate(self.spacing_scale):
            lines.append(f"  --spacing-{i}: {spacing}px;")
        for i, radius in enumerate(self.border_radius):
            lines.append(f"  --radius-{i}: {radius}px;")
        lines.append("}")
        return "\n".join(lines)


@dataclass
class GeneratedCode:
    """Generated code output"""
    html: str
    css: str
    framework: ExportFramework
    components: List[UIComponent]
    design_system: Optional[DesignSystem] = None
    
    def get_full_html(self) -> str:
        """Get complete HTML document"""
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Generated UI</title>
    <style>
{self.css}
    </style>
</head>
<body>
{self.html}
</body>
</html>"""


# =============================================================================
# SCREENSHOT ANALYZER
# =============================================================================

class ScreenshotAnalyzer:
    """
    Analyze screenshots for code generation.
    
    Extracts colors, typography, and layout information.
    """
    
    def __init__(self):
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def extract_colors(self, image: Image.Image, max_colors: int = 8) -> List[ExtractedColor]:
        """Extract dominant colors from screenshot"""
        # Resize for faster processing
        img = image.copy()
        img.thumbnail((200, 200))
        
        # Convert to RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Get all pixels
        pixels = list(img.getdata())
        
        # Simple color clustering
        from collections import Counter
        
        # Quantize colors (reduce to 64 levels per channel)
        def quantize(rgb):
            return tuple((c // 32) * 32 + 16 for c in rgb)
        
        quantized = [quantize(p) for p in pixels]
        color_counts = Counter(quantized)
        
        # Get top colors
        top_colors = color_counts.most_common(max_colors)
        total_pixels = len(pixels)
        
        # Classify colors by usage
        colors = []
        for i, (rgb, count) in enumerate(top_colors):
            frequency = count / total_pixels
            
            # Determine usage based on position and brightness
            r, g, b = rgb
            brightness = (r + g + b) / 3
            
            if i == 0:
                usage = "background" if brightness > 200 else "primary"
            elif i == 1:
                usage = "primary" if brightness < 200 else "text"
            elif brightness < 50:
                usage = "text"
            elif brightness > 240:
                usage = "background"
            else:
                usage = f"accent-{i}"
            
            hex_color = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            colors.append(ExtractedColor(
                hex=hex_color,
                rgb=rgb,
                usage=usage,
                frequency=frequency,
            ))
        
        return colors
    
    def analyze_layout(self, image: Image.Image) -> Dict[str, Any]:
        """Use VLM to analyze layout structure"""
        vlm = self._get_vlm()
        
        prompt = """Analyze this UI screenshot and describe the layout structure.

Identify:
1. LAYOUT TYPE: single-column, two-column, grid, sidebar+main, etc.
2. SECTIONS: header, navigation, main content, sidebar, footer
3. ALIGNMENT: left, center, right, justified
4. SPACING: tight, normal, loose

Format:
LAYOUT: [type]
SECTIONS: [list]
ALIGNMENT: [type]
SPACING: [type]
RESPONSIVE: [yes/no - looks mobile-friendly?]"""
        
        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        return {
            "layout": self._extract_field(text, "LAYOUT"),
            "sections": self._extract_field(text, "SECTIONS"),
            "alignment": self._extract_field(text, "ALIGNMENT"),
            "spacing": self._extract_field(text, "SPACING"),
            "responsive": "yes" in self._extract_field(text, "RESPONSIVE").lower(),
        }
    
    def _extract_field(self, text: str, field: str) -> str:
        pattern = rf"{field}:\s*(.+?)(?:\n|$)"
        match = re.search(pattern, text, re.IGNORECASE)
        return match.group(1).strip() if match else ""


# =============================================================================
# CODE GENERATOR
# =============================================================================

class ScreenshotToCode:
    """
    Generate HTML/CSS code from screenshots using VLM.
    
    Example:
        generator = ScreenshotToCode()
        
        # Generate code from screenshot
        result = generator.generate(screenshot, framework="html_css")
        
        print(result.html)
        print(result.css)
        
        # Save to file
        generator.save(result, "output.html")
    """
    
    def __init__(self):
        self._vlm = None
        self.analyzer = ScreenshotAnalyzer()
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def generate(
        self,
        image: Union[Image.Image, str, Path],
        framework: str = "html_css",
        include_design_system: bool = True,
        responsive: bool = True,
    ) -> GeneratedCode:
        """
        Generate code from screenshot.
        
        Args:
            image: Screenshot as PIL Image or path
            framework: Target framework (html_css, html_tailwind, react, vue)
            include_design_system: Extract and include CSS variables
            responsive: Generate responsive code
        
        Returns:
            GeneratedCode with HTML, CSS, components, and design system
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        
        # Convert framework string to enum
        try:
            export_framework = ExportFramework(framework.lower())
        except ValueError:
            export_framework = ExportFramework.HTML_CSS
        
        # Extract design system if requested
        design_system = None
        if include_design_system:
            colors = self.analyzer.extract_colors(image)
            design_system = DesignSystem(
                colors=colors,
                fonts=[],
                spacing_scale=[4, 8, 12, 16, 24, 32, 48, 64],
                border_radius=[0, 4, 8, 12, 16, 9999],
                shadows=[
                    "0 1px 3px rgba(0,0,0,0.12)",
                    "0 4px 6px rgba(0,0,0,0.1)",
                    "0 10px 20px rgba(0,0,0,0.15)",
                ],
            )
        
        # Generate code based on framework
        if export_framework in [ExportFramework.HTML_TAILWIND, ExportFramework.REACT_TAILWIND]:
            html, css = self._generate_tailwind(image, responsive)
        elif export_framework == ExportFramework.REACT:
            html, css = self._generate_react(image, responsive)
        elif export_framework == ExportFramework.VUE:
            html, css = self._generate_vue(image, responsive)
        else:
            html, css = self._generate_html_css(image, responsive, design_system)
        
        # Extract components
        components = self._extract_components(image)
        
        return GeneratedCode(
            html=html,
            css=css,
            framework=export_framework,
            components=components,
            design_system=design_system,
        )
    
    def _generate_html_css(
        self,
        image: Image.Image,
        responsive: bool,
        design_system: Optional[DesignSystem],
    ) -> Tuple[str, str]:
        """Generate vanilla HTML/CSS"""
        vlm = self._get_vlm()
        
        # Get design tokens as context
        css_vars = ""
        if design_system:
            css_vars = design_system.to_css_variables()
        
        prompt = f"""You are an expert frontend developer. Convert this UI screenshot to pixel-perfect HTML and CSS.

REQUIREMENTS:
1. Use semantic HTML5 elements
2. Use modern CSS (flexbox/grid)
3. Match colors and spacing exactly
4. {"Make it responsive with media queries" if responsive else "Fixed width layout"}
5. Use these CSS variables for colors:
{css_vars if css_vars else "Extract colors from the image"}

OUTPUT FORMAT:
First output the HTML (just the body content, no doctype/head):
```html
<div class="container">
  <!-- your HTML here -->
</div>
```

Then output the CSS:
```css
/* Your CSS here */
```

Generate COMPLETE, production-ready code. Be thorough and accurate."""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        # Parse HTML and CSS from response
        html = self._extract_code_block(text, "html")
        css = self._extract_code_block(text, "css")
        
        # Add design system variables to CSS
        if design_system and css:
            css = css_vars + "\n\n" + css
        
        return html, css
    
    def _generate_tailwind(self, image: Image.Image, responsive: bool) -> Tuple[str, str]:
        """Generate HTML with Tailwind CSS classes"""
        vlm = self._get_vlm()
        
        prompt = f"""You are an expert Tailwind CSS developer. Convert this UI screenshot to HTML with Tailwind classes.

REQUIREMENTS:
1. Use semantic HTML5 elements
2. Use Tailwind CSS utility classes only (no custom CSS)
3. Match the design exactly
4. {"Use responsive prefixes (sm:, md:, lg:)" if responsive else "Fixed width"}
5. Use modern Tailwind features (flex, grid, gap, etc.)

OUTPUT FORMAT:
```html
<div class="container mx-auto">
  <!-- your Tailwind HTML here -->
</div>
```

Generate COMPLETE code with all Tailwind classes. Be thorough."""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        html = self._extract_code_block(text, "html")
        
        # Tailwind CDN include
        css = """/* Add to your HTML head:
<script src="https://cdn.tailwindcss.com"></script>
*/"""
        
        return html, css
    
    def _generate_react(self, image: Image.Image, responsive: bool) -> Tuple[str, str]:
        """Generate React component"""
        vlm = self._get_vlm()
        
        prompt = f"""You are an expert React developer. Convert this UI screenshot to a React functional component.

REQUIREMENTS:
1. Use functional component with hooks if needed
2. Use CSS modules or styled-components syntax
3. Match the design exactly
4. {"Make it responsive" if responsive else "Fixed width"}
5. Use proper React patterns

OUTPUT FORMAT:
```jsx
export default function Component() {{
  return (
    <div className="container">
      {{/* your JSX here */}}
    </div>
  );
}}
```

Then the CSS:
```css
.container {{
  /* styles */
}}
```

Generate COMPLETE, production-ready code."""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        html = self._extract_code_block(text, "jsx") or self._extract_code_block(text, "javascript")
        css = self._extract_code_block(text, "css")
        
        return html, css
    
    def _generate_vue(self, image: Image.Image, responsive: bool) -> Tuple[str, str]:
        """Generate Vue component"""
        vlm = self._get_vlm()
        
        prompt = f"""You are an expert Vue.js developer. Convert this UI screenshot to a Vue 3 Single File Component.

REQUIREMENTS:
1. Use Vue 3 Composition API
2. Use scoped styles
3. Match the design exactly
4. {"Make it responsive" if responsive else "Fixed width"}

OUTPUT FORMAT:
```vue
<template>
  <div class="container">
    <!-- your template here -->
  </div>
</template>

<script setup>
// component logic if needed
</script>

<style scoped>
.container {{
  /* styles */
}}
</style>
```

Generate COMPLETE code."""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        vue_code = self._extract_code_block(text, "vue")
        
        return vue_code, ""
    
    def _extract_code_block(self, text: str, language: str) -> str:
        """Extract code block from text"""
        # Try markdown code block
        pattern = rf"```{language}\s*(.*?)```"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        # Try generic code block
        pattern = r"```\s*(.*?)```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        
        return ""
    
    def _extract_components(self, image: Image.Image) -> List[UIComponent]:
        """Extract UI components from screenshot"""
        vlm = self._get_vlm()
        
        prompt = """List all UI components visible in this screenshot.

For each component, specify:
- TYPE: button, input, card, navbar, etc.
- TEXT: any text content
- POSITION: approximate location (top-left, center, etc.)

Format each as:
[TYPE] "TEXT" at POSITION

Example:
[button] "Sign In" at top-right
[input] "Email address" at center
[card] "Product details" at left"""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        components = []
        pattern = r'\[(\w+)\]\s*"([^"]*)"'
        
        for match in re.finditer(pattern, text):
            comp_type = match.group(1).lower()
            text_content = match.group(2)
            
            try:
                component_type = ComponentType(comp_type)
            except ValueError:
                component_type = ComponentType.CONTAINER
            
            components.append(UIComponent(
                component_type=component_type,
                bounds=(0, 0, 0, 0),  # Would need detection for precise bounds
                text_content=text_content,
            ))
        
        return components
    
    def save(self, result: GeneratedCode, output_path: Union[str, Path]):
        """Save generated code to file"""
        output_path = Path(output_path)
        
        if result.framework == ExportFramework.HTML_CSS:
            # Save as single HTML file
            with open(output_path, 'w') as f:
                f.write(result.get_full_html())
        
        elif result.framework in [ExportFramework.REACT, ExportFramework.REACT_TAILWIND]:
            # Save as JSX file
            jsx_path = output_path.with_suffix('.jsx')
            with open(jsx_path, 'w') as f:
                f.write(result.html)
            
            if result.css:
                css_path = output_path.with_suffix('.css')
                with open(css_path, 'w') as f:
                    f.write(result.css)
        
        elif result.framework == ExportFramework.VUE:
            # Save as Vue SFC
            vue_path = output_path.with_suffix('.vue')
            with open(vue_path, 'w') as f:
                f.write(result.html)
        
        else:
            # Default: save HTML
            with open(output_path, 'w') as f:
                f.write(result.get_full_html())


# =============================================================================
# COMPONENT EXTRACTOR
# =============================================================================

class UIComponentExtractor:
    """
    Extract and classify UI components from screenshots.
    
    Example:
        extractor = UIComponentExtractor()
        components = extractor.extract(screenshot)
        
        for comp in components:
            print(f"{comp.component_type}: {comp.text_content}")
    """
    
    def __init__(self):
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def extract(self, image: Union[Image.Image, str, Path]) -> List[UIComponent]:
        """Extract all UI components from image"""
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        
        vlm = self._get_vlm()
        
        prompt = """Analyze this UI and list ALL interactive and visual components.

For EACH component provide:
TYPE: [button/input/card/navbar/image/text/link/icon/badge/form/table/list/modal/dropdown/toggle/checkbox/radio/slider/progress/tab/alert/container]
TEXT: [visible text or placeholder]
BOUNDS: [x%, y%, width%, height%] as percentages of image size
STATE: [default/hover/active/disabled/selected]
VARIANT: [primary/secondary/outline/ghost/destructive]

Output as JSON array:
[
  {"type": "button", "text": "Sign Up", "bounds": [80, 5, 10, 4], "state": "default", "variant": "primary"},
  ...
]"""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        # Parse JSON
        components = []
        try:
            # Find JSON in response
            json_match = re.search(r'\[.*\]', text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                
                for item in data:
                    try:
                        comp_type = ComponentType(item.get("type", "container"))
                    except ValueError:
                        comp_type = ComponentType.CONTAINER
                    
                    bounds = item.get("bounds", [0, 0, 0, 0])
                    
                    components.append(UIComponent(
                        component_type=comp_type,
                        bounds=tuple(bounds),
                        text_content=item.get("text"),
                        properties={
                            "state": item.get("state", "default"),
                            "variant": item.get("variant"),
                        },
                    ))
        except json.JSONDecodeError:
            pass
        
        return components
    
    def classify(self, image: Union[Image.Image, str, Path]) -> Dict[str, int]:
        """Count components by type"""
        components = self.extract(image)
        
        counts = {}
        for comp in components:
            type_name = comp.component_type.value
            counts[type_name] = counts.get(type_name, 0) + 1
        
        return counts


# =============================================================================
# DESIGN SYSTEM MATCHER
# =============================================================================

class DesignSystemMatcher:
    """
    Match screenshot elements against known design systems.
    
    Example:
        matcher = DesignSystemMatcher()
        
        # Register design systems
        matcher.register_system("tailwind", {...})
        matcher.register_system("material", {...})
        
        # Find best match
        match = matcher.match(screenshot)
        print(f"Best match: {match['system']} ({match['confidence']})")
    """
    
    # Common design system signatures
    KNOWN_SYSTEMS = {
        "tailwind": {
            "colors": ["#3b82f6", "#10b981", "#ef4444", "#f59e0b"],
            "spacing": [4, 8, 12, 16, 24, 32, 48],
            "radius": [4, 8, 12, 9999],
        },
        "material": {
            "colors": ["#1976d2", "#dc004e", "#f50057", "#9c27b0"],
            "spacing": [4, 8, 16, 24, 32, 40, 48],
            "radius": [4, 8, 16, 28],
        },
        "bootstrap": {
            "colors": ["#0d6efd", "#198754", "#dc3545", "#ffc107"],
            "spacing": [4, 8, 16, 24, 48],
            "radius": [4, 8, 12, 50],
        },
        "shadcn": {
            "colors": ["#18181b", "#fafafa", "#ef4444", "#22c55e"],
            "spacing": [4, 8, 12, 16, 24, 32],
            "radius": [6, 8, 12],
        },
    }
    
    def __init__(self):
        self.systems = dict(self.KNOWN_SYSTEMS)
        self.analyzer = ScreenshotAnalyzer()
    
    def register_system(self, name: str, tokens: Dict[str, Any]):
        """Register a custom design system"""
        self.systems[name] = tokens
    
    def match(self, image: Union[Image.Image, str, Path]) -> Dict[str, Any]:
        """Find best matching design system"""
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        
        # Extract colors from image
        colors = self.analyzer.extract_colors(image)
        extracted_hexes = [c.hex.lower() for c in colors]
        
        # Compare against known systems
        best_match = None
        best_score = 0
        
        for system_name, tokens in self.systems.items():
            system_colors = [c.lower() for c in tokens.get("colors", [])]
            
            # Calculate color overlap
            matches = sum(1 for c in extracted_hexes if any(
                self._color_distance(c, sc) < 30 for sc in system_colors
            ))
            
            score = matches / max(len(system_colors), 1)
            
            if score > best_score:
                best_score = score
                best_match = system_name
        
        return {
            "system": best_match or "custom",
            "confidence": round(best_score, 2),
            "extracted_colors": extracted_hexes,
            "recommendations": self._get_recommendations(best_match),
        }
    
    def _color_distance(self, hex1: str, hex2: str) -> float:
        """Calculate color distance"""
        def hex_to_rgb(h):
            h = h.lstrip('#')
            return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
        
        r1, g1, b1 = hex_to_rgb(hex1)
        r2, g2, b2 = hex_to_rgb(hex2)
        
        return ((r1-r2)**2 + (g1-g2)**2 + (b1-b2)**2) ** 0.5
    
    def _get_recommendations(self, system: Optional[str]) -> List[str]:
        """Get recommendations for the design system"""
        if system == "tailwind":
            return [
                "Use Tailwind utility classes",
                "Add `@tailwind base` imports",
                "Consider using `tailwind.config.js` for customization",
            ]
        elif system == "material":
            return [
                "Consider using MUI or Material Web",
                "Use 8px grid system",
                "Follow Material Design elevation guidelines",
            ]
        elif system == "bootstrap":
            return [
                "Use Bootstrap grid system",
                "Leverage Bootstrap components",
                "Consider Bootstrap Icons",
            ]
        elif system == "shadcn":
            return [
                "Use shadcn/ui components",
                "Leverage Radix UI primitives",
                "Use CSS variables for theming",
            ]
        return ["Custom design system detected"]


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

CODEGEN_TOOLS = [
    {
        "name": "screenshot_to_code",
        "description": "Convert a screenshot to HTML/CSS code. Generates pixel-accurate frontend code from any UI image.",
        "parameters": {
            "type": "object",
            "properties": {
                "framework": {
                    "type": "string",
                    "enum": ["html_css", "html_tailwind", "react", "react_tailwind", "vue"],
                    "description": "Target framework for code generation",
                    "default": "html_css"
                },
                "responsive": {
                    "type": "boolean",
                    "description": "Generate responsive code with media queries",
                    "default": True
                },
                "include_design_system": {
                    "type": "boolean",
                    "description": "Extract and include CSS variables for colors/spacing",
                    "default": True
                }
            },
            "required": []
        }
    },
    {
        "name": "extract_ui_components",
        "description": "Extract and classify all UI components from a screenshot (buttons, inputs, cards, etc.)",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "extract_color_palette",
        "description": "Extract the color palette from a screenshot including primary, secondary, and accent colors.",
        "parameters": {
            "type": "object",
            "properties": {
                "max_colors": {
                    "type": "integer",
                    "description": "Maximum number of colors to extract",
                    "default": 8
                }
            },
            "required": []
        }
    },
    {
        "name": "match_design_system",
        "description": "Identify which design system (Tailwind, Material, Bootstrap, etc.) a UI most closely matches.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "analyze_ui_layout",
        "description": "Analyze the layout structure of a UI (grid, flexbox, columns, sections).",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
]


def get_codegen_tool_definitions() -> List[Dict]:
    """Get codegen tool definitions"""
    return CODEGEN_TOOLS


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_generator: Optional[ScreenshotToCode] = None
_extractor: Optional[UIComponentExtractor] = None
_matcher: Optional[DesignSystemMatcher] = None


def get_generator() -> ScreenshotToCode:
    global _generator
    if _generator is None:
        _generator = ScreenshotToCode()
    return _generator


def get_extractor() -> UIComponentExtractor:
    global _extractor
    if _extractor is None:
        _extractor = UIComponentExtractor()
    return _extractor


def get_matcher() -> DesignSystemMatcher:
    global _matcher
    if _matcher is None:
        _matcher = DesignSystemMatcher()
    return _matcher


def screenshot_to_html(
    image: Union[Image.Image, str, Path],
    framework: str = "html_css",
) -> GeneratedCode:
    """Quick function to generate code from screenshot"""
    return get_generator().generate(image, framework)


def extract_components(image: Union[Image.Image, str, Path]) -> List[UIComponent]:
    """Quick function to extract components"""
    return get_extractor().extract(image)


def match_design_system(image: Union[Image.Image, str, Path]) -> Dict[str, Any]:
    """Quick function to match design system"""
    return get_matcher().match(image)
