from typing import Literal, Dict, Tuple, Optional
import pymupdf

ConfidenceLevel = Literal["HIGH", "MEDIUM", "LOW"]
AnnotationType = Literal["citation", "abbreviation", "symbol"]


class ConfidenceVisualizer:
    """
    Multi-channel visual encoding for confidence levels.

    Uses 3 redundant visual channels to ensure perception across
    diverse user populations (including colorblind users):
    1. Color (hue)
    2. Opacity (alpha)
    3. Icon prefix (symbolic)
    """

    CONFIDENCE_SCHEME = {
        "HIGH": {
            "color": (0.0, 0.45, 0.0),
            "alpha": 1.0,
            "icon": "",
            "description": "Extracted from document",
        },
        "MEDIUM": {
            "color": (0.7, 0.35, 0.0),
            "alpha": 0.85,
            "icon": "≈",
            "description": "LLM inferred with moderate confidence",
        },
        "LOW": {
            "color": (0.55, 0.0, 0.0),
            "alpha": 1.0,
            "icon": "?",
            "description": "LLM inferred with low confidence",
        }
    }

    @classmethod
    def get_color(cls, confidence: ConfidenceLevel) -> Tuple[float, float, float]:
        """
        Get RGB color tuple for confidence level.

        Returns values in range [0, 1] compatible with PyMuPDF.
        """
        return cls.CONFIDENCE_SCHEME[confidence]["color"]

    @classmethod
    def get_alpha(cls, confidence: ConfidenceLevel) -> float:
        """Get opacity value for confidence level."""
        return cls.CONFIDENCE_SCHEME[confidence]["alpha"]

    @classmethod
    def get_icon(cls, confidence: ConfidenceLevel) -> str:
        """Get Unicode icon for confidence level."""
        return cls.CONFIDENCE_SCHEME[confidence]["icon"]

    @classmethod
    def get_description(cls, confidence: ConfidenceLevel) -> str:
        """Get human-readable description of confidence level."""
        return cls.CONFIDENCE_SCHEME[confidence]["description"]

    @classmethod
    def format_annotation(
        cls,
        term: str,
        definition: str,
        confidence: ConfidenceLevel,
        include_icon: bool = True
    ) -> str:
        """
        Format annotation text with icon prefix.

        Args:
            term: The term being annotated (e.g., "CNN", "[14]")
            definition: The definition/expansion
            confidence: Confidence level
            include_icon: Whether to prepend confidence icon

        Returns:
            Formatted string ready for rendering
        """
        icon = cls.get_icon(confidence) if include_icon else ""
        if icon:
            return f"{icon} {term}: {definition}"
        return f"{term}: {definition}"

    @classmethod
    def map_source_to_confidence(
        cls,
        source: str,
        critique_result: str = None
    ) -> ConfidenceLevel:
        """
        Map extraction source and critique to confidence level.

        Args:
            source: "extracted" or "inferred" from LLM
            critique_result: Optional critique judgment ("HIGH", "MEDIUM", "LOW")

        Returns:
            Confidence level for visual encoding
        """
        if source == "extracted":
            return "HIGH"

        if critique_result:
            if critique_result == "HIGH":
                return "MEDIUM"
            elif critique_result == "MEDIUM":
                return "MEDIUM"
            else:
                return "LOW"

        return "MEDIUM"


class TypographyOptimizer:
    """
    Typography system for readable margin annotations.
    """

    FONT_SIZE = 5  # pt — fixed, matches original proven-readable size

    @classmethod
    def get_font_size(cls, text: str = "", available_width: float = 0) -> float:
        """Return fixed font size. Dynamic scaling caused inconsistent rendering."""
        return cls.FONT_SIZE

    @classmethod
    def get_line_height(cls, font_size: float) -> float:
        """Get line height for font size."""
        return font_size * 1.2


class LayoutOptimizer:
    """
    Advanced margin layout algorithm for annotation placement.

    Implements a greedy-with-backtracking approach to maximize
    annotation density while maintaining readability.
    """

    MIN_SPACING = 8  # pt - minimum vertical spacing between annotations
    PROXIMITY_WEIGHT = 0.5  # Weight for proximity to source
    SPACING_WEIGHT = 0.3    # Weight for annotation spacing
    BALANCE_WEIGHT = 0.2    # Weight for margin balance

    def __init__(self, page: pymupdf.Page, content_bbox: pymupdf.Rect):
        """
        Initialize layout optimizer for a page.

        Args:
            page: PyMuPDF page object
            content_bbox: Bounding box of main content area
        """
        self.page = page
        self.content_bbox = content_bbox
        self.placed_annotations = []
        self.left_margin_count = 0
        self.right_margin_count = 0

    def find_optimal_position(
        self,
        target_y: float,
        text_height: float,
        margin_side: Literal["left", "right"],
        margin_bbox: pymupdf.Rect
    ) -> Optional[pymupdf.Rect]:
        """
        Find optimal position for annotation in margin.

        Args:
            target_y: Desired Y coordinate (aligned with source)
            text_height: Height of annotation text block
            margin_side: Which margin to use
            margin_bbox: Bounding box of margin area

        Returns:
            Optimal bounding box for annotation, or None if no space
        """
        candidate_y = target_y

        max_offset = 100
        step = 5

        for offset in range(0, max_offset, step):
            for dy in [offset, -offset]:
                test_y = candidate_y + dy

                # Check bounds
                if test_y < margin_bbox.y0 or test_y + text_height > margin_bbox.y1:
                    continue

                # Create candidate bbox
                test_bbox = pymupdf.Rect(
                    margin_bbox.x0,
                    test_y,
                    margin_bbox.x1,
                    test_y + text_height
                )

                if not self._has_collision(test_bbox):
                    return test_bbox

        return None

    def _has_collision(self, bbox: pymupdf.Rect) -> bool:
        """
        Check if bbox collides with existing annotations or page content.

        Includes MIN_SPACING buffer for readability.
        """
        # Add spacing buffer
        buffered_bbox = pymupdf.Rect(
            bbox.x0,
            bbox.y0 - self.MIN_SPACING / 2,
            bbox.x1,
            bbox.y1 + self.MIN_SPACING / 2
        )

        # Check against placed annotations
        for placed_bbox in self.placed_annotations:
            if buffered_bbox.intersects(placed_bbox):
                return True

        # Check against existing page content
        blocks = self.page.get_text("blocks")
        for block in blocks:
            block_bbox = pymupdf.Rect(block[:4])
            if buffered_bbox.intersects(block_bbox):
                return True

        return False

    def mark_placed(self, bbox: pymupdf.Rect, margin_side: Literal["left", "right"]):
        """Record annotation placement."""
        self.placed_annotations.append(bbox)
        if margin_side == "left":
            self.left_margin_count += 1
        else:
            self.right_margin_count += 1

    def get_margin_balance(self) -> float:
        """Calculate margin balance score (0 = balanced, higher = imbalanced)."""
        return abs(self.left_margin_count - self.right_margin_count)
