"""CustomTkinter desktop user interface components and views."""

from interface.components import (
    PALETTE,
    GestureGuideCard,
    SectionHeader,
    SliderSettingRow,
    StatCard,
    StatusPill,
    ThemePalette,
    ToggleSettingRow,
)
from interface.dashboard import (
    HomeDashboardScreen,
    InfoDocumentScreen,
    PerformanceMonitorScreen,
    VirtualMouseApp,
    launch_desktop_app,
)
from interface.live_tracking import (
    LiveTrackingScreen,
    PipelineTelemetry,
    VideoPreviewPanel,
    VirtualMousePipeline,
)
from interface.settings import GestureControlsScreen, MouseSettingsScreen

__all__ = [
    "GestureControlsScreen",
    "GestureGuideCard",
    "HomeDashboardScreen",
    "InfoDocumentScreen",
    "LiveTrackingScreen",
    "MouseSettingsScreen",
    "PALETTE",
    "PerformanceMonitorScreen",
    "PipelineTelemetry",
    "SectionHeader",
    "SliderSettingRow",
    "StatCard",
    "StatusPill",
    "ThemePalette",
    "ToggleSettingRow",
    "VideoPreviewPanel",
    "VirtualMouseApp",
    "VirtualMousePipeline",
    "launch_desktop_app",
]
