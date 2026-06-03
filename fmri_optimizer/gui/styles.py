"""Qt stylesheet constants and theme management."""

DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #2b2b2b;
    color: #e0e0e0;
    font-family: "Segoe UI", "Helvetica Neue", sans-serif;
    font-size: 13px;
}
QTabWidget::pane { border: 1px solid #444; }
QTabBar::tab {
    background: #3c3c3c; color: #ccc; padding: 8px 18px;
    border: 1px solid #555; border-bottom: none;
    margin-right: 2px; border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}
QTabBar::tab:selected { background: #505050; color: #fff; }
QGroupBox {
    border: 1px solid #555; border-radius: 4px;
    margin-top: 10px; padding-top: 14px;
    font-weight: bold;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #3c3c3c; border: 1px solid #666;
    border-radius: 3px; padding: 4px 8px; color: #e0e0e0;
}
QPushButton {
    background: #4a90d9; color: white; border: none;
    border-radius: 4px; padding: 8px 16px; font-weight: bold;
}
QPushButton:hover { background: #5aa0e9; }
QPushButton:pressed { background: #3a80c9; }
QPushButton:disabled { background: #555; color: #888; }
QProgressBar {
    border: 1px solid #555; border-radius: 3px;
    text-align: center; background: #3c3c3c; color: #fff;
}
QProgressBar::chunk { background: #4a90d9; border-radius: 2px; }
QTableWidget {
    background: #333; gridline-color: #555;
    selection-background-color: #4a90d9;
}
QHeaderView::section { background: #3c3c3c; border: 1px solid #555; padding: 4px; }
QScrollBar:vertical { width: 10px; background: #2b2b2b; }
QScrollBar::handle:vertical { background: #555; border-radius: 4px; min-height: 20px; }
QStatusBar { background: #333; color: #aaa; }
"""

LIGHT_STYLE = """
QMainWindow, QWidget {
    font-family: "Segoe UI", "Helvetica Neue", sans-serif;
    font-size: 13px;
}
QGroupBox {
    border: 1px solid #ccc; border-radius: 4px;
    margin-top: 10px; padding-top: 14px;
    font-weight: bold;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; }
QPushButton {
    background: #4a90d9; color: white; border: none;
    border-radius: 4px; padding: 8px 16px; font-weight: bold;
}
QPushButton:hover { background: #5aa0e9; }
QPushButton:pressed { background: #3a80c9; }
QPushButton:disabled { background: #ccc; color: #888; }
QProgressBar {
    border: 1px solid #ccc; border-radius: 3px; text-align: center;
}
QProgressBar::chunk { background: #4a90d9; border-radius: 2px; }
"""