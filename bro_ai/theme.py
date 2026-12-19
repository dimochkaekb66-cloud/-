"""Dark, clean visual theme for BRO AI."""
APP_STYLE = """
QMainWindow, QWidget {
    background-color: #0b1020;
    color: #e6edf7;
    font-family: "Segoe UI";
    font-size: 10pt;
}
QTabWidget::pane { border: 0; background: #0b1020; }
QTabBar::tab {
    background: transparent; color: #8391a8;
    padding: 12px 24px; margin: 5px;
    border-radius: 10px; font-weight: 600;
}
QTabBar::tab:selected {
    color: #ffffff; background: #1b2942;
    border: 1px solid #2d4265;
}
QTabBar::tab:hover:!selected { background: #141f33; color: #dce8f8; }
QWidget#sidebar { background-color: #111a2b; border: 1px solid #202f48; border-radius: 16px; }
QPushButton {
    background: #1a2941; color: #e8f0fc;
    border: 1px solid #2a3d5d; border-radius: 10px;
    padding: 10px 15px; font-weight: 650;
}
QPushButton:hover { background: #243957; border-color: #3b5b86; }
QPushButton:pressed { background: #142239; }
QPushButton:disabled {
    color: #68768c; background: #141d2c; border-color: #202b3d;
}
QPushButton#primaryButton {
    background: #3978ed; color: white; border: 1px solid #4d8aff;
}
QPushButton#primaryButton:hover { background: #4a87fa; }
QPushButton#subtleButton { background: #151f32; border: 1px solid #273650; }
QListWidget {
    background: #111a2b; color: #aab8cd;
    border: 1px solid #202f48; border-radius: 14px;
    outline: 0; padding: 6px;
}
QListWidget::item {
    background: transparent; border-radius: 8px;
    padding: 11px 9px; margin: 2px 0;
}
QListWidget::item:hover { background: #1a2940; color: #eff5ff; }
QListWidget::item:selected {
    background: #243b5e; color: #ffffff;
    border: 1px solid #365783;
}
QTextEdit, QLineEdit, QSpinBox {
    background: #0d1627; color: #e6edf7;
    border: 1px solid #263752; border-radius: 11px;
    padding: 10px 12px; selection-background-color: #3978ed;
}
QTextEdit:focus, QLineEdit:focus, QSpinBox:focus { border: 1px solid #4b8cff; }
QLineEdit { min-height: 24px; }
QSpinBox { min-width: 105px; }
QProgressBar {
    background: #0b1423; border: 1px solid #273750;
    border-radius: 7px; min-height: 13px; max-height: 13px;
    text-align: center; color: #dce8f8;
}
QProgressBar::chunk { background: #3978ed; border-radius: 6px; }
QProgressBar#lossBar::chunk { background: #f0a94c; }
QSplitter::handle { background: #1e2b40; width: 1px; }
QScrollBar:vertical { background: #0d1627; width: 10px; margin: 3px; }
QScrollBar::handle:vertical {
    background: #344660; border-radius: 4px; min-height: 25px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QToolTip {
    background: #18263b; color: #eff5ff;
    border: 1px solid #385477; padding: 6px;
}
QLabel#pageTitle { color: #f5f8ff; font-size: 19pt; font-weight: 750; }
QLabel#brand { color: #f5f8ff; font-size: 23pt; font-weight: 800; }
QLabel#brandSub { color: #7487a5; font-size: 8pt; font-weight: 700; }
QLabel#sectionHint, QLabel#muted { color: #8d9bb2; }
QLabel#sectionTitle { color: #f5f8ff; font-size: 12pt; font-weight: 700; }
QLabel#statusPill[offline="true"] { background: #302719; color: #f5c46b; border-color: #5e4825; }
QLabel#statusPill {
    background: #172b36; color: #77e0bb;
    border: 1px solid #245244; border-radius: 10px;
    padding: 7px 11px; font-weight: 600;
}
"""
