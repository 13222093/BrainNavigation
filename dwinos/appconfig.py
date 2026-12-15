"""Constants used by the whole program (colours, rates, registration settings).

Named appconfig.py, not config.py: tracking_b has its own module called `config`,
and two modules with the same name would collide.
"""

APP_NAME = "DwiNOS"
APP_FULL_NAME = "Dwi Navigasi Optik Sederhana"
APP_VERSION = "3.65-ex"

TICK_HZ = 60                  # how often the main timer reads the stylus and redraws
REG_SAMPLES = 30              # frames averaged per recorded point
REG_TIMEOUT_S = 10.0          # give up a recording after this long
REG_MAX_SPREAD_MM = 0.5       # spread above this = the hand moved: record again

# status shown to the user
STATUS_TEXT = {"off": "MATI", "starting": "MENUNGGU", "tracking": "TERLACAK",
               "lost": "HILANG", "error": "GALAT"}
STATUS_COLOR = {"off": "#777777", "starting": "#e0c040", "tracking": "#30d060",
                "lost": "#ff9a00", "error": "#ff4040"}

CROSSHAIR_OK = "#00ff66"      # slice crosshair while the stylus is tracked and inside the scan
CROSSHAIR_LOST = "#ff9a00"    # dashed orange: lost or outside the scan
SURFACE_COLOR = (0.87, 0.80, 0.72)
STYLUS_COLOR = (1.0, 0.12, 0.12)
STYLUS_LOST_COLOR = (0.55, 0.55, 0.55)
POINT_COLOR = (0.25, 0.8, 1.0)       # registration point on the scan
MEASURED_COLOR = (0.2, 1.0, 0.35)    # where the stylus recorded it (after registration)
SELECTED_COLOR = (1.0, 0.85, 0.1)    # the point selected in the registration table

STYLE = """
QWidget { font-size: 13px; }
QPushButton#big { font-size: 17px; font-weight: 600; padding: 18px; border-radius: 8px;
                  background: #2c3e57; border: 1px solid #3d5675; }
QPushButton#big:disabled { color: #6b6b72; background: #2a2a30; border-color: #333; }
QPushButton#quit { background: #6b2525; border: 1px solid #8a3232; border-radius: 6px;
                   padding: 6px 14px; font-weight: 600; }
QFrame#card { background: #222228; border: 1px solid #34343c; border-radius: 10px; }
"""


def dark_palette():
    from PyQt5.QtGui import QColor, QPalette
    pal = QPalette()
    for role, rgb in ((QPalette.Window, (26, 26, 30)), (QPalette.WindowText, (212, 212, 218)),
                      (QPalette.Base, (16, 16, 20)), (QPalette.AlternateBase, (40, 40, 46)),
                      (QPalette.Text, (212, 212, 218)), (QPalette.Button, (40, 40, 46)),
                      (QPalette.ButtonText, (212, 212, 218)), (QPalette.Highlight, (0, 112, 220)),
                      (QPalette.HighlightedText, (255, 255, 255)), (QPalette.ToolTipBase, (40, 40, 46)),
                      (QPalette.ToolTipText, (212, 212, 218))):
        pal.setColor(role, QColor(*rgb))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(110, 110, 115))
    return pal
