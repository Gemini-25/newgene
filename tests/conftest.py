import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("LEAPS_HOME", os.path.join(os.path.dirname(__file__), ".leaps_home"))
