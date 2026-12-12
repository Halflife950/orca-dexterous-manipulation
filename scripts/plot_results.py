"""Regenerate the fresh Z endpoint figure in the release's paper style."""
import matplotlib.pyplot as plt
from visuals.figures import STYLE, z_outcomes

if __name__ == "__main__":
    with plt.style.context(STYLE):
        z_outcomes()
