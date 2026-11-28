import os

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D
import matplotlib.font_manager as fm

# Optional Times New Roman file, relative to this script.
font_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "TIMES.TTF")
if os.path.isfile(font_path):
    fm.fontManager.addfont(font_path)
    fm.ft2font.FT2Font(str(font_path))
    plt.rcParams['font.family'] = 'Times New Roman'

plt.rcParams['font.size'] = 20


def radar_factory(num_vars, frame='circle'):
    """
    Create a radar chart with `num_vars` axes.

    This function creates a RadarAxes projection and registers it.

    Parameters
    ----------
    num_vars : int
        Number of variables for radar chart.
    frame : {'circle', 'polygon'}
        Shape of frame surrounding axes.

    """
    # calculate evenly-spaced axis angles
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    class RadarTransform(PolarAxes.PolarTransform):

        def transform_path_non_affine(self, path):
            # Paths with non-unit interpolation steps correspond to gridlines,
            # in which case we force interpolation (to defeat PolarTransform's
            # autoconversion to circular arcs).
            if path._interpolation_steps > 1:
                path = path.interpolated(num_vars)
            return Path(self.transform(path.vertices), path.codes)

    class RadarAxes(PolarAxes):

        name = 'radar'
        PolarTransform = RadarTransform

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # rotate plot such that the first axis is at the top
            self.set_theta_zero_location('N')

        def fill(self, *args, closed=True, **kwargs):
            """Override fill so that line is closed by default"""
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            """Override plot so that line is closed by default"""
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        def _close_line(self, line):
            x, y = line.get_data()
            # FIXME: markers at x[0], y[0] get doubled-up
            if x[0] != x[-1]:
                x = np.append(x, x[0])
                y = np.append(y, y[0])
                line.set_data(x, y)

        def set_varlabels(self, labels):
            self.set_thetagrids(np.degrees(theta), labels)

        def _gen_axes_patch(self):
            # The Axes patch must be centered at (0.5, 0.5) and of radius 0.5
            # in axes coordinates.
            if frame == 'circle':
                return Circle((0.5, 0.5), 0.5)
            elif frame == 'polygon':
                return RegularPolygon((0.5, 0.5), num_vars,
                                      radius=.5, edgecolor="k")
            else:
                raise ValueError("Unknown value for 'frame': %s" % frame)

        def _gen_axes_spines(self):
            if frame == 'circle':
                return super()._gen_axes_spines()
            elif frame == 'polygon':
                # spine_type must be 'left'/'right'/'top'/'bottom'/'circle'.
                spine = Spine(axes=self,
                              spine_type='circle',
                              path=Path.unit_regular_polygon(num_vars))
                # unit_regular_polygon gives a polygon of radius 1 centered at
                # (0, 0) but we want a polygon of radius 0.5 centered at (0.5,
                # 0.5) in axes coordinates.
                spine.set_transform(Affine2D().scale(.5).translate(.5, .5)
                                    + self.transAxes)
                return {'polar': spine}
            else:
                raise ValueError("Unknown value for 'frame': %s" % frame)

    register_projection(RadarAxes)
    return theta


def example_data():
    data = [
        ["CPGC-X", "UCODE-X", "SCDNC",  "E2G2", "SSGCAE",  "DCAT"],
        ('Fb_1684', [
            [0.4126, 0.3483, 0.3542, 0.3256, 0.3677, 0.3937],
            [0.4273, 0.3572, 0.3784, 0.3345, 0.3764, 0.4104]])
    ]
    return data


if __name__ == '__main__':

    N = 6
    theta = radar_factory(N, frame='polygon')
    # CPGC-X UCODE-X SCDNC  E2G2 SSGCAE  DCAT
    # fb_1684_onmi
    # case_data = [
    #     [0.4126, 0.3483, 0.3542, 0.3937, 0.3256, 0.3677, ],
    #     [0.4273, 0.3572, 0.3784, 0.4104, 0.3345, 0.3764, ]]  # [0.3, 0.35, 0.4, 0.45]

    # # fb_1684_f1
    # case_data = [
    #     [0.4465, 0.3313, 0.5342, 0.6616, 0.5431, 0.6021],
    #     [0.4673, 0.3567, 0.5674, 0.6924, 0.5666, 0.6283]]  # [0.2, 0.3, 0.5, 0.6, 0.7, 0.8]

    # # fb_1912_onmi
    # case_data = [
    #     [0.3449, 0.3508, 0.3248, 0.3988, 0.3168, 0.3258, ],
    #     [0.3564, 0.3749, 0.3333, 0.4146, 0.3481, 0.3487, ]]  # [0.3, 0.38, 0.4, 0.45]

    # # fb_1912_f1
    # case_data = [
    #     [0.3261, 0.2701, 0.5264, 0.5874, 0.4797, 0.5233, ],
    #     [0.3466, 0.3004, 0.5588, 0.6093, 0.488, 0.5504, ]]  # [0.3, 0.4, 0.5, 0.6, 0.7]

    # # mag_eng_onmi
    # case_data = [
    #     [0.4839, 0.4091, 0.5278, 0.5694, 0.3839, 0.5003, ],
    #     [0.4903, 0.4388, 0.5339, 0.5775, 0.3994, 0.5344, ]]  # [0.3, 0.4, 0.5, 0.6, 0.7]

    # # mag_eng_f1
    case_data = [
        [0.6609, 0.6039, 0.7223, 0.7927, 0.6446, 0.7152,],
        [0.6778, 0.6356, 0.7594, 0.8119, 0.6609, 0.7485, ]]  # [0.6, 0.7, 0.8, 0.9, 1]

    data = example_data()
    spoke_labels = data.pop(0)

    fig, ax = plt.subplots(nrows=1, ncols=1,
                           subplot_kw=dict(projection='radar'))
    fig.subplots_adjust(wspace=0.25, hspace=0.20, top=0.85, bottom=0.05)

    colors = ['g', 'y']
    ax.set_rgrids([0.3, 0.4, 0.5, 0.6, 0.7])
    # ax.set_title('Fb_1684', eight='bold', size='medium', position=(0.5, 1.1),
    #              horizontalalignment='center', verticalalignment='center')

    for d, color in zip(case_data, colors):
        ax.plot(theta, d, color=color)
        ax.fill(theta, d, facecolor=color, alpha=0.25, label='_nolegend_')
    ax.set_varlabels(spoke_labels)
    ax.legend(spoke_labels, loc='upper right', bbox_to_anchor=(1.2, 1))
    # add legend relative to top-left plot
    labels = ('MM', 'EMM')
    legend = ax.legend(labels, loc=(0.75, .9),
                       labelspacing=0.1, fontsize='small')
    plt.show()
