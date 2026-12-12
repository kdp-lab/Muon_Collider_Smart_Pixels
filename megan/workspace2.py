
import os
import numpy as np
import pandas as pd
# from plotUtils import *
from matplotlib.transforms import Affine2D
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
import mpl_toolkits.axisartist.floating_axes as floating_axes

# from coordinateValidation_Utils import *

def populate_module(data_df, clusters, tracklist):

    x_l = (data_df['z-global']%13)*40 # 1mm = 40px
    x_l = x_l.to_numpy()
    x_l = x_l.astype(int)

    y_l = ((data_df['y-local'])+4.475)*40 # changes range from 0 to 13 and convert to px
    y_l = y_l.to_numpy()
    y_l = y_l.astype(int)

    mod_array = np.zeros((520,520))

    signal_map = np.zeros((520,520), dtype = bool)
    pid_map = np.zeros((520,520), dtype = int)
    time_map = np.zeros((520,520), dtype = float)
    secondary_map = np.zeros((520,520), dtype = bool)

    i=0
    for i in range(clusters.shape[0]):
            cx_min = x_l[i] - 6
            cy_min = y_l[i] - 10
            cx_max = x_l[i] + 7
            cy_max = y_l[i] + 11

            wx_min = 0
            wy_min = 0 
            wx_max = 13
            wy_max = 21

            if cx_min < 0:
                 wx_min -= cx_min
                 cx_min = 0
            if cy_min < 0:
                 wy_min -= cy_min
                 cy_min = 0
            if cx_max > 520:
                 wx_max -= (cx_max-520)
                 cx_max = 520
            if cy_max > 520:
                 wy_max -= (cy_max-520)
                 cy_max = 520

            mod_array[cx_min:cx_max, cy_min:cy_max] += clusters[i, wx_min:wx_max, wy_min:wy_max]
            cluster_map = clusters[i, wx_min:wx_max, wy_min:wy_max] != 0
            if not tracklist.iloc[i]['overlay']:
                signal_map[cx_min:cx_max, cy_min:cy_max] |= cluster_map

            pid_map[cx_min:cx_max, cy_min:cy_max] = tracklist.iloc[i]['MCParticles.PDG'] * cluster_map
            # time_map[cx_min:cx_max, cy_min:cy_max] = tracklist.iloc[i]['time'] * cluster_map
            time_map[cx_min:cx_max, cy_min:cy_max] = data_df.iloc[i]['adjusted_hit_time'] * cluster_map * 1e3 # to ps
            if tracklist.iloc[i]['secondary']:
                secondary_map[cx_min:cx_max, cy_min:cy_max] |= cluster_map
            
    return mod_array, signal_map, pid_map, time_map, secondary_map

def plotMap(map_array, show, outpath, label, discrete=False, value_labels=None,
            xlabel='x-local [mm]', ylabel='y-local [mm]', extent=(0, 13, 0, 13), **imshow_kwargs):
    """Plot a 2D per-pixel map indexed [x, y]. Only pixels where `show` is True are drawn.

    label:         colorbar label (continuous) or legend title (discrete).
    discrete:      if True, each distinct value gets its own color and a legend entry.
    value_labels:  optional {value: name} for legend entries (default: str(value)).
    imshow_kwargs: passed to imshow for continuous maps (e.g. cmap, norm, vmin, vmax).
    """
    fig, ax = plt.subplots(figsize=(7,5),dpi=200)

    # map_array is indexed [x, y]; imshow puts the first index on the vertical axis, so transpose.
    imshow_kw = dict(interpolation='nearest', origin='lower', extent=extent)

    if discrete:
        values = np.unique(map_array[show])
        index_map = np.searchsorted(values, map_array) % 10  # tab10 has 10 colors
        cmap = plt.get_cmap('tab10')
        ax.imshow(np.ma.masked_where(~show, index_map).T, cmap=cmap, vmin=-0.5, vmax=9.5, **imshow_kw)
        handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i % 10), label=(value_labels or {}).get(v, v))
                   for i, v in enumerate(values)]
        ax.legend(handles=handles, title=label, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)
    else:
        im = ax.imshow(np.ma.masked_where(~show, map_array).T, **imshow_kw, **imshow_kwargs)
        fig.colorbar(im, ax=ax, label=label)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    plt.tight_layout(pad=3.5)
    plt.savefig(outpath)
    plt.close()


def main():

    datadir = '/home/ryanroberts/smartpix/MCSP2/Data_Files/Data_Set_20261210_235959_fullTime/'

    # flp = 0
    # trackHeader = ["cota", "cotb", "p", "flp", "ylocal", "zglobal", "pt", "t", "hit_pdg"]
    # data = pd.read_csv('.BIB_tracklist0.txt',sep=' ',header=None,names=trackHeader)

    truth_small = pd.read_parquet(f"{datadir}/Parquet_Files/signal_labels_joined.parquet")
    recon_small = pd.read_parquet(f"{datadir}/Parquet_Files/signal_recon2D_joined.parquet")
    tracklist = pd.read_csv(f"{datadir}/Track_Lists/digi_output_mugun_v32_real_nowindow.edm4hep.root.overlay.simhits.csv")

    # Parse quality (needed when using uproot conversion)
    # Magic numbers from here: https://github.com/key4hep/EDM4hep/blob/main/edm4hep.yaml#L340
    q = tracklist["quality"].astype(np.int64) & 0xFFFFFFFF 
    tracklist["overlay"]   = (q & (1 << 31)).astype(bool)
    tracklist["secondary"] = (q & (1 << 30)).astype(bool)

    clusters = recon_small.to_numpy().reshape(recon_small.shape[0],13,21)

    print(f"# of reco clusters: {len(recon_small)}\n# of truth clusters {len(truth_small)}")
    print(f"# of sim hits before pixelav: {len(tracklist)}")

    print(f"Dropped sim hits:")
    print(tracklist.iloc[~tracklist.index.isin(truth_small['index_in_tracklist'])])

    tracklist = tracklist.iloc[truth_small['index_in_tracklist']].reset_index(drop=True)
    l0mask = tracklist['cellID.layer'] == 0
    print(l0mask)

    truth_small = truth_small[l0mask]
    clusters = clusters[l0mask]
    tracklist = tracklist[l0mask]
    tracklist['phi'] = np.arctan2(tracklist['position.y'], tracklist['position.x'])

    print(f"# of reco clusters: {len(clusters)}\n# of truth clusters {len(truth_small)}")
    print(f"# of sim hits before pixelav: {len(tracklist)}")

    print(truth_small.columns)
    print(tracklist.columns)
    print(tracklist['position.z'])
    print(truth_small['z-global'])
    print(tracklist[['cellID.system', 'cellID.side', 'cellID.layer', 'cellID.module', 'cellID.sensor']].value_counts())
    print(truth_small[['adjusted_hit_time', 'adjusted_hit_time_30ps_gaussian']])

    os.makedirs(f"{datadir}/plots", exist_ok=True)
    for event in tracklist['ievent'].unique():
        for module in tracklist['cellID.module'].unique():
            for sensor in tracklist['cellID.sensor'].unique():
                mod_mask = (tracklist['cellID.module'] == module) & (tracklist['cellID.sensor'] == sensor) & (tracklist['ievent'] == event)
                if mod_mask.any():
                    print(f"Event: {event}, Module: {module}, Sensor: {sensor}")
                    print(sum(mod_mask))
                    pixel_arr, signal_map, pid_map, time_map, secondary_map = populate_module(truth_small[mod_mask], clusters[mod_mask], tracklist[mod_mask])
                    base = f"{datadir}/plots/event_{event}_module_{module}_sensor_{sensor}"
                    # thresholds: which pixels are shown
                    selections = [('', pixel_arr > 0), ('_600e', pixel_arr >= 600)]
                    for suffix, show in selections:
                        plotMap(pixel_arr, show, f"{base}_charge{suffix}.png",
                                label='Number of e-h pairs', cmap='magma_r', norm='log', vmin=0.5)

                    show = pixel_arr != 0
                    plotMap(signal_map, show, f"{base}_signal.png",
                            label='Signal', discrete=True,
                            value_labels={False: 'BIB', True: 'Signal'})
                    # plotMap(pid_map, show, f"{base}_pid.png",
                    #         label='PDG code', discrete=True)
                    plotMap(time_map, show, f"{base}_time.png",
                            label='Time Relative to Prompt Signal [ps]', cmap='viridis')
                    plotMap(secondary_map, show, f"{base}_secondary.png",
                            label='Secondary', discrete=True,
                            value_labels={False: 'Primary', True: 'Secondary'})

if __name__ == "__main__":
    main()