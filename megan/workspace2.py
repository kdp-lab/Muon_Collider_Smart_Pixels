
import os
import numpy as np
import pandas as pd
# from plotUtils import *
from matplotlib.transforms import Affine2D
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
import mpl_toolkits.axisartist.floating_axes as floating_axes
import cmocean as cmc
# from coordinateValidation_Utils import *

# ((`z-global`<=-52.0624973 and `z-global`>=-65.074997 and xSize>=3.0 and xSize<=5.5) or (`z-global`<=-39.0499976 and `z-global`>=-52.0624973 and xSize>=2.0 and xSize<=5.5) or (`z-global`<=-26.03749789999999 and `z-global`>=-39.0499976 and xSize>=2.0 and xSize<=4.5) or (`z-global`<=-13.024998199999992 and `z-global`>=-26.03749789999999 and xSize>=1.0 and xSize<=3.5) or (`z-global`<=-0.012498499999992418 and `z-global`>=-13.024998199999992 and xSize>=1.0 and xSize<=3.5) or (`z-global`<=13.000001200000014 and `z-global`>=-0.012498499999992418 and xSize>=1.0 and xSize<=3.5) or (`z-global`<=26.012500900000006 and `z-global`>=13.000001200000014 and xSize>=1.0 and xSize<=3.5) or (`z-global`<=39.02500060000001 and `z-global`>=26.012500900000006 and xSize>=2.0 and xSize<=4.5) or (`z-global`<=52.03750030000002 and `z-global`>=39.02500060000001 and xSize>=2.0 and xSize<=5.5) or (`z-global`<=65.05 and `z-global`>=52.03750030000002 and xSize>=3.0 and xSize<=5.5)) and (nPix < 10)
def xcut(clusters, truth_small):
    # hit = data_df.to_numpy().reshape(-1, 13, 21) != 0  # [cluster, y, x]
    hit = clusters != 0
    nPix = hit.sum(axis=(1, 2))
    xSize = hit.any(axis=2).sum(axis=1)

    z = truth_small['z-global'].to_numpy()
    edges = [-52.062, -39.050, -26.0375, -13.0250, -0.0125, 13.000, 26.0125, 39.025, 52.0375]
    lo = np.array([3.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0])
    hi = np.array([5.5, 5.5, 4.5, 3.5, 3.5, 3.5, 3.5, 4.5, 5.5, 5.5])
    i = np.digitize(z, edges)
    print(i)
    print(lo[i])
    print(hi[i])
    print(xSize)
    print(nPix)
    return (xSize >= lo[i]) & (xSize <= hi[i]) & (nPix < 10)


def populate_module(data_df, clusters, tracklist):

    x_l = (data_df['z-global']%13)*40 # 1mm = 40px
    x_l = x_l.to_numpy()
    x_l = x_l.astype(int)

    y_l = ((data_df['y-local'])+8.525)*40 # changes range from 0 to 13 and convert to px
    y_l = y_l.to_numpy()
    y_l = y_l.astype(int)

    mod_array = np.zeros((520,520))

    signal_map = np.zeros((520,520), dtype = bool)
    pid_map = np.zeros((520,520), dtype = float)
    time_map = np.zeros((520,520), dtype = float)
    secondary_map = np.zeros((520,520), dtype = bool)

    i=0
    for i in range(clusters.shape[0]):
            cx_min = x_l[i] - 10
            cy_min = y_l[i] - 6
            cx_max = x_l[i] + 11
            cy_max = y_l[i] + 7

            wx_min = 0
            wy_min = 0 
            wx_max = 21
            wy_max = 13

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

            try:
                mod_array[cx_min:cx_max, cy_min:cy_max] += clusters[i, wx_min:wx_max, wy_min:wy_max]
                cluster_map = clusters[i, wx_min:wx_max, wy_min:wy_max] != 0
            except Exception as e:
                print(f"Error processing cluster {i}: {e}")
                print(x_l[i], y_l[i], cx_min, cy_min, cx_max, cy_max, wx_min, wy_min, wx_max, wy_max)
                raise e
            if not tracklist.iloc[i]['overlay']:
                signal_map[cx_min:cx_max, cy_min:cy_max] |= cluster_map

            pid_map[cx_min:cx_max, cy_min:cy_max] = tracklist.iloc[i]['MCParticles.PDG'] * cluster_map
            # time_map[cx_min:cx_max, cy_min:cy_max] = tracklist.iloc[i]['time'] * cluster_map
            time_map[cx_min:cx_max, cy_min:cy_max] = data_df.iloc[i]['adjusted_hit_time'] * cluster_map * 1e3 # to ps
            if tracklist.iloc[i]['secondary']:
                secondary_map[cx_min:cx_max, cy_min:cy_max] |= cluster_map
            
    return mod_array, signal_map, pid_map, time_map, secondary_map

def plotMap(map_array, show, outpath, label, discrete=False, value_labels=None,
            xlabel='x-local [mm]', ylabel='y-local [mm]', extent=(0, 13, 0, 13), title=None, **imshow_kwargs):
    """Plot a 2D per-pixel map indexed [x, y]. Only pixels where `show` is True are drawn.

    label:         colorbar label (continuous) or legend title (discrete).
    discrete:      if True, each distinct value gets its own color and a legend entry.
    value_labels:  optional {value: name} for legend entries (default: str(value)).
    imshow_kwargs: passed to imshow for continuous maps (e.g. cmap, norm, vmin, vmax).
    """
    fig, ax = plt.figure(figsize=(7,5),dpi=200), plt.gca()
    occ_label = f"Occupancy: {np.sum(show)/np.prod(show.shape):.2%}"

    # map_array is indexed [x, y]; imshow puts the first index on the vertical axis, so transpose.
    imshow_kw = dict(interpolation='nearest', origin='lower', extent=extent)

    if discrete:
        values = np.unique(map_array[show])
        index_map = np.searchsorted(values, map_array) % 10  # tab10 has 10 colors
        cmap = plt.get_cmap('tab10')
        ax.imshow(np.ma.masked_where(~show, index_map).T, cmap=cmap, vmin=-0.5, vmax=9.5, **imshow_kw)
        handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i % 10), label=(value_labels or {}).get(v, v))
                   for i, v in enumerate(values)]
        handles.append(plt.Line2D([], [], linestyle='none', label=occ_label))
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)
    else:
        im = ax.imshow(np.ma.masked_where(~show, map_array).T, **imshow_kw, **imshow_kwargs)
        fig.colorbar(im, ax=ax, label=label)
        ax.legend(handles=[plt.Line2D([], [], linestyle='none', label=occ_label)], loc='upper right', handlelength=0, handletextpad=0)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(outpath)
    plt.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


def plotScatter(x, y, groups, outpath, label, xlabel, ylabel):
    """Scatter y vs x with one color per distinct value of groups (legend titled label)."""
    fig, ax = plt.subplots(figsize=(7,5),dpi=200)

    cmap = plt.get_cmap('tab10')
    for i, g in enumerate(np.unique(groups)):
        ax.scatter(x[groups == g], y[groups == g], s=2, color=cmap(i % 10), label=g)
    ax.legend(title=label, markerscale=4, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plotScatter(x, y, groups, outpath, label, xlabel, ylabel):
    """Scatter y vs x with one color per distinct value of groups (legend titled label)."""
    fig, ax = plt.subplots(figsize=(7,5),dpi=200)

    cmap = plt.get_cmap('tab10')
    for i, g in enumerate(np.unique(groups)):
        ax.scatter(x[groups == g], y[groups == g], s=2, color=cmap(i % 10), label=g)
    ax.legend(title=label, markerscale=4, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    plt.tight_layout(pad=3.5)
    plt.savefig(outpath)
    plt.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


def main():

    datadir = '/home/ryanroberts/smartpix/MCSP2/Data_Files/Data_Set_20261229_230931_fullTime/'

    plt.tight_layout()
    # flp = 0
    # trackHeader = ["cota", "cotb", "p", "flp", "ylocal", "zglobal", "pt", "t", "hit_pdg"]
    # data = pd.read_csv('.BIB_tracklist0.txt',sep=' ',header=None,names=trackHeader)

    truth_small = pd.read_parquet(f"{datadir}/Parquet_Files/signal_labels_joined.parquet")
    recon_small = pd.read_parquet(f"{datadir}/Parquet_Files/signal_recon2D_joined.parquet")
    tracklist = pd.read_csv(f"{datadir}/Track_Lists/digi_output_mugun_v32_real_nowindow.edm4hep.root.overlay.simhits.csv")
    nnlist = pd.read_parquet("/home/ryanroberts/smartpix/Muon_Collider_Smart_Pixels/MuC_Smartpix_ML/results/Model2.5_087_training/eval_quantized_10bit.parquet")

    nnlist = nnlist.set_index('index_in_tracklist', drop=False)

    tracklist['nn'] = nnlist['predictions']

    nncut = 0.3125 # See mucoll_v1_087_eval.log

    # Parse quality (needed when using uproot conversion)
    # Magic numbers from here: https://github.com/key4hep/EDM4hep/blob/main/edm4hep.yaml#L340
    q = tracklist["quality"].astype(np.int64) & 0xFFFFFFFF 
    tracklist["overlay"]   = (q & (1 << 31)).astype(bool)
    tracklist["secondary"] = (q & (1 << 30)).astype(bool)

    # 21 is x local, 13 is y local
    clusters = recon_small.to_numpy().reshape(recon_small.shape[0],13,21).transpose(0,2,1)

    print(f"# of reco clusters: {len(recon_small)}\n# of truth clusters {len(truth_small)}")
    print(f"# of sim hits before pixelav: {len(tracklist)}")

    print(f"Dropped sim hits:")
    # print(tracklist.iloc[~tracklist.index.isin(truth_small['index_in_tracklist'])])
    dropped_cota = tracklist.iloc[~tracklist.index.isin(truth_small['index_in_tracklist'])]['cota']
    dropped_cotb = tracklist.iloc[~tracklist.index.isin(truth_small['index_in_tracklist'])]['cotb']
    print(sum(abs(dropped_cota) < 10))
    print(sum((abs(dropped_cotb) < 10) & (abs(dropped_cota) < 10)))

    tracklist = tracklist.iloc[truth_small['index_in_tracklist']].reset_index(drop=True)
    l0mask = (tracklist['cellID.layer'] == 0)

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

    print(tracklist[~tracklist['overlay']][['nn','overlay','secondary']])

    # print(min(truth_small['y-local']))
    # print(max(truth_small['y-local']))

    # print(min(tracklist['ylocal']))
    # print(max(tracklist['ylocal']))

    target_dir = f"{datadir}/plots"
    restrict = True
    if restrict:
        target_dir = f"{datadir}/plots/restricted"
    else:
        target_dir = f"{datadir}/plots/full"
    os.makedirs(target_dir, exist_ok=True)
    for module in tracklist['cellID.module'].unique():
        hits = tracklist[tracklist['cellID.module'] == module]
        half_module = pd.Series(None, index=hits.index, dtype=object)
        for sensor in tracklist['cellID.sensor'].unique():
            for sensor_half in (0,1):
                half_mask = (hits['cellID.sensor'] == sensor) & ( (hits['position.z'] > 13 * (2 * sensor - 4)) == sensor_half )
                half_module[half_mask] = f"sensor {sensor} half {sensor_half}"
        selected = half_module.notna()
        plotScatter(hits['position.z'][selected], hits['phi'][selected], half_module[selected], f"{target_dir}/module_{module}_z_phi.png",
                    label='Half module', xlabel='z [mm]', ylabel='phi [rad]')

    usages = np.zeros_like(tracklist['ievent'])

    skip_plotting = False
    restrict_list = [(0, 3, 3, 1), (1, 4, 3, 0), (2,12,1,0), (3,3,1,1)]  # (event, module, sensor, half)
    time_mask = (truth_small['adjusted_hit_time'] >= -0.090) & (truth_small['adjusted_hit_time'] <= 0.150)
    nn_mask = (tracklist['nn'] > nncut)
    rect_mask = xcut(clusters, truth_small)

    for event in tracklist['ievent'].unique():
        for module in tracklist['cellID.module'].unique():
            for sensor in tracklist['cellID.sensor'].unique():
                for sensor_half in (0,1):
                    if restrict and (event, module, sensor, sensor_half) not in restrict_list:
                        continue
                    # Sensor 0 starts at the most negative z. Sensor 2 bridges from negative to positive. Each MAIA geo 'sensor' is two 13mm modules long.
                    mod_mask = (tracklist['cellID.module'] == module) & (tracklist['cellID.sensor'] == sensor) & (tracklist['ievent'] == event) & ( (tracklist['position.z'] > 13 * (2 * sensor - 4)) == sensor_half )
                    if mod_mask.any():
                        usages[mod_mask] += 1
                        print(f"Event: {event}, Module: {module}, Sensor: {sensor}")
                        print(sum(mod_mask))
                        if skip_plotting:
                            continue
                        for tag, sel, title in [('', mod_mask, None),
                                                ('_tcut', mod_mask & time_mask, '[-90, 150] ps Cut'),
                                                ('_nncut', mod_mask & nn_mask, 'NN Cut'),
                                                ('_xcut', mod_mask & rect_mask, 'Rectangular Shape Cuts')]:
                            if not sel.any():
                                continue
                            pixel_arr, signal_map, pid_map, time_map, secondary_map = populate_module(truth_small[sel], clusters[sel], tracklist[sel])
                            base = f"{target_dir}/event_{event}_module_{module}_sensor_{sensor}_half_{sensor_half}{tag}"
                            # thresholds: which pixels are shown
                            selections = [('', pixel_arr > 0), ('_600e', pixel_arr >= 600)]
                            print(f'Occupancy with thresholds{tag}:')
                            for suffix, show in selections:
                                print(f'  {suffix}: {np.sum(show)/np.prod(show.shape)}')
                            for suffix, show in selections:
                                plotMap(pixel_arr, show, f"{base}_charge{suffix}.png",
                                        label='Number of e-h pairs', title=title, cmap='magma_r', norm='log', vmin=max([0.8]))#, np.min(pixel_arr[show])*0.8))

                            show = pixel_arr != 0
                            plotMap(signal_map, show, f"{base}_signal.png",
                                    label='Signal', discrete=True, title=title,
                                    value_labels={False: 'BIB', True: 'Signal'})
                            plotMap(pid_map, show, f"{base}_pid.png",
                                    label='PDG code', discrete=True, title=title)
                            plotMap(time_map, show, f"{base}_time.png",
                                    label='Time Relative to Prompt Signal [ps]', title=title, cmap='viridis', vmin=-500, vmax=500)
                            plotMap(secondary_map, show, f"{base}_secondary.png",
                                    label='Secondary', discrete=True, title=title,
                                    value_labels={False: 'Primary', True: 'Secondary'})

    print(f"Usages per event: {usages}")
    print(f"min usages: {usages.min()}, max usages: {usages.max()}")
    mask = usages == 0
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)

if __name__ == "__main__":
    main()
