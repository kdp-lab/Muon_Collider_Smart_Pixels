"""
Author: Daniel Abadjiev
Date: October 26, 2026
Description: Attempts to replicate make_tracklists but on edm4hep instead of slcio files

"""

import numpy as np
# import pyLCIO
# import ROOT
import uproot
from math import *
import argparse
import os
import random
# from plothelper import *
from datetime import datetime
import pandas as pd
import edm4hepTracksUtils
import glob

def main(
        # file_list = ["./edmTestFiles/sim_output.edm4hep.root","./edmTestFiles/sim_output2.edm4hep.root","./edmTestFiles/sim_output3.edm4hep.root","./edmTestFiles/digi_real.edm4hep.root","./edmTestFiles/sim_output_mu2.edm4hep.root","./edmTestFiles/digi_output_mu2.edm4hep.root","./edmTestFiles/sim_output_mu1.edm4hep.root","./edmTestFiles/sim_output_nu1.edm4hep.root","./edmTestFiles/sim_output_H1.edm4hep.root",],#"./edmTestFiles/gen_output.edm4hep.root",]
        file_list = ["./edmTestFiles/digi_output_mu1_fulltime.edm4hep.root","./edmTestFiles/digi_output_nu1_fulltime.edm4hep.root","./edmTestFiles/digi_output_H1_fulltime.edm4hep.root",],
        # file_list = file_list + ["./edmTestFiles/digi_output_mu1.edm4hep.root","./edmTestFiles/digi_output_nu1.edm4hep.root","./edmTestFiles/digi_output_H1.edm4hep.root",]
        # file_list = ["/local/d1/smartpixML/MaiaBIBNov2026/fedeBib/sim_mp/BIB_sim_100.edm4hep.root"]
        directory = "/local/d1/smartpixML/MaiaBIBNov2026/fedeBib/sim_mp/",
        # directory = "/local/d1/smartpixML/MaiaBIBNov2026/fedeBib/sim_mm/"
        # directory = "/local/d1/smartpixML/MaiaBIBNov2026/gregBib/sim_mp/"
        # directory = "/local/d1/smartpixML/MaiaBIBNov2026/gregBib/sim_mm/"
        globStr = "/local/d1/smartpixML/MaiaBIBNov2026/*Bib/sim*/*.root",
        track_count=0,
        break_loop=False,
        count = 0,
        fileCountStart = 0,
        fileCountLimit = 1000,
        filterSecondaries=False,
        addMCParticle=True,
        float_precision=5,
        readBIB = True,
):

    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", help="Directory containing EDM4HEP files", default=None)
    parser.add_argument("--globStr", help="Glob pattern for finding EDM4HEP files", default=None)
    parser.add_argument("--files", nargs='+', help="List of EDM4HEP files to process", default=[])
    args = parser.parse_args()

    file_list = args.files

    if sum([args.directory is not None, args.globStr is not None, len(args.files) > 0]) != 1:
        raise ValueError("Please provide only one of --directory, --globStr, or --files.")

    if args.directory is not None:
            file_list = [entry.path if entry.is_file() else "" for entry in os.scandir(args.directory)]
    if args.globStr is not None:
        file_list = [filename for filename in glob.iglob(args.globStr)]
    for file_path in file_list:
        if break_loop:
                break
        count +=1
        if count<fileCountStart:
            continue
        print("count", count, " ", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        if count>fileCountLimit:
            print("count>fileCountLimit, so breaking")
            break
        # Get the full path to the file
        if not file_path.endswith("edm4hep.root"):
            continue
        print("Processing file: ", file_path)
        processEdmFileToTrack(file_path,filterSecondaries=filterSecondaries,addMCParticle=addMCParticle,float_precision=float_precision)
        if readBIB and ("digi_output" in file_path):
            print("WARNING: not super well tested")
            processEdmFileToTrack(file_path,collectionBranch="OverlayVertexBarrelCollection",overlayStr=".overlay",
                                  filterSecondaries=filterSecondaries,addMCParticle=addMCParticle,float_precision=float_precision)

def processEdmFileToTrack(file_path,collectionBranch = "VertexBarrelCollection",overlayStr="",
                          filterSecondaries=True,
                          addMCParticle=True,float_precision=5):
    """
    process a single file
    """
    with uproot.open(file_path) as f:
        # print( f.keys())
        print("Processing collectionBranch:", collectionBranch)
        vertexEventsDf,eventMcDf = collectionDfFromTree(f,collectionBranch=collectionBranch)
        print("Number of events in vertexEventsDf:", len(vertexEventsDf))
        # print(vertexEventsDf)
        _,hitDf = collectionDfToFlatHits(vertexEventsDf)
        print("Number of hits in hitDf:", len(hitDf))
        edm4hepTracksUtils.addDecodedCellId(hitDf)
        hitDf = hitDf[hitDf['cellID.layer'] == 0] # Only VXB L0 for now
        print("Number of hits in hitDf after layer filter:", len(hitDf))
        if hitDf.empty:
            print("this file empty of hits")
            return None,None
        if filterSecondaries:
            # hitDf.filter(cond=hitDf["index"]==0)
            hitDf.filter(cond=hitDf["particle_index"]==0)
        if addMCParticle:
            hitDf = addMcToHits(hitDf,eventMcDf)
        tracklistDf = edm4hepTracksUtils.hitDftoTracklistDf(hitDf, flp=1)

        #####saving
        savePath = file_path+overlayStr+".simhits.csv"
        hitDf.to_csv(savePath)
        print(f"saved {len(hitDf)} hits to {savePath}")
        
        savePath = file_path+overlayStr+".tracks.csv"
        tracklistDf.to_csv(savePath,sep=" ",index=False,float_format=f"%.{float_precision}f")
        print(f"saved {len(tracklistDf)} hits to {savePath}")
        return hitDf,tracklistDf
    
def collectionDfFromTree(f: uproot.reading.ReadOnlyDirectory,collectionBranch = "VertexBarrelCollection",collectionBranchIndex="",mcBranch="MCParticles",getMcDf=True):
    assert isinstance(f,uproot.reading.ReadOnlyDirectory)
    # assert ("events;1" in f.keys()) or ("events;2" in f.keys()) or ("events;3" in f.keys())
    if collectionBranchIndex=="":
        collectionBranchIndex = "_"+collectionBranch+"_particle"
    assert collectionBranch in f["events"].keys()
    assert collectionBranchIndex in f["events"].keys()
    assert mcBranch in f["events"].keys()
    df1 = f["events"][collectionBranch].arrays(library="pd")
    df2 = f["events"][collectionBranchIndex].arrays(library="pd")
    # print(df2.keys())
    df2 = df2.rename(lambda a: a.replace("_particle.","_particle.particle_"),axis="columns")
    # print(df2.keys())
    assert len(df1)==len(df2)
    eventHitDf = df1.merge(df2,how='outer',left_index=True,right_index=True)
    # print(eventHitDf.keys())
    for ievent in eventHitDf.index:#works for empty rows (e.g. neutrino gun, photon gun, etc.)
        row=eventHitDf.loc[ievent]
        numHits = [len(row[key]) for key in row.keys()]
        assert len(set(numHits)) == 1
    if getMcDf:
        eventMcDf = f["events"][mcBranch].arrays(library="pd")
        assert len(eventHitDf)==len(eventMcDf)
    else:
        eventMcDf=pd.DataFrame()
    return eventHitDf,eventMcDf

# def collectionDfToFlatHits(eventsDf:pd.DataFrame):
#     hitRows = []
#     for ievent in eventsDf.index:#works for empty rows (e.g. neutrino gun, photon gun, etc.)
#         row=eventsDf.loc[ievent]
#         firstKey = row.keys()[0]
#         for ihit in range(len(row[firstKey])):
#             hitRow = {".".join(key.split(".")[1:]):row[key][ihit] for key in row.keys()}
#             hitRow["ievent"] =ievent;
#             hitRows.append(hitRow)
#     hitDf = pd.DataFrame(hitRows)
#     return hitRows,hitDf

# rewritted by Claude following Ryan's instruction to remove loop over rows with concat.
def collectionDfToFlatHits(eventsDf: pd.DataFrame):
    """
    Flatten an events DataFrame (one row per event, each cell a per-hit array)
    into a hit DataFrame (one row per hit), with an 'ievent' column.
    """
    # strip the collection prefix, e.g. "VertexBarrelCollection.position.x" -> "position.x"
    newNames = {key: ".".join(key.split(".")[1:]) for key in eventsDf.columns}

    perEventDfs = []
    for ievent in eventsDf.index:  # works for empty events (neutrino gun, photon gun, etc.)
        row = eventsDf.loc[ievent]
        eventDf = pd.DataFrame({newNames[key]: np.asarray(row[key]) for key in eventsDf.columns})
        if eventDf.empty:
            continue
        eventDf["ievent"] = ievent
        perEventDfs.append(eventDf)

    if not perEventDfs:
        return None, pd.DataFrame()  # same as before: empty, no columns, so hitDf.empty is True
    hitDf = pd.concat(perEventDfs, ignore_index=True)
    return None, hitDf

# #rewritten by claude with explode
# def collectionDfToFlatHits(eventsDf):
#     df = eventsDf.copy()
#     df.columns = [".".join(k.split(".")[1:]) for k in df.columns]   # strip collection prefix
#     cols = list(df.columns)
#     df = df[df[cols[0]].map(len) > 0]            # drop events with no hits
#     df["ievent"] = df.index
#     flat = df.explode(cols).reset_index(drop=True)
#     return None,flat.infer_objects()
def addMcToHitsPersonal(hitDf,eventMcDf):
    rows=[]
    for ihit,hitRow in hitDf.iterrows():
        ievent=int(hitRow["ievent"])
        # mcParticleIndex=int(hitRow["index"])
        mcParticleIndex=int(hitRow["particle_index"])
        mcParticleCols = [eventMcDf.iloc[ievent][key][mcParticleIndex] for key in eventMcDf.keys()]
        rows.append(mcParticleCols)
    out = hitDf.copy()
    out[eventMcDf.keys()] = pd.DataFrame(rows, index=out.index, columns=eventMcDf.keys())
    return out
#rewritten by cluade has some more checks
def addMcToHits(hitDf:pd.DataFrame, eventMcDf:pd.DataFrame):
    mcKeys = list(eventMcDf.columns)
    newCols = mcKeys
    rows = []
    # for e, i in zip(hitDf["ievent"], hitDf["index"]):
    for e, i in zip(hitDf["ievent"], hitDf["particle_index"]):
        e=int(e)
        i=int(i)
        n = len(eventMcDf[mcKeys[0]].iloc[e])          # particles in this event
        if 0 <= i < n:
            rows.append([eventMcDf[k].iloc[e][i] for k in mcKeys])
        else:
            rows.append([None] * len(mcKeys))          # invalid or out-of-range reference
    out = hitDf.copy()
    out[newCols] = pd.DataFrame(rows, index=out.index, columns=newCols)
    out["mc_valid"] = out[mcKeys[0]].notna()
    return out

def hitDftoTracklistDf(hitDf,flp=0):
    raise ValueError("USE THE VERSION IN THE UTILS CLASS")

if __name__=="__main__":
    main()