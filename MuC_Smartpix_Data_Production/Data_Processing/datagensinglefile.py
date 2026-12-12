import sys
import numpy as np
import pandas as pd
import math
import os

def split(output_file,df1,df2,df3):

        df1.columns = df1.columns.astype(str)
        df2.columns = df2.columns.astype(str)
        df3.columns = df3.columns.astype(str)

        # unflipped, all charge                                                                         
        df1.to_parquet(output_file.replace("*", "labels"))
        df2.to_parquet(output_file.replace("*", "recon2D"))
        df3.to_parquet(output_file.replace("*", "recon3D"))

def parseFile(filein):

        with open(filein) as f:
                lines = f.readlines()

        header = lines.pop(0).strip()
        pixelstats = lines.pop(0).strip()

        #print("Header: ", header)
        #print("Pixelstats: ", pixelstats)

        nSlices, nRows, nCols = 20, 13, 21
        linesPerCluster = 2 + nSlices*(nRows+1)
        if len(lines) % linesPerCluster != 0:
                raise ValueError(f"{len(lines)} lines is not a multiple of {linesPerCluster}")
        nClusters = len(lines)//linesPerCluster

        print("Parsing file: ", filein)
        cluster_truth = []
        arr_events = np.empty((nClusters, nSlices, nRows*nCols))
        for k in range(nClusters):
                if (k+1) % 10000 == 0:
                        print(f"Processed {k+1}/{nClusters} clusters")
                block = lines[k*linesPerCluster:(k+1)*linesPerCluster]

                if block[0].strip() != "<cluster>":
                        raise ValueError(f"Cluster {k}: expected <cluster>, got {block[0]!r}")
                truth = block[1].split()
                if len(truth) != 13:
                        raise ValueError(f"Cluster {k}: expected 13 truth fields, got {len(truth)}")
                body = block[2:]
                if not all(l.startswith("<time slice") for l in body[::nRows+1]):
                        raise ValueError(f"Cluster {k}: time slice headers not where expected")

                data = [l for j, l in enumerate(body) if j % (nRows+1)]
                cur_cluster = np.array(" ".join(data).split(), dtype=float).reshape(nSlices, nRows*nCols).tolist()

                cluster_truth.append(truth)
                adjustCluster(cur_cluster, cluster_truth)
                arr_events[k] = cur_cluster

        print("Number of clusters = ", len(cluster_truth))
        print("Number of events = ",len(arr_events))
        print("Number of time slices in cluster = ", arr_events.shape[1])

        arr_truth = np.array(cluster_truth)

        return arr_events, arr_truth


def adjustCluster(cluster, truth):
        # adjust y axis
        charge = np.zeros(13)
        pixelNo = np.arange(0,13) 
        lastSlice = cluster[19]
        for i in range(13):
                charge[i] = np.sum(lastSlice[i*21:(i+1)*21])
        center = int(np.round(np.sum(charge*pixelNo)/np.sum(charge)))

        # adjust array
        originalCenter = 6 
        nRows = center-originalCenter 
        
        if nRows>0: 
                for i in range(len(cluster)):
                        cluster[i] = cluster[i][nRows*21:]
                        for j in range(nRows*21):
                                cluster[i].append(0)
        if nRows<0: 
                for i in range(len(cluster)):
                        cluster[i] = cluster[i][:13*21+nRows*21]
                        for j in range(abs(nRows*21)):
                                cluster[i].insert(0,0)     
        # determine new y local
        truth[len(truth)-1][7]=str(float(truth[len(truth)-1][7])+nRows*25e-3)

        # adjust x axis

        charge = np.zeros(21)
        pixelNo = np.arange(0,21)
        for i in range(21):
                for j in range(13):
                        charge[i] += lastSlice[i+j*21]

        center = int(np.round(np.sum(charge*pixelNo)/np.sum(charge)))
        nCols = center-10

        if nCols>0:
                for k in range(len(cluster)):
                        for i in range(13):
                                for j in range(nCols):
                                        cluster[k].insert(21+i*21,0)
                                        cluster[k].pop(i*21)
        if nCols<0:
                for k in range(len(cluster)):
                        for i in range(13):
                                for j in range(abs(nCols)):
                                        cluster[k].pop(20+i*21)
                                        cluster[k].insert(i*21,0)

        # determine new z global
        truth[len(truth)-1][8]=str(float(truth[len(truth)-1][8])+nCols*25e-3)


def makeParquet(input_file, output_file):
        print('Parsing input file: ', input_file)
        arr_events, arr_truth = parseFile(filein=input_file)

        #truth quantities - all are dumped to DF    
        print('Making truth df')                                                                                                                       
        df = pd.DataFrame(arr_truth, columns = ['x-entry', 'y-entry','z-entry', 'n_x', 'n_y', 'n_z', 'number_eh_pairs', 'y-local', 'z-global', 'pt',  'hit_time', 'PID', 'index_in_tracklist'])
        cols = df.columns
        for col in cols:
            df[col] = df[col].astype(float)

        df['cotAlpha'] = df['n_x']/df['n_z']
        df['cotBeta'] = df['n_y']/df['n_z']

        sensor_thickness = 100 #um                                                          
        df['y-midplane'] = df['y-entry'] + df['cotBeta']*(sensor_thickness/2 - df['z-entry'])
        df['x-midplane'] = df['x-entry'] + df['cotAlpha']*(sensor_thickness/2 - df['z-entry'])
        
        df['adjusted_hit_time'] = df['hit_time']-1e6*np.sqrt(df['z-global']**2+30**2)/299792458
        df['adjusted_hit_time_30ps_gaussian'] = df['adjusted_hit_time']+np.random.normal(loc=0,scale=30e-3,size=len(df['adjusted_hit_time']))
        df['adjusted_hit_time_60ps_gaussian'] = df['adjusted_hit_time']+np.random.normal(loc=0,scale=60e-3,size=len(df['adjusted_hit_time']))

        print("The shape of the event array: ", arr_events.shape)
        print("The ndim of the event array: ", arr_events.ndim)
        print("The dtype of the event array: ", arr_events.dtype)
        print("The size of the event array: ", arr_events.size)
    
        df2 = {}
        df2list = []

        df3 = {}
        df3list = []

        for i, e in enumerate(arr_events):

                # Only last time slice
                df2list.append(np.array(e[-1]).flatten())

                # All time slices
                # df3list.append(np.array(e).flatten())

                max_val = np.amax(e)

        df2 = pd.DataFrame(df2list)
        df3 = pd.DataFrame(df3list)  

        split(output_file, df,df2,df3)

        print(f"\nConverted {input_file} to parquet format and saved as {output_file}\n")