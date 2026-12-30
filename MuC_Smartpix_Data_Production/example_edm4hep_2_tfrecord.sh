BASE=${PWD}
TODAY=$(date +%Y%m%d_%H%M%S)
EDM4HEP=${BASE}/MAIADataset/edmTestFiles/digi_output_mugun_v32_real_nowindow.edm4hep.root
TARGET_DIR=${BASE}/../Data_Files/Data_Set_${TODAY}_fullTime/

mkdir -p ${TARGET_DIR}
mkdir -p ${TARGET_DIR}/Track_Lists ${TARGET_DIR}/PixelAV ${TARGET_DIR}/TF_Records ${TARGET_DIR}/Parquet_Files

# Make tracklists from EDM4HEP files
cd MAIADataset
python make_tracklists_fromEdm4hep.py --files ${EDM4HEP}
cp ${EDM4HEP}.overlay.tracks.csv ${TARGET_DIR}/Track_Lists/
cp ${EDM4HEP}.overlay.simhits.csv ${TARGET_DIR}/Track_Lists/

# Pre-process tracklists into pixel AV input
cd ${TARGET_DIR}/Track_Lists
cp ${EDM4HEP##*/}.overlay.tracks.csv signal_tracks.txt
sed -i '1d' signal_tracks.txt # remove header
cd ${BASE}
python chopper.py ${TARGET_DIR}/Track_Lists/

# Run PixelAV
python launchDataProduction.py -c 40 -tl ${TARGET_DIR}/Track_Lists/ -sig 2>&1 | tee log_${TODAY}.txt
python parquet_joiner.py --target_dir ${TARGET_DIR}/Parquet_Files/

# Now make tfRecords
# Warning, double check shuffling settings and make sure all files are labeled as train or test with no split
# May also need to adjust the file naming convention if using parquet_joiner.py to join parquet files
python tfRecords/generate_all_batches_normalized.py --dataset_path ${TARGET_DIR}/