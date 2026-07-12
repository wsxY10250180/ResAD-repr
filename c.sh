#python sample_leaf_images.py --input-dir /root/dataset/ResAD-data/4shot --output-dir /root/dataset/ResAD-data/2shot --keep 2
#python sample_leaf_images.py --input-dir /root/dataset/ResAD-data/4shot --output-dir /root/dataset/ResAD-data/1shot --keep 1


SHOT=1
DATASET=visa
python extract_ref_features.py --dataset ${DATASET} --few_shot_dir /root/autodl-tmp/dataset/ResAD-data/${SHOT}shot/${DATASET} --save_dir ./ref_features/w50/${DATASET}_${SHOT}shot