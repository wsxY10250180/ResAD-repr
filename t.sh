train_data=mvtec
test_data=visa
shot=1

python main.py --setting ${train_data}_to_${test_data} \
--train_dataset_dir /root/autodl-tmp/dataset/${train_data} \
--test_dataset_dir  /root/autodl-tmp/dataset/${test_data} \
--test_ref_feature_dir ./ref_features/w50/${test_data}_${shot}shot \
--num_ref_shot ${shot} \
--train_ref_shot ${shot} \
--device cuda:0 > ./logs/${train_data}_to_${test_data}_${shot}.txt 2>&1 &