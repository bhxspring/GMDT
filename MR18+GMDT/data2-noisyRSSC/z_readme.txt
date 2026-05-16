0. Download UCM dataset at: https://www.kaggle.com/datasets/abdulhasibuddin/uc-merced-land-use-dataset?resource=
download

1. Run the file "1remove_repeated_images_add_Gaussian-UCM.ipynb";
(Set your dataset path first: dataset_path = './UCM')

2. Run the file "2rename_images.py" by a command
"python rename_images.py UCM" 
in a terminal window;

3. Run the file "3produce_txt_libsvm_MR18.py" by a command
"python -u 3produce_txt_libsvm_MR18.py UCM | Out-File z_txt_dat_MR18/output_UCM.txt" 
in a terminal window. 
This will generate 4 files into directory "z_txt_dat_MR18":
'dat_UCM_cnn_train.libsvm','dat_UCM_cnn_val.libsvm',
'dat_UCM_cnn_test.libsvm','prediction_result_UCM.txt'.




