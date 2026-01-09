from os.path import join
import platform

operation_system = platform.system()


### 1. DB_PATH

if operation_system == 'Linux':
    import dlp

    ### DLP_DB_PATH
    DLP_PATH = dlp.dataset_paths['CER']
    DB_PATH = join(DLP_PATH, 'db')

    # DB_PATH = '/datasets/DTS2022000007/db/'
    
else:
    DB_PATH = '../dataset'



### 2. DB_NAME

DB_META_NAME = 'db_chvs_cb_meta.db'

test_check = '_test_220615'
# test_check = ''

L0_DB_NAME = f'db_chvs_cb_l0{test_check}.db'
L1_DB_NAME = f'db_chvs_cb_l1.db'
# TEST_DB_NAME = 'test_sqlite.db'



### 3. DATA_PATH

if operation_system == 'Linux':
    import dlp

    ### DLP_DB_PATH
    DLP_PATH = dlp.dataset_paths['CER']
    DATA_PATH = join(DLP_PATH, 'data')

    # DATA_PATH = '/datasets/DTS2022000007/data/'
    
else:
    DATA_PATH = '../data'







