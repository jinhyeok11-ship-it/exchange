# -*- coding: utf-8 -*-
"""
#########################
  1. 라이브러리 임포트
#########################
"""

import sys
import os
from glob import glob
import pandas as pd
import numpy as np
import dlp
import matplotlib.pyplot as plt
import datatable
from tqdm import tqdm
from scipy import stats
from datetime import datetime as dt
from pandas.tseries.offsets import BDay
from datetime import datetime
from datetime import timedelta

sys.path.append('/project/work/')
import ac_preprocess_util as prep
import DBHelper_AC as dbh

"""
########################################
  2. 중요변수 후보 가져오기
  차후 운영에 20_df_scaled_v,80_df_scaled_v 파일 추가 후
  운영으로 경로 변경
########################################
"""


M1_fs_path = glob(sorted(glob(dlp.dataset_paths["PREP"]+'/data/fs/FS*'))[-1]+'/20_pearson_result*')[0]  ## 
M4_fs_path = glob(sorted(glob(dlp.dataset_paths["PREP"]+'/data/fs/FS*'))[-1]+'/80_pearson_result*')[0]  ## 
df_scaled_path_20 = glob(sorted(glob(dlp.dataset_paths["PREP"]+'/data/fs/FS*'))[-1]+'/20_df_scaled_v*')[0]
df_scaled_path_80 = glob(sorted(glob(dlp.dataset_paths["PREP"]+'/data/fs/FS*'))[-1]+'/80_df_scaled_v*')[0]

M1_fs = pd.read_csv(M1_fs_path, encoding='cp949', index_col=0)            # M+1 중요 변수 후보 선행성 분석 결과
M4_fs = pd.read_csv(M4_fs_path, encoding='cp949', index_col=0)            # M+4 중요 변수 후보 선행성 분석 결과

# M1_fs.to_csv(M1_fs_path.replace('.csv','_backup.csv'))
# M4_fs.to_csv(M4_fs_path.replace('.csv','_backup.csv'))

# 제반 변수 전처리 결과

var_meta = dbh.select_data('VAR_META', dest=1)  # 메타 정보 가져오기

df_scaled_20 = datatable.fread(df_scaled_path_20).to_pandas().rename(columns = {'Date' : 'DATE'}).set_index('DATE') 
df_scaled_80 = datatable.fread(df_scaled_path_80).to_pandas().rename(columns = {'Date' : 'DATE'}).set_index('DATE') 

# m1_fs_subset=M1_fs[M1_fs['col'].str[:2]!='MV']
# m4_fs_subset=M4_fs[M4_fs['col'].str[:2]!='MV']

# m1_fs_subset.to_csv(M1_fs_path, encoding='cp949') 
# m4_fs_subset.to_csv(M4_fs_path, encoding='cp949') 



"""
##############################################################
   3. 중요변수 후보 상위 70개(M+1), 30개(M+4) 및 2배 수 가져오기
##############################################################
"""

feat_comb_m1, df_features_m1 = prep.get_feat(df_scaled_20, M1_fs, var_meta, 70) 
feat_comb_m4, df_features_m4 = prep.get_feat(df_scaled_80, M4_fs, var_meta, 30)

feat_comb_m1_mult2, df_features_m1_mult2 = prep.get_feat(df_scaled_20, M1_fs, var_meta, 140)
feat_comb_m4_mult2, df_features_m4_mult2 = prep.get_feat(df_scaled_80, M4_fs, var_meta, 60)

"""
#########################################################################
   4. 상위 70(30)개에는 Flag=1 매핑, 하위 70(30)개에는 Flag=0 매핑
#########################################################################
"""


df_features_m1_mult2['FLAG'] = 0
df_features_m4_mult2['FLAG'] = 0

df_features_m1_mult2.set_index('Field', inplace = True)
df_features_m4_mult2.set_index('Field', inplace = True)

df_features_m1_mult2.loc[df_features_m1.Field, 'FLAG'] = 1
df_features_m4_mult2.loc[df_features_m4.Field, 'FLAG'] = 1

df_features_m1_mult2.to_csv(sorted(glob(dlp.dataset_paths["PREP"]+'/data/fs/FS*'))[-1] + '/df_features_flag_m1.csv')
df_features_m4_mult2.to_csv(sorted(glob(dlp.dataset_paths["PREP"]+'/data/fs/FS*'))[-1] + '/df_features_flag_m4.csv')
