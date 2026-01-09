# -*- coding: utf-8 -*-
# ### Predict - Base Model
# ### Predict - 1) Informer

'''
Predict - Informer 
'''
import pandas as pd
import numpy as np
from datetime import datetime as dt
import matplotlib.pyplot as plt
import sys
import os
import torch
import re
import dlp
import time
import glob
from pandas.tseries.offsets import BDay

db_path = dlp.dataset_paths['DB']+'/data/'
var_path = dlp.dataset_paths['VAR']+'/data/'
set_path = dlp.dataset_paths['SET']+'/data/'
path_bmdl = dlp.dataset_paths['BMDL']+'/data/' #datasets :납사_BaseModel
path_com = dlp.dataset_paths['COMMON']+'/data/' #datasets :납사_ModelCom

import DBHelper
import util as ut

from tqdm import tqdm
from utils.metrics import metric
from utils.tools import dotdict
from utils.tools import date_target_slice
from utils.tools import chgrat_target
from exp1.exp_informer import Exp_Informer

dbh = DBHelper.DBHelper()

def str_to_datetime(date_str):
    try:
        dt = pd.to_datetime(date_str.replace('v','')) 
        return date_str.replace('v','')
    except:
        return None

def remove_none_from_list(li):
    ret = []
    for l in li:
        if l != None:
            ret.append(l)
    return ret

# common variable
shift_len_list = [20, 40, 60]

versions = [f.split("workflow/")[-1].split('_')[-2] for f in glob.glob(db_path+"workflow/RANKSUM_WITH_RANK_v*")]
date_versions = [str_to_datetime(v) for v in versions]
date_versions = remove_none_from_list(date_versions)
latest = list(set(date_versions))
latest.sort()

set_versions = [f.split("/v")[-1][:-3] for f in glob.glob(set_path+"/v202*")]
set_ver_list = [str_to_datetime(v) for v in set_versions]
set_ver_list = remove_none_from_list(set_ver_list)
set_ver_list.sort()

for shift_len in shift_len_list:
    db_res_inf_to_db = pd.DataFrame(columns=['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE',
                                  'PRED_VAL','PRED_DIREC','UPDATE_DATE'])

    # COMMON VARIABLE
    idx = 1 if shift_len==20 else 2 if shift_len==40 else 3
    target_var = 'MOPJ_chgrat'+str(shift_len)
    target_pre = 'MOPJ_M-'+str(idx)
    target_raw = 'MOPJ'
    str_date = '2015-01-01'
    target_shift = 'M+'+str(idx)
    pred_period = 1
    
    # SET DATE
    pred_end_date = dt.today().strftime('%Y-%m-%d')
    pred_str_date = (pd.to_datetime(pred_end_date)-BDay(pred_period)).strftime('%Y-%m-%d')
        
    path_res = dlp.dataset_paths['BM'+str(idx)]+'/data/' #datasets :납사_BM{idx}
    latest_ver = latest[-1]+'_'+str(shift_len)    
    SET_VER = set_ver_list[-1]+'_'+str(shift_len)   
    mdl_versions = [f.split('data/')[-1] for f in glob.glob(path_res+'*')]
    mdl_versions.sort()
    mdl_id = mdl_versions[-1]

    '''
    Create Informer & DeepAR input set
    '''
    t = dbh.select_from_target().loc[:,['DATE','MOPJ']]
    t.columns = ['Date','MOPJ']

    mopj_chgrat = dbh.select_from_target().loc[:,['MOPJ_CHGRAT'+str(shift_len)]]
    mopj_chgrat.columns = ['MOPJ_chgrat'+str(shift_len)]

    x = pd.read_csv(db_path+'workflow/RANKSUM_WITH_RANK_v'+latest_ver+'.csv', index_col=0)
    xList = x.Field[:30]

    mopj_chgrat['date'] = t['Date']
    mopj_chgrat=mopj_chgrat[['date','MOPJ_chgrat'+str(shift_len)]]
    mopj_chgrat=mopj_chgrat[(mopj_chgrat['date']>=str_date)&(mopj_chgrat['date']<=pred_end_date)]
    mopj_chgrat.reset_index(drop=True, inplace=True)

    set_ = dbh.select_from_set_unique(STEP='SCLD', SET_VER=SET_VER)
    set_ts = ut.extract_series_by_list(set_, list(xList))

    ### top 30 ###
    res_y = mopj_chgrat.copy()
    col = []
    col.append(res_y.columns[0])
    col.extend(set_ts.columns)
    col.append(res_y.columns[1])
    set_ts.reset_index(inplace=True, drop=True)
    res = res_y.merge(set_ts, left_index=True, right_index=True)
    res = res[col]
    res.rename(columns={'Date':'date'},inplace=True)

    #######################################################################################
    input_csv = 'fcst_'+str(shift_len)+'_top30_chgrat_ts_XRawYRate_scld.csv'

    if not os.path.exists(path_res+str(mdl_id)):
        os.mkdir(path_res+str(mdl_id))

    if not os.path.exists(path_res+str(mdl_id)+"/INF"+str(mdl_id)+"/model_input/"):
        os.mkdir(path_res+str(mdl_id)+"/INF"+str(mdl_id))
        os.mkdir(path_res+str(mdl_id)+"/INF"+str(mdl_id)+"/model_input/")
    res.to_csv(path_res+str(mdl_id)+"/INF"+str(mdl_id)+"/model_input/"+input_csv, index=False)

    if not os.path.exists(path_res+str(mdl_id)+"/DAR"+str(mdl_id)+"/model_input/"):
        os.mkdir(path_res+str(mdl_id)+"/DAR"+str(mdl_id))
        os.mkdir(path_res+str(mdl_id)+"/DAR"+str(mdl_id)+"/model_input/")
    res.to_csv(path_res+str(mdl_id)+"/DAR"+str(mdl_id)+"/model_input/"+input_csv, index=False)
    #######################################################################################
    
    # SET PARAMETERS
    train_data = input_csv

    args = dotdict()

    args.model = 'informer' # model of experiment, options: [informer, informerstack, informerlight(TBD)]
    args.data = 'custom' # data
    args.scale = False
    args.inverse = True
    args.root_path = path_res+str(mdl_id)+'/INF'+str(mdl_id)+'/model_input/' # root path of data file
    args.data_path = train_data # data file
    args.features = 'MS' # forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate
    args.target = target_var # target feature in S or MS task
    args.freq = 'd' # freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h
    args.checkpoints = path_res+str(mdl_id)+'/INF'+str(mdl_id)+'/checkpoints/' # location of model checkpoints

    args.seq_len = 120 if shift_len == 20 else 240 # input sequence length of Informer encoder
    args.label_len = 10 # start token length of Informer decoder
    args.pred_len = shift_len # prediction sequence length
    train_pred_len = args.pred_len
    # Informer decoder input: concat[start token series(label_len), zero padding series(pred_len)]

    args.enc_in = 31 # encoder input size
    args.dec_in = 31 # decoder input size
    args.c_out = 31 # output size
    args.factor = 5 # probsparse attn factor
    args.d_model = 256 # dimension of model
    args.n_heads = 8 # num of heads
    args.e_layers = 4 # num of encoder layers
    args.d_layers = 2 # num of decoder layers
    args.d_ff = 1024 # dimension of fcn in model
    args.dropout = 0.05 # dropout
    args.attn = 'prob' # attention used in encoder, options:[prob, full]
    args.embed = 'timeF' # time features encoding, options:[timeF, fixed, learned]
    args.activation = 'gelu' # activation
    args.distil = True # whether to use distilling in encoder
    args.output_attention = False # whether to output attention in ecoder
    args.mix = True
    args.padding = 0

    args.batch_size = 10 
    args.learning_rate = 0.001
    args.loss = 'mse'
    args.lradj = 'type1'
    args.use_amp = False # whether to use automatic mixed precision training

    args.num_workers = 0
    args.itr = 3
    args.train_epochs = 100
    args.patience = 10
    args.des = 'exp'

    args.use_gpu = True if torch.cuda.is_available() else False
    args.gpu = 0
    args.use_multi_gpu = False
    args.devices = '0,1,2,3'
    args.detail_freq = args.freq
    args.freq = args.freq[-1:]
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ','')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    ##################### prediction args.########################
    test_data = 'fcst_'+str(shift_len)+'_top30_chgrat_ts_test.csv'
    # pred_period = 1

    args.pred_len = shift_len
    args.data_path = test_data
    args.freq = 'b'
    args.checkpoints = path_res+str(mdl_id)+'/INF'+str(mdl_id)+'/checkpoints/'
    #############################################################
    setting = '{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_at{}_fc{}_eb{}_dt{}_mx{}_{}_{}'.format(
        args.model, args.data, args.features, args.seq_len, args.label_len, train_pred_len, args.d_model, 
        args.n_heads, args.e_layers, args.d_layers, args.d_ff, args.attn, args.factor, args.embed, args.distil, args.mix, 
        args.des, args.itr-1)
    
    # CREATE INPUT FOR PREDICTION   
    input_ts_org=pd.read_csv(path_res+str(mdl_id)+'/INF'+str(mdl_id)+'/model_input/'+input_csv)
    input_ts=input_ts_org.copy()
    pred_res=pd.DataFrame(input_ts[['date',target_var]])
    date_mopj = dbh.select_from_target().loc[:,['DATE','MOPJ']]
    date_mopj.rename(columns={'DATE':'date'},inplace=True)

    pred_res['pred']=np.nan
    db_res_inf = pd.DataFrame(columns = ["MODEL_ID","PRED_DATE","PRED_TARGET_POINT","PRED_TARGET_DATE","PRED_VAL","PRED_VAL_ROC"])
    
    # START PREDICTION
    Exp = Exp_Informer
    exp = Exp(args)
    for i in np.arange(pred_period,0,-1): 
        db_res_inf_daily = pd.DataFrame(columns = ["MODEL_ID","PRED_DATE","PRED_TARGET_POINT","PRED_TARGET_DATE","PRED_VAL","PRED_VAL_ROC"])
        if shift_len == 20:
            ts = input_ts.iloc[-i-args.seq_len-120:-i,:]
        else :
            ts = input_ts.iloc[-i-args.seq_len-360:-i,:]
        ts.to_csv(args.root_path+test_data, index=False)
        res = exp.predict_daily(setting, True)
        tmp_res = list(res[0,:,-1])

        ''' 
        save informer prediction in DB
        '''
        db_res_inf_daily['PRED_VAL_ROC'] = tmp_res
        db_res_inf_daily['PRED_DATE'] = ts.date.iloc[-1]
        db_res_inf_daily['PRED_DATE'] = (db_res_inf_daily['PRED_DATE']).astype(str)
        db_res_inf_daily['PRED_TARGET_DATE'] = list(pd.to_datetime(list(ts.date.iloc[-len(tmp_res):]))+BDay(shift_len))
        db_res_inf_daily['PRED_TARGET_DATE'] = db_res_inf_daily['PRED_TARGET_DATE'].astype(str)
        db_res_inf=db_res_inf.append(db_res_inf_daily)
        
    db_res_inf['PRED_TARGET_POINT'] = 'M+1' if shift_len==20 else 'M+2' if shift_len==40 else 'M+3'
    db_res_inf = db_res_inf.merge(date_mopj[['date','MOPJ']], how='left', left_on ='PRED_DATE', right_on='date')
    db_res_inf['PRED_VAL'] = db_res_inf['MOPJ']*db_res_inf['PRED_VAL_ROC']+db_res_inf['MOPJ']
    db_res_inf.drop(columns={'date'}, inplace=True)
    db_res_inf['UPDATE_DATE'] = dt.today().strftime('%Y-%m-%d')
    db_res_inf['MODEL_ID'] = str('INF')+str(mdl_id)
    
    db_res_inf['DIR_UPPER'] = db_res_inf['MOPJ']*1.05
    db_res_inf['DIR_LOWER'] = db_res_inf['MOPJ']*0.95
    db_res_inf['PRED_DIREC'] = -1
    db_res_inf.loc[(db_res_inf.PRED_VAL<db_res_inf.DIR_LOWER),'PRED_DIREC'] = 0
    db_res_inf.loc[(db_res_inf.PRED_VAL>db_res_inf.DIR_UPPER),'PRED_DIREC'] = 1
    db_res_inf.loc[(db_res_inf.PRED_VAL>=db_res_inf.DIR_LOWER) & (db_res_inf.PRED_VAL<=db_res_inf.DIR_UPPER),'PRED_DIREC'] = 2
    # db_res_inf_to_db=db_res_inf_to_db.append(db_res_inf)

    db_res_inf_to_db = db_res_inf[['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE','PRED_VAL','PRED_DIREC','UPDATE_DATE']]
    db_res_inf_to_db.to_csv(path_com+'inf_daily_seq_pred_from_'+str(pred_str_date)+'_to_'+str(pred_end_date)+'days_M+'+str(idx)+'.csv',index=False)

# ### Predict - 2) DeepAR

'''
Predict - DeepAR 
'''
from datetime import datetime
from gluonts.dataset.common import ListDataset, Dataset
from gluonts.dataset.util import to_pandas
from gluonts.model.deepar import DeepAREstimator
from gluonts.mx.distribution import ZeroInflatedNegativeBinomialOutput, StudentTOutput #likelihood
from gluonts.mx import copy_parameters
from gluonts.mx.model.predictor import GluonPredictor
from gluonts.mx.trainer.learning_rate_scheduler import LearningRateReduction
from gluonts.mx.trainer import Trainer
from gluonts.mx.trainer.callback import Callback
from gluonts.mx.trainer.model_averaging import ModelAveraging, SelectNBestSoftmax, SelectNBestMean
from gluonts.evaluation import Evaluator
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.mx.distribution.neg_binomial import NegativeBinomialOutput
from gluonts.mx.distribution.gaussian import *
from gluonts.mx.distribution.gamma import *


from DeepAR import deepar_util as d_util
from tqdm import tqdm
from pathlib import Path
from gluonts.model.predictor import Predictor

shift_len_list = [20, 40, 60]
db_res_dar_to_db = pd.DataFrame(columns=['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE',
                                  'PRED_VAL','PRED_DIREC','UPDATE_DATE'])

date_mopj = dbh.select_from_target().loc[:,['DATE','MOPJ']]
date_mopj.rename(columns={'DATE':'date'},inplace=True)

for sl in shift_len_list:
    db_res_dar = pd.DataFrame(columns=['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE',
                                  'PRED_VAL','PRED_DIREC','UPDATE_DATE'])
    # common variable
    idx = 1 if sl==20 else 2 if sl==40 else 3
    target_var = 'MOPJ_chgrat'+str(sl)
    target_pre = 'MOPJ_M-'+str(idx)
    target_raw = 'MOPJ'
    str_date = '2015-01-01'
    end_date = dt.today().strftime('%Y-%m-%d')
    target_shift = 'M+'+str(idx)
    path_res = dlp.dataset_paths['BM'+str(idx)]+'/data/' #datasets :납사_BM{idx}
    
    mdl_versions = [f.split('data/')[-1] for f in glob.glob(path_res+'*')]
    mdl_versions.sort()
    mdl_id = mdl_versions[-1]
    
    input_csv = 'fcst_'+str(sl)+'_top30_chgrat_ts_XRawYRate_scld.csv'
    pred_period = 1
    
    latest_ver = latest[-1]+'_'+str(sl)
    SET_VER = set_ver_list[-1]+'_'+str(sl)
    
    NAPH_ = pd.read_csv(path_res+str(mdl_id)+"/DAR"+str(mdl_id)+"/model_input/"+input_csv)
    NAPH_.rename(columns={'MOPJ_chgrat'+str(sl):"MOPJ"},inplace=True)
    NAPH_['date'] = pd.to_datetime(NAPH_['date']).astype('datetime64[ns]')

    test_set=NAPH_.copy()
    test_set.set_index("date",drop=True, inplace=True)

    # loads model
    predictor = Predictor.deserialize(Path(path_res+str(mdl_id)+'/DAR'+str(mdl_id)+'/predcitor/'))

    ff = pd.DataFrame()
    for i in np.arange(pred_period)+1 : 
        df_tmp=test_set.iloc[:len(test_set)-pred_period+i,:]
        #test
        test_data = ListDataset(
        [{"start": df_tmp.index[0], "target": df_tmp.MOPJ[:], }],
        freq = "B"
        )
        # get the first time series in the test set
        entry = next(iter(test_data))
        test_series = to_pandas(entry)
        #forecast evaluation
        forecast_it, ts_it = make_evaluation_predictions(
        dataset=test_data,  # test dataset
        predictor=predictor,  # predictor
        num_samples=2000,  # number of sample paths we want for evaluation
        )
        #
        forecasts = list(forecast_it)
        tss = list(ts_it)
        # first entry of the time series list
        ts_entry = tss[0]
        # first entry of the forecast list
        forecast_entry = forecasts[0]
        #output
        forecast=pd.DataFrame(d_util.sample_df(forecast_entry))
        forecast=forecast[-1:]
        median=np.median(forecast)
        ff2 = pd.DataFrame({median : median},index = [forecast.index])
        ff2.columns=['med']
        ff = ff.append(ff2)
        
    ff.rename(columns={'med':1000},inplace=True)
    ff.reset_index(inplace=True)
    db_res_dar['PRED_DATE']=[dt.strftime(x, '%Y-%m-%d') for x in list(ff.iloc[:,0])]
    db_res_dar['PRED_VAL']=ff.iloc[:,-1]
    db_res_dar['PRED_TARGET_POINT'] = 'M+'+str(idx)
    db_res_dar = db_res_dar.merge(date_mopj[['date','MOPJ']], how='left', left_on ='PRED_DATE', right_on='date')
    db_res_dar['PRED_VAL']=db_res_dar['PRED_VAL']*db_res_dar['MOPJ']+db_res_dar['MOPJ']
    db_res_dar['PRED_TARGET_DATE'] =list(pd.to_datetime(db_res_dar['PRED_DATE'])+BDay(sl))
    db_res_dar['PRED_TARGET_DATE'] =db_res_dar['PRED_TARGET_DATE'].astype(str)
    db_res_dar['UPDATE_DATE'] = dt.today().strftime('%Y-%m-%d')
    
    db_res_dar['MODEL_ID'] = 'DAR'+str(mdl_id)
    db_res_dar['DIR_UPPER'] = db_res_dar['MOPJ']*1.05
    db_res_dar['DIR_LOWER'] = db_res_dar['MOPJ']*0.95
    db_res_dar['PRED_DIREC'] = -1
    db_res_dar.loc[(db_res_dar.PRED_VAL<db_res_dar.DIR_LOWER),'PRED_DIREC'] = 0
    db_res_dar.loc[(db_res_dar.PRED_VAL>db_res_dar.DIR_UPPER),'PRED_DIREC'] = 1
    db_res_dar.loc[(db_res_dar.PRED_VAL>=db_res_dar.DIR_LOWER) & (db_res_dar.PRED_VAL<=db_res_dar.DIR_UPPER),'PRED_DIREC'] = 2
#     db_res_dar_to_db = db_res_dar_to_db.append(db_res_dar)

    db_res_dar_to_db =db_res_dar[['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE','PRED_VAL','PRED_DIREC','UPDATE_DATE']]
    # dbh.insert_into_base_pred_rslt(db_res_dar_to_db)

# # ### Predict - 3) Prophet

import re
from pandas import read_csv
from pandas import to_datetime
from prophet import Prophet
from tqdm import tqdm
from datetime import datetime

def km_shift(km_index, shift_len):
    km_start = km_index['DATE'][0] # km index 시작일
    km_end = km_index['DATE'][len(km_index)-1]   # km index 종료일
    date = pd.date_range(start = '2014-01-01', end= '2015-01-01', freq = "B")
    start = date[-(shift_len+1)]
    end = km_index['DATE'][len(km_index)-shift_len-1]
    shift_ds = pd.date_range(start = start, end = end, freq = 'B')
    return shift_ds

# Load Data & KM Index
df_prop_dir ='data_shift/df_prop/'
km_index = dbh.select_from_target().loc[:,['DATE','KM_INDEX','KM_SIGNAL']]
target = dbh.select_from_target()
date_mopj = dbh.select_from_target().loc[:,['DATE','MOPJ']]
date_mopj.rename(columns={'DATE':'date'},inplace=True)

shift_len_list = [20, 40, 60]
db_res_pro_to_db = pd.DataFrame(columns=['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE',
                                  'PRED_VAL','PRED_DIREC','UPDATE_DATE'])

for sl in shift_len_list:
    
    SET_VER = set_ver_list[-1]+'_'+str(sl)
    SET_VER_outl_ts = set_ver_list[-1]+'_'+str(20)   
    idx = 1 if sl ==20 else 2 if sl ==40 else 3
    
    path_res = dlp.dataset_paths['BM'+str(idx)]+'/data/' #datasets :납사_BM{idx}
    mdl_versions = [f.split('data/')[-1] for f in glob.glob(path_res+'*')]
    mdl_versions.sort()
    mdl_id = mdl_versions[-1]
    
    target_var = 'M+'+str(idx)
    target_raw = 'MOPJ'
    pred_period = 1
    db_res_pro = pd.DataFrame(columns=['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE',
                              'PRED_VAL','PRED_DIREC','UPDATE_DATE'])
    #########################################################################################################
    # create prophet input set
    set_ = dbh.select_from_set_unique(STEP='OUTL_FULL', SET_VER=SET_VER_outl_ts)
    add_reg_ts = set_.loc[:,['Date','NCC Product_Propylene ']] # get regressor time series, need to edit if any regressor is added
    add_reg_ts['Date'] = (add_reg_ts['Date']).astype(str)
    add_reg_ts = add_reg_ts[add_reg_ts['Date']<=end_date]
    add_reg_ts.rename(columns={'Date':'ds'},inplace=True)
    
    df_mopj = target.loc[:,['DATE','MOPJ']]
    df_mopj = df_mopj[df_mopj['DATE']<=end_date]
    df_mopj[target_var] = df_mopj[target_raw]
    for i in range(0, len(df_mopj)) :
        if (i+sl)<len(df_mopj) :
            df_mopj[target_var].iloc[i] = df_mopj[target_raw].iloc[i+sl]
    df_mopj.drop(target_raw, axis=1, inplace=True)
    df_mopj[target_var] = df_mopj[target_var].apply(pd.to_numeric)
    df_mopj = df_mopj.iloc[:-sl,:]
    df_mopj = df_mopj[['DATE',target_var]]
    df_mopj.rename(columns={'DATE':'ds', target_var:'y'}, inplace=True)
    
    train = df_mopj.copy()
    train = train.merge(add_reg_ts, how='left', left_on='ds', right_on='ds')
    
    # Load KM Index
    km_index = target.loc[:,['DATE', 'KM_SIGNAL']]
    km_index['DATE'] = km_shift(km_index, shift_len = sl)
    ########################################################################################################

    fcst = pd.DataFrame()
    for i in np.arange(pred_period,0,-1):
        start = train['ds'][0]
        tr_end = train['ds'][len(train)-i]
        train_input=train[train['ds']<=tr_end]
        print('tr_end is '+tr_end)

        tt_date=(pd.to_datetime(tr_end)+BDay(sl)).strftime('%Y-%m-%d')
        test = add_reg_ts.copy()
        test = test[(test['ds']>tr_end)&(test['ds']<=tt_date)]
        
        km_index = km_index[(km_index['DATE'] >= start) & (km_index['DATE']<= tr_end)]
        km_index = km_index[(km_index['DATE'] >= start) & (km_index['DATE']<= tt_date)]   # train & test 구간까지의 km index
        km_index1 = km_index[(km_index['DATE'] >= start) & (km_index['DATE']<= tr_end)]  # train 구간 km index
        km_index2 = km_index[km_index['DATE'] >= tt_date] # test 구간 km index

        km1 = list(km_index1['DATE'][km_index1['KM_SIGNAL'] == 1])
        km2 = list(km_index2['DATE'][km_index2['KM_SIGNAL'] == 1])
        km_cp = km1

        # 사용할 KM index 종류 선정
        km_changepoints = list(km_index['DATE'][(km_index['KM_SIGNAL'] == 1)])   # 상승 index만 사용
        if km2:
            km2 = km2.strftime("%Y-%m-%d")
            if tt_date == km2:   # test 날짜에 km index 존재시 append
                km_cp.append(km2)
        tr_tt = pd.concat([train_input, test], axis = 0)
        tr_tt.reset_index(drop = True, inplace = True)

        future_df = pd.DataFrame(tr_tt.ds)

        model = Prophet(
                    # Trend
                    changepoint_prior_scale=0.3,  # (default = 0.05 --> range(0.001 ~ 0.5))
                    changepoints = km_cp,
                    daily_seasonality = False
        )
        model.add_regressor('NCC Product_Propylene ')
        model.fit(train_input)
        future = model.make_future_dataframe(periods=len(test), freq = 'B')
        future['NCC Product_Propylene '] = tr_tt['NCC Product_Propylene '][:len(tr_tt)]

        forecast = model.predict(future)
        tmp = forecast[['ds','yhat']][-1:]
        tmp.reset_index(inplace=True, drop=True)
        fcst = fcst.append(tmp)
        print('pred target date & pred val : ',list(tmp['ds'])[0],list(tmp['yhat'])[0])
    
    db_res_pro['PRED_DATE'] = fcst['ds']
    db_res_pro['PRED_TARGET_DATE'] = list(fcst['ds']+BDay(sl))
    db_res_pro['PRED_DATE'] = db_res_pro['PRED_DATE'].astype(str)
    db_res_pro['PRED_TARGET_DATE'] = db_res_pro['PRED_TARGET_DATE'].astype(str)
    
    db_res_pro['PRED_VAL'] = fcst['yhat']
    db_res_pro['MODEL_ID'] = 'PRO'+str(mdl_id)
    db_res_pro['PRED_TARGET_POINT'] = 'M+'+str(idx)
    db_res_pro['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d')
    db_res_pro = db_res_pro.merge(date_mopj, left_on='PRED_DATE', right_on='date', how='left')

    db_res_pro['DIR_UPPER'] = db_res_pro['MOPJ']*1.05
    db_res_pro['DIR_LOWER'] = db_res_pro['MOPJ']*0.95
    db_res_pro['PRED_DIREC'] = -1
    db_res_pro.loc[(db_res_pro.PRED_VAL<db_res_pro.DIR_LOWER),'PRED_DIREC'] = 0
    db_res_pro.loc[(db_res_pro.PRED_VAL>db_res_pro.DIR_UPPER),'PRED_DIREC'] = 1
    db_res_pro.loc[(db_res_pro.PRED_VAL>=db_res_pro.DIR_LOWER) & (db_res_pro.PRED_VAL<=db_res_pro.DIR_UPPER),'PRED_DIREC'] = 2
#     db_res_pro_to_db = db_res_pro_to_db.append(db_res_pro)

    db_res_pro_to_db = db_res_pro[['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE','PRED_VAL','PRED_DIREC','UPDATE_DATE']]
    # dbh.insert_into_base_pred_rslt(db_res_pro_to_db)


    
# ### predcit - 4) Enesemble
 
# ### predcit - 4) Enesemble

from sklearn.ensemble import RandomForestRegressor as RFC 
from sklearn.tree import DecisionTreeRegressor as DTC
from sklearn.metrics import accuracy_score
from sklearn.ensemble import AdaBoostRegressor as adab
from sklearn.ensemble import GradientBoostingRegressor as GBC # 그래디언트 부스팅 알고리즘
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error
from datetime import datetime

shift_len_list = [20,40,60]

db_res_ens_to_db = pd.DataFrame(columns=['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE',
                                  'PRED_VAL','PRED_DIREC','UPDATE_DATE'])

type_res_db = dbh.select_from_type_pred_rslt() ########### edit file path
type_res_db.sort_values(by=['PRED_DATE'], inplace = True)
type_res_db = type_res_db[['PRED_DATE', 'PRED_TARGET_POINT', 'PRED_ROC_WGT_AVG']]
pred_res = dbh.select_from_base_pred_rslt()
date_mopj = dbh.select_from_target().loc[:,['DATE','MOPJ']]
date_mopj.rename(columns={'DATE':'date'},inplace=True)

weight_matrix = pd.DataFrame()
for i in (np.arange(60)+1):
    a = pd.DataFrame()
    a['base'] = np.tile([i], i)
    a['seq'] = np.arange(i)+1
    a['exp'] = 1/np.exp(a['seq']/1)
    a['exp2'] = 1/np.exp(a['seq']/60) 
    
    a['weight'] = a['exp'] / (a['exp'].sum())
    a['weight2'] = a['exp2'] / (a['exp2'].sum()) 
    
    weight_matrix = pd.concat([weight_matrix, a])

for sl in shift_len_list:
    
    pred_period = 1
    db_res_ens = pd.DataFrame(columns=['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE',
                                  'PRED_VAL','PRED_DIREC','UPDATE_DATE'])
    idx = 1 if sl==20 else 2 if sl==40 else 3    
    target_raw = 'MOPJ'
    target_shift = 'M+'+str(idx)
    path_res = dlp.dataset_paths['BM'+str(idx)]+'/data/' #datasets :납사_BM{idx}
    mdl_versions = [f.split('data/')[-1] for f in glob.glob(path_res+'*')]
    mdl_versions.sort()
    mdl_id = mdl_versions[-1]
    
    # LOAD BASE PRED RESULTS AND REMOVE ALL BUT LATEST RESULTS BY MODEL ID
    
    df = pred_res[pred_res['PRED_TARGET_POINT']=='M+'+str(idx)]
    df['MODEL_TYPE']=df['MODEL_ID'].map(lambda x : x[:3])    
    df = df[df.MODEL_TYPE.isin(['INF', 'DAR', 'PRO'])]
    
    df['PRED_TARGET_DATE'] = list((pd.to_datetime(df['PRED_DATE'])+BDay(sl)))
    df['PRED_TARGET_DATE'] = (df['PRED_TARGET_DATE']).astype(str)
    df.sort_values(by=['UPDATE_DATE', 'MODEL_ID', 'PRED_DATE', 'PRED_TARGET_DATE'], inplace = True)
    
    df['key'] = df['MODEL_ID'] + df['PRED_DATE'] + df['PRED_TARGET_DATE']
    df.drop_duplicates('key',keep = 'last', inplace = True)
    
    df['key2'] = df['MODEL_TYPE']+ df['PRED_DATE'] + df['PRED_TARGET_DATE']
    df.drop_duplicates('key2', keep = 'last',inplace = True)
    df.drop('key', axis = 1, inplace = True)
    df.drop('key2', axis = 1, inplace = True)
    df.drop('MODEL_TYPE', axis = 1, inplace = True)    
    
    # USE DATA AFTER 2018
    df = df[df.PRED_TARGET_DATE >= '2018-01-01']
    
    ens_input_inf = df[df['MODEL_ID'].str.contains('INF')].loc[:, ['PRED_DATE', 'PRED_TARGET_DATE','PRED_VAL']]
    ens_input_inf.columns=['pred_date', 'pred_target_date','informer_pred']
    
    ens_input_dar = df[df['MODEL_ID'].str.contains('DAR')].loc[:, ['PRED_DATE', 'PRED_TARGET_DATE','PRED_VAL']]
    ens_input_dar.columns=['pred_date', 'pred_target_date','deepar_pred']
    
    ens_input_pro = df[df['MODEL_ID'].str.contains('PRO')].loc[:, ['PRED_DATE', 'PRED_TARGET_DATE','PRED_VAL']]
    ens_input_pro.columns=['pred_date', 'pred_target_date','prophet_pred']
    
    ens_input = ens_input_inf.copy()
    
    ens_input = ens_input.merge(ens_input_dar, how='inner', left_on=['pred_date', 'pred_target_date'], right_on= ['pred_date', 'pred_target_date'])   
    ens_input = ens_input.merge(ens_input_pro, how='inner', left_on=['pred_date', 'pred_target_date'], right_on= ['pred_date', 'pred_target_date'])
    ens_input['date_diff'] = np.busday_count(ens_input['pred_date'].values.astype('datetime64[D]'), ens_input['pred_target_date'].values.astype('datetime64[D]'))
    
    train_dt = ts.date.iloc[-1]
    # train_dt = set_ver_list[-1]
    # train_dt = '2022-05-02'
    test_str_dt = (pd.to_datetime(train_dt)+BDay(1)).strftime('%Y-%m-%d')[:10]
    test_end_dt = (pd.to_datetime(train_dt)+BDay(sl)).strftime('%Y-%m-%d')[:10]

    
    # CREATE WEIGHTED AVERAGE OF BASELINE SEQUENCE
    ens_input = ens_input[ens_input.pred_date <= train_dt]

####################################    
    ens_input.sort_values(['pred_target_date', 'pred_date'], inplace = True)
    ens_input['seq'] = ens_input.groupby(['pred_target_date'])['date_diff'].rank(method='min').astype(int)

    cnt = ens_input['pred_target_date'].value_counts().reset_index()
    cnt.columns = ['pred_target_date', 'base']

    ens_input = ens_input.merge(cnt, how = 'left')
    ens_input = ens_input.merge(weight_matrix, how = 'left', on=['base', 'seq'])

    ens_input['weighted_informer_pred'] = ens_input['informer_pred']*ens_input['weight']
    ens_input['weighted_informer_pred2'] = ens_input['informer_pred']*ens_input['weight2']
    ens_input['weighted_deepar_pred'] = ens_input['deepar_pred']*ens_input['weight2']
    ens_input['weighted_prophet_pred'] = ens_input['prophet_pred']*ens_input['weight']

    weighted_baseline = ens_input.groupby('pred_target_date')[['weighted_informer_pred', 'weighted_deepar_pred', 'weighted_prophet_pred', 'weighted_informer_pred2']].sum().reset_index()
####################################

    #weighted_baseline = get_time_decay(ens_input)


    # WEIGHTED AVERAGE ROC OF KM 
    unique_dt = pd.DataFrame(ens_input['pred_target_date'].unique(), columns = ['pred_target_date'])

    km_input = type_res_db[type_res_db['PRED_TARGET_POINT']=='M+'+str(idx)]
    km_input.drop_duplicates('PRED_DATE', keep = 'last',inplace = True)
    km_input['PRED_TARGET_DATE'] = list((pd.to_datetime(km_input['PRED_DATE'])+BDay(sl)))
    km_input['PRED_TARGET_DATE'] = km_input['PRED_TARGET_DATE'].astype(str)
    km_input.columns = ['pred_date', 'pred_target_point', 'weighted_avg_roc', 'pred_target_date']
    
    km_input_fin = pd.merge(unique_dt, km_input, on = 'pred_target_date', how ='left')
    
    km_input_fin['weighted_avg_roc'] = km_input_fin['weighted_avg_roc'].interpolate(method='linear')
    km_input_fin['weighted_avg_roc'] = km_input_fin['weighted_avg_roc'].interpolate(method='ffill')
    km_input_fin['weighted_avg_roc'] = km_input_fin['weighted_avg_roc'].interpolate(method='bfill')

    df_mopj = date_mopj.copy()
    df_mopj['SHIFT'] = df_mopj['MOPJ'].shift(sl)
    
    df_fin=pd.merge(weighted_baseline, km_input_fin, how='left', left_on = 'pred_target_date', right_on = 'pred_target_date')
    df_fin = pd.merge(df_fin, df_mopj, how = 'left', left_on = 'pred_target_date', right_on = 'date')
    
    df_fin['MOPJ_SHIFT'] = df_fin['MOPJ'].shift(sl)
    df_fin['MOPJ_SHIFT'][:20] = df_fin.iloc[:20]['SHIFT'].values
    df_fin['weighted_avg_roc2'] = df_fin['MOPJ_SHIFT']*df_fin['weighted_avg_roc'].astype('float64')
    df_fin = df_fin[['pred_target_date' , 'weighted_informer_pred', 'weighted_deepar_pred', 'weighted_prophet_pred', 'weighted_informer_pred2','weighted_avg_roc2', 'MOPJ' ]]
    df_fin.rename(columns={'pred_target_date':'date'}, inplace = True)

    x_cols = ['weighted_informer_pred','weighted_deepar_pred','weighted_prophet_pred','weighted_avg_roc2']   
    y_cols = ['MOPJ']

    x_train = pd.DataFrame(df_fin[df_fin.date <= train_dt])
    x_test=pd.DataFrame(df_fin[(df_fin.date >= test_str_dt)&(df_fin.date <= test_end_dt)])
    x_test['weighted_informer_pred']= x_test['weighted_informer_pred2']

    y_train=pd.DataFrame(df_fin[df_fin.date <= train_dt])

    a = pd.DataFrame(1/np.exp(np.arange(len(x_train),0,-1)/10), columns = ['Base'])
    a['weight'] = a['Base']/a.Base.sum()

    
    # print('start test')
    r2 = RFC(n_estimators=250, max_depth=4, min_samples_leaf = 6, min_samples_split = 20, random_state=1)
    r3 = GBC(n_estimators=250, max_depth=4, min_samples_leaf = 6, min_samples_split = 20, random_state=1)
    r4 = adab(n_estimators=300, base_estimator=GBC(max_depth=4,  min_samples_leaf = 6, min_samples_split = 20), random_state=1)
    er = VotingRegressor([('rf', r2),('gbc', r3),('adab',r4)])

    ens_res = pd.DataFrame(er.fit(x_train[x_cols], np.ravel(y_train[y_cols]), a.weight.copy()).predict(x_test[x_cols]))
    
    # print('done')
    ens_res.columns = ['pred']
    ens_res['pred_date'] = train_dt
    ens_res['target_date'] = np.stack(x_test['date'])

    db_res_ens['PRED_VAL'] = ens_res['pred']
    db_res_ens['PRED_DATE'] = ens_res['pred_date']
    db_res_ens['MODEL_ID'] = 'ENS'+str(mdl_id)
    db_res_ens['PRED_TARGET_POINT'] = 'M+'+str(idx)
    db_res_ens['PRED_TARGET_DATE'] = ens_res['target_date']
    db_res_ens['PRED_TARGET_DATE'] = db_res_ens['PRED_TARGET_DATE'].astype(str)
    db_res_ens['MOPJ_DATE'] = np.stack(pd.to_datetime(db_res_ens['PRED_TARGET_DATE'])-BDay(sl))
    db_res_ens['MOPJ_DATE'] = db_res_ens['MOPJ_DATE'].astype('str')
    db_res_ens = db_res_ens.merge(date_mopj, left_on='MOPJ_DATE', right_on='date', how='left')
    db_res_ens['UPDATE_DATE'] =datetime.today().strftime('%Y-%m-%d')
    db_res_ens['DIR_UPPER'] = db_res_ens['MOPJ']*1.05
    db_res_ens['DIR_LOWER'] = db_res_ens['MOPJ']*0.95
    db_res_ens['PRED_DIREC'] = -1
    db_res_ens.loc[(db_res_ens.PRED_VAL<db_res_ens.DIR_LOWER),'PRED_DIREC'] = 0
    db_res_ens.loc[(db_res_ens.PRED_VAL>db_res_ens.DIR_UPPER),'PRED_DIREC'] = 1
    db_res_ens.loc[(db_res_ens.PRED_VAL>=db_res_ens.DIR_LOWER) & (db_res_ens.PRED_VAL<=db_res_ens.DIR_UPPER),'PRED_DIREC'] = 2

    db_res_ens_to_db = db_res_ens[['MODEL_ID','PRED_DATE','PRED_TARGET_POINT','PRED_TARGET_DATE','PRED_VAL','PRED_DIREC','UPDATE_DATE']]
    # dbh.insert_into_base_pred_rslt(db_res_ens_to_db2)    

    
###############################################################################
# # CJY - 중요변수목록 ##################################################################################################################################
# ######################################################################################################################################################

# '''
# Train - Informer 
# '''
# import pandas as pd
# import numpy as np
# from datetime import datetime as dt
# import matplotlib.pyplot as plt
# import sys
# import os
# import torch
# import re
# import dlp
# import time
# import glob
# from pandas.tseries.offsets import BDay
# start_time = time.time()

# db_path = dlp.dataset_paths['DB']+'/data/'
# var_path = dlp.dataset_paths['VAR']+'/data/'
# set_path = dlp.dataset_paths['SET']+'/data/'
# path_bmdl = dlp.dataset_paths['BMDL']+'/data/' #datasets :납사_BaseModel
# path_com = dlp.dataset_paths['COMMON']+'/data/' #datasets :납사_ModelCom

# sys.path.append('/project/work/Model/Informer2020')
# sys.path.append(path_com+'eyai/')
# import technical_indicator as ti
# import DBHelper
# import util as ut

# from tqdm import tqdm

# dbh = DBHelper.DBHelper()

# def str_to_datetime(date_str):
#     try:
#         dt = pd.to_datetime(date_str.replace('v','')) 
#         return date_str.replace('v','')
#     except:
#         return None

# def remove_none_from_list(li):
#     ret = []
#     for l in li:
#         if l != None:
#             ret.append(l)
#     return ret

""
# ## sys.path.append(db_path)
# import pandas as pd
# from glob import glob
# import feature_selection_util as fs
# import util_eyai
# import dlp
# import DBHelper
# pd.set_option('display.width', 320)
# dbh = DBHelper.DBHelper()

# def str_to_datetime(date_str):
#     try:
#         dt = pd.to_datetime(date_str.replace('v','')) 
#         return date_str.replace('v','')
#     except:
#         return None

# def remove_none_from_list(li):
#     ret = []
#     for l in li:
#         if l != None:
#             ret.append(l)
#     return ret

# def lst_latest_date(sl, latest_date):
#     """
#     latest_date = 
#     - 빈값
#     - '2022-01-01'
#     latest_date(20) -> ['YYYY-MM-DD_20']
#     """
#     if len(latest_date) == 0:
#         versions = [f.split("workflow/")[-1].split('_')[-2] for f in glob.glob(db_path+"workflow/RANKSUM_WITH_RANK_v*")]
#         date_versions = [str_to_datetime(v) for v in versions]
#         date_versions = remove_none_from_list(date_versions)
#         latest = list(set(date_versions))
#         latest.sort()
#         return [f'{latest[-1]}_{sl}']
#     if len(latest_date) != 0:
#         return [f'{d}_{sl}' for d in latest_date]

# def lst_latest_date_new(sl, idx, latest_date):
#     """
#     latest_date = 
#     - 빈값
#     latest_date('01', 2) -> ['2.01']
#     - '2022-01-01'
#     latest_date(20) -> ['YYYY-MM-DD_20']
#     """
#     if len(latest_date) == 0:
#         versions = [f.split("workflow/")[-1].split('_')[-2] for f in glob.glob(db_path+"workflow/RANKSUM_WITH_RANK_v*")]
#         date_versions = [str_to_datetime(v) for v in versions]
#         date_versions = remove_none_from_list(date_versions)
#         latest = list(set(date_versions))
#         latest.sort()
#         return [f'{latest[-1]}_{sl}']
#     if len(latest_date[0]) == 10:
#         return [f'{d}_{sl}' for d in latest_date]
#     else:
#         return [f'{d}.{idx}' for d in latest_date]

# def recent_mdl_versions(idx):
#     path_res = dlp.dataset_paths['BM'+str(idx)]+'/data/' #datasets :납사_BM{idx}
#     mdl_versions = [f.split('data/')[-1] for f in glob.glob(path_res+'*')]
#     mdl_versions = [f for f in mdl_versions if len(f) == 10]
#     mdl_versions.sort()
#     return mdl_versions[-1]

# def df_whole(df=None, raw_meta=None, pred_period=None, target_var=None):
#     print('whole[date] : ', df["Date"].min()+' ~ '+df["Date"].max())
#     df.reset_index(drop= True, inplace =True)

#     # merge
#     df = df.replace(r'\W+','', regex=True)
#     df.replace('.', np.nan, regex=False, inplace = True)
#     df = df.apply(pd.to_numeric)
#     df[df>1.00e+15] = np.inf
#     df[df<-1.00e+15] = -np.inf
#     df = df.replace([np.inf, -np.inf], np.nan)
#     df = df.interpolate(method='cubic')
#     df = df.fillna(method='bfill')
#     df = df.fillna(method='ffill')

#     # train test
#     X_train, X_test, y_train, y_test = fs.feature_selection_train_test_split_predfix(df, pred_period, target_var)

#     # XGBoost
#     max_depth = 20
#     eta = 0.2
#     num_rounds = 80

#     xgb_result = fs.xgboost(df, max_depth, eta, num_rounds, X_train, y_train, X_test, y_test)
#     xgb_result['xgb_score'] = np.abs(xgb_result['xgb_score'])
#     xgb_result['xgb_ranking'] = xgb_result['xgb_score'].rank(method='dense', ascending=False, na_option='bottom')
#     xgb_result.sort_values(by='xgb_ranking', ascending=True, inplace=True)
#     xgb_result.reset_index(inplace=True, drop=True)
#     xgb_result.columns = ['Field','Xgb_score','Xgb_score_rank']

#     sf_meta, sf_meta_uniq = util_eyai.ranksum_unique_var(xgb_result, raw_meta)
#     sf_meta_uniq_res = sf_meta_uniq.copy()
#     return df, xgb_result, sf_meta, sf_meta_uniq_res

# def df_corr(whole, sl):
#     ######## Correlation 값 추가
#     df_corr = pd.DataFrame(columns=['FEATURE_NAME', 'CORRELATION_RAW'])
#     num_date = whole.columns.tolist().count('Date')
#     for col in whole.columns[:-2]:
#         # 'Date' column 이  dataframe 에 두개의 column 으로 들어가는 경우가 있다. 'Date' column 뛰어넘고 correlation 구하기
#         # ex) 2021-08-04
#         if num_date != 1:
#             if 'Date' == col:
#                 continue
#         temp = pd.DataFrame({'FEATURE_NAME': col, 'CORRELATION_RAW': [whole[col].corr(whole[f'MOPJ_chgrat{sl}'])]})
#         df_corr = df_corr.append(temp, ignore_index=True)
#     # fs_res = pd.merge(fs_res, df_new, on=['FEATURE_NAME'], how='inner').sort_values(by=['CORRELATION_RAW'], key=abs, ascending=False, ignore_index=True)
#     df_corr['CORRELATION_RAW'] = round(df_corr['CORRELATION_RAW'], 2)
#     df_corr['RANK_CORR'] = list(map(lambda x: x+1, df_corr.index.tolist()))
#     df_corr['CORRELATION_ABS'] = df_corr['CORRELATION_RAW'].abs()
#     df_corr = df_corr[df_corr.columns.tolist()]
    
#     return df_corr


# def df_fs_res(mdl_id, sl, df, df_fs_res, df_sf_meta, pred_date, idx, date_end_scld, data_type):
#     # 중요변수 목록 DB 저장
#     col_fs_res = ["BASE_FEAT_ID", "FEATURE_NAME","FEATURE_DESC","BASE_PRED_ID","PRED_TARGET_POINT","PRED_DATE","PRED_TARGET_DATE","FEATURE_VAL",
#                   "UNIT", "RANKSUM_CUM_PER","CORRELATION_ABS","CORRELATION_RAW","XGB_SCORE","RANK_CORR","RANK_XGB","RANKSUM","RANKSUM_CUM","UPDATE_DATE"]
#     fs_res = pd.DataFrame(columns = [c for c in col_fs_res if c not in ["BASE_FEAT_ID", "UNIT", "FEATURE_DESC", "CORRELATION_ABS","CORRELATION_RAW","RANK_CORR","RANKSUM","RANKSUM_CUM","RANKSUM_CUM_PER"]])
#     for col in ['FEATURE_NAME', 'CORRELATION_RAW', 'RANK_CORR', 'CORRELATION_ABS']:
#         fs_res[col] = df_fs_res[col]
#     fs_res['XGB_SCORE'] = df_fs_res['Xgb_score']
#     fs_res['RANK_XGB'] = df_fs_res['Xgb_score_rank']
#     fs_res['XGB_SCORE'].fillna(0, inplace=True)
    
#     fs_res = pd.merge(fs_res, df_sf_meta[['Field', 'DESC', 'UNIT']].rename(columns={'Field': 'FEATURE_NAME', 'DESC': 'FEATURE_DESC'}), on=['FEATURE_NAME'], how='left')
#     fs_res['PRED_TARGET_POINT'] = 'M+'+str(idx)
#     fs_res.reset_index(inplace=True,drop=True)

#     r = pd.DataFrame()
#     if data_type == 'specific':
#         print(f'MODEL_ID = ENS{mdl_id}, PRED_TARGET_POINT=M+{idx}, pred_date={pred_date}')
#         r = dbh.select_from_base_pred_rslt(PRED_TARGET_POINT='M+'+str(idx))
#         r = r[(r['PRED_DATE'].str.contains(date_end_scld[:-3])) & (r['MODEL_ID'].str.contains('ENS')) & (r['PRED_DATE'] == pred_date)]
#         fs_res['BASE_PRED_ID'] = r['BASE_PRED_ID'].values[0]
    
#     tmp = np.transpose(df[list(fs_res['FEATURE_NAME'])][-1:]).reset_index()
#     tmp.columns=['FEATURE_NAME','FEATURE_VAL']
#     fs_res['FEATURE_VAL'] = round(tmp['FEATURE_VAL'], 3)
#     fs_res['UPDATE_DATE'] = dt.today().strftime('%Y-%m-%d')
#     fs_res['PRED_DATE'] = r['PRED_DATE'].values[-1]
#     fs_res['PRED_TARGET_DATE'] = r['PRED_TARGET_DATE'].values[-1]
#     fs_res['RANK_XGB'].fillna(fs_res['RANK_XGB'].max()+1, inplace=True)
    
#     fs_res['RANKSUM'] = (fs_res['RANK_CORR'] + fs_res['RANK_XGB']) / 2
#     fs_res.sort_values(by=['RANKSUM'], ignore_index=True, inplace=True)
#     fs_res['RANKSUM_CUM'] = fs_res['RANKSUM'].cumsum()
#     fs_res['RANKSUM_CUM_PER'] = fs_res['RANKSUM_CUM'] / fs_res[fs_res['RANKSUM_CUM'].notnull()]['RANKSUM_CUM'].values[-1] * 100
#     fs_res['RANKSUM_CUM_PER'] = fs_res['RANKSUM_CUM_PER'].apply(lambda x: str(round(x, 2))+"%")
#     fs_res['BASE_FEAT_ID'] = np.nan
#     fs_res = fs_res[col_fs_res]
    
#     return fs_res


# def main_fs(model_id=None, date_ranksum=None, date_start_scld=None, date_end_scld=None):
#     shift_len_list = [20, 40, 60]
#     raw_meta = dbh.select_from_var()
#     pred_period = 1
#     targets = dbh.select_from_target()

#     for sl in shift_len_list:
#         idx = 1 if sl==20 else 2 if sl==40 else 3
#         idxx = '01' if sl==20 else '02' if sl==40 else '03'
#         for latest_ver in lst_latest_date_new(sl, idxx, [date_ranksum]):
#             mdl_id = ''
#             if model_id is None:
#                 mdl_id = recent_mdl_versions(idx)
#             else:
#                 mdl_id = model_id

#             # 특정 날짜 배치
#             if date_start_scld != None and date_end_scld != None:
#                 bizday = pd.date_range(start='2015-01-01', end=date_end_scld, freq='b').strftime('%Y-%m-%d').tolist()
#                 bizday = dict(zip(bizday, [r for r in range(len(bizday))]))
#                 recent_set_file_date = sorted([f for f in glob(set_path+'*') if 'v2022' in f])[-1].split('/')[-1].replace('v', '').split('_')[0]
#                 for pred_date in pd.date_range(start=date_start_scld, end=date_end_scld, freq='b').strftime('%Y-%m-%d').tolist():
#                     # 파일이 없는 날짜
#                     # >> '2022-01-20', '2022-02-01', '2022-02-02', '2022-02-03'
#                     # 파일이 있는데 read 안되는 것
#                     # >> '2022-01-21', '2022-01-25'
#                     print("Working on  "+db_path+'workflow/RANKSUM_WITH_RANK_META_v'+latest_ver+'.csv')
#                     # RANKSUM_WITH_RANK_META 를 date_ranksum 으로 고정 (ranksum 생성시 날짜로 고정)
#                     x = pd.read_csv(db_path+'workflow/RANKSUM_WITH_RANK_META_v'+latest_ver+'.csv', index_col=0)
#                     ################################################################################################
#                     # 예외상황
#                     if pred_date < '2022-01-26':
#                         x['VAR_ORG'] = [x.split('^')[0] for x in x.Field]
#                         x_int = x[x['SRC1'] == 'INT'].copy()
#                         x_ext = x[(x['SRC1'] != 'INT') & (x['SRC2'] != 'VIX')].copy()
#                         x_vix = x[x['SRC2'] == 'VIX'].copy()
#                         x_ext.VAR_ORG = [x.split('_')[0] for x in x_ext.VAR_ORG]
#                         x_vix.VAR_ORG = x_vix.VAR_ORG.str.replace('vix ', '').str.replace('vix_', '')

#                         x = pd.concat([x_int, x_ext, x_vix], axis=0)
#                         x = x[x['VAR_ORG'].isin(raw_meta['VAR_NAME'].unique().tolist())].drop(['VAR_ORG'], axis=1)
#                     ################################################################################################
#                     x_int = x[x['SRC1'] == 'INT']
#                     x_ext = x[x['SRC1'] != 'INT']
#                     # 내부 unique 값 (대시보드 - x+alpha 개)
#                     # 외부 unique 값 (대시보드 - y 개)
#                     # 총 내부+외부 데이터 개수 : x+alpha + y 개
#                     num_int_unique = x_int['DESC'].nunique()
#                     num_ext_unique = 300 - num_int_unique
#                     x_ext = x_ext.head(num_ext_unique)

#                     x = pd.concat([x_int, x_ext], axis=0, ignore_index=True)
#                     xList = x.Field
                    
#                     df_scld = pd.DataFrame()
#                     if pred_date in ['2022-01-28', '2022-01-31'] + [f'2022-02-0{r}' for r in range(1,4)]:
#                         print(f"1. Cutting data (up to {pred_date}) from SET_VER = {recent_set_file_date}_{sl}, STEP = 'SCLD'")
#                         df_scld = dbh.select_from_set_unique(SET_VER = f'{recent_set_file_date}_{sl}', STEP = 'SCLD')
#                         df_scld.loc[:bizday[pred_date], :]
#                     elif pred_date in ['2022-01-20', '2022-01-21', '2022-01-25']:
#                         print(f"2. Cutting data (up to {pred_date}) from SET_VER = 2022-01-26_{sl}, STEP = 'SCLD'")
#                         df_scld = dbh.select_from_set_unique(SET_VER = f'2022-01-26_{sl}', STEP = 'SCLD')
#                         df_scld.loc[:bizday[pred_date], :]
#                     else:
#                         print(f"3. Getting data from SET_VER = {pred_date}_{sl}, STEP = 'SCLD'")
#                         df_scld = dbh.select_from_set_unique(SET_VER = f'{pred_date}_{sl}', STEP = 'SCLD')
#                     ################################################################################################
#                     whole_total = df_scld.loc[:,xList]

#                     mopj_chgrat = targets.loc[:,['DATE','MOPJ_CHGRAT'+str(sl)]]
#                     mopj_chgrat.columns = ['Date','MOPJ_chgrat'+str(sl)]
#                     target_var = mopj_chgrat.columns[-1]

#                     whole_total = pd.merge(whole_total, mopj_chgrat, left_index=True,right_index=True, how='left')
#                     ################################################################################################
#                     whole = whole_total[whole_total['Date'] <= pred_date].copy()
#                     corr = df_corr(whole, sl)
#                     whole, xgb_result, sf_meta, sf_meta_uniq_res = df_whole(df=whole, raw_meta=raw_meta, pred_period=pred_period, target_var=target_var)
#                     fs_res = pd.merge(corr, xgb_result.rename(columns={'Field': 'FEATURE_NAME'}), on=['FEATURE_NAME'], how='left')
#                     fs_res = df_fs_res(mdl_id, sl, whole, fs_res, sf_meta, pred_date, idx, date_end_scld, 'specific')
#                     fs_res.to_csv(f'test_fs_res_{pred_date}_{"M+"+str(idx)}_{dt.today().strftime("%Y-%m-%d")}.csv', encoding='utf-8-sig', index=False)
#                     # print("Appending data to dataset..")
#                     # dbh.insert_into_base_feat_list(fs_res)

""
# # model_id 날짜 부분
# # select_from_base_pred_rslt
# tmp = dbh.select_from_base_pred_rslt()
# mdl_id = sorted([x.replace('ENS', '') for x in tmp['MODEL_ID'].unique() if 'ENS' in x])
# mdl_id = tmp[tmp['MODEL_ID'].str.contains('ENS')]['MODEL_ID'].unique()[-1]

# # date_ranksum 부분
# from glob import glob
# dt_ranksum = sorted([f for f in glob(db_path+'workflow/*') if f'RANKSUM_WITH_RANK_META_v{dt.today().year}' in f])[-1]
# dt_ranksum = dt_ranksum.split('/')[-1].replace('RANKSUM_WITH_RANK_META_v', '').split('_')[0]

# dt_start = dt.today().strftime('%Y-%m-%d')
# dt_end = dt_start

# main_fs(model_id=mdl_id, date_ranksum=dt_ranksum, date_start_scld=dt_start, date_end_scld=dt_end)
