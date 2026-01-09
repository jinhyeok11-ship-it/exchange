import warnings
warnings.filterwarnings(action='ignore')
import matplotlib.pyplot as plt
######### matplotlib 설정 #########################
plt.rcParams["font.family"] = 'NanumGothic'
plt.rcParams["font.size"] = 12
plt.rcParams['xtick.labelsize'] = 12.
plt.rcParams['ytick.labelsize'] = 12.
plt.rcParams["figure.figsize"] = (10,10)
plt.rcParams['axes.grid'] = True 
plt.rcParams['axes.unicode_minus'] = False
####################################################
import os
import os.path as path
import sys
import argparse
import numpy as np
import pandas as pd
import dlp  # dlp sdk 공통모듈 로드

import tensorflow as tf
from sklearn.preprocessing import StandardScaler,MinMaxScaler,RobustScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint , EarlyStopping, ReduceLROnPlateau

#### cumstum_fuction ####
from lgcdeepQA import model_lgcdeepQA, get_data_recurrent, train_graph, acc_graph
from train_data_generater import data_loading
from dlp_keras_callback import dlp_kpi_init, MyCustomModelCehck

#import jsonpickle
import joblib
from trend_make_function import trend_make

###################################################
# #### parameter 불러오기 ####################
def params_init():
    
    global params 
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--factory', type=str, default='dsssbr', metavar='N')
    parser.add_argument('--lineno', type=int, default=340, metavar='N')
    parser.add_argument('--ystd', type=str, default='MV', metavar='N')
    parser.add_argument('--timelag', type=int, default=170, metavar='N')
    parser.add_argument('--gruunit', type=int, default=0, metavar = 'N')
    parser.add_argument('--grulayer', type=int, default=1, metavar = 'N')
    parser.add_argument('--mlpunit', type=int, default=10000, metavar = 'N')
    parser.add_argument('--mlplayer', type=int, default=1, metavar = 'N')
    parser.add_argument('--steps', type=int, default=1000, metavar='N')
    parser.add_argument('--dropout', type=float, default=0, metavar='N')
    parser.add_argument('--lr', type=float, default=0.001, metavar='N')
    parser.add_argument('--batchsize', type=int, default=0, metavar='N')
    parser.add_argument('--loss', type=str, default="mse", metavar='N')
    parser.add_argument('--optimizer', type=str, default="Adam", metavar='N')
    parser.add_argument('--skipcut', type=int, default=0, metavar='N')
    parser.add_argument('--trendstart', type=str, default='2021-02-01 00:00:00', metavar='N')
    parser.add_argument('--gradeselect', type=str, default='all', metavar='N')
    parser.add_argument('--autoupdate', type=int, default=0, metavar='N')
    parser.add_argument('--inferip', type=str, default='10.88.126.245:31328', metavar='N')
    parser.add_argument('--modelid', type=str, default='MDL20210033', metavar='N')
    
    
    if 'ipykernel' in sys.modules:
        args = parser.parse_args([])
    else:
        args = parser.parse_args()
        
    params = vars(args)
 
    
    # LOAD PARAMETERS FROM JOB_PARAMETERS & PIPELINE_PARAMETERS
    for eachkey in params:
        if eachkey in dlp.job_parameters.keys():
            try:
                eachparam= int(dlp.job_parameters[eachkey])
            except:
                try:
                    eachparam= float(dlp.job_parameters[eachkey])
                except:
                    eachparam = dlp.job_parameters[eachkey]
                    
            params[eachkey]=eachparam
 
        elif eachkey in dlp.pipeline_parameters.keys():
            try:
                eachparam= int(dlp.pipeline_parameters[eachkey])
            except:
                try: 
                    eachparam= float(dlp.pipeline_parameters[eachkey])
                except:
                    eachparam = dlp.pipeline_parameters[eachkey]
            params[eachkey]=eachparam
 
        print('** PARAMS // %s: %s, dtype:%s'%(eachkey,params[eachkey],type(params[eachkey])))
    

def main():
    params_init()

    factory = params['factory']
    line_no = params['lineno']
    Y_std = params['ystd']
    #max_time_lag = params['timelag'] ### dataloading에서 자동 선정
    gru_unit = params['gruunit']
    gru_layer = params['grulayer']
    mlp_unit = params['mlpunit']
    mlp_layer = params['mlplayer']
    drop_out_rate = params['dropout']
    learning_rate = params['lr']
    batch_data = params['batchsize']
    steps = params['steps']
    loss = params['loss']
    sel_opt = params['optimizer']
    skipcut = params['skipcut']
    trend_start_time = params['trendstart']
    # grade_select 추가
    grade_select = params['gradeselect']
    #
    autoupdate= params['autoupdate'] 
    inferip= params['inferip'] 
    modelid= params['modelid'] 
    
    model_names = '{}{}-{}-model'.format(factory,line_no,Y_std)
    
    df_x,df_Y,Qual,DATA_LABEL,max_time_lag = data_loading(factory,line_no,Y_std,grade_select)
    
    ################### 특정 날짜 기준으로 학습용 (추후 삭제) ###############
#     df_Y = df_Y.reset_index()[df_Y.reset_index()['TIME'] <= '2021-03-16 17:00:00'].set_index(["TIME","GRADE"])
#     df_x = df_x.reset_index()[df_x.reset_index()['TIME'] <= '2021-03-16 17:00:00'].set_index(["QMS_TIME","TIME","SCH_ID","CNT","GRADE"])
    
#     val_len = int(len(df_x)*.95)
#     val_len = min([i for i, x in enumerate(df_Y.reset_index()['TIME'] > '2021-03-02 09:00:00') if x])
    ###################################################################
    
    #### 데이터 Scaler 설정 및 Train/test 설정 실시 #######
    feature_num = df_x.shape[1]
    feature_name = df_x.columns
    print(feature_num, feature_name) 
    scaler = MinMaxScaler(copy=False)
    ###0514 train 데이터에만 scaler fit
    test_len = int(len(df_x)/max_time_lag*.95)#*.95
    ### x기간으로 test값 선정 ####
    x_test, y_test = df_x[test_len*max_time_lag:], df_Y[test_len:]
    train_val_Y = df_Y[:test_len]
    ### y train, validation split
    y_train, y_val = train_test_split(train_val_Y, test_size=0.2, random_state=100)
    y_train = y_train.reset_index().sort_values('TIME').set_index(['TIME','GRADE'])
    y_val = y_val.reset_index().sort_values('TIME').set_index(['TIME','GRADE'])
    ### y의 TIME을 기준으로 x데이터 split
    #train x
    df_x_reset = df_x.reset_index()
    list_train_date = y_train.reset_index()['TIME'].to_list()
    df_x_train = df_x_reset.query("QMS_TIME in @list_train_date")
    df_x_train = df_x_train.sort_values(['QMS_TIME','TIME'])
    df_x_train = df_x_train.set_index(['QMS_TIME','TIME','SCH_ID','CNT','GRADE'])
    #val x
    list_val_date = y_val.reset_index()['TIME'].to_list()
    df_x_val = df_x_reset.query("QMS_TIME in @list_val_date")
    df_x_val = df_x_val.sort_values(['QMS_TIME','TIME'])
    df_x_val = df_x_val.set_index(['QMS_TIME','TIME','SCH_ID','CNT','GRADE'])
    #scaler fit
    scaler.fit(df_x_train)
    #train scale transform
    pis_scaled_train = scaler.transform(df_x_train)
    df_x_train = pd.DataFrame(pis_scaled_train, columns=df_x_train.columns, index=list(df_x_train.index))
    df_x_train = np.reshape(df_x_train.values, (int(len(df_x_train)/max_time_lag),max_time_lag,feature_num))
    x_train = df_x_train.copy()
    #val scale transform
    pis_scaled_val = scaler.transform(df_x_val)
    df_x_val = pd.DataFrame(pis_scaled_val, columns=df_x_val.columns, index=list(df_x_val.index))
    df_x_val = np.reshape(df_x_val.values, (int(len(df_x_val)/max_time_lag),max_time_lag,feature_num))
    x_val = df_x_val.copy()

#     print(list(df_x.index))
#     print(df_x.columns)
    print(df_x.shape, x_train.shape, x_val.shape, x_test.shape)
    print(df_Y.shape, y_train.shape, y_val.shape, y_test.shape)
    
    #predict x transform (train, val, test)
    pis_scaled = scaler.transform(df_x)
    df_x = pd.DataFrame(pis_scaled, columns=df_x.columns, index=list(df_x.index))
    df_x = np.reshape(df_x.values, (int(len(df_x)/max_time_lag),max_time_lag,feature_num))

    ######################################################################
    scaler_filename = "{}-scaler.save".format(model_names)
    x_feature_filename = "{}-x-feature.save".format(model_names)
    scaler_file = os.path.join(dlp.PATH_OUTPUT, 'model',scaler_filename)
    feature_file = os.path.join(dlp.PATH_OUTPUT, 'model',x_feature_filename)

    joblib.dump(scaler, scaler_file)
    joblib.dump(feature_name, feature_file)
        
    print("{} : scaler & x_feature 파일 저장 완료".format(model_names))
    
    total_no = len(df_Y)
    train_no = len(y_train)
    test_no = len(y_test)
    val_no = len(y_val)
    
    print("[ 전체 데이터 : {} - (Train : {} /Test : {} / Vali : {} ]".format(total_no,train_no,test_no,val_no))
    ##### 데이터 Scaler 설정 및 Train/test 설정 완료 #######
    
    ##### mlp kpi 설정 #######################################
    #### 향후 dlp kpi 설정 필요 ####
    TRAINING_KPIS = dlp_kpi_init(max_steps = steps, train_no = train_no,test_no = test_no)
    ############################################################
    strategy = tf.distribute.MirroredStrategy()
    print('Number of devices: {}'.format(strategy.num_replicas_in_sync))
    
    with strategy.scope():
        model = model_lgcdeepQA(time_steps = max_time_lag, input_dim = feature_num, 
                                gru_unit = gru_unit, gru_layer = gru_layer,
                                mlp_unit = mlp_unit, mlp_layer = mlp_layer, 
                                drop_out_rate = drop_out_rate, learning_rate = learning_rate,
                                loss=loss,sel_opt = sel_opt, skipcut= skipcut)

    #### 모델 keras callback 설정 #############################################
    model_output_path = os.path.join(dlp.PATH_OUTPUT, 'model')
    if (not os.path.exists(model_output_path)):
        os.makedirs(model_output_path)
        print(model_output_path, ' CREATED')
    
    #model_path = path.join(dlp.PATH_OUTPUT,model_names+'-{epoch:02d}-{val_loss:.4f}.h5')
    #### Model CallBack Function #######################################
    
    checkpoint = MyCustomModelCehck(kpi = TRAINING_KPIS, 
                                   file_path = model_output_path, 
                                   monitor='val_loss', 
                                   model_names = model_names,
                                   scaler_filename = scaler_filename,
                                   x_feature_filename = x_feature_filename)
    
    early_stopping = EarlyStopping(patience = 60)
    reduceLR = ReduceLROnPlateau(
        monitor='val_loss',  # 검증 손실을 기준으로 callback이 호출됩니다
        factor=0.3,          # callback 호출시 학습률을 new_lr = lr * factor 로 줄입니다
        patience=20,         # epoch x 동안 개선되지 않으면 callback이 호출됩니다
        verbose= 2 ,
        cooldown = 10,      # 학습속도 감소 후 몇epoch 이후 평소 가동 제개 epoch 수
        min_lr = 0.00001    # 최소 Learining Rate
    )
    
    ###########################################################################
    if batch_data == 0:
        batch_size = 1
    else :
        batch_size = int(len(y_train) / batch_data)
    
    print("학습 실시 - 데이터 배치 Size [{}], Max Steps [{}]".format(batch_data,steps))    
    ##### 분산 학습 설정 ########################################################
    hist = model.fit(x_train, y_train, epochs=steps, batch_size=batch_size, validation_data=(x_val, y_val),verbose=2,callbacks=[reduceLR,early_stopping,checkpoint])
    
    last_echo = max(hist.epoch)
    ### 모델 학습 그래프 ##########
    train_graph(hist, model_names)
    
    #print("모델 Weight_file : [{}]".format(weights_file))
    
    #last_model_files = "model_last.h5"
    print("Last 모델 저장")
    #model.save(last_model_files)
    
    model_filename = os.path.join(model_output_path, '{}-{:04}.h5'.format(model_names,last_echo))
    model.save(model_filename)
    #self.model.save_weights(model_filename)
    TRAINING_KPIS.add_models(last_echo,['/model/{}'.format(model_filename),'/model/{}'.format(scaler_filename),'/model/{}'.format(x_feature_filename)])
    ###### model interense 결과 확인 ######
    ######auto model 저장 
    
    if autoupdate ==1 : 
        cp_model_filename = os.path.join(dlp.dataset_paths['AUTOUPDATE'], "data","model.h5")
        # cp_model_filename = os.path.join(dlp.dataset_paths['TEST'], "data","model.h5")
        cp_scaler_filename = os.path.join(dlp.dataset_paths['AUTOUPDATE'], "data","scaler.save")
        # cp_scaler_filename = os.path.join(dlp.dataset_paths['TEST'], "data","scaler.save")
        cp_x_feature_filename = os.path.join(dlp.dataset_paths['AUTOUPDATE'], "data","feature.save")
        # cp_x_feature_filename = os.path.join(dlp.dataset_paths['TEST'], "data","feature.save")
        joblib.dump(scaler, cp_scaler_filename)
        joblib.dump(feature_name, cp_x_feature_filename)
        model.save(cp_model_filename) 
        
        import json
        import requests

        config = {'DEFAULT': {'DEBUG': 'False',
          'SWAGGER_UI_DOC_EXPANSION': 'list',
          'VALIDATE': 'True',
          'MASK_S WAGGER': 'False',
          'ERROR_404_HELP': 'False',
          'API_PATH_INFER': '/api/infer',
          'API_PATH_INFO': '/api/info',
          'HOST': '0.0.0.0',
          'LOG_NAME': 'dlp_inference_service',
          'LOG_FILENAME': 'dlp_inference_service.log'}}

        IP = inferip#'10.88.126.245:31188'#'모델 추론 IP:port'# 추론서비스에서 운영/test IP다름, test->운영변경 시 확인필요
        MODEL_ID = modelid#'모델 ID'

        request_df = pd.DataFrame([1],columns = ['UPDATE'])
        data_tmp = request_df.to_json()
        print("Dataframe -> Json 변경 출력")
#         display(data_tmp)
        data = '{"data":'+ data_tmp +'}'
        headers = {"Content-type": "application/json"} 
        resp = requests.post('http://%s%s/%s'%(IP,config['DEFAULT']['API_PATH_INFER'],MODEL_ID), data=data, headers=headers)
        result = resp.json()
        print(result)
    ############################################################        
    ### weights_file 검색 #################
    import glob
    #list_of_files = glob.glob(f"{model_output_path}/*.h5")
    #weights_file = max(list_of_files, key=os.path.getctime)
    filst = sorted(glob.glob(f"{model_output_path}/*.h5"), key=os.path.getctime, reverse=True) # 파일 생성일
    len_file = len(filst)
    
    for i in range(2):
        #now_file_names = filst[len_file-1-i]
        now_file_names = filst[i]
        now_file_name = [s for s in now_file_names.split('/') if ".h5" in s][0].split('.')[0]
        print("######### 모델 결과 확인 {} ################".format(now_file_name))
    ### 수정 모델 파일 Load Weight가 아닌 실제 모델 저장 ####
        #model.load_weights(weights_file)
        model= tf.keras.models.load_model(now_file_names)
        ###### print 분석 결과 ##################
        pred_y = model.predict(df_x)
        result_data = pd.DataFrame(data = pred_y, columns=["Pred"], index =df_Y.index )
        result_data["Actual"] = df_Y.values
        result_data.loc[y_train.index,"Check"] = "train"
        result_data.loc[y_test.index,"Check"] = "test"
        result_data.loc[y_val.index,"Check"] = "valid"
        result_data.Check = pd.Categorical(result_data.Check, categories = ['train', 'test', 'valid']) 
        result_data["Error"] = abs(result_data["Pred"]-result_data["Actual"])
        result_data["MAPE"] = round(abs(result_data["Pred"]-result_data["Actual"])/result_data["Actual"] *100,2)
        file_name = path.join(dlp.PATH_OUTPUT,"{}-result.csv".format(now_file_name))
        result_data.to_csv(file_name)

        def func(x):
            d = {}
            d['Count'] = len(x)
            d['MAE'] = round(x['Error'].mean(),3)
            d['MAPE'] = round(np.mean(np.abs(x['Pred']-x['Actual'])/x['Actual'] * 100),2)
            return pd.Series(d, index=['Count', 'MAE', 'MAPE'])

        result_data_summary = result_data.groupby(["Check","GRADE"]).apply(func)
        print(result_data_summary)
        result_data_summary.to_csv(path.join(dlp.PATH_OUTPUT, "{}-summary.csv".format(now_file_name)))

        #model_names = "{}{}-{}".format(factory,line_no,Y_std)
        model_names = now_file_name
        acc_graph(result_data,model_names)

        from sklearn.metrics import r2_score
        valid_data = result_data.query("Check == 'valid'")
        print("{} - Total MAPE".format(now_file_name))
        print(round(np.mean(np.abs(valid_data['Pred']-valid_data['Actual'])/valid_data['Actual'] * 100),2))
        print("{} - Total R2".format(now_file_name))
        print(round(r2_score(valid_data.dropna().Actual,valid_data.dropna().Pred),2))
    print("#########################################################################################")
    
    del model
#     trend_make(trend_start_time,DATA_LABEL,Qual)
    
if __name__ == "__main__":
    #model_path = dlp.PATH_OUTPUT

    main()
