# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd



def volatility_summary(market_vol_res,model_vol_res):
    '''
    계산된 종합 변동 결과를 토대로 당일 변동 유무를 판단하는 함수
    
    1. 변수 종류 (모델소속, 시장소속) > 군집 별로 소속 변수의 loading 별로 가중치를 계산 (std_loadings)
    2. 군집별로 실행일의 변동 / 기준 변동값 의 std_loadings의 가중평균을 구함
    3. 모델/시장의 군집 중요도 (cluster_loadings)별로 2번 결과의 가중 평균을 구함
    4. 최종 result_volatility가 1을 넘는지 확인하고, 1을 넘을 경우 변동으로서 처리함 (+군집 유형 정보를 포함함 --> model, in_model_clusters, not_in_model_clusters)
    
    Output
    위 과정이 완료된 데이터 테이블
    
    '''
    
    
    if (market_vol_res['class'].unique()[0] != 'bulk') | (model_vol_res['class'].unique()[0] != 'model'):
        raise Exception('Check input dataframes, the order should be market result , model result')
        
    else:
        bulk_concat=market_vol_res
        model_concat=model_vol_res

        def loadings_processInput(row):
            row.index=row['column']
            return row['loadings']/sum(row['loadings'])

        result_df=pd.concat([model_concat,bulk_concat])
        result_df['target_over_ref']=result_df['target_coef']/result_df['ref_value']
        standardized_loadings=result_df.groupby(['date','cluster','class']).apply(loadings_processInput).to_frame().reset_index().rename(columns={'loadings':'std_loadings'})
        result_df=result_df.merge(standardized_loadings,how='left',left_on=['date','cluster','class','column'],right_on=['date','cluster','class','column'])

        
        cluster_loadings_df=result_df[['date','cluster','class','cluster_loadings']].dropna().drop_duplicates()

        
        cluster_sr_ref=model_concat.groupby('date')['cluster'].unique()
        bulk_cluster_sr_ref=bulk_concat.groupby('date')['cluster'].unique()
        
        in_model_ls=[]
        for idx, row in cluster_loadings_df.iterrows():
            if row['class']=='model':
                in_model_ls.append('NA')
            else:
                row_cluster=row['cluster']
                in_model_ls.append(row_cluster in np.setdiff1d(bulk_cluster_sr_ref.loc[row['date']],cluster_sr_ref.loc[row['date']]))
        cluster_loadings_df['in_model']=in_model_ls

        
        def get_variance_ratio_processInput(row):
            return np.average(row['target_over_ref'].values,weights=row['std_loadings'].values)
        def get_variance_ratio_class(row):
            return row.groupby('class').apply(get_variance_ratio_processInput).to_frame()

        result_df_gr=result_df.groupby(['date','cluster']).apply(get_variance_ratio_class).rename(columns={0:'weighted_volatility'}).reset_index()
        result_df_gr=result_df_gr.merge(cluster_loadings_df,how='left',left_on=['date','cluster','class'],right_on=['date','cluster','class'])

        
        dfs=[]
        for idx, row in result_df_gr.groupby(['date','class','in_model']):
            row['cluster_loadings']=row['cluster_loadings']**2/np.sum(row['cluster_loadings']**2)
            date_weighted_result_volatility=np.average(row['weighted_volatility'],weights=row['cluster_loadings'])
            df=pd.DataFrame({'date':idx[0],'class':idx[1],'in_model':idx[2],'result_volatility':date_weighted_result_volatility},index=[0])
            dfs.append(df)

        
        final_res=pd.concat(dfs)
        final_res['result_volatility_bin']=np.where(final_res['result_volatility']>1,1,0)
        final_res['vol_class']=np.select([(final_res['class']=='model'),
                                         ((final_res['class']=='bulk') & (final_res['in_model']==False)),
                                         ((final_res['class']=='bulk') & (final_res['in_model']==True))],['model','not_in_model_clusters','in_model_clusters'])
        
        final_res_piv=final_res.pivot(index='date',columns='vol_class',values='result_volatility_bin')

        return final_res_piv
